"""ImageNet-1K pretrained ANN, low-L QCFS and matched signed-ECL evaluation."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
from functools import partial
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from scripts.train_tiny_imagenet import restore_rng, rng_state, write
from src.imagenet1k import (
    TRAIN_COUNT, VAL_COUNT, ImageNetECL, load_dataset, load_initializer,
    load_qcfs_initializer, make_model,
)
from src.runtime import digest, save
from src.imagenet_parallel import EpochBatchShard, ImageNetRanks
from src.tiny_imagenet import SEED, calibrate_thresholds, install_qcfs
from src.conversion.activation_sites import activation_sites
from src.conversion.channel_qcfs_source import install_channel_qcfs
from src.conversion.group_neuron_imagenet import IMAGENET_GN_METHODS, ImageNetGroupNeuron
from src.conversion.qcfs_ecl_resnet18 import AuthorQCFS, DualThresholdSequence
from src.conversion.triangular_density_horizon import TriangularDensityHorizonSequence


SNN_STAGES = ('triangular', 'density', *IMAGENET_GN_METHODS)
RESNET_LAYER_LR_SCALES = dict(stem=.0625, layer1=.125, layer2=.25, layer3=.5, layer4=1., fc=1.)


def loader(dataset, batch, workers, *, sampler=None, seed=SEED, start_method=None):
    return DataLoader(dataset, batch_size=batch, num_workers=workers, pin_memory=True,
                      sampler=sampler, generator=torch.Generator().manual_seed(seed),
                      multiprocessing_context=start_method)


@torch.inference_mode()
def evaluate(model, batches, device, ranks=ImageNetRanks()):
    model.eval()
    correct = top5 = count = 0
    loss = 0.
    original = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for images, labels in batches:
            labels = labels.to(device, non_blocking=True)
            logits = model(images.to(device, non_blocking=True)).float()
            ranked = logits.topk(5, dim=1).indices
            correct += int((ranked[:, 0] == labels).sum())
            top5 += int((ranked == labels[:, None]).any(dim=1).sum())
            count += len(labels)
            loss += float(F.cross_entropy(logits, labels, reduction='sum'))
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = original
    count, correct, top5, loss = ranks.sum_metrics(device, count, correct, top5, loss)
    if count != VAL_COUNT or not math.isfinite(loss):
        raise ValueError(f'Invalid official validation pass, count={count} CE sum={loss}')
    return dict(count=count, correct=correct, top1=100*correct/count,
                top5=100*top5/count, ce=loss/count)


def require_evaluated_checkpoint(checkpoint, epoch):
    path = checkpoint.with_name(f'test_epoch{epoch}.json')
    evaluation = json.loads(path.read_text())
    if (evaluation['count'] != VAL_COUNT or evaluation['evaluated_epoch'] != epoch
            or evaluation['checkpoint_sha256'] != digest(checkpoint)):
        raise ValueError(f'Checkpoint {checkpoint} lacks a bound official evaluation for epoch {epoch}')


def install_saved_qcfs(model, levels, thresholds, config):
    if config.get('threshold_granularity') == 'channel':
        install_channel_qcfs(model, thresholds, levels)
    else:
        install_qcfs(model, levels, thresholds)


def expand_learned_qcfs_thresholds(model, levels):
    units = {
        name: model.get_submodule(name).thresh.detach().reshape(-1).expand(channels).clone().cpu()
        for name, channels in activation_sites(model)
    }
    install_channel_qcfs(model, units, levels)
    return units


def enable_snn_threshold_training(model, *, channelwise=False):
    for module in model.modules():
        if isinstance(module, DualThresholdSequence):
            threshold = module.threshold
            if threshold.numel()!=1 and not channelwise:
                raise ValueError('SNN threshold fine-tuning requires scalar source thresholds')
            del module.threshold
            module.register_parameter('threshold', torch.nn.Parameter(threshold))


def fitted_qcfs(architecture, checkpoint, entry_sha, levels, input_profile, *, checkpoint_epoch=None):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    recipe = state['config']
    if (recipe['stage'], recipe['architecture'], recipe['L'], recipe['manifest_sha256']) != (
            'qcfs', architecture, levels, entry_sha):
        raise ValueError('QCFS source does not match the requested architecture, L and data')
    expected_epoch = recipe['epochs'] if checkpoint_epoch is None else checkpoint_epoch
    if (not 1 <= expected_epoch <= recipe['epochs'] or state['epoch'] != expected_epoch
            or state['examples'] != expected_epoch * TRAIN_COUNT):
        raise ValueError('QCFS source does not contain the requested complete training epochs')
    if checkpoint_epoch is not None:
        require_evaluated_checkpoint(checkpoint, checkpoint_epoch)
    if recipe.get('input_profile') != input_profile:
        raise ValueError('QCFS source preprocessing differs from SNN preprocessing')
    pooling = recipe.get('pooling', 'average')
    if pooling not in ('average', 'max_before_activation'):
        raise ValueError('Unknown QCFS source pooling recipe')
    model = make_model(architecture, average_pool=pooling == 'average',
                       maxpool_before_activation=pooling == 'max_before_activation')
    install_saved_qcfs(model, levels, state['thresholds'], recipe)
    model.load_state_dict(state['model'], strict=True)
    return model


def initial_thresholds(model, val, train, batch, workers, device, levels):
    # Use only training images. Temporarily use the deterministic evaluation transform.
    selected = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED))[:2048].tolist()
    original = train.transform
    train.transform = val.transform
    try:
        return calibrate_thresholds(model.to(device).eval(),
            loader(Subset(train, selected), min(batch, 64), workers), levels, sample_seed=SEED)
    finally:
        train.transform = original


def save_checkpoint(path, model, optimizer, config, thresholds, epoch, updates, *, rng_by_rank=None):
    state = dict(model={name: value.detach().cpu() for name, value in model.state_dict().items()},
                 optimizer=optimizer.state_dict(), rng=rng_state(), config=config,
                 thresholds=thresholds, epoch=epoch, updates=updates, examples=epoch*TRAIN_COUNT)
    if rng_by_rank is not None:
        state['rng_by_rank'] = rng_by_rank
    save(path, state)


def teacher_for(args, train, device, *, logits_only=False):
    kind = 'resnet101_v2' if logits_only else args.teacher_kind
    weights_path = args.logits_teacher_weights if logits_only else args.teacher_weights
    profile_path = args.logits_teacher_profile if logits_only else args.teacher_profile
    if kind == 'resnet101_v2':
        from torchvision.models import resnet101

        teacher = resnet101(weights=None)
        weights = torch.load(weights_path, map_location='cpu', weights_only=True)
        teacher.load_state_dict(weights, strict=True)
    else:
        teacher = make_model('resnet34')
        load_initializer(teacher, 'resnet34', weights_path)
    teacher = teacher.to(device).eval().requires_grad_(False)
    target_norm = json.loads(profile_path.read_text())['pretrained_cfg']
    student_norm = train.transform.transforms[-1]
    if (list(student_norm.mean), list(student_norm.std)) == (target_norm['mean'], target_norm['std']):
        return teacher, None, None

    def vector(values):
        return torch.as_tensor(values, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    multiplier = vector(student_norm.std) / vector(target_norm['std'])
    offset = (vector(student_norm.mean) - vector(target_norm['mean'])) / vector(target_norm['std'])
    return teacher, multiplier, offset


def checkpoint_evaluation(args, epoch, metrics):
    last = args.output/'last.pt'
    retained = args.output/f'epoch{epoch}.pt'
    pending = retained.with_suffix('.link')
    pending.unlink(missing_ok=True)
    os.link(last, pending)
    pending.replace(retained)
    write(args.output/f'test_epoch{epoch}.json',
          dict(**metrics,checkpoint_sha256=digest(retained),evaluated_epoch=epoch))


def forward_with_features(model, layers, images, timesteps, *, spatial_attention=False, **forward_options):
    features = []

    def capture(_module, _inputs, output):
        pooled = F.adaptive_avg_pool2d(output, (4, 4)).float()
        integrated = pooled.unflatten(0, (timesteps, len(images))).mean(0)
        if spatial_attention:
            energy = integrated.square().mean(1).flatten(1)
            features.append(energy - energy.mean(1,keepdim=True))
        else:
            features.append(integrated.flatten(1))

    with ExitStack() as hooks:
        for layer in layers:
            hooks.enter_context(layer.register_forward_hook(capture))
        logits = model(images, **forward_options)
    return logits, features[0] if len(layers) == 1 else torch.stack(features, dim=1)


def forward_with_stage4(model, layer4, images, timesteps, *, spatial_attention=False, **forward_options):
    return forward_with_features(model, (layer4,), images, timesteps,
                                 spatial_attention=spatial_attention, **forward_options)


def distillation_layers(backbone, stages):
    return tuple(getattr(backbone, f'layer{stage}') for stage in stages)


def distillation_targets(teacher_pack, images, args, *, logits_teacher_pack=None):
    teacher, multiplier, offset = teacher_pack
    probabilities, features = [], []
    layers = distillation_layers(teacher, getattr(args, 'r101_attention_stages', (4,))) if args.feature_kd_weight else ()
    for part in images.split(args.teacher_chunk):
        teacher_input = part if multiplier is None else part * multiplier + offset
        if args.feature_kd_weight:
            logits, feature = forward_with_features(teacher, layers, teacher_input, 1,
                spatial_attention=getattr(args,'r101_spatial_feature_kd',False))
            features.append(feature)
        else:
            logits = teacher(teacher_input)
        if logits_teacher_pack is not None:
            logits_teacher, logits_multiplier, logits_offset = logits_teacher_pack
            logits_input = part if logits_multiplier is None else part * logits_multiplier + logits_offset
            logits = logits_teacher(logits_input)
        probabilities.append((logits.float()/args.kd_temperature).softmax(1))
    return torch.cat(probabilities), torch.cat(features) if features else None


def top1_margin_loss(logits, labels):
    scores, classes = logits.topk(2, dim=1)
    competitor = torch.where(classes[:, 0] == labels, scores[:, 1], scores[:, 0])
    true_score = logits.gather(1, labels[:, None]).squeeze(1)
    return F.softplus(competitor - true_score).mean()


def teacher_guided_cross_entropy(logits, labels, teacher_probabilities):
    student_wrong = logits.detach().argmax(1).ne(labels)
    teacher_right = teacher_probabilities.argmax(1).eq(labels)
    losses = F.cross_entropy(logits, labels, reduction='none')
    return (losses * (1. + (student_wrong & teacher_right))).mean()


def decoupled_teacher_kl(student_log_probs, teacher_probabilities, labels):
    target = labels.reshape(-1, 1)
    is_target = torch.zeros_like(student_log_probs, dtype=torch.bool).scatter_(1, target, True)
    student_other = student_log_probs.masked_fill(is_target, -1e9)
    other_student_mass = student_other.logsumexp(1, keepdim=True)
    teacher_other = teacher_probabilities.masked_fill(is_target, 0.)
    other_teacher_mass = teacher_other.sum(1, keepdim=True)
    teacher_binary = torch.cat((teacher_probabilities.gather(1, target), other_teacher_mass), dim=1)
    student_binary = torch.cat((student_log_probs.gather(1, target), other_student_mass), dim=1)
    binary_kl = F.kl_div(student_binary, teacher_binary, reduction='batchmean')
    other_kl = F.kl_div(student_other - other_student_mass,
                       teacher_other / other_teacher_mass.clamp_min(1e-12), reduction='batchmean')
    return binary_kl + 2 * other_kl


def teacher_kl(student_log_probs, teacher_probabilities, labels, *,
               correct_only=False, protect_student_correct=False):
    if not correct_only and not protect_student_correct:
        return F.kl_div(student_log_probs, teacher_probabilities, reduction='batchmean')
    per_image_kl = F.kl_div(student_log_probs, teacher_probabilities, reduction='none').sum(dim=1)
    teacher_correct = teacher_probabilities.argmax(dim=1).eq(labels)
    keep = teacher_correct
    if protect_student_correct:
        keep = teacher_correct | student_log_probs.argmax(dim=1).ne(labels)
    return torch.where(keep,per_image_kl,0.).mean()


def record_snn_parallel_resume(args, config, checkpoint, ranks):
    previous = checkpoint['config']
    previous_size = previous.get('world_size', 1)
    history = previous.get('snn_parallelism_history', [])
    changed = previous_size != ranks.world_size or (
        ranks.parallel and any(previous[name] != config[name] for name in ('batch_size', 'workers')))
    if changed:
        if not args.reconfigure_snn_parallelism or args.stage not in SNN_STAGES:
            raise ValueError('Changing SNN rank count or DDP batch/workers requires an explicit epoch-boundary resume')
        if checkpoint['examples'] != checkpoint['epoch'] * TRAIN_COUNT:
            raise ValueError('Changing SNN rank count requires a checkpoint after a complete epoch')
        history = [*history, dict(next_epoch=checkpoint['epoch'] + 1,
                                 old_world_size=previous_size, new_world_size=ranks.world_size,
                                 old_batch_size=previous['batch_size'], new_batch_size=config['batch_size'],
                                 old_workers=previous['workers'], new_workers=config['workers'])]
    if history:
        config['snn_parallelism_history'] = history


def restore_training_rng(checkpoint, ranks):
    previous_size = checkpoint['config'].get('world_size', 1)
    previous_states = checkpoint.get('rng_by_rank', [checkpoint['rng']])
    if len(previous_states) != previous_size:
        raise ValueError('The checkpoint is missing saved rank RNG states')
    if ranks.rank < previous_size:
        restore_rng(previous_states[ranks.rank])
    else:
        # The next epoch's global data permutation still uses SEED + epoch.
        # Give newly added ranks a distinct deterministic model RNG stream.
        seed = SEED + checkpoint['epoch'] * TRAIN_COUNT + ranks.rank
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)


def record_snn_lr_resume(args, config, checkpoint):
    previous = checkpoint['config'].get('snn_lr_resume')
    new_peak = args.resume_snn_lr
    if new_peak is None or (previous and previous['peak_lr'] == new_peak):
        if previous is not None:
            config['snn_lr_resume'] = previous
        return
    completed = checkpoint['epoch']
    if checkpoint['examples'] != completed * TRAIN_COUNT or not 1 <= completed < args.epochs:
        raise ValueError('An SNN learning-rate change requires a complete nonterminal epoch')
    config['snn_lr_resume'] = dict(
        first_epoch=completed + 1, peak_lr=new_peak, end_lr=min(.0001, new_peak),
        previous=previous)


def epoch_learning_rate(args, config, epoch):
    if extension := config.get('extension'):
        start = extension['base_epochs'] + 1
        progress = (epoch - start) / max(1, args.epochs - start)
        cosine = .5 * (1 + math.cos(math.pi * progress))
        return extension['end_lr'] + (args.lr - extension['end_lr']) * cosine
    phase = config.get('snn_lr_resume')
    if phase and epoch >= phase['first_epoch']:
        fraction = (epoch - phase['first_epoch']) / max(1, args.epochs - phase['first_epoch'])
        span = .5 * (1 + math.cos(math.pi * fraction))
        return phase['end_lr'] + (phase['peak_lr'] - phase['end_lr']) * span
    if epoch <= args.warmup_epochs:
        return args.lr * epoch / args.warmup_epochs
    position = epoch - args.warmup_epochs - 1
    duration = max(1, args.epochs - args.warmup_epochs - 1)
    span = .5 * (1 + math.cos(math.pi * position / duration))
    floor = min(.0001, args.lr)
    return floor + (args.lr - floor) * span


def train_model(model, train, validation, args, config, device, resume, thresholds, teacher_pack=None,
                *, ranks=ImageNetRanks(), logits_teacher_pack=None):
    cutmix_prob = config.get('cutmix_probability', 0.)
    prefix_weight = config.get('prefix_loss_weight', 0.)
    forward_options = {'prefix_steps': config['prefix_loss_steps']} if prefix_weight else {}
    if args.feature_kd_weight:
        student_backbone = model if args.stage == 'qcfs' else model.source
        student_layers = distillation_layers(student_backbone, getattr(args, 'r101_attention_stages', (4,)))
        feature_horizon = 1 if args.stage == 'qcfs' else args.T
    cutmix = None
    if cutmix_prob:
        from torchvision.transforms.v2 import CutMix

        cutmix = CutMix(num_classes=1000)
    training_model = model
    if ranks.parallel:
        training_model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[ranks.rank], broadcast_buffers=False, gradient_as_bucket_view=True)
    teacher_stream = None
    if args.aux_teacher:
        from src.imagenet_teacher_stream import TeacherStream

        teacher_stream = TeacherStream(next(teacher_pack[0].parameters()).device)
        teacher_targets = partial(distillation_targets, teacher_pack, args=args,
                                  logits_teacher_pack=logits_teacher_pack)
    quantizers = [module for module in model.modules() if isinstance(module, AuthorQCFS)]
    anneal_epochs = config.get('qcfs_relu_anneal_epochs', 0)
    quantized_fraction = 1.
    if anneal_epochs:
        def blend_with_relu(quantizer, inputs, quantized):
            if quantizer.training and quantized_fraction < 1.:
                relu = inputs[0].relu().to(quantized.dtype)
                return torch.lerp(relu, quantized, quantized_fraction)
            return quantized

        for quantizer in quantizers:
            quantizer.register_forward_hook(blend_with_relu)
    threshold_params = [module.thresh for module in quantizers]
    if args.train_snn_thresholds or args.resnet_snn_tail_thresholds:
        threshold_params.extend(module.threshold for module in model.modules()
                                 if isinstance(module,DualThresholdSequence) and module.threshold.requires_grad)
    threshold_ids = {id(p) for p in threshold_params}
    layer_scales = config.get('resnet_layer_lr_scales')
    if layer_scales:
        base_params = {}
        for name, parameter in model.source.named_parameters():
            if parameter.requires_grad and id(parameter) not in threshold_ids:
                stage = name.split('.', 1)[0]
                scale = layer_scales.get(stage, layer_scales['stem'])
                base_params.setdefault(scale, []).append(parameter)
        groups = [dict(params=parameters, scale=scale, weight_decay=args.weight_decay)
                  for scale, parameters in base_params.items()]
    else:
        groups = [dict(params=[p for p in model.parameters() if id(p) not in threshold_ids
                               and (not args.vgg_snn_head_only or p.requires_grad)],
                       scale=1., weight_decay=args.weight_decay)]
    if threshold_params:
        groups.append(dict(params=threshold_params,
                           scale=config.get('qcfs_threshold_lr_scale', .1), weight_decay=0.))
    optimizer = torch.optim.SGD(groups, lr=args.lr, momentum=.9)
    first, updates = 1, 0
    if resume:
        optimizer.load_state_dict(resume['optimizer'])
        if config.get('qcfs_channels_last', False) != resume['config'].get('qcfs_channels_last', False):
            for parameter, buffers in optimizer.state.items():
                momentum = buffers.get('momentum_buffer')
                if momentum is not None and momentum.ndim == 4:
                    layout = (torch.channels_last if parameter.is_contiguous(memory_format=torch.channels_last)
                              else torch.contiguous_format)
                    buffers['momentum_buffer'] = momentum.contiguous(memory_format=layout)
        restore_training_rng(resume, ranks)
        first, updates = resume['epoch']+1, resume['updates']
        resumed = dict(next_epoch=first, completed_epochs=first-1, updates=updates,
                       training_images=resume['examples'], pid=os.getpid(),
                       qcfs_backend=config.get('qcfs_backend'))
        if ranks.primary:
            write(args.output/'resume.json', resumed)
            print(json.dumps({'resume': resumed}), flush=True)
        saved_epoch = first - 1
        if (saved_epoch in config['official_eval_epochs']
                and not (args.output/f'test_epoch{saved_epoch}.json').is_file()):
            score = evaluate(model, validation, device, ranks)
            if ranks.primary:
                checkpoint_evaluation(args, saved_epoch, score)
            ranks.barrier()
    final_epoch = args.stop_after_epoch
    if not first <= final_epoch <= args.epochs:
        raise ValueError('Stop epoch must follow the restored checkpoint and fit the schedule')
    for epoch in range(first, final_epoch+1):
        model.train()
        if args.vgg_snn_head_only:
            for node in model.source.classifier.modules():
                if isinstance(node, torch.nn.Dropout):
                    node.eval()
        if args.update_snn_bn:
            for node in model.modules():
                if isinstance(node, torch.nn.modules.batchnorm._BatchNorm):
                    node.train()
        fast_vgg = args.fast_vgg_convolution and epoch > args.vgg_fast_after_epoch
        if args.fast_vgg_convolution:
            model.fast_vgg_convolution = fast_vgg
        use_bf16 = args.train_precision == 'bf16' and (not args.fast_vgg_convolution or fast_vgg)
        teacher_bf16 = args.teacher_bf16 or use_bf16
        rate = epoch_learning_rate(args, config, epoch)
        for group in optimizer.param_groups:
            group['lr'] = rate*group['scale']
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED+epoch))
        shard = None
        if ranks.parallel:
            shard = EpochBatchShard(order, args.batch_size, ranks.rank, ranks.world_size)
            batches = DataLoader(train, batch_sampler=shard, num_workers=args.workers, pin_memory=True,
                                 generator=torch.Generator().manual_seed(SEED+epoch+ranks.rank*TRAIN_COUNT),
                                 multiprocessing_context=args.loader_start_method)
        else:
            batches = loader(train, args.batch_size, args.workers, sampler=order.tolist(), seed=SEED+epoch,
                             start_method=args.loader_start_method)
        seen = proxy_seen = 0
        use_qcfs_proxy = args.qcfs_proxy_levels is not None and epoch >= args.qcfs_proxy_start_epoch
        correct = torch.zeros((), device=device, dtype=torch.int64)
        total_loss = torch.zeros((), device=device, dtype=torch.float64)
        total_ce = torch.zeros_like(total_loss)
        total_kd = torch.zeros_like(total_loss)
        total_feature_kd = torch.zeros_like(total_loss) if args.feature_kd_weight else None
        total_prefix = torch.zeros_like(total_loss) if prefix_weight else None
        loss_totals = (total_loss, total_ce, total_kd)
        extra_metric_names = []
        if total_feature_kd is not None:
            loss_totals += (total_feature_kd,)
            extra_metric_names.append('train_feature_kd')
        if total_prefix is not None:
            loss_totals += (total_prefix,)
            extra_metric_names.append('train_prefix_ce_kd')
        started = time.monotonic()
        if ranks.primary and args.stage in IMAGENET_GN_METHODS:
            write(args.output/'status.json', dict(status='starting_epoch', epoch=epoch,
                                                  epochs=final_epoch, train_seen_this_epoch=0))
        if teacher_stream is not None:
            batches_with_targets = teacher_stream.prefetch(batches, teacher_targets, bf16=teacher_bf16)
        else:
            batches_with_targets = ((batch, None) for batch in batches)
        for batch_index, ((images, labels), pending_targets) in enumerate(batches_with_targets):
            if anneal_epochs:
                progress = epoch - 1 + (batch_index + 1) / len(batches)
                quantized_fraction = min(1., progress / anneal_epochs)
            if use_qcfs_proxy:
                use_coarse_grid = batch_index % 2 == 1
                levels = args.qcfs_proxy_levels if use_coarse_grid else args.L
                for quantizer in quantizers:
                    quantizer.L = levels
                if use_coarse_grid:
                    proxy_seen += len(labels)
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            ce_labels = labels
            if cutmix is not None and len(labels) > 1 and torch.rand(()).item() < cutmix_prob:
                images, ce_labels = cutmix(images, labels)
            if config.get('qcfs_channels_last'):
                images = images.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            teacher_probabilities = teacher_features = None
            if teacher_pack is not None and teacher_stream is None:
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=teacher_bf16):
                    teacher_probabilities, teacher_features = distillation_targets(
                        teacher_pack, images, args, logits_teacher_pack=logits_teacher_pack)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                if not args.feature_kd_weight:
                    logits = training_model(images, **forward_options)
                else:
                    logits, student_features = forward_with_features(
                        training_model, student_layers, images, feature_horizon,
                        spatial_attention=args.r101_spatial_feature_kd, **forward_options)
            if teacher_stream is not None:
                teacher_probabilities, teacher_features = teacher_stream.receive_prefetched(
                    pending_targets, device)
            if prefix_weight:
                logits, prefix_logits = logits
            logits_fp32 = logits.float()
            ce = (teacher_guided_cross_entropy(logits_fp32, labels, teacher_probabilities)
                  if config.get('teacher_guided_error_ce') else F.cross_entropy(logits_fp32, ce_labels))
            supervised = top1_margin_loss(logits_fp32, labels) if args.top1_margin else ce
            kd = ce.new_zeros(())
            if teacher_probabilities is not None:
                student_log_probs = (logits_fp32/args.kd_temperature).log_softmax(1)
                if config.get('decoupled_kd'):
                    kd = decoupled_teacher_kl(student_log_probs, teacher_probabilities, labels)
                else:
                    kd = teacher_kl(student_log_probs, teacher_probabilities, labels,
                                    correct_only=args.kd_correct_only, protect_student_correct=args.kd_protect_correct)
                kd = args.kd_temperature**2 * kd
            loss = supervised + args.kd_weight*kd
            if teacher_features is not None:
                feature_kd = (1 - F.cosine_similarity(student_features, teacher_features, dim=-1)).mean()
                loss = loss + args.feature_kd_weight * feature_kd
            if prefix_weight:
                prefix_logits = prefix_logits.float()
                prefix_ce = F.cross_entropy(prefix_logits, ce_labels)
                prefix_log_probs = (prefix_logits / args.kd_temperature).log_softmax(1)
                prefix_kd = args.kd_temperature**2 * teacher_kl(prefix_log_probs, teacher_probabilities, labels)
                prefix_loss = prefix_ce + args.kd_weight * prefix_kd
                loss = loss + prefix_weight * prefix_loss
            finite_loss = loss.isfinite()
            # DDP averages gradients across ranks. Weight the uneven tail by samples.
            backward_loss = loss if shard is None else loss * (
                ranks.world_size * len(labels) / shard.global_count(batch_index))
            backward_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            if not bool(finite_loss & grad_norm.isfinite()):
                raise RuntimeError('Nonfinite ImageNet training CE or gradient norm')
            optimizer.step()
            with torch.no_grad():
                for scale in threshold_params:
                    scale.clamp_min_(1.e-6)
                total_loss.add_(loss.detach().to(torch.float64) * len(labels))
                total_ce.add_(ce.detach().to(torch.float64) * len(labels))
                total_kd.add_(kd.detach().to(torch.float64) * len(labels))
                if total_feature_kd is not None:
                    total_feature_kd.add_(feature_kd.detach().to(torch.float64) * len(labels))
                if total_prefix is not None:
                    total_prefix.add_(prefix_loss.detach().to(torch.float64) * len(labels))
                correct.add_((logits.argmax(dim=1)==labels).sum())
            seen += len(labels)
            updates += 1
            if updates % 50 == 0:
                elapsed = time.monotonic()-started
                count, _, loss_sum, ce_sum, kd_sum, *extra_sums = ranks.sum_metrics(
                    device, seen, correct, *loss_totals)
                if ranks.primary:
                    progress = dict(status='running', epoch=epoch, epochs=final_epoch,
                          train_seen_this_epoch=count, training_images=(epoch-1)*TRAIN_COUNT+count,
                          steps=updates, train_loss=loss_sum/count, train_ce=ce_sum/count,
                          train_kd=kd_sum/count, images_per_s=count/elapsed,
                          peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
                    progress.update({key: value/count for key, value in zip(extra_metric_names, extra_sums)})
                    write(args.output/'status.json', progress)
        seen, correct_count, loss_sum, ce_sum, kd_sum, *extra_sums = ranks.sum_metrics(
            device, seen, correct, *loss_totals)
        if seen != TRAIN_COUNT:
            raise ValueError('Incomplete training epoch')
        if use_qcfs_proxy:
            for quantizer in quantizers:
                quantizer.L = args.L
        row = dict(epoch=epoch, steps=updates, training_images=epoch*seen, train_loss=loss_sum/seen,
                   train_ce=ce_sum/seen, train_kd=kd_sum/seen,
                   train_top1=100*correct_count/seen, epoch_seconds=time.monotonic()-started,
                   order_sha256=digest_order(order), lr=rate,
                   train_precision='bf16' if use_bf16 else 'fp32')
        row.update({key: value/seen for key, value in zip(extra_metric_names, extra_sums)})
        if use_qcfs_proxy:
            row['qcfs_proxy_images'] = proxy_seen
            row['qcfs_source_grid_images'] = seen - proxy_seen
        if anneal_epochs:
            row['qcfs_anneal_fraction_at_end'] = quantized_fraction
        if epoch in config['official_eval_epochs'] or epoch == final_epoch:
            if ranks.primary:
                write(args.output/'status.json', dict(status='evaluating', **row))
            evaluation_started = time.monotonic()
            row['test'] = evaluate(model, validation, device, ranks)
            row['validation_seconds'] = time.monotonic() - evaluation_started
        rank_rng = ranks.gather_rng(rng_state()) if ranks.parallel else None
        if ranks.primary:
            saving_started = time.monotonic()
            save_checkpoint(args.output/'last.pt', model, optimizer, config, thresholds, epoch, updates,
                            rng_by_rank=rank_rng)
            if 'test' in row:
                checkpoint_evaluation(args, epoch, row['test'])
            row['checkpoint_and_digest_seconds'] = time.monotonic() - saving_started
            with (args.output/'epochs.jsonl').open('a') as stream:
                stream.write(json.dumps(row)+'\n')
            write(args.output/'status.json',dict(status='running',**row))
            print(json.dumps(row),flush=True)
        ranks.barrier()
    return updates


def digest_order(order):
    import hashlib
    return hashlib.sha256(order.numpy().tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--architecture', choices=('resnet34','vgg16'), required=True)
    p.add_argument('--stage', choices=('initial','qcfs',*SNN_STAGES), required=True)
    p.add_argument('--initializer', type=Path)
    p.add_argument('--warm-start-qcfs', action='store_true')
    p.add_argument('--qcfs-warm-start-levels', type=int, choices=(4, 8, 16))
    p.add_argument('--qcfs-channel-thresholds', action='store_true')
    p.add_argument('--fused-channel-qcfs', action='store_true',
                   help='Fuse the channels-last QCFS activation and straight-through gradient')
    p.add_argument('--qcfs-threshold-lr-scale', type=float, default=.1,
                   help='QCFS threshold learning rate relative to weight learning rate')
    p.add_argument('--maxpool-before-activation', action='store_true')
    p.add_argument('--recalibrate-from-levels', type=int, choices=(4, 16))
    p.add_argument('--source', type=Path)
    p.add_argument('--source-checkpoint-epoch', type=int)
    p.add_argument('--qcfs-proxy-levels', type=int, choices=(4,))
    p.add_argument('--qcfs-proxy-start-epoch', type=int, default=1)
    p.add_argument('--qcfs-relu-anneal-epochs', type=int, default=0,
                   help='Gradually replace the training ReLU contribution with L8 QCFS')
    p.add_argument('--input-profile', type=Path)
    p.add_argument('--L', type=int, choices=(2,4,8,16), default=2)
    p.add_argument('--teacher-weights', type=Path)
    p.add_argument('--teacher-profile', type=Path)
    p.add_argument('--logits-teacher-weights', type=Path,
                   help='Optional ResNet101 V2 logits teacher alongside RA4 feature distillation')
    p.add_argument('--logits-teacher-profile', type=Path)
    p.add_argument('--teacher-kind', choices=('resnet34_ra4', 'resnet101_v2'), default='resnet34_ra4')
    p.add_argument('--kd-weight', type=float, default=0.)
    p.add_argument('--kd-protect-correct', action='store_true',
                   help='Suppress logits KD when the teacher is wrong and the student is correct')
    p.add_argument('--teacher-guided-error-ce', action='store_true',
                   help='Double labelled CE when the teacher gets an example right and the student misses it')
    p.add_argument('--kd-correct-only', action='store_true',
                   help='Apply logits distillation only where the teacher predicts the training label')
    p.add_argument('--decoupled-kd', action='store_true',
                   help='Separate target-vs-rest KL from conditional non-target KL')
    p.add_argument('--feature-kd-weight', type=float, default=0.)
    p.add_argument('--r101-spatial-feature-kd', action='store_true',
                   help='Align centered spatial energy from the same ResNet-101 logits teacher')
    p.add_argument('--r101-attention-stages', type=int, nargs='+', choices=(1, 2, 3, 4),
                   default=(4,), help='ResNet stages used for the spatial feature loss')
    p.add_argument('--kd-temperature', type=float, default=2.)
    p.add_argument('--teacher-chunk', type=int, default=64)
    p.add_argument('--warm-start-snn', type=Path)
    p.add_argument('--warm-start-snn-checkpoint-epoch', type=int)
    p.add_argument('--extend-snn-from', type=Path, help='Continue a completed SNN checkpoint with optimizer and RNG intact')
    p.add_argument('--transfer-t4-to-t2', action='store_true')
    p.add_argument('--transfer-t8-to-t4', action='store_true')
    p.add_argument('--fast-ecl-eval', action='store_true',
                   help='Fuse signed FP32 event evaluation while preserving accumulation order')
    p.add_argument('--evaluate-initial-snn', action='store_true',
                   help='Record an official test of the SNN before the first optimizer update')
    p.add_argument('--evaluate-direct-before-warm-start', action='store_true',
                   help='Measure the QCFS direct conversion before loading the SNN donor')
    p.add_argument('--update-snn-bn', action='store_true')
    p.add_argument('--top1-margin', '--vgg-top1-margin', action='store_true',
                   help='Optimize the true-class margin to the strongest competitor during Full J')
    p.add_argument('--resnet-unfreeze-stage3', action='store_true',
                   help='Train the third residual stage as well during ResNet34 tail tuning')
    p.add_argument('--resnet-layer-lr-decay', action='store_true',
                   help='Use smaller SGD steps for earlier stages during full ResNet34 fine-tuning')
    p.add_argument('--resnet-damp-identity-temporal-credit', action='store_true',
                   help='Keep Full J in residual branches and halve redistribution in identity shortcuts')
    p.add_argument('--resnet-train-membrane-jitter', action='store_true',
                   help='Use a small training-only initial membrane offset in each residual block')
    p.add_argument('--resnet-snn-tail-only', action='store_true',
                   help='Freeze the ResNet stem and stages 1–3, and train stage 4 and the head')
    p.add_argument('--vgg-snn-head-only', action='store_true',
                   help='Freeze VGG convolutional features and train its spiking classifier without dropout')
    p.add_argument('--train-snn-thresholds', action='store_true')
    p.add_argument('--resnet-snn-tail-thresholds', action='store_true',
                   help='Learn per-channel stage-4 thresholds during ResNet34 eight-step tail tuning')
    p.add_argument('--eval-epochs', type=int, nargs='+')
    p.add_argument('--T', type=int, choices=(2, 4, 8), default=2)
    p.add_argument('--direct-eval-horizons', type=int, nargs='+', choices=(2, 4, 8), default=(2, 4))
    p.add_argument('--extend-qcfs-schedule', action='store_true',
                   help='Increase the QCFS epoch budget when resuming a verified checkpoint')
    p.add_argument('--ann-only', action='store_true',
                   help='Finish QCFS training after official ANN validation, before SNN conversion')
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--stop-after-epoch', type=int, required=True)
    p.add_argument('--batch-size', type=int, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--loader-start-method', choices=('fork', 'forkserver', 'spawn'))
    p.add_argument('--lr', type=float, default=.01)
    p.add_argument('--warmup-epochs', type=int, default=0)
    p.add_argument('--weight-decay', type=float, default=5e-4)
    p.add_argument('--train-precision', choices=('fp32', 'bf16'), default='fp32')
    p.add_argument('--train-crop-min-area', type=float,
                   help='Raise the minimum area of the training RandomResizedCrop')
    p.add_argument('--cutmix-prob', type=float, default=0.,
                   help='Probability of training on a CutMix batch with matching teacher inputs')
    p.add_argument('--prefix-loss-weight', type=float, default=0.,
                   help='Add CE+KD on the first six steps of the training trajectory')
    p.add_argument('--disable-train-tf32', action='store_true',
                   help='Disable TF32 convolution and matmul throughout training')
    p.add_argument('--teacher-bf16', action='store_true',
                   help='Use BF16 teacher autocast independently of the student precision')
    p.add_argument('--qcfs-channels-last', action='store_true',
                   help='Use a channels-last layout in BF16 QCFS training')
    p.add_argument('--compact-bf16-ecl', action='store_true',
                   help='Keep BF16 currents with FP32 Full-J neuron arithmetic')
    p.add_argument('--compact-vgg-charge', action='store_true',
                   help='Fuse the BF16 cast into VGG neuron and pool outputs that feed a convolution')
    p.add_argument('--fast-vgg-convolution', action='store_true')
    p.add_argument('--fused-vgg-pool', action='store_true',
                   help='Use Triton for VGG training-only 2x2 average pooling')
    p.add_argument('--vgg-fast-after-epoch', type=int, default=0)
    p.add_argument('--shared-vgg-stem', action='store_true',
                   help='Reuse VGG’s time-constant stem current in the T=2 Triton kernels')
    p.add_argument('--resnet-channels-last', action='store_true',
                   help='Use channels-last student activations in ResNet34 BF16 Full J training')
    p.add_argument('--fused-resnet-residual', action='store_true',
                   help='Fuse the ResNet skip addition into the Full-J kernels')
    p.add_argument('--compact-resnet-charge', action='store_true',
                   help='Fuse the BF16 cast at ResNet34 activations that feed only a convolution')
    p.add_argument('--aux-teacher', action='store_true',
                   help='Prefetch KD targets on the second visible authorized GPU')
    p.add_argument('--reconfigure-snn-parallelism', action='store_true',
                   help='Allow new SNN rank counts and batching when resuming a complete epoch')
    p.add_argument('--resume-snn-lr', type=float,
                   help='Start a new cosine learning-rate phase from the latest complete SNN epoch')
    p.add_argument('--memory-cap-gib', type=float, default=44)
    args = p.parse_args()
    use_group_neuron = args.stage in IMAGENET_GN_METHODS
    if use_group_neuron and (args.T not in (2, 4) or args.update_snn_bn or args.fast_ecl_eval):
        p.error('Group Neuron uses T=2/4, frozen BN and its own fused hard events')
    if args.resume_snn_lr is not None and (
            args.stage not in SNN_STAGES or args.extend_snn_from
            or not math.isfinite(args.resume_snn_lr) or args.resume_snn_lr <= 0):
        p.error('A resume learning rate requires a positive value and an existing SNN run')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    expected_devices = world_size if world_size > 1 else (2 if args.aux_teacher else 1)
    if world_size > 1 and (args.stage not in SNN_STAGES or args.aux_teacher or args.update_snn_bn
                           or args.batch_size < 2):
        p.error('DDP uses the SNN path with frozen BN and an optional local teacher')
    if len(visible) != expected_devices or len(set(visible)) != expected_devices or any(
            gpu not in ('0', '2', '3') for gpu in visible):
        p.error(f'Expose exactly {expected_devices} distinct authorized GPUs')
    if (not math.isfinite(args.qcfs_threshold_lr_scale) or args.qcfs_threshold_lr_scale <= 0
            or (args.qcfs_threshold_lr_scale != .1 and args.stage != 'qcfs')):
        p.error('A custom QCFS threshold learning-rate scale must be positive and use the QCFS stage')
    if args.fused_channel_qcfs and not (args.qcfs_channels_last and args.qcfs_channel_thresholds):
        p.error('The fused channelwise QCFS path requires channels-last and per-channel thresholds')
    if args.qcfs_channels_last and (args.stage != 'qcfs' or args.train_precision != 'bf16'):
        p.error('Channels-last QCFS is a BF16 ANN training option')
    if args.teacher_bf16 and not args.teacher_weights:
        p.error('BF16 teacher precision requires a teacher checkpoint')
    if args.aux_teacher and not args.teacher_weights:
        p.error('A teacher checkpoint is required for auxiliary-GPU KD')
    physical = visible[0]
    if min(args.epochs,args.batch_size,args.workers) < 1:
        p.error('Positive epochs, batch size and workers are required')
    if not 0 <= args.warmup_epochs < args.epochs:
        p.error('Warmup epochs must be nonnegative and leave at least one cosine epoch')
    if not 0 <= args.vgg_fast_after_epoch < args.epochs:
        p.error('VGG convolution switch must leave at least one optimized training epoch')
    if args.vgg_fast_after_epoch and not args.fast_vgg_convolution:
        p.error('A VGG convolution switch requires fast VGG convolution')
    if (args.ann_only or args.extend_qcfs_schedule) and args.stage != 'qcfs':
        p.error('ANN-only completion and QCFS schedule extensions apply to QCFS training')
    if args.stage in ('initial','qcfs') and args.initializer is None:
        p.error('This stage requires an ImageNet initializer')
    if args.maxpool_before_activation and (args.architecture, args.stage) != ('resnet34', 'qcfs'):
        p.error('Native MaxPool is set when training the ResNet34 QCFS source')
    if args.warm_start_qcfs and args.stage != 'qcfs':
        p.error('QCFS warm start is only supported during source training')
    if args.L == 16 and (args.stage != 'qcfs' or not args.ann_only):
        p.error('L16 is supported as an ANN-only QCFS training stage')
    if args.qcfs_warm_start_levels is not None and (
            (args.architecture, args.stage) != ('resnet34', 'qcfs')
            or (args.qcfs_warm_start_levels, args.L) not in ((8, 4), (4, 8), (16, 8))
            or not args.warm_start_qcfs or args.recalibrate_from_levels is not None):
        p.error('Preserving warm-start thresholds requires ResNet34 QCFS L4↔L8 or L16→L8')
    if args.qcfs_channel_thresholds and (
            (args.architecture, args.stage) != ('resnet34', 'qcfs') or args.L not in (8, 16)
            or not args.warm_start_qcfs or args.recalibrate_from_levels is not None):
        p.error('Channel thresholds require an L8 or L16 ResNet34 QCFS warm start without scalar recalibration')
    if args.recalibrate_from_levels is not None and (
            not args.warm_start_qcfs or args.recalibrate_from_levels <= args.L):
        p.error('Recalibration requires warm-starting from a higher quantization level')
    if args.compact_bf16_ecl and args.train_snn_thresholds:
        p.error('Compact BF16 ECL requires frozen thresholds')
    if args.compact_vgg_charge and not (args.fused_vgg_pool and args.compact_bf16_ecl):
        p.error('Compact VGG charge requires fused pooling and compact BF16 ECL')
    if args.shared_vgg_stem and not (args.fast_vgg_convolution and args.compact_bf16_ecl):
        p.error('Shared VGG stem requires fast VGG convolution and compact BF16 Full J')
    if args.fused_resnet_residual and not args.resnet_channels_last:
        p.error('Fused ResNet skip addition requires channels-last training')
    if (args.resnet_channels_last or args.compact_resnet_charge) and (
            args.architecture != 'resnet34' or not args.compact_bf16_ecl):
        p.error('ResNet layout and charge optimizations require ResNet34 compact BF16 Full J')
    if args.fused_vgg_pool and not args.fast_vgg_convolution:
        p.error('Fused VGG pooling requires the fast VGG convolution path')
    if args.compact_bf16_ecl and (
            args.stage != 'density' or args.train_precision != 'bf16'
            or (args.architecture == 'vgg16' and not args.fast_vgg_convolution)):
        p.error('Compact BF16 ECL requires BF16 Full J and fast convolution for VGG')
    if args.fast_vgg_convolution and (
            args.architecture != 'vgg16' or args.stage not in SNN_STAGES
            or args.train_precision != 'bf16'):
        p.error('Fast VGG convolution requires BF16 VGG16 SNN training')
    if args.kd_protect_correct and (args.stage!='density' or not args.teacher_weights or args.kd_correct_only):
        p.error('Correct-prediction protection requires a Full J logits teacher')
    if args.teacher_guided_error_ce and (
            args.stage != 'density' or not args.teacher_weights or args.top1_margin or args.cutmix_prob):
        p.error('Teacher-guided CE requires a Full J teacher and unmixed labelled cross-entropy')
    if args.decoupled_kd and (
            args.stage != 'density' or not args.teacher_weights or args.cutmix_prob
            or args.kd_correct_only or args.kd_protect_correct or args.prefix_loss_weight):
        p.error('Decoupled KD requires one supervised Full J logits objective with unmixed labels')
    if args.kd_correct_only and (args.stage != 'qcfs' or not args.teacher_weights):
        p.error('Label-conditional KD requires a teacher and applies to QCFS ANN training')
    if args.stage=='initial' and args.teacher_weights:
        p.error('Distillation requires a training stage')
    if bool(args.teacher_weights) != bool(args.teacher_profile) or bool(args.teacher_weights) != (args.kd_weight > 0) or not (
            math.isfinite(args.kd_weight) and args.kd_weight>=0
            and math.isfinite(args.kd_temperature) and args.kd_temperature>0
            and args.teacher_chunk>=1):
        p.error('KD needs a teacher checkpoint and input profile, positive weight, temperature and chunk')
    if args.r101_spatial_feature_kd and (not args.feature_kd_weight or not args.teacher_weights
            or args.architecture!='resnet34' or args.stage not in ('qcfs','density')
            or args.teacher_kind!='resnet101_v2' or args.logits_teacher_weights):
        p.error('ResNet-101 spatial feature KD requires one R101 teacher and a QCFS or Full J ResNet34')
    stages = tuple(args.r101_attention_stages)
    if stages != tuple(sorted(set(stages))) or (stages != (4,) and not args.r101_spatial_feature_kd):
        p.error('Specify ascending, distinct stages for ResNet-101 spatial feature KD')
    if args.qcfs_relu_anneal_epochs and (
            (args.stage, args.L) != ('qcfs', 8) or not 1 <= args.qcfs_relu_anneal_epochs < args.epochs
            or args.qcfs_proxy_levels is not None):
        p.error('ReLU annealing requires L8 QCFS with at least one subsequent pure QCFS epoch')
    if not math.isfinite(args.feature_kd_weight) or args.feature_kd_weight < 0 or (
            args.feature_kd_weight and not args.r101_spatial_feature_kd and
            (not args.teacher_weights or args.architecture != 'resnet34'
             or args.stage not in ('qcfs', *SNN_STAGES) or args.teacher_kind != 'resnet34_ra4')):
        p.error('Stage-4 feature distillation needs a ResNet34 student and the matching teacher features')
    if (bool(args.logits_teacher_weights) != bool(args.logits_teacher_profile)
            or (args.logits_teacher_weights and not args.feature_kd_weight)):
        p.error('The second teacher needs both logits inputs and an active RA4 feature loss')
    if (args.update_snn_bn or args.warm_start_snn) and args.stage not in SNN_STAGES:
        p.error('SNN BN adaptation and SNN warm-start require an SNN stage')
    if args.train_snn_thresholds and ((args.architecture,args.stage,args.T)!=('resnet34','density',4)
                                      or not args.warm_start_snn):
        p.error('SNN scalar threshold training requires a warm-started ResNet34 Full J T4 model')
    if args.qcfs_proxy_levels is not None and (
            (args.architecture, args.stage, args.L) != ('resnet34', 'qcfs', 8)
            or not 1 <= args.qcfs_proxy_start_epoch <= args.epochs):
        p.error('The coarse-grid proxy requires an L8 ResNet34 QCFS source and a valid start epoch')
    if args.source_checkpoint_epoch is not None and (
            args.stage not in SNN_STAGES or args.source_checkpoint_epoch < 1 or not args.source):
        p.error('A source checkpoint epoch requires a validated QCFS snapshot and an SNN stage')
    if args.transfer_t4_to_t2 and (args.stage!='density' or args.T!=2 or not args.warm_start_snn):
        p.error('T4 transfer requires a T4 checkpoint and a T2 full-J training stage')
    if args.transfer_t8_to_t4 and (args.stage!='density' or args.T!=4 or not args.warm_start_snn):
        p.error('T8 transfer requires a T8 checkpoint and a T4 full-J training stage')
    if args.warm_start_snn_checkpoint_epoch is not None and (
            args.warm_start_snn_checkpoint_epoch < 1 or not args.warm_start_snn):
        p.error('An explicit warm-start epoch requires a validated SNN checkpoint')
    if args.evaluate_direct_before_warm_start and not args.warm_start_snn:
        p.error('A pre-donor direct evaluation needs an SNN warm start')
    if args.extend_snn_from and (args.stage not in SNN_STAGES or args.warm_start_snn
                                 or not math.isfinite(args.lr) or args.lr <= 0):
        p.error('SNN extension requires a positive LR and a completed checkpoint as the sole SNN initializer')
    if args.top1_margin and (args.stage != 'density' or args.feature_kd_weight
                             or (args.architecture == 'vgg16' and not args.vgg_snn_head_only)):
        p.error('Top-1 margin requires Full J, frozen VGG features where applicable, and no feature KD')
    if args.vgg_snn_head_only and ((args.architecture, args.stage) != ('vgg16', 'density')
                                   or args.update_snn_bn or args.train_snn_thresholds):
        p.error('VGG head-only training requires VGG16 Full J with frozen BN and thresholds')
    if args.resnet_snn_tail_only and ((args.architecture,args.stage) != ('resnet34','density')
                                     or args.update_snn_bn or args.train_snn_thresholds):
        p.error('Tail-only training requires ResNet34 Full J with frozen BN and thresholds')
    if args.resnet_unfreeze_stage3 and not args.resnet_snn_tail_only:
        p.error('Stage-3 unfreezing applies to ResNet34 tail tuning')
    if args.resnet_layer_lr_decay and (
            (args.architecture, args.stage) != ('resnet34', 'density')
            or args.resnet_snn_tail_only or args.extend_snn_from):
        p.error('Layer-wise LR decay requires full ResNet34 training from a fresh optimizer')
    if args.resnet_damp_identity_temporal_credit and (
            (args.architecture, args.stage, args.T) != ('resnet34', 'density', 8)
            or args.train_snn_thresholds or args.resnet_snn_tail_thresholds or args.resnet_channels_last):
        p.error('Identity shortcut credit requires the NCHW ResNet34 T8 Full J path with frozen thresholds')
    if args.resnet_train_membrane_jitter and (
            (args.architecture, args.stage, args.T) != ('resnet34', 'density', 8)
            or args.resnet_channels_last or args.resnet_damp_identity_temporal_credit
            or args.train_snn_thresholds or args.resnet_snn_tail_thresholds):
        p.error('Membrane jitter requires the NCHW ResNet34 T8 Full J path with frozen thresholds')
    if args.resnet_snn_tail_thresholds and (not args.resnet_snn_tail_only
            or (args.L,args.T)!=(8,8) or not args.warm_start_snn):
        p.error('Tail threshold tuning needs a warm-started L8/T8 ResNet34 tail')
    if args.update_snn_bn and args.fast_vgg_convolution:
        p.error('Folded VGG convolutions require frozen BN statistics')
    eval_epochs=sorted(set(args.eval_epochs or range(2,args.epochs+1,2)) | {1,args.epochs})
    if min(eval_epochs)<1 or max(eval_epochs)>args.epochs:
        p.error('Official evaluation epochs must lie within the training schedule')
    if args.train_crop_min_area is not None and not .08 <= args.train_crop_min_area < 1:
        p.error('The minimum training crop area must be in [0.08, 1)')
    if not 0 <= args.cutmix_prob <= 1:
        p.error('CutMix probability must be between 0 and 1')
    if args.cutmix_prob and (args.top1_margin or args.kd_correct_only or args.kd_protect_correct or args.aux_teacher):
        p.error('CutMix requires standard cross-entropy and KD evaluated on the mixed inputs')
    if (not math.isfinite(args.prefix_loss_weight) or args.prefix_loss_weight < 0 or
            (args.prefix_loss_weight and ((args.architecture, args.stage, args.T) != ('resnet34', 'density', 8)
             or args.kd_weight <= 0 or args.top1_margin or args.kd_correct_only or args.kd_protect_correct))):
        p.error('Prefix supervision requires ResNet34 T8 Full J and standard CE+KD with a positive weight')
    if args.stage in SNN_STAGES and args.source is None:
        p.error('This stage requires a matching completed QCFS source')
    ranks = ImageNetRanks.initialize()
    args.output.mkdir(parents=True,exist_ok=True)
    if ranks.primary:
        lock = (args.output/'run.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    ranks.barrier()
    torch.set_num_threads(2)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = not args.disable_train_tf32
    free, total = torch.cuda.mem_get_info()
    cap = int(args.memory_cap_gib*1024**3)
    if free < cap+512*1024**2:
        raise RuntimeError('GPU free memory below the requested allocator cap')
    torch.cuda.set_per_process_memory_fraction(cap/total)
    device = torch.device('cuda', ranks.rank)
    if ranks.primary:
        runtime = dict(pid=os.getpid(), physical_gpu=physical, batch_size=args.batch_size)
        if ranks.parallel:
            runtime.update(physical_gpus=list(map(int, visible)), world_size=ranks.world_size,
                           global_batch_size=args.batch_size*ranks.world_size)
        write(args.output/'runtime.json', runtime)
    input_profile = (json.loads(args.input_profile.read_text())['pretrained_cfg']
                     if args.input_profile else None)
    train, val, manifest_sha = load_dataset(args.data.resolve(), input_profile)
    if args.train_crop_min_area is not None:
        train.transform.transforms[0].scale = (args.train_crop_min_area, 1.0)
    local_validation = Subset(val, range(ranks.rank, len(val), ranks.world_size)) if ranks.parallel else val
    validation = loader(local_validation, min(args.batch_size,64), args.workers,
                        start_method=args.loader_start_method)
    pooling = ('max' if args.stage=='initial' else
               'max_before_activation' if args.maxpool_before_activation else 'average')
    threshold_granularity = 'channel' if args.qcfs_channel_thresholds else None
    if args.stage in SNN_STAGES:
        original = torch.load(args.source, map_location='cpu', weights_only=False)
        pooling = original['config'].get('pooling', 'average')
        threshold_granularity = original['config'].get('threshold_granularity')
        del original
    config = dict(dataset='ImageNet-1K', training_source='imagenet_80.zip train',
                  evaluation_split='official ImageNet-1K validation', eval_count=VAL_COUNT,
                  architecture=args.architecture, stage=args.stage, L=args.L, T=args.T,
                  batch_size=args.batch_size, physical_gpu=physical, workers=args.workers,
                  seed=SEED, epochs=args.epochs, training_images_per_epoch=TRAIN_COUNT, lr=args.lr,
                  weight_decay=args.weight_decay, warmup_epochs=args.warmup_epochs,
                  manifest_sha256=manifest_sha, input_profile=input_profile,
                  pooling=pooling,
                  train_precision=args.train_precision,
                  fast_vgg_convolution=args.fast_vgg_convolution,
                  vgg_fast_after_epoch=args.vgg_fast_after_epoch,
                  fused_vgg_pool=args.fused_vgg_pool,
                  compact_vgg_charge=args.compact_vgg_charge,
                  shared_vgg_stem=args.shared_vgg_stem,
                  resnet_channels_last=args.resnet_channels_last,
                  compact_resnet_charge=args.compact_resnet_charge,
                  fused_resnet_residual=args.fused_resnet_residual,
                  precision=('BF16 autocast with FP32 neuron updates; original FP32 validation, TF32 disabled'
                             if args.train_precision=='bf16'
                             else 'FP32; TF32 disabled in training and validation' if args.disable_train_tf32
                             else 'FP32; TF32 enabled for training and disabled for validation'),
                  BN=('updated' if args.stage=='qcfs' or args.update_snn_bn else 'frozen'),
                  loss='CE_plus_KD' if args.teacher_weights else 'cross_entropy',
                  kd_weight=args.kd_weight,kd_temperature=args.kd_temperature,
                  teacher_chunk=args.teacher_chunk,official_eval_epochs=eval_epochs)
    if args.train_crop_min_area is not None:
        config['train_crop_scale'] = [args.train_crop_min_area, 1.0]
    if args.loader_start_method:
        config['loader_start_method'] = args.loader_start_method
    if args.disable_train_tf32:
        config['disable_train_tf32'] = True
    if args.teacher_bf16:
        config['teacher_bf16'] = True
    if args.vgg_snn_head_only:
        config.update(vgg_snn_head_only=True, classifier_dropout='disabled')
    if args.resnet_snn_tail_only:
        config['resnet_snn_tail_only'] = True
    if args.resnet_snn_tail_thresholds:
        config['resnet_snn_tail_thresholds'] = True
    if args.resnet_unfreeze_stage3:
        config['resnet_unfreeze_stage3'] = True
    if args.resnet_layer_lr_decay:
        config['resnet_layer_lr_scales'] = RESNET_LAYER_LR_SCALES
    if args.resnet_damp_identity_temporal_credit:
        config['resnet_damp_identity_temporal_credit'] = True
    if args.resnet_train_membrane_jitter:
        config['resnet_train_membrane_jitter'] = True
    if args.top1_margin:
        config['loss'] = 'top1_margin_plus_KD' if args.teacher_weights else 'top1_margin'
    if args.qcfs_channels_last:
        config['qcfs_channels_last'] = True
    if args.ann_only:
        config['ann_only'] = True
    if args.fused_channel_qcfs:
        config['fused_channel_qcfs'] = True
    if ranks.parallel:
        config.update(world_size=ranks.world_size, physical_gpus=list(map(int, visible)),
                      global_batch_size=args.batch_size*ranks.world_size, ddp_tail_policy='exact_no_padding')
    if threshold_granularity is not None:
        config['threshold_granularity'] = threshold_granularity
    if args.qcfs_threshold_lr_scale != .1:
        config['qcfs_threshold_lr_scale'] = args.qcfs_threshold_lr_scale
    if args.train_snn_thresholds:
        config['train_snn_thresholds'] = True
    if args.teacher_weights:
        config['teacher_architecture'] = ('torchvision ImageNet ResNet101 V2' if args.teacher_kind == 'resnet101_v2'
                                          else 'ImageNet ResNet34 RA4, native max pooling')
        config['teacher_sha256']=digest(args.teacher_weights)
        config['teacher_profile_sha256']=digest(args.teacher_profile)
    if args.kd_correct_only:
        config['kd_correct_only'] = True
    if args.kd_protect_correct:
        config['kd_protect_correct'] = True
    if args.teacher_guided_error_ce:
        config['teacher_guided_error_ce'] = True
    if args.decoupled_kd:
        config['decoupled_kd'] = dict(target=1., non_target=2.)
    if args.cutmix_prob:
        config.update(cutmix_probability=args.cutmix_prob, train_top1_target='original_labels')
    if args.prefix_loss_weight:
        config.update(prefix_loss_weight=args.prefix_loss_weight, prefix_loss_steps=6)
    if args.feature_kd_weight:
        config['loss'] = 'CE_plus_KD_plus_stage4_cosine'
        config['feature_kd_weight'] = args.feature_kd_weight
    if args.r101_spatial_feature_kd:
        config.update(loss='CE_plus_KD_plus_r101_stage4_attention',r101_spatial_feature_kd=True)
        if stages != (4,):
            config.update(loss='CE_plus_KD_plus_r101_multistage_attention', r101_attention_stages=list(stages))
    if args.logits_teacher_weights:
        config['logits_teacher_architecture'] = 'torchvision ImageNet ResNet101 V2'
        config['logits_teacher_sha256'] = digest(args.logits_teacher_weights)
        config['logits_teacher_profile_sha256'] = digest(args.logits_teacher_profile)
    if args.warm_start_snn:
        config['warm_start_snn_sha256']=digest(args.warm_start_snn)
        if args.warm_start_snn_checkpoint_epoch is not None:
            config['warm_start_snn_checkpoint_epoch'] = args.warm_start_snn_checkpoint_epoch
    if args.initializer:
        config['initializer_sha256'] = digest(args.initializer)
        config['initializer_mode'] = 'qcfs' if args.warm_start_qcfs else 'relu'
        config['recalibrate_from_levels'] = args.recalibrate_from_levels
    if args.qcfs_warm_start_levels is not None:
        config['qcfs_warm_start_levels'] = args.qcfs_warm_start_levels
    if args.compact_bf16_ecl:
        config['compact_bf16_ecl'] = True
    if args.source:
        config['source_sha256'] = digest(args.source)
        if args.source_checkpoint_epoch is not None:
            config['source_checkpoint_epoch']=args.source_checkpoint_epoch
        if use_group_neuron:
            config.update(neuron='group_neuron', group_size=4, event_backend='Triton FP32 recurrence',
                          boundaries='shared constant-input stem and affine logits readout')
        else:
            config['ecl_event_backend'] = 'fused CUDA for supported FP32 tensors, PyTorch fallback'
            config['ecl_boundaries'] = 'shared constant-input stem and affine logits readout'
    if args.transfer_t4_to_t2:
        config['warm_start_horizon_transition'] = [4, 2]
    if args.transfer_t8_to_t4:
        config['warm_start_horizon_transition'] = [8, 4]
    if args.fast_ecl_eval:
        config['fused_hard_evaluation'] = True
    if args.qcfs_proxy_levels is not None:
        config['qcfs_proxy_levels'] = args.qcfs_proxy_levels
        config['qcfs_proxy_start_epoch'] = args.qcfs_proxy_start_epoch
        config['qcfs_proxy_schedule'] = 'Alternate true L8 and static L4 mini-batches; validate and checkpoint on L8'
    if args.qcfs_relu_anneal_epochs:
        config['qcfs_relu_anneal_epochs'] = args.qcfs_relu_anneal_epochs
    qcfs_fuser = None
    if args.stage == 'qcfs':
        try:
            from src.conversion.qcfs_triton import enable_fused_qcfs
        except ImportError:
            if args.fused_channel_qcfs:
                raise
            config['qcfs_backend'] = 'pytorch'
        else:
            qcfs_fuser = enable_fused_qcfs
            config['qcfs_backend'] = ('triton for channels-last channelwise FP32 tensors'
                                      if args.fused_channel_qcfs else 'triton for supported scalar FP32 tensors')
            config['qcfs_backend'] += ', PyTorch fallback'
    last = args.output/'last.pt'
    resume = torch.load(last,map_location='cpu',weights_only=False) if last.is_file() else None
    if args.extend_qcfs_schedule and resume is None:
        raise ValueError('A QCFS schedule extension requires the current run’s last.pt')
    if args.resume_snn_lr is not None and resume is None:
        raise ValueError('A resume learning-rate change requires this run’s last.pt')
    starting_extension = args.extend_snn_from is not None and resume is None
    if args.extend_snn_from:
        if starting_extension:
            resume = torch.load(args.extend_snn_from, map_location='cpu', weights_only=False)
            completed = resume['epoch']
            if not 1 <= completed <= resume['config']['epochs'] or resume['examples'] != completed * TRAIN_COUNT:
                raise ValueError('SNN extension requires a checkpoint after a complete training epoch')
            require_evaluated_checkpoint(args.extend_snn_from, completed)
            source_loss = resume['config'].get('loss')
        else:
            previous = resume['config'].get('extension')
            if not previous:
                raise ValueError('Cannot extend an existing run without extension provenance')
            completed = previous['base_epochs']
            source_loss = previous.get('source_loss')
        if args.epochs <= completed:
            raise ValueError('The extension total must exceed its completed base epochs')
        config['extension'] = dict(base_epochs=completed, donor_sha256=digest(args.extend_snn_from),
                                   start_lr=args.lr, end_lr=.4*args.lr)
        if (args.top1_margin and source_loss in ('CE_plus_KD', 'cross_entropy')
                and source_loss != config['loss']):
            config['extension']['source_loss'] = source_loss
        if args.r101_spatial_feature_kd and source_loss=='CE_plus_KD':
            config['extension']['source_loss'] = source_loss
    if args.stage == 'qcfs':
        sampling = 'pretrained_thresholds' if args.warm_start_qcfs else f'uniform_flat_seed_{SEED}'
        if args.recalibrate_from_levels is not None:
            sampling = f'uniform_flat_seed_{SEED}_from_L{args.recalibrate_from_levels}'
        config['threshold_sampling'] = (
            resume['config'].get('threshold_sampling', 'legacy_stride') if resume else sampling
        )
    if resume:
        previous_config = resume['config']
        qcfs_extension = args.extend_qcfs_schedule and args.epochs > previous_config['epochs']
        qcfs_schedule_history = previous_config.get('qcfs_schedule_history', [])
        if qcfs_extension:
            completed = resume['epoch']
            if resume['examples'] != completed * TRAIN_COUNT:
                raise ValueError('A QCFS extension requires a complete training epoch')
            require_evaluated_checkpoint(last, completed)
            qcfs_schedule_history = [*qcfs_schedule_history, dict(
                completed_epochs=completed, old_total=previous_config['epochs'], new_total=args.epochs)]
        if qcfs_schedule_history:
            config['qcfs_schedule_history'] = qcfs_schedule_history
        kernel_history = previous_config.get('qcfs_channelwise_kernel_history', [])
        old_fused_channel = previous_config.get('fused_channel_qcfs', False)
        if old_fused_channel != args.fused_channel_qcfs:
            kernel_history = [*kernel_history, dict(epoch=resume['epoch']+1,
                              was_fused=old_fused_channel, fused=args.fused_channel_qcfs)]
        if kernel_history:
            config['qcfs_channelwise_kernel_history'] = kernel_history
        layout_history = previous_config.get('qcfs_layout_history', [])
        old_channels_last = previous_config.get('qcfs_channels_last', False)
        if old_channels_last != args.qcfs_channels_last:
            layout_history = [*layout_history, dict(epoch=resume['epoch']+1,
                               from_channels_last=old_channels_last, to_channels_last=args.qcfs_channels_last)]
        if layout_history:
            config['qcfs_layout_history'] = layout_history
        record_snn_parallel_resume(args, config, resume, ranks)
        record_snn_lr_resume(args, config, resume)
        if starting_extension:
            for key in ('batch_size', 'workers'):
                if previous_config[key] != config[key]:
                    raise ValueError(f'Cannot extend with changed sampler configuration: {key}')
        switching_vgg = (
            args.fast_vgg_convolution and args.vgg_fast_after_epoch > 0
            and resume['epoch'] == args.vgg_fast_after_epoch
            and previous_config.get('train_precision', 'fp32') == 'fp32'
            and not previous_config.get('fast_vgg_convolution', False)
        )
        if not switching_vgg:
            for key, default in (('train_precision', 'fp32'), ('fast_vgg_convolution', False),
                                 ('vgg_fast_after_epoch', 0)):
                if previous_config.get(key, default) != config[key]:
                    raise ValueError(f'Cannot resume with changed ImageNet configuration: {key}')
        if args.initializer and resume['config'].get('initializer_mode', 'relu') != config['initializer_mode']:
            raise ValueError('Cannot resume with changed initializer mode')
        if resume['config'].get('weight_decay', 5e-4) != args.weight_decay:
            raise ValueError('Cannot resume with changed weight decay')
        if resume['config'].get('warmup_epochs', 0) != args.warmup_epochs:
            raise ValueError('Cannot resume with changed warmup epochs')
        proxy_keys = ('qcfs_proxy_levels', 'qcfs_proxy_start_epoch', 'qcfs_proxy_schedule')
        if any(previous_config.get(key) != config.get(key) for key in proxy_keys):
            introducing_proxy_after_checkpoint = (
                not any(key in previous_config for key in proxy_keys)
                and args.qcfs_proxy_levels is not None
                and args.qcfs_proxy_start_epoch == resume['epoch'] + 1
            )
            if not introducing_proxy_after_checkpoint:
                raise ValueError('QCFS proxy recipe changed outside its recorded first activation boundary')
        for key in ('architecture','stage','L','T','seed','epochs','lr','manifest_sha256','input_profile',
                    'initializer_sha256','source_sha256','recalibrate_from_levels','BN','loss',
                    'kd_weight','kd_correct_only','kd_protect_correct','teacher_guided_error_ce','decoupled_kd',
                    'kd_temperature','teacher_chunk','official_eval_epochs',
                    'teacher_sha256','pooling',
                    'teacher_profile_sha256','logits_teacher_sha256','logits_teacher_profile_sha256',
                    'warm_start_snn_sha256','warm_start_horizon_transition',
                    'source_checkpoint_epoch','feature_kd_weight','warm_start_snn_checkpoint_epoch',
                    'threshold_granularity','qcfs_warm_start_levels','qcfs_threshold_lr_scale',
                    'train_snn_thresholds','extension','disable_train_tf32','teacher_bf16',
                    'vgg_snn_head_only','resnet_snn_tail_only','train_crop_scale','r101_spatial_feature_kd',
                    'r101_attention_stages','qcfs_relu_anneal_epochs',
                    'resnet_snn_tail_thresholds','resnet_unfreeze_stage3','cutmix_probability',
                    'prefix_loss_weight','prefix_loss_steps','resnet_damp_identity_temporal_credit',
                    'resnet_train_membrane_jitter','resnet_layer_lr_scales'):
            if starting_extension and key in ('epochs', 'lr', 'official_eval_epochs', 'extension'):
                continue
            if starting_extension and key == 'resnet_snn_tail_only' and args.resnet_snn_tail_only:
                continue
            if starting_extension and key == 'train_crop_scale' and args.train_crop_min_area is not None:
                continue
            if starting_extension and key == 'loss' and 'source_loss' in config['extension']:
                continue
            if (starting_extension and args.r101_spatial_feature_kd
                    and config['extension'].get('source_loss')=='CE_plus_KD'
                    and key in ('feature_kd_weight','r101_spatial_feature_kd')):
                continue
            if qcfs_extension and key in ('epochs', 'official_eval_epochs'):
                continue
            if resume['config'].get(key) != config.get(key):
                raise ValueError(f'Cannot resume changed ImageNet configuration: {key}')
    if args.aux_teacher:
        config['teacher_physical_gpu'] = int(visible[1])
        config['teacher_prefetch_ahead_batches'] = 1
    config['run_stop_after_epoch'] = args.stop_after_epoch
    if ranks.primary:
        write(args.output/'config.json',config)
    thresholds = None
    if args.stage in ('initial','qcfs'):
        model = make_model(args.architecture, average_pool=pooling == 'average',
                           maxpool_before_activation=pooling == 'max_before_activation')
        if resume and args.stage=='qcfs':
            thresholds = resume['thresholds']
            install_saved_qcfs(model,args.L,thresholds,config)
        elif args.warm_start_qcfs:
            levels = args.recalibrate_from_levels or args.qcfs_warm_start_levels or args.L
            previous = torch.load(args.initializer,map_location='cpu',weights_only=False)
            if isinstance(previous.get('model'),dict):
                old=previous['config']
                if (old['stage'],old['architecture'],old['L'],old['manifest_sha256'],old.get('input_profile')) != (
                        'qcfs',args.architecture,levels,manifest_sha,input_profile):
                    raise ValueError('Warm-start QCFS checkpoint has incompatible provenance')
                if old.get('pooling','average')!=pooling:
                    raise ValueError('Warm-start QCFS checkpoint uses a different pooling recipe')
                if old.get('threshold_granularity') == 'channel' and not args.qcfs_channel_thresholds:
                    raise ValueError('A channelwise QCFS source requires --qcfs-channel-thresholds')
                thresholds=previous['thresholds']
                install_saved_qcfs(model,levels,thresholds,old)
                model.load_state_dict(previous['model'],strict=True)
                del previous
            else:
                del previous
                thresholds = load_qcfs_initializer(model, args.initializer, levels)
            if args.qcfs_channel_thresholds:
                thresholds = expand_learned_qcfs_thresholds(model,args.L)
            if args.qcfs_warm_start_levels is not None:
                for node in model.modules():
                    if isinstance(node, AuthorQCFS):
                        node.L = args.L
            if args.recalibrate_from_levels is not None:
                thresholds = initial_thresholds(model,val,train,args.batch_size,args.workers,device,args.L)
                with torch.no_grad():
                    for name, threshold in thresholds.items():
                        node = model.get_submodule(name)
                        node.thresh.fill_(threshold)
                        node.L = args.L
        elif not resume:
            load_initializer(model,args.architecture,args.initializer)
            if args.stage=='qcfs':
                thresholds = initial_thresholds(model,val,train,args.batch_size,args.workers,device,args.L)
                install_qcfs(model,args.L,thresholds)
    else:
        source = fitted_qcfs(args.architecture,args.source,manifest_sha,args.L,input_profile,
                             checkpoint_epoch=args.source_checkpoint_epoch)
        if use_group_neuron:
            model = ImageNetGroupNeuron(source, args.T, args.stage,
                                        fold_vgg_bn=args.fast_vgg_convolution).requires_grad_(True)
        else:
            model = ImageNetECL(source,args.T,args.stage,fused_events=True,
                                fast_vgg_convolution=args.fast_vgg_convolution,
                                fused_vgg_pool=args.fused_vgg_pool,
                                compact_vgg_charge=args.compact_vgg_charge,
                                shared_vgg_stem=args.shared_vgg_stem,
                                resnet_channels_last=args.resnet_channels_last,
                                compact_resnet_charge=args.compact_resnet_charge,
                                fused_resnet_residual=args.fused_resnet_residual,
                                fused_hard_evaluation=args.fast_ecl_eval,
                                damp_identity_temporal_credit=args.resnet_damp_identity_temporal_credit,
                                jitter_initial_voltage=args.resnet_train_membrane_jitter).requires_grad_(True)
        del source
        if args.vgg_snn_head_only:
            model.source.features.requires_grad_(False)
        if args.resnet_snn_tail_only:
            model.source.requires_grad_(False)
            if args.resnet_unfreeze_stage3:
                model.source.layer3.requires_grad_(True)
            model.source.layer4.requires_grad_(True)
            model.source.fc.requires_grad_(True)
        if args.compact_bf16_ecl:
            for module in model.modules():
                if isinstance(module, TriangularDensityHorizonSequence):
                    module.compact_bf16_currents = True
        if args.train_snn_thresholds:
            enable_snn_threshold_training(model)
        if args.resnet_snn_tail_thresholds:
            enable_snn_threshold_training(model.source.layer4,channelwise=True)
        if args.warm_start_snn and not resume:
            previous=torch.load(args.warm_start_snn,map_location='cpu',weights_only=False)
            old=previous['config']
            expected_donor_horizon = config.get('warm_start_horizon_transition', [args.T])[0]
            if old['T'] != expected_donor_horizon:
                raise ValueError('SNN donor horizon differs from the initialization recipe')
            for key in ('architecture','stage','L','manifest_sha256','input_profile','source_sha256','pooling'):
                if old.get(key)!=config.get(key):
                    raise ValueError(f'Incompatible SNN warm-start {key}')
            donor_epoch = args.warm_start_snn_checkpoint_epoch
            expected_epoch = old['epochs'] if donor_epoch is None else donor_epoch
            if (not 1 <= expected_epoch <= old['epochs'] or previous['epoch'] != expected_epoch
                    or previous['examples'] != expected_epoch * TRAIN_COUNT):
                raise ValueError('SNN warm-start requires all training images for the specified epoch')
            if donor_epoch is not None:
                require_evaluated_checkpoint(args.warm_start_snn, donor_epoch)
            if args.evaluate_direct_before_warm_start:
                direct_path = args.output/'direct_snn.json'
                recorded = json.loads(direct_path.read_text()) if direct_path.is_file() else {}
                provenance = dict(source_sha256=config['source_sha256'], L=args.L, T=args.T,
                                  warm_start_snn_sha256=None)
                if (recorded.get('count') != VAL_COUNT
                        or any(recorded.get(key) != value for key, value in provenance.items())):
                    if ranks.primary:
                        write(args.output/'status.json', dict(
                            status='evaluating_direct_before_warm_start', epoch=0, epochs=args.epochs))
                    direct = evaluate(model.to(device), validation, device, ranks)
                    if ranks.primary:
                        write(direct_path, dict(**direct, **provenance,
                                                fused_hard_evaluation=args.fast_ecl_eval))
            model.load_state_dict(previous['model'],strict=True)
            del previous
    if resume:
        model.load_state_dict(resume['model'],strict=True)
    model.to(device)
    if args.qcfs_channels_last:
        model.to(memory_format=torch.channels_last)
    if qcfs_fuser is not None:
        qcfs_fuser(model, channelwise=args.fused_channel_qcfs)
    if args.train_precision == 'bf16':
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('The selected GPU does not support BF16')
        compact_layers = 0
        for module in model.modules():
            # Compact ECL preserves BF16 storage and computes its recurrence in FP32.
            if getattr(module, 'compact_bf16_currents', False):
                compact_layers += 1
            elif not use_group_neuron and isinstance(module, (AuthorQCFS, DualThresholdSequence)):
                module.register_forward_pre_hook(lambda _module, inputs: (inputs[0].float(),))
        if ranks.primary and compact_layers:
            write(args.output/'runtime.json', dict(runtime, compact_bf16_ecl_layers=compact_layers))
    if args.stage=='initial':
        result = dict(status='complete',test=evaluate(model,validation,device))
    else:
        if args.stage in SNN_STAGES and args.evaluate_initial_snn and resume is None:
            initial_path = args.output/'initial_snn.json'
            provenance = dict(source_sha256=config['source_sha256'], L=args.L, T=args.T,
                              warm_start_snn_sha256=config.get('warm_start_snn_sha256'),
                              fused_hard_evaluation=args.fast_ecl_eval)
            old = json.loads(initial_path.read_text()) if initial_path.is_file() else {}
            reusable = (args.stage in IMAGENET_GN_METHODS and old.get('count') == VAL_COUNT
                        and all(old.get(k) == v for k, v in provenance.items()))
            if not reusable:
                if ranks.primary:
                    write(args.output/'status.json', dict(status='evaluating_initial_snn', epoch=0, epochs=args.epochs))
                metrics = evaluate(model, validation, device, ranks)
                if ranks.primary:
                    write(initial_path, dict(**metrics, **provenance))
        teacher_device = torch.device('cuda:1') if args.aux_teacher else device
        teacher_pack = teacher_for(args,train,teacher_device) if args.teacher_weights else None
        logits_teacher_pack = (teacher_for(args, train, teacher_device, logits_only=True)
                               if args.logits_teacher_weights else None)
        updates = train_model(model, train, validation, args, config, device, resume, thresholds, teacher_pack,
                              ranks=ranks, logits_teacher_pack=logits_teacher_pack)
        if ranks.parallel:
            torch.distributed.destroy_process_group()
            if not ranks.primary:
                return
        final_epoch = args.stop_after_epoch
        test = json.loads((args.output/f'test_epoch{final_epoch}.json').read_text())
        result = dict(status='complete',epochs=final_epoch,training_images=final_epoch*TRAIN_COUNT,
                      steps=updates,test=test,checkpoint=str(last),checkpoint_sha256=digest(last))
        if args.stage=='qcfs' and not args.ann_only:
            # Keep one conversion on the GPU at a time, with identical final ANN weights.
            model.cpu()
            direct = {}
            for horizon in args.direct_eval_horizons:
                converted = ImageNetECL(model,horizon,'ecl',fused_hard_evaluation=args.fast_ecl_eval).to(device)
                direct[str(horizon)] = evaluate(converted,validation,device)
                del converted
            result['direct_ECL'] = direct
            write(args.output/'direct_conversion.json',direct)
    write(args.output/'summary.json',dict(config=config,**result))
    write(args.output/'status.json',dict(status='complete',**result['test']))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
