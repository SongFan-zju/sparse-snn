"""One training loop for ANN preparation, QCFS QAT and hard-SNN adaptation."""
from contextlib import nullcontext
from functools import partial
import json
import math
import os
from pathlib import Path
import subprocess
import time

import torch
from torch.nn import functional as F

from src.calibration import calibrate
from src.conversion.channel_qcfs_source import project_thresholds, threshold_parameters
from src.conversion.learned_event_threshold import event_threshold_parameters, project_event_thresholds
from src.conversion.paper_surrogates import (
    PAPER_SURROGATES, restore_surrogate_state, set_adali_epoch, surrogate_state,
)
from src.data import augment, load_cifar, mixed_batch, partitions
from src.evaluation import evaluate
from src.models.factory import activation_sites, backbone, convert, install_qat, load_ann, load_model, load_qat
from src.runtime import cpu_state, digest, generators, report, restore_rng, rng_state, save
from src.weight_quantization import quantization_parameters


def optimizer_for(model, cfg):
    thresholds = [*threshold_parameters(model), *event_threshold_parameters(model)]
    quantizer_steps = quantization_parameters(model)
    ids = {id(p) for p in [*thresholds, *quantizer_steps]}
    groups = [dict(params=[p for p in model.parameters() if p.requires_grad and id(p) not in ids],
                   name='source', lr_multiplier=1., weight_decay=cfg['weight_decay'])]
    if thresholds:
        groups.append(dict(params=thresholds, name='threshold', lr_multiplier=cfg.get('threshold_lr_multiplier',.1), weight_decay=cfg.get('threshold_weight_decay',0.)))
    if quantizer_steps:
        groups.append(dict(params=quantizer_steps, name='weight_quantizer', lr_multiplier=1., weight_decay=0.))
    return torch.optim.SGD(groups, lr=cfg['lr'], momentum=cfg['momentum'])


def schedule(optimizer, cfg, epoch):
    warmup, peak, minimum = cfg['warmup_epochs'], cfg['lr'], cfg['min_lr']
    lr = peak * epoch / warmup if epoch <= warmup else minimum + (peak - minimum) * .5 * (
        1 + math.cos(math.pi * (epoch - warmup) / (cfg['epochs'] - warmup)))
    if cfg.get('schedule')=='qcfs_author':
        lr=peak*.5*(1+math.cos(math.pi*(epoch-1)/cfg['epochs']))
    for group in optimizer.param_groups:
        group['lr'] = lr * group['lr_multiplier']
    return lr


def teacher_probabilities(teacher, images, cfg):
    with torch.no_grad():
        return torch.cat([(teacher(x) / cfg['temperature']).softmax(1)
                          for x in images.split(cfg['teacher_chunk'])])


def train_step(runner, model, optimizer, images, y1, y2, lam, cfg, teacher=None, sparsifier=None,
               *, autocast=nullcontext, scaler=None, cached_targets=None, save_targets=None):
    optimizer.zero_grad(set_to_none=True)
    probabilities = None
    if cfg['kd_weight']:
        if teacher is None or teacher.training:
            raise ValueError('KD requires a frozen teacher in eval mode')
        probabilities = (teacher_probabilities(teacher, images, cfg)
                         if cached_targets is None else cached_targets)
    with autocast():
        logits = runner(images)
        ce = lam * F.cross_entropy(logits, y1) + (1 - lam) * F.cross_entropy(logits, y2)
        kd = logits.new_zeros(()) if probabilities is None else cfg['temperature']**2 * F.kl_div(
            (logits / cfg['temperature']).log_softmax(1), probabilities, reduction='batchmean')
        loss = ce + cfg['kd_weight'] * kd
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite training loss')
    if cfg.get('gn_curvature_weight', 0):
        model.curvature_backward(logits, loss, cfg['kd_weight'], cfg['temperature'])
    elif cfg.get('method') == 'phase_curvature':
        if runner is not model or cfg['kd_weight']:
            raise ValueError('Curvature phase uses one device and CE without KD')
        model.curvature_backward(logits, loss)
    else:
        (scaler.scale(loss) if scaler is not None else loss).backward()
    scale_before = None if scaler is None else scaler.get_scale()
    if scaler is not None:
        scaler.unscale_(optimizer)
    if sparsifier is not None:
        sparsifier.observe_gradients()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'],
                                        error_if_nonfinite=scaler is None) if cfg['gradient_clip'] else 0.
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()
    if sparsifier is not None:
        sparsifier.enforce(optimizer)
    if cfg['stage'] == 'qat':
        project_thresholds(model)
    if cfg.get('train_event_thresholds', False):
        project_event_thresholds(model)
    row = dict(loss=float(loss.detach()), ce=float(ce.detach()), kd=float(kd.detach()),
               gradient_norm=float(norm))
    if save_targets is not None:
        save_targets(probabilities)
    if scaler is not None:
        row['optimizer_step_applied'] = scaler.get_scale() >= scale_before
        if not row['optimizer_step_applied'] and not math.isfinite(row['gradient_norm']):
            row['gradient_norm'] = 0.
    return row


def train_epoch(model, runner, optimizer, teacher, raw, labels, indices, streams, cfg, device,
                *, capture=None, step_offset=0, update_offset=0, autocast=nullcontext, scaler=None,
                teacher_epoch=None):
    model.train()
    order = indices[torch.randperm(len(indices), generator=streams['order']).numpy()]
    if cfg.get('augmentation')=='qcfs_author':
        from src.author_augmentation import CIFARAuthorDataset
        # Small CPU batches keep augmentation workers busy even when the GPU
        # batch is large. Packing does not change the optimizer batch size.
        loader_batch=min(cfg['batch_size'],cfg.get('author_loader_batch_size',512))
        if cfg['batch_size'] % loader_batch:
            loader_batch=cfg['batch_size']
        loader=torch.utils.data.DataLoader(CIFARAuthorDataset(raw,labels,order,cfg['dataset']),
            batch_size=loader_batch,shuffle=False,num_workers=cfg.get('workers',8),
            pin_memory=True,generator=streams['augment'])
        totals=dict(loss=0.,ce=0.,kd=0.);max_norm=0.;steps=0
        def packed_batches():
            images_parts=[];target_parts=[];count=0;seen=0
            for images,targets in loader:
                images_parts.append(images);target_parts.append(targets)
                count+=len(images);seen+=len(images)
                if count==cfg['batch_size'] or seen==len(order):
                    yield torch.cat(images_parts),torch.cat(target_parts)
                    images_parts=[];target_parts=[];count=0
        for images,targets in packed_batches():
            images=images.to(device,non_blocking=True);targets=targets.to(device,non_blocking=True)
            observation=train_step(runner,model,optimizer,images,targets,targets,1.,cfg,teacher)
            for key in totals:totals[key]+=observation[key]*len(images)
            max_norm=max(max_norm,observation['gradient_norm']);steps+=1
        return dict(**{key:value/len(order) for key,value in totals.items()},gradient_norm=max_norm,steps=steps,training_examples=len(order))
    totals = dict(loss=0., ce=0., kd=0.)
    max_norm, steps, applied = 0., 0, 0
    for offset in range(0, len(order), cfg['batch_size']):
        chosen = order[offset:offset + cfg['batch_size']]
        targets = save_targets = None
        if teacher_epoch is not None:
            tag = teacher_epoch.tag(chosen, streams)
            targets = teacher_epoch.lookup(steps, offset, len(chosen), tag, device)
            if teacher_epoch.targets is not None:
                save_targets = partial(teacher_epoch.store, steps, offset, tag)
        step = step_offset + steps + 1
        recording = capture is not None and capture.wants(step)
        mix = {} if recording else None
        if cfg.get('augmentation') == 'crop_flip':
            images = augment(raw, chosen, streams['augment'], device, cfg['dataset'])
            y1 = y2 = torch.from_numpy(labels[chosen].copy()).to(device)
            lam = 1.
            mode = 'crop_flip'
        else:
            images, y1, y2, lam, mode = mixed_batch(raw, labels, chosen, streams, device,
                                                  cfg['dataset'], metadata=mix)
        if recording:
            capture.begin_step(step=step, sample_ids=chosen, labels1=y1.cpu().numpy(),
                labels2=y2.cpu().numpy(), mixing_lambda=lam, augmentation=mode,
                learning_rate=optimizer.param_groups[0]['lr'], weights_before_update=update_offset+applied,
                optimizer_update_attempt=step, split='train', gradient_accumulation=1,
                loss_reduction='mixed mean cross entropy + weighted batchmean KL' if teacher is not None
                               else 'mixed mean cross entropy',
                loss_scale=1. if scaler is None else scaler.get_scale(), **mix)
        observation = train_step(runner, model, optimizer, images, y1, y2, lam, cfg, teacher,
                                 autocast=autocast, scaler=scaler, cached_targets=targets,
                                 save_targets=save_targets)
        updated = observation.get('optimizer_step_applied', True)
        applied += int(updated)
        if recording:
            capture.context.update(optimizer_update_applied=updated,
                                   weights_after_update=update_offset+applied)
            capture.end_step()
        for name in totals:
            totals[name] += observation[name] * len(chosen)
        max_norm = max(max_norm, observation['gradient_norm'])
        steps += 1
    return dict(**{name: value / len(order) for name, value in totals.items()},
                gradient_norm=max_norm, steps=steps, training_examples=len(order),
                skipped_optimizer_steps=steps-applied)


def prepare_model(cfg, args, raw, roles, device):
    if cfg.get('snn_from_scratch'):
        if args.source or args.thresholds:
            raise ValueError('Random ECL initialization requires no student weights or threshold file')
        source = backbone(cfg)
        # Only the threshold buffers are needed to construct the signed IF layers.
        thresholds = {name: torch.tensor([float(cfg['threshold_init'])])
                      for name, _ in activation_sites(source, cfg)}
        return convert(install_qat(source, thresholds, cfg), cfg, training=True)
    if cfg['stage'] == 'ann':
        return load_ann(args.source, cfg) if args.source else backbone(cfg)
    if cfg['stage']=='qat' and cfg.get('qat_from_scratch',False):
        source=backbone(cfg)
        thresholds={name:torch.tensor([cfg.get('threshold_init',8.)]) for name,_ in activation_sites(source,cfg)}
        return install_qat(source,thresholds,cfg)
    if not args.source:
        raise ValueError('QAT requires --source ANN; SNN adaptation requires --source QAT')
    if cfg['stage'] == 'snn':
        return convert(load_qat(args.source, cfg), cfg, training=True)
    if cfg.get('qat_warm_start', False):
        # Continue an already quantized source without discarding its learned
        # channel thresholds or recalibrating it as a ReLU network.
        return load_qat(args.source, cfg)
    source = load_ann(args.source, cfg)
    if args.thresholds:
        saved = torch.load(args.thresholds, map_location='cpu', weights_only=False)
        if 'source_sha256' in saved and saved['source_sha256'] != digest(args.source):
            raise ValueError('Thresholds were calibrated from a different source checkpoint')
        thresholds = saved.get('thresholds', saved)
    else:
        if cfg.get('require_thresholds'):
            raise ValueError('This paper QAT recipe requires the supplied --thresholds initialization')
        # C10's reported calibration was on CPU; R50's was on the training GPU.
        calibration_device = torch.device('cpu') if cfg['dataset'] == 'cifar10' else device
        thresholds = calibrate(source, raw, roles['calibration'], cfg, calibration_device)
    return install_qat(source, thresholds, cfg)


def capture_code():
    root = Path(__file__).resolve().parents[1]
    paths = ('scripts/train.py', 'src/training.py', 'src/cli.py', 'src/config.py', 'src/data.py',
             'src/runtime.py', 'src/surrogate_capture.py', 'src/jacobian_capture.py',
             'src/models/factory.py', 'src/models/resnet18_cifar.py', 'src/models/resnet20_cifar.py',
             'src/models/vgg16_cifar.py', 'src/conversion/qcfs_ecl_vgg16.py',
             'src/conversion/qcfs_ecl_resnet18.py', 'src/conversion/paper_surrogates.py',
             'src/conversion/activation_sites.py', 'src/conversion/channel_qcfs_source.py',
             'src/third_party/qcfs_layer.py')
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, text=True, capture_output=True)
    return dict(git_head=commit.stdout.strip() if commit.returncode == 0 else None,
                sha256={path:digest(root/path) for path in paths}, torch_version=str(torch.__version__))


def train(cfg, args, device):
    from src.conversion.group_neuron import GROUP_METHODS, MEMBERS, set_gn_adali_epoch

    base_epochs = cfg.get('continuation_base_epochs')
    schedule_cfg = dict(cfg, epochs=base_epochs) if base_epochs else cfg
    if base_epochs and (not args.resume or cfg['method'] not in GROUP_METHODS
                        or not 0 < base_epochs < cfg['epochs']):
        raise ValueError('GN continuation requires resume past the base schedule')
    if cfg['epochs'] < 1:
        raise ValueError('This preset describes an external ANN; use it for evaluation, not retraining')
    if cfg['kd_weight'] and not args.teacher:
        raise ValueError('This recipe requires --teacher (an ordinary ANN checkpoint)')
    cache_root = getattr(args, 'teacher_target_cache', None)
    if cache_root and (not cfg['kd_weight'] or cfg['dataset'] != 'cifar100'
                       or cfg.get('augmentation') not in (None, 'crop_flip', 'mixup_cutmix')):
        raise ValueError('Teacher target cache requires CIFAR-100 KD with crop/flip or Mixup/CutMix')
    amp = getattr(args, 'amp', 'none')
    capture_every = getattr(args, 'capture_every', 0)
    scratch = cfg.get('snn_from_scratch', False)
    if scratch and (args.source or args.thresholds or amp == 'float16' or args.data_parallel or capture_every):
        raise ValueError('Random ECL training supports single-device FP32/BF16 with no source or capture')
    gn_curvature = cfg.get('gn_curvature_weight', 0)
    if gn_curvature and (args.data_parallel or amp == 'float16' or capture_every):
        raise ValueError('GN curvature uses one device without FP16 scaling or gradient capture')
    uses_probe = cfg.get('method') == 'phase_curvature' or gn_curvature
    if capture_every < 0:
        raise ValueError('--capture-every must be nonnegative')
    if amp != 'none' or capture_every:
        methods = PAPER_SURROGATES if capture_every else (*PAPER_SURROGATES, *GROUP_METHODS)
        if scratch:
            methods = (*methods, 'phase_triangular_density')
        if (cfg['method'] not in methods or cfg['stage'] != 'snn' or args.data_parallel
                or cfg.get('augmentation') == 'qcfs_author'):
            raise ValueError('Capture or AMP requires a supported single-device SNN recipe with crop/flip or mix augmentation')
    if amp == 'float16' and device.type != 'cuda':
        raise ValueError('Float16 AMP requires CUDA')
    autocast = nullcontext if amp == 'none' else partial(torch.autocast, device.type, dtype=getattr(torch, amp))
    scaler = torch.cuda.amp.GradScaler() if amp == 'float16' else None
    settings = None
    if capture_every:
        settings = dict(every=capture_every, examples=args.capture_examples, features=args.capture_features,
                        probe_every=args.probe_every, probe_examples=args.probe_examples,
                        milestone_every=args.milestone_every)
        if min(settings['examples'], settings['features'], settings['probe_examples'],
               settings['milestone_every']) < 1 or settings['probe_every'] < 0:
            raise ValueError('Use positive sampling sizes and milestone frequency; probe frequency can be zero')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(out.iterdir()):
        raise FileExistsError('Choose an empty output directory, or use --resume')
    saved = None
    if args.resume:
        saved = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
        if saved.get('format_version') != 1:
            raise ValueError('Resume requires a checkpoint from this public runner')
        # Batch changes are allowed; the images and epoch budget remain fixed.
        if {k: v for k, v in saved['config'].items() if k != 'batch_size'} != {
                k: v for k, v in cfg.items() if k != 'batch_size'}:
            raise ValueError('Resume configuration differs from the saved experiment')
        if saved.get('amp', 'none') != amp or saved.get('capture_settings') != settings:
            raise ValueError('Resume AMP or capture settings differ from the saved experiment')
    raw, labels = load_cifar(args.data, cfg['dataset'], 'train')
    roles = partitions(cfg['dataset'], len(raw), args.split_file, cfg['seed'])
    if cfg.get('use_full_cifar100_training_set'):
        if cfg['dataset'] != 'cifar100' or len(raw) != 50000 or cfg['eval_epochs']:
            raise ValueError('Full CIFAR100 training uses all 50,000 images and no internal hold-out evaluation')
        roles['training'] = torch.arange(len(raw)).numpy()
    if len(roles['training']) != cfg['training_examples']:
        raise ValueError('Training image count differs from the declared recipe')
    model = (load_model(out / 'latest.pt', cfg, training=True) if saved else
             prepare_model(cfg, args, raw, roles, device)).to(device)
    if scratch and device.type == 'cuda':
        from src.conversion.triangular_density_horizon import TriangularDensityHorizonSequence
        model.to(memory_format=torch.channels_last)
        for node in model.modules():
            if isinstance(node, TriangularDensityHorizonSequence):
                node.fused_events = True
                node.channels_last_currents = True
                node.compact_bf16_currents = amp == 'bfloat16'
                node.fuse_residual_add = amp == 'bfloat16'
    teacher_cfg = dict(cfg, architecture=cfg.get('teacher_architecture', cfg['architecture']),
                       base_width=cfg.get('teacher_base_width', cfg['base_width']))
    teacher = load_ann(args.teacher, teacher_cfg).to(device).eval().requires_grad_(False) if cfg['kd_weight'] else None
    if args.data_parallel:
        if device.type != 'cuda' or device.index != 0 or torch.cuda.device_count() < 2:
            raise ValueError('--data-parallel requires cuda:0 and at least two visible GPUs')
        runner = torch.nn.DataParallel(model, device_ids=list(range(torch.cuda.device_count())))
    else:
        runner = model
    optimizer = optimizer_for(model, cfg)
    streams = generators(cfg['seed'])
    inputs = dict(source_sha256=digest(args.source) if args.source else None,
                  teacher_sha256=digest(args.teacher) if args.teacher else None,
                  thresholds_sha256=digest(args.thresholds) if args.thresholds else None,
                  split_sha256=digest(args.split_file) if cfg['dataset'] == 'cifar100' else None)
    teacher_cache = None
    if cache_root:
        from src.teacher_cache import TeacherTargetCache
        teacher_cache = TeacherTargetCache(cache_root, cfg, teacher_cfg, inputs['teacher_sha256'],
                                           raw, labels, device)
    first, steps, applied, elapsed = 1, 0, 0, 0.
    if saved:
        if inputs['teacher_sha256'] != saved['inputs']['teacher_sha256'] or inputs['split_sha256'] != saved['inputs']['split_sha256']:
            raise ValueError('Resume teacher or data partition changed')
        if args.source and inputs['source_sha256'] != saved['inputs']['source_sha256']:
            raise ValueError('Resume source changed')
        inputs = saved['inputs']
        optimizer.load_state_dict(saved['optimizer'])
        if scaler is not None:
            scaler.load_state_dict(saved['scaler'])
        if 'surrogate_state' in saved:
            restore_surrogate_state(model, saved['surrogate_state'])
        restore_rng(saved['rng'], streams)
        if uses_probe:
            if 'probe_rng' not in saved:
                raise ValueError('Curvature resume requires the saved probe RNG state')
            model.set_probe_rng_state(saved['probe_rng'])
        first, steps, elapsed = saved['epoch'] + 1, saved['steps'], saved['training_seconds']
        applied = saved.get('optimizer_updates', steps)
        if first > cfg['epochs']:
            if (settings or base_epochs) and 'final_row' in saved and not (out/'summary.json').is_file():
                report(dict(status='complete', config=cfg, final=saved['final_row']), out/'summary.json')
            report(dict(status='already_complete', epoch=saved['epoch'], output=str(out)))
            return
    runtime = dict(device=str(device), data_parallel=args.data_parallel,
                   visible_gpus=torch.cuda.device_count() if device.type == 'cuda' else 0,
                   torch_version=str(torch.__version__), training_examples=len(roles['training']))
    if amp != 'none':
        runtime['amp'] = amp
    if scratch:
        runtime.update(student_initialization='random', channels_last=device.type == 'cuda',
                       event_backend='triton_with_pytorch_fallback' if device.type == 'cuda' else 'pytorch')
    if gn_curvature:
        runtime['gn_curvature'] = dict(weight=gn_curvature, probes_per_batch=1,
                                      diagonal='Gauss-Newton of CE and temperature-scaled KD')
    if cfg['method'] in GROUP_METHODS:
        runtime.update(group_size=MEMBERS, channels_last=model.channels_last,
                       event_backend='triton_with_pytorch_fallback' if cfg.get('gn_triton', True) else 'pytorch')
        if cfg['method'] in ('gn_triangular', 'gn_atan', 'gn_dspike', 'gn_adali'):
            runtime['surrogate_margin_units'] = 'member threshold spacing'
    if teacher_cache is not None:
        runtime['teacher_target_cache_key'] = teacher_cache.key
    fused_channels = os.environ.get('SPARSE_SNN_PER_CHANNEL_SG_TRITON') == '1'
    if cfg['method'] in PAPER_SURROGATES:
        if os.environ.get('SPARSE_SNN_PAPER_SG_TRITON') != '1':
            runtime['event_backend'] = 'pytorch'
        else:
            runtime['event_backend'] = ('triton_scalar_or_channel_with_pytorch_fallback' if fused_channels
                                        else 'triton_scalar_with_pytorch_fallback')
    elif cfg['method'] == 'atan':
        runtime['event_backend'] = ('triton_scalar_or_channel_with_pytorch_fallback' if fused_channels
                                    else 'triton_scalar_with_pytorch_fallback')
    save(out / 'config.json', dict(recipe=cfg, inputs=inputs, runtime=runtime), json_format=True)
    recorder = None
    if settings:
        from src.surrogate_capture import SurrogateCapture
        recorder = SurrogateCapture(model, out/'jacobians', cfg=cfg, inputs=inputs,
            code_version=capture_code(), settings=settings, resume_epoch=saved['epoch'] if saved else None)

    def checkpoint(epoch, seconds):
        result = dict(format_version=1, config=cfg, inputs=inputs, runtime=runtime,
                      model=cpu_state(model), optimizer=optimizer.state_dict(), rng=rng_state(streams),
                      epoch=epoch, steps=steps, training_seconds=seconds)
        if scratch or cfg['method'] in (*PAPER_SURROGATES, *GROUP_METHODS):
            result.update(surrogate_state=surrogate_state(model), amp=amp, optimizer_updates=applied,
                          scaler=scaler.state_dict() if scaler is not None else None,
                          scheduler=dict(name=cfg.get('schedule','warmup_cosine'),
                                         completed_epoch=epoch, total_epochs=cfg['epochs'],
                                         lr=[group['lr'] for group in optimizer.param_groups]))
        if base_epochs:
            result['scheduler']['base_epochs'] = base_epochs
        if settings:
            result['capture_settings'] = settings
        if uses_probe:
            result['probe_rng'] = model.get_probe_rng_state()
        return result

    if recorder and not saved:
        if cfg['method'] == 'adali':
            set_adali_epoch(model, 1, cfg['epochs'])
        if settings['probe_every']:
            recorder.run_probe(raw, labels, device, 0, 0, streams, autocast)
        initial = checkpoint(0, 0.)
        save(out/'epoch0.pt', initial)
        save(out/'latest.pt', initial)
        del initial
    journal = out/'epochs.jsonl'
    if (recorder or base_epochs) and saved and journal.exists():
        rows = [line for line in journal.read_bytes().splitlines(keepends=True)
                if line.endswith(b'\n') and json.loads(line)['epoch'] < first]
        temporary = journal.with_suffix('.pending')
        temporary.write_bytes(b''.join(rows))
        temporary.replace(journal)
    started = time.monotonic()
    stop_epoch = getattr(args, 'stop_after_epoch', None) or cfg['epochs']
    if stop_epoch < first:
        raise ValueError('--stop-after-epoch is earlier than the next epoch')
    for epoch in range(first, stop_epoch + 1):
        epoch_started = time.monotonic()
        if cfg['method'] == 'adali':
            set_adali_epoch(model, epoch, cfg['epochs'])
        if cfg['method'] == 'gn_adali':
            set_gn_adali_epoch(model, min(epoch, schedule_cfg['epochs']), schedule_cfg['epochs'])
        lr = schedule(optimizer, schedule_cfg, min(epoch, schedule_cfg['epochs']))
        if recorder:
            recorder.start_epoch(epoch)
        cached_epoch = (teacher_cache.epoch(epoch, len(roles['training']), cfg['batch_size'])
                        if teacher_cache is not None else nullcontext())
        with cached_epoch as teacher_epoch:
            row = train_epoch(model, runner, optimizer, teacher, raw, labels, roles['training'], streams, cfg, device,
                              capture=recorder, step_offset=steps, update_offset=applied, autocast=autocast,
                              scaler=scaler, teacher_epoch=teacher_epoch)
            if teacher_epoch is not None:
                row.update(teacher_epoch.finish())
        epoch_steps = row.pop('steps')
        skipped = row.pop('skipped_optimizer_steps', 0)
        steps += epoch_steps
        applied += epoch_steps-skipped
        if amp != 'none':
            row.update(optimizer_updates=applied, skipped_optimizer_steps=skipped)
        if recorder:
            row['capture'] = recorder.finish_epoch()
            probe_every = settings['probe_every']
            if probe_every and (epoch % probe_every == 0 or epoch == cfg['epochs']):
                row['probe'] = recorder.run_probe(raw, labels, device, epoch, steps, streams, autocast,
                                                   optimizer_updates=applied)
        row.update(epoch=epoch, steps=steps, lr=lr, batch_size=cfg['batch_size'],
                   epoch_seconds=time.monotonic() - epoch_started,
                   training_seconds=elapsed + time.monotonic() - started)
        if epoch in cfg['eval_epochs'] and cfg['dataset'] == 'cifar100':
            names = ['selection'] + (['confirmation'] if epoch == cfg['epochs'] else [])
            row['evaluation'] = {name: evaluate(model, raw, labels, roles[name], cfg['dataset'], device, 1024)
                                 for name in names}
        current = None
        if (recorder or epoch == 1 or epoch % args.checkpoint_every == 0 or epoch == stop_epoch
                or epoch in cfg['eval_epochs'] or epoch in cfg.get('official_test_epochs', [])):
            current = checkpoint(epoch, row['training_seconds'])
            if not recorder and not base_epochs:
                save(out / 'latest.pt', current)
            if (epoch in cfg['eval_epochs'] or epoch == cfg['epochs']
                    or epoch in cfg.get('official_test_epochs', [])
                    or 'probe' in row
                    or recorder and epoch % settings['milestone_every'] == 0):
                save(out / f'epoch{epoch}.pt', current)
            if epoch in cfg.get('official_test_epochs', []):
                test_raw, test_labels = load_cifar(args.data, cfg['dataset'], 'test')
                metrics = evaluate(model, test_raw, test_labels, range(len(test_raw)),
                                   cfg['dataset'], device, 512)
                row['official_test'] = metrics
                report(dict(experiment=cfg['experiment'], config=cfg, split='test',
                            checkpoint_sha256=digest(out / f'epoch{epoch}.pt'),
                            evaluated_epoch=epoch, device=str(device), batch_size=512,
                            unadapted=False, metrics=metrics), out / f'test_epoch{epoch}.json')
        with journal.open('a') as handle:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
        if recorder or (base_epochs and current is not None):
            current['final_row'] = row
            save(out / 'latest.pt', current)
        report(row)
    if recorder:
        recorder.close()
    if stop_epoch < cfg['epochs']:
        report(dict(status='stopped_at_epoch_boundary', epoch=stop_epoch, steps=steps))
        return
    report(dict(status='complete', config=cfg, final=row), out / 'summary.json')
