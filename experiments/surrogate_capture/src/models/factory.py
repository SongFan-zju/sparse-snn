"""Build trainable or hard-deployment models from portable or original weights."""
import torch

from src.models.resnet18_cifar import resnet18_cifar_ann
from src.models.resnet20_cifar import resnet20_cifar_ann
from src.models.resnet34_cifar import resnet34_cifar_ann
from src.models.resnet50_ann import resnet50_cifar_ann
from src.conversion.activation_sites import activation_sites as sites18
from src.conversion.channel_qcfs_source import install_channel_qcfs as install18
from src.conversion.diagonal_phase_adjoint import DiagonalPhaseResNet18
from src.conversion.ecl_triangular_surrogate import TriangularResNet18, TriangularSequence
from src.conversion.integer_cap_phase import IntegerCapResNet18, IntegerCapPhaseResNet18
from src.conversion.joint_phase_adjoint import JointPhaseResNet18
from src.conversion.learned_event_threshold import LearnedCapResNet18, LearnedPhaseResNet20
from src.conversion.paper_surrogates import PAPER_SURROGATES, paper_surrogate
from src.conversion.qcfs_ecl_resnet18 import DualThresholdSequence, ECLResNet18
from src.conversion.qcfs_ecl_resnet50 import (
    ECLResNet50, SurrogateResNet50, activation_sites as sites50, install_channel_qcfs as install50,
)
from src.conversion.recursive_phase_adjoint import RecursivePhaseResNet18
from src.conversion.temporal_weighted import TemporalWeightedResNet18
from src.low_rank import install_low_rank


def backbone(cfg):
    if cfg['architecture'] == 'resnet20':
        return resnet20_cifar_ann(num_classes=10 if cfg['dataset'] == 'cifar10' else 100,
                                  base_width=cfg['base_width'], hidden_widths=cfg.get('resnet20_hidden_widths'))
    if cfg['architecture'] == 'vgg16':
        from src.models.vgg16_cifar import vgg16_cifar_ann
        return vgg16_cifar_ann(num_classes=10 if cfg['dataset']=='cifar10' else 100,
                              base_width=cfg['base_width'])
    build = {'resnet18':resnet18_cifar_ann,
             'resnet34':resnet34_cifar_ann,'resnet50':resnet50_cifar_ann}[cfg['architecture']]
    return build(num_classes=10 if cfg['dataset'] == 'cifar10' else 100, base_width=cfg['base_width'])


def activation_sites(model, cfg):
    if cfg['architecture'] == 'vgg16':
        from src.conversion.qcfs_ecl_vgg16 import activation_sites as vgg_sites
        return vgg_sites(model)
    return (sites50 if cfg['architecture'] == 'resnet50' else sites18)(model)


def install_qat(model, thresholds, cfg):
    if cfg['architecture'] == 'vgg16':
        from src.conversion.qcfs_ecl_vgg16 import install_channel_qcfs as install_vgg
        return install_vgg(model, thresholds, cfg.get('qcfs_levels',2))
    if cfg['architecture'] == 'resnet50':
        return install50(model, thresholds)
    return install18(model, thresholds, cfg.get('qcfs_levels',2))


def convert(source, cfg, *, training=False):
    t, cap = cfg['timesteps'], cfg['max_count']
    from src.conversion.group_neuron import GROUP_METHODS, GroupResNet18, GroupVGG16
    if cfg['method'] in GROUP_METHODS:
        if training and cfg.get('gn_curvature_weight', 0):
            from src.conversion.group_curvature import CurvatureGroupResNet18
            return CurvatureGroupResNet18(
                source, strength=cfg['gn_curvature_weight'], seed=cfg['seed'],
                use_triton=cfg.get('gn_triton', True), channels_last=cfg.get('gn_channels_last', True)
            ).requires_grad_(True)
        group_model = GroupVGG16 if cfg['architecture'] == 'vgg16' else GroupResNet18
        model = group_model(source, t, cfg['method'], use_triton=cfg.get('gn_triton', True),
                            channels_last=cfg.get('gn_channels_last', True))
        return model.requires_grad_(training)
    if cfg['architecture'] in ('resnet20', 'resnet34', 'vgg16') and cap != 1:
        raise ValueError('This CNN uses fixed standard binary events')
    encoding = cfg.get('temporal_encoding', 'rate')
    if encoding not in ('rate', 'weighted2'):
        raise ValueError('Unknown temporal encoding')
    if cfg['architecture'] == 'vgg16':
        from src.conversion.qcfs_ecl_vgg16 import ECLVGG16
        if encoding != 'rate' or cfg.get('train_event_thresholds',False):
            raise ValueError('VGG16 uses fixed binary events and rate decoding')
        return ECLVGG16(source, t, method=cfg['method'] if training else 'hard')
    if cfg.get('train_event_thresholds', False):
        if (cfg['architecture'] == 'resnet20' and t == 4 and cap == 1
                and encoding == 'rate' and cfg['method'] == 'phase'):
            return LearnedPhaseResNet20(source, t) if training else ECLResNet18(source, t, True)
        if (cfg['architecture'] != 'resnet18' or t != 2 or cap != 3
                or encoding != 'rate' or cfg['method'] != 'phase'):
            raise ValueError('Learned thresholds use M3/T2 ResNet18 or M1/T4 ResNet20 with phase gradients')
        return (LearnedCapResNet18 if training else IntegerCapResNet18)(source, t, cap)
    if encoding == 'weighted2':
        if cfg['architecture'] != 'resnet18' or t != 2 or cap != 3:
            raise ValueError('Weighted-coding comparison uses M3/T2 ResNet18')
        return TemporalWeightedResNet18(source, t, cap, training=training)
    if cfg['architecture'] == 'resnet50':
        if cap != 1 or cfg['method'] not in ('phase', 'triangular'):
            raise ValueError('ResNet50 supports M1 phase/triangular controls')
        return SurrogateResNet50(source, t, cfg['method']) if training else ECLResNet50(source, t, True)
    if cfg['method'] == 'phase_triangular_density':
        if cap != 1 or t not in (2, 4):
            raise ValueError('Triangular-density phase uses fixed binary events at T=2/4')
        if not training:
            return ECLResNet18(source, t, True)
        from src.conversion.triangular_density_phase import TriangularDensityPhaseResNet18
        if t == 2:
            return TriangularDensityPhaseResNet18(source)
        from src.conversion.triangular_density_horizon import TriangularDensityHorizonResNet18
        return TriangularDensityHorizonResNet18(source, t)
    if cap == 3:
        return (IntegerCapPhaseResNet18 if training else IntegerCapResNet18)(source, t, cap)
    if not training:
        return ECLResNet18(source, t, True)
    if cfg['method'] in PAPER_SURROGATES:
        model = ECLResNet18(source, t, signed=True)
        for name, node in list(model.source.named_modules()):
            if isinstance(node, DualThresholdSequence):
                parent, _, child = name.rpartition('.')
                replacement = paper_surrogate(cfg['method'], node.threshold, t)
                setattr(model.source.get_submodule(parent), child, replacement)
        return model.requires_grad_(True)
    if cfg['method'] == 'atan':
        from src.conversion.arctan_surrogate import ATanResNet
        return ATanResNet(source, t)
    if cfg['method'] == 'phase_curvature':
        from src.conversion.curvature_phase import CurvaturePhaseResNet18
        if (t, cap) != (2, 1):
            raise ValueError('Curvature phase currently requires M1/T2')
        return CurvaturePhaseResNet18(source, probe_seed=cfg['seed'])
    if cfg['method'] == 'diagonal':
        return DiagonalPhaseResNet18(source)
    if cfg['method'] == 'triangular':
        model = TriangularResNet18(source)
        model.timesteps = t
        for node in model.modules():
            if isinstance(node, TriangularSequence):
                node.timesteps = t
        return model
    return JointPhaseResNet18(source) if t == 2 else RecursivePhaseResNet18(source, t)


def read_checkpoint(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    state = saved.get('model', saved.get('state_dict', saved))
    state = {k.replace('.downsample.', '.shortcut.'): v for k, v in state.items()}
    if not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError('Expected a state_dict or a checkpoint containing model/state_dict')
    return saved, state


def load_ann(path, cfg):
    _, state = read_checkpoint(path)
    model = backbone(cfg)
    model.load_state_dict(state, strict=True)
    return model


def load_qat(path, cfg):
    saved, state = read_checkpoint(path)
    recorded_config = saved.get('config', {})
    recorded_levels = recorded_config.get('qcfs_levels', recorded_config.get('L'))
    if recorded_levels is not None and recorded_levels != cfg.get('qcfs_levels', 2):
        raise ValueError('Source ANN quantization L differs from the requested recipe')
    model = backbone(cfg)
    thresholds = {name: state[name + '.thresh'] for name, _ in activation_sites(model, cfg)}
    install_qat(model, thresholds, cfg)
    model.load_state_dict(state, strict=True)
    return model


def load_model(path, cfg, *, training=False, allow_encoding_change=False):
    """SNN checkpoints contain all weights and thresholds: no source ANN needed."""
    if cfg.get('static_qcfs_source', False):
        from src.preconversion import StaticQCFSResNet
        if cfg['stage'] != 'qat' or cfg['architecture'] != 'resnet20' or cfg['max_count'] != 1:
            raise ValueError('Static compression sources use QCFS ResNet20 ANN recipes')
        base = load_model(path, dict(cfg, stage='snn', static_qcfs_source=False), training=training,
                          allow_encoding_change=allow_encoding_change)
        return StaticQCFSResNet(base.source, cfg['qcfs_levels'], training=training)
    if cfg['stage'] == 'ann':
        return load_ann(path, cfg)
    if cfg['stage'] == 'qat':
        return load_qat(path, cfg)
    saved, state = read_checkpoint(path)
    recorded = saved.get('config', {})
    from src.conversion.group_neuron import GROUP_METHODS
    if (cfg['method'] in GROUP_METHODS) != (recorded.get('method') in GROUP_METHODS) and recorded:
        raise ValueError('Checkpoint neuron type differs from requested recipe')
    if (recorded.get('temporal_encoding', 'rate') != cfg.get('temporal_encoding', 'rate')
            and not allow_encoding_change):
        raise ValueError('Checkpoint temporal encoding differs; only explicit conversion initialization may change it')
    for key in ('timesteps', 'max_count', 'max_absolute_count_per_step'):
        expected = cfg['timesteps'] if key == 'timesteps' else cfg['max_count']
        if key in recorded and recorded[key] != expected:
            raise ValueError(f'Checkpoint {key}={recorded[key]} differs from recipe {expected}')
    source = backbone(cfg)
    thresholds = {name: state['source.' + name + '.threshold']
                  for name, _ in activation_sites(source, cfg)}
    model = convert(install_qat(source, thresholds, cfg), cfg, training=training)
    for key, default in (('lowrank_rank', 0), ('lowrank_bits', 8)):
        if recorded.get(key, default) != cfg.get(key, default):
            raise ValueError(f'Checkpoint {key} differs from recipe')
    install_low_rank(model, cfg.get('lowrank_rank', 0), cfg.get('lowrank_bits', 8))
    model.load_state_dict(state, strict=True)
    return model
