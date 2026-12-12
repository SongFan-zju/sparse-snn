"""Paper recipes, independent of local experiment directories."""
import json
import math
from pathlib import Path

from src.conversion.group_neuron import GROUP_METHODS
from src.conversion.paper_surrogates import PAPER_SURROGATES

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/experiments.json'
DEFAULT_SPLIT = ROOT / 'configs/cifar100_split.json'


def recipe(name, path=DEFAULT_CONFIG):
    spec = json.loads(Path(path).read_text())
    if name not in spec['experiments']:
        raise ValueError(f'Unknown experiment {name}; choose from {list(spec["experiments"])}')
    cfg = dict(spec['defaults'], **spec['experiments'][name], experiment=name)
    # The binary ResNet interface exposes source levels L and horizon T only.
    # Retain the old internal field for historical checkpoint compatibility.
    if 'L' in cfg:
        cfg['qcfs_levels'] = cfg.pop('L')
    if 'T' in cfg:
        cfg['timesteps'] = cfg.pop('T')
    cfg.setdefault('max_count', 1)
    if cfg['dataset'] not in ('cifar10', 'cifar100'):
        raise ValueError('Expected cifar10 or cifar100')
    if cfg['architecture'] not in ('resnet18', 'resnet20', 'resnet34', 'resnet50', 'vgg16'):
        raise ValueError('Expected resnet18, resnet20, resnet34, resnet50 or vgg16')
    if cfg['architecture'] in ('resnet20', 'resnet34', 'vgg16') and cfg['max_count']!=1:
        raise ValueError('These CNNs use fixed standard binary events')
    if cfg['stage'] not in ('ann', 'qat', 'snn'):
        raise ValueError('Expected ann, qat or snn stage')
    if cfg['method'] not in ('phase', 'triangular', 'atan', 'diagonal',
                              'phase_triangular_density', 'phase_curvature', *PAPER_SURROGATES, *GROUP_METHODS):
        raise ValueError('Unknown surrogate method')
    horizon = cfg['timesteps']
    if cfg.get('snn_from_scratch'):
        if (cfg['dataset'], cfg['architecture'], cfg['stage'], cfg['method'], horizon,
                cfg['max_count'], cfg.get('temporal_encoding', 'rate')) != (
                'cifar100', 'resnet18', 'snn', 'phase_triangular_density', 4, 1, 'rate'):
            raise ValueError('Random ECL training requires CIFAR100 ResNet18 with four-step Full J')
        threshold = cfg.get('threshold_init')
        if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold <= 0:
            raise ValueError('Random ECL training requires a finite positive threshold_init')
    if (not isinstance(horizon, int) or horizon < 1 or
            (horizon not in (2, 4) and cfg['method'] not in PAPER_SURROGATES)
            or cfg['max_count'] not in (1, 3)):
        raise ValueError('Paper recipes use T=2/4 and M=1/3')
    if cfg['method'] in PAPER_SURROGATES and (
            cfg['stage'] != 'snn' or cfg['max_count'] != 1
            or cfg['architecture'] not in ('resnet18', 'resnet20', 'vgg16')
            or cfg.get('temporal_encoding', 'rate') != 'rate'
            or cfg.get('train_event_thresholds', False)):
        raise ValueError('Paper surrogates require signed binary ResNet18/20 or VGG16 SNNs with fixed thresholds')
    if cfg['method'] in GROUP_METHODS and (
            cfg['stage'] != 'snn' or cfg['max_count'] != 1
            or cfg['architecture'] not in ('resnet18', 'resnet20', 'resnet34', 'vgg16')
            or cfg.get('temporal_encoding', 'rate') != 'rate' or cfg.get('train_event_thresholds', False)):
        raise ValueError('Group Neuron requires a rate-coded ResNet18/20/34 or VGG16 SNN with fixed thresholds')
    if 'gn_curvature_weight' in cfg:
        weight = cfg['gn_curvature_weight']
        if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
            raise ValueError('GN curvature weight must be nonnegative and finite')
        if (cfg['dataset'], cfg['architecture'], cfg['method'], cfg['qcfs_levels'], horizon) != (
                'cifar100', 'resnet18', 'gn_full_j', 4, 4):
            raise ValueError('GN curvature requires CIFAR100 ResNet18 GN Full J at L=4 and T=4')
    if cfg['stage'] == 'snn':
        if cfg['method'] == 'atan' and (cfg['max_count'] != 1 or cfg['architecture'] == 'resnet50'):
            raise ValueError('ATan uses standard binary events on ResNet18/20/34 or VGG16')
        if cfg['method'] == 'phase_triangular_density' and (
                cfg['architecture'] not in ('resnet18', 'resnet20', 'resnet34', 'vgg16')
                or cfg['max_count'] != 1):
            raise ValueError('Triangular-density phase uses fixed binary CNN events')
        if cfg['method'] == 'phase_curvature' and (
                cfg['architecture'] not in ('resnet18', 'resnet20')
                or (cfg['timesteps'], cfg['max_count']) != (2, 1)):
            raise ValueError('Curvature phase currently requires binary ResNet18/20 at T=2')
        if cfg['architecture'] == 'resnet50' and (cfg['max_count'] != 1 or cfg['method'] not in ('phase', 'triangular')):
            raise ValueError('ResNet50 recipes use M1 phase/triangular gradients')
        if cfg['method'] == 'diagonal' and (cfg['timesteps'], cfg['max_count']) != (2, 1):
            raise ValueError('Diagonal control requires M1/T2')
        if cfg['max_count'] == 3 and cfg['method'] != 'phase':
            raise ValueError('The M3 recipe uses phase gradients')
    return cfg
