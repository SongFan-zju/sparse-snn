"""Static QCFS recovery before temporal conversion, with portable SNN keys.

The original author QCFS forward/backward is used with frozen thresholds. Only
the container/key layout is shared with the SNN; static recovery has no time
axis, membrane state or spiking trajectory. BN statistics update during training,
matching the existing dense SNN adaptation that this first stage replaces.
"""
import copy

import torch
from torch import nn

from src.conversion.activation_sites import activation_sites
from src.conversion.qcfs_ecl_resnet18 import AuthorQCFS


class StaticQCFSActivation(nn.Module):
    def __init__(self, threshold, levels):
        super().__init__()
        if type(levels) is not int or levels < 1:
            raise ValueError('QCFS levels must be a positive integer')
        if not bool(torch.isfinite(threshold).all() and (threshold > 0).all()):
            raise ValueError('QCFS thresholds must be finite and positive')
        self.register_buffer('threshold', threshold.detach().clone())
        self.T, self.L = 0, levels

    @property
    def thresh(self):
        return self.threshold

    def forward(self, value):
        return AuthorQCFS.forward(self, value)


class StaticQCFSResNet(nn.Module):
    def __init__(self, source, levels, *, training=False):
        super().__init__()
        self.source = copy.deepcopy(source)
        self.timesteps, self.qcfs_levels = 1, levels
        for name, _ in list(activation_sites(self.source)):
            node = self.source.get_submodule(name)
            threshold = node.thresh if isinstance(node, AuthorQCFS) else getattr(node, 'threshold', None)
            if threshold is None:
                raise ValueError('A calibrated QCFS or SNN source is required')
            parent, _, child = name.rpartition('.')
            setattr(self.source.get_submodule(parent), child, StaticQCFSActivation(threshold, levels))
        self.source.requires_grad_(training)
        self.train(training)

    def forward(self, images):
        return self.source(images)


def calibration_timesteps(cfg):
    return 1 if cfg.get('static_qcfs_source', False) else cfg['timesteps']


def handoff_static_checkpoint(saved, target_cfg):
    """Carry exact masks, latent weights and grids into a fresh SNN optimizer.

Both containers use the same tensor names. Changing the explicitly recorded
model recipe changes activation semantics; no tensor rescaling or re-pruning
is applied at this boundary, and retained zero-code slots remain learnable.
"""
    from src.sparsity import sparse_initialization_spec
    source_cfg = saved['config']
    if (saved.get('sparse_format_version') != 1 or not source_cfg.get('static_qcfs_source', False)
            or source_cfg['stage'] != 'qat' or saved['epoch'] != source_cfg['epochs']
            or target_cfg.get('static_qcfs_source', False) or target_cfg['stage'] != 'snn'):
        raise ValueError('Handoff requires completed static recovery and a new SNN recipe')
    for key in ('architecture', 'base_width', 'dataset', 'qcfs_levels', 'timesteps', 'max_count',
                'pruning_method', 'target_sparsity', 'weight_bits', 'weight_quantizer',
                'weight_bits_by_layer', 'lowrank_rank', 'temporal_encoding', 'train_event_thresholds'):
        if source_cfg.get(key) != target_cfg.get(key):
            raise ValueError('Conversion changed the compression/model setting: ' + key)
    return dict(model=copy.deepcopy(saved['model']), sparse_model=copy.deepcopy(saved['sparse_model']),
                weight_quantization=copy.deepcopy(saved['weight_quantization']),
                config=dict(target_cfg), sparse_initialization=sparse_initialization_spec(target_cfg),
                preconversion=dict(source_config=source_cfg, static_epochs=saved['epoch'],
                                   static_steps=saved['steps'], static_training_seconds=saved['training_seconds'],
                                   static_training_images=saved['epoch'] * source_cfg['training_examples'],
                                   tensors_unchanged=True, optimizer_reset=True))
