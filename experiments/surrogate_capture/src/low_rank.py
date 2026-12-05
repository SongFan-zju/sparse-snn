"""Sparse convolution plus a small two-factor, quantized residual current.

The factors stay separate at deployment. Their first convolution receives
spikes; their second receives analog values and must be charged as MACs.
Sparse-plus-low-rank quantization is established prior work (e.g. SLiM).
Here initialization fits the original SNN's cumulative current on its student's
compressed prefix, using the existing SBC temporal moments.
"""
import torch
from torch import nn
from torch.nn import functional as F

from src.weight_quantization import LearnedWeightQuantizer


def factor_weights(module):
    down, up = module.lowrank_down, module.lowrank_up
    if hasattr(module, 'lowrank_down_quantizer'):
        down = module.lowrank_down_quantizer(down)
        up = module.lowrank_up_quantizer(up)
    return down, up


def residual_current(module, x):
    down, up = factor_weights(module)
    intermediate = F.conv2d(x, down, stride=module.stride,
                            padding=module.padding, dilation=module.dilation)
    return F.conv2d(intermediate, up)


class LowRankConv2d(nn.Conv2d):
    def __init__(self, original, rank, bits=8):
        if (not isinstance(rank, int) or isinstance(rank, bool)
                or not 1 <= rank <= min(original.out_channels, original.weight[0].numel())):
            raise ValueError('Invalid convolution residual rank')
        if original.groups != 1 or original.padding_mode != 'zeros':
            raise ValueError('Low-rank residuals require ordinary zero-padded convolutions')
        super().__init__(original.in_channels, original.out_channels, original.kernel_size,
                         original.stride, original.padding, original.dilation,
                         original.groups, original.bias is not None,
                         device=original.weight.device, dtype=original.weight.dtype)
        self.weight, self.bias = original.weight, original.bias
        self.lowrank_rank, self.lowrank_bits = rank, bits
        self.lowrank_down = nn.Parameter(self.weight.new_zeros(rank, original.in_channels, *original.kernel_size))
        self.lowrank_up = nn.Parameter(self.weight.new_zeros(original.out_channels, rank, 1, 1))

    def forward(self, x):
        return super().forward(x) + residual_current(self, x)


def install_low_rank(model, rank, bits=8):
    if not rank:
        return model
    if not isinstance(bits, int) or isinstance(bits, bool) or not 2 <= bits <= 8:
        raise ValueError('Invalid factor bit width')
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Conv2d) and name != 'source.conv1':
            if hasattr(module, 'lowrank_down'):
                raise ValueError('Low-rank residuals are already installed')
            parent, _, child = name.rpartition('.')
            setattr(model.get_submodule(parent), child, LowRankConv2d(module, rank, bits))
    return model


@torch.no_grad()
def weighted_low_rank(hessian, correction, rank, damping=.01):
    """Fit rank-r Delta to tr(Delta H Delta^T)-2 tr(Delta D^T)+ridge||Delta||².

    Whitening turns this into a truncated SVD, with balanced factors. H and D
    are the actual student temporal moments, including residual-path errors.
    """
    from src.sbc import regularize_hessian
    if correction.ndim != 2 or hessian.shape != (correction.shape[1], correction.shape[1]):
        raise ValueError('Low-rank moment shapes disagree')
    if not 1 <= rank <= min(correction.shape) or not torch.isfinite(correction).all():
        raise ValueError('Invalid rank or nonfinite correction')
    h, ridge = regularize_hessian(hessian, damping)
    chol = torch.linalg.cholesky(h)
    whitened = torch.linalg.solve_triangular(chol, correction.double().T, upper=False).T
    left, values, right = torch.linalg.svd(whitened, full_matrices=False)
    root = values[:rank].sqrt()
    up = left[:, :rank] * root
    down_white = root[:, None] * right[:rank]
    down = torch.linalg.solve_triangular(chol.T, down_white.T, upper=True).T
    return up, down, dict(ridge=ridge, retained_whitened_energy=float(values[:rank].square().sum()),
                         total_whitened_energy=float(values.square().sum()))


@torch.no_grad()
def initialize_module(group, hessian, correction, rank, damping=.01):
    """Share the initial left factor across joint main/projection branches.

    Each branch subsequently trains its own factors. BN scales are unfolded
    into the left factor; stored factors are never merged into a dense kernel.
    """
    up, down, stats = weighted_low_rank(hessian, correction, rank, damping)
    offset, actual = 0, []
    for conv, bn in group.branches:
        if conv.lowrank_rank != rank:
            raise ValueError('Module factor rank differs from initialization')
        width = conv.weight[0].numel()
        conv.lowrank_down.copy_(down[:, offset:offset + width].reshape_as(conv.lowrank_down))
        conv.lowrank_up.copy_((up / group.scale(bn)[:, None]).reshape_as(conv.lowrank_up))
        # Zero-initialized deployment factors have no meaningful LSQ scale.
        # Initialize each scale once from its fitted factor; resumes restore it.
        for direction in ('down', 'up'):
            weight = getattr(conv, 'lowrank_' + direction)
            quantizer = getattr(conv, 'lowrank_' + direction + '_quantizer')
            quantizer.step.copy_(LearnedWeightQuantizer(weight, conv.lowrank_bits).step)
        effective_down, effective_up = factor_weights(conv)
        actual.append(group.scale(bn)[:, None] * (effective_up.flatten(1) @ effective_down.flatten(1)))
        offset += width
    if offset != down.shape[1]:
        raise ValueError('Joint factor width differs from module branches')
    delta = torch.cat(actual, dim=1).double()
    stats['quantized_current_objective_change'] = float(((delta @ hessian) * delta).sum() - 2 * (delta * correction).sum())
    return stats
