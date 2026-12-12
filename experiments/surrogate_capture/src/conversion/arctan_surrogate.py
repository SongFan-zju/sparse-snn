"""Standard ATan (alpha=2) backward on normalized signed-ECL margins."""

import math
import os

import torch
from torch.autograd.function import once_differentiable

from .qcfs_ecl_resnet18 import DualThresholdSequence, ECLResNet18, channel_threshold_layout


def atan_slope(margin):
    return (1 + (math.pi * margin).square()).reciprocal()


class _ATanEvent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, membrane, threshold, eligible):
        event = (membrane > threshold).to(membrane.dtype)
        event -= ((membrane <= -1e-3) & eligible).to(membrane.dtype)
        if ctx.needs_input_grad[0]:
            positive = (membrane - threshold) / threshold
            negative = (-1e-3 - membrane) / threshold
            slope = (atan_slope(positive) + eligible * atan_slope(negative)) / threshold
            ctx.save_for_backward(slope)
        return event

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (slope,) = ctx.saved_tensors
        return gradient * slope, None, None


class ATanSequence(DualThresholdSequence):
    fused_channel_events = os.environ.get('SPARSE_SNN_PER_CHANNEL_SG_TRITON') == '1'

    def __init__(self, threshold, timesteps, *, fused_cuda=True):
        super().__init__(threshold, timesteps=timesteps, signed=True)
        self.fused_cuda = fused_cuda

    def forward(self, x):
        if not torch.is_grad_enabled():
            return super().forward(x)
        if x.dtype == torch.bfloat16:
            # Keep the ECL membrane and emitted charge in FP32, as in the BF16 Full J runs.
            x = x.float()
        if (self.fused_cuda and self.timesteps in (2, 3, 4, 7)
                and x.is_cuda and x.device == self.threshold.device
                and x.dtype == self.threshold.dtype == torch.float32
                and x.is_contiguous() and x.requires_grad and x.numel()
                and x.shape[0] % self.timesteps == 0
                and (self.threshold.numel() == 1 or self.fused_channel_events
                     and channel_threshold_layout(x, self.threshold))
                and self.threshold.ndim <= x.ndim):
            try:
                from .ecl_triangular_triton import atan_sequence_cuda
            except ImportError:
                pass
            else:
                return atan_sequence_cuda(x, self.threshold, self.timesteps)
        values = x.unflatten(0, (self.timesteps, -1))
        membrane = .5 * self.threshold
        count = torch.zeros_like(values[0])
        outputs = []
        for current in values:
            membrane = membrane + current
            event = _ATanEvent.apply(membrane, self.threshold, count >= 1)
            output = event * self.threshold
            membrane = membrane - output
            count = count + event
            outputs.append(output)
        return torch.stack(outputs).flatten(0, 1)


class ATanResNet(ECLResNet18):
    def __init__(self, source, timesteps):
        super().__init__(source, timesteps, signed=True)
        for name, node in list(self.source.named_modules()):
            if isinstance(node, DualThresholdSequence):
                parent, _, child = name.rpartition('.')
                setattr(self.source.get_submodule(parent), child, ATanSequence(node.threshold, timesteps))
        self.requires_grad_(True)
