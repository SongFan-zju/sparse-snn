"""Fused CUDA QCFS with the author's straight-through floor and trainable threshold."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from src.conversion.qcfs_ecl_resnet18 import AuthorQCFS


@triton.jit
def _quantized(normalized, levels: tl.constexpr):
    clipped = tl.minimum(tl.maximum(normalized, 0.0), 1.0)
    return tl.div_rn(tl.floor(clipped * levels + 0.5), levels)


@triton.jit
def _forward(values, threshold, output, count, levels: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < count
    theta = tl.load(threshold)
    normalized = tl.div_rn(tl.load(values + index, valid, 0.0), theta)
    y = _quantized(normalized, levels) * theta
    tl.store(output + index, y, valid)


@triton.jit
def _backward(values, threshold, gradient, input_grad, threshold_grads,
              count, levels: tl.constexpr, block: tl.constexpr):
    block_id = tl.program_id(0)
    index = block_id * block + tl.arange(0, block)
    valid = index < count
    theta = tl.load(threshold)
    z = tl.div_rn(tl.load(values + index, valid, 0.0), theta)
    g = tl.load(gradient + index, valid, 0.0)
    # Match the forward's divide/multiply order, the floor STE, and the
    # inclusive derivative at the two clamp boundaries.
    clip_grad = tl.div_rn(g * theta, levels) * levels
    z_grad = tl.where((z >= 0.0) & (z <= 1.0), clip_grad, 0.0)
    tl.store(input_grad + index, tl.div_rn(z_grad, theta), valid)
    theta_grad = g * _quantized(z, levels) - tl.div_rn(z_grad * z, theta)
    tl.store(threshold_grads + block_id, tl.sum(theta_grad))


class _QCFSFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, threshold, levels):
        output = torch.empty_like(values)
        count = values.numel()
        _forward[(triton.cdiv(count, 512),)](
            values, threshold, output, count, levels, 512, enable_fp_fusion=False,
        )
        ctx.save_for_backward(values, threshold)
        ctx.levels = levels
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradient):
        values, threshold = ctx.saved_tensors
        gradient = gradient.contiguous()
        input_grad = torch.empty_like(values)
        count = values.numel()
        blocks = triton.cdiv(count, 512)
        partials = threshold.new_empty(blocks)
        _backward[(blocks,)](
            values, threshold, gradient, input_grad, partials, count, ctx.levels, 512,
            enable_fp_fusion=False,
        )
        return input_grad, partials.sum().reshape_as(threshold), None


class FusedQCFS(AuthorQCFS):
    def forward(self, x):
        if (self.T == 0 and self.L in (2, 4) and torch.is_grad_enabled()
                and x.is_cuda and x.dtype == self.thresh.dtype == torch.float32
                and x.is_contiguous() and x.numel() and self.thresh.numel() == 1):
            return _QCFSFunction.apply(x, self.thresh, self.L)
        return super().forward(x)


def enable_fused_qcfs(model):
    """Preserve parameter identities and state_dict names when switching backend."""
    for name, node in list(model.named_modules()):
        if name and isinstance(node, AuthorQCFS) and node.T == 0:
            fused = FusedQCFS(T=0, L=node.L).train(node.training)
            fused.thresh = node.thresh
            parent, _, child = name.rpartition('.')
            setattr(model.get_submodule(parent), child, fused)
