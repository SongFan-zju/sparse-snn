"""Optional fused CUDA events and backward for the signed ECL controls."""
import math

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .ecl_triangular_triton import _threshold_at


@triton.jit
def _slope(margin, left_or_half_temp, right_or_peak, left_value, right_value,
           use_adali: tl.constexpr):
    if use_adali:
        within = (margin >= -left_or_half_temp) & (margin <= right_or_peak)
        slope = tl.where(margin < 0, left_value, right_value)
    else:
        within = tl.abs(margin) <= 1.
        value = libdevice.tanh(left_or_half_temp * margin)
        slope = right_or_peak * (1. - value * value)
    return tl.where(within, slope, 0.)


@triton.jit
def _forward(currents, threshold, outputs, slopes, neurons,
             left_or_half_temp, right_or_peak, left_value, right_value,
             steps: tl.constexpr, block: tl.constexpr, use_adali: tl.constexpr,
             channels: tl.constexpr, spatial: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < neurons
    theta = _threshold_at(threshold, index, valid, channels, spatial)
    membrane = tl.full((block,), 0., tl.float32) + theta * .5
    count = tl.full((block,), 0., tl.float32)
    for t in tl.static_range(steps):
        offset = index + t * neurons
        membrane = membrane + tl.load(currents + offset, valid, other=0.).to(tl.float32)
        eligible = count >= 1
        event = (membrane > theta).to(tl.float32) - ((membrane <= -.001) & eligible).to(tl.float32)
        pos = _slope(tl.div_rn(membrane - theta, theta), left_or_half_temp, right_or_peak,
                     left_value, right_value, use_adali)
        neg = _slope(tl.div_rn(-.001 - membrane, theta), left_or_half_temp, right_or_peak,
                     left_value, right_value, use_adali)
        tl.store(slopes + offset, tl.div_rn(pos + eligible.to(tl.float32) * neg, theta), valid)
        output = event * theta
        tl.store(outputs + offset, output, valid)
        membrane = membrane - output
        count = count + event


@triton.jit
def _backward(adjoint, threshold, slopes, output, neurons, steps: tl.constexpr,
              block: tl.constexpr, round_event: tl.constexpr, channels: tl.constexpr,
              spatial: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < neurons
    theta = _threshold_at(threshold, index, valid, channels, spatial)
    carry = tl.full((block,), 0., tl.float32)
    for t in tl.static_range(steps - 1, -1, -1):
        offset = index + t * neurons
        direct = tl.load(adjoint + offset, valid, other=0.)
        event_adjoint = (direct - carry) * theta
        if round_event:
            # The native signed event casts to the current dtype before
            # multiplication by theta. Backward crosses that BF16 cast once.
            event_adjoint = event_adjoint.to(tl.bfloat16).to(tl.float32)
        carry = carry + event_adjoint * tl.load(slopes + offset, valid, other=0.)
        tl.store(output + offset, carry, valid)


class _SignedFused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, currents, threshold, steps, method, parameters):
        if method == 'adali':
            left, right = parameters
            args = left, right, .5 / left, .5 / right
        else:
            temperature, = parameters
            half = temperature / 2.
            norm = math.tanh(half)
            args = half, (temperature / norm) / 4. if norm else .5, 0., 0.
        outputs = torch.empty_like(currents, dtype=torch.float32)
        slopes = torch.empty_like(outputs)
        neurons = currents.numel() // steps
        block = 256
        ctx.channels = threshold.numel()
        ctx.spatial = currents.shape[-2] * currents.shape[-1] if ctx.channels > 1 else 1
        _forward[(triton.cdiv(neurons, block),)](
            currents, threshold, outputs, slopes, neurons, *args,
            steps, block, method == 'adali', ctx.channels, ctx.spatial, enable_fp_fusion=False,
        )
        ctx.save_for_backward(threshold, slopes)
        ctx.steps = steps
        ctx.dtype = currents.dtype
        return outputs

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        threshold, slopes = ctx.saved_tensors
        gradient = gradient.contiguous()
        result = torch.empty_like(gradient, dtype=ctx.dtype)
        neurons = gradient.numel() // ctx.steps
        block = 256
        _backward[(triton.cdiv(neurons, block),)](
            gradient, threshold, slopes, result, neurons, ctx.steps, block,
            ctx.dtype == torch.bfloat16, ctx.channels, ctx.spatial, enable_fp_fusion=False,
        )
        return result, None, None, None, None


def signed_events_cuda(currents, threshold, steps, method, parameters):
    return _SignedFused.apply(currents, threshold, steps, method, parameters)
