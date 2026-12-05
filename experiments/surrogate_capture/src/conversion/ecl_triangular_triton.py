"""Fused signed ECL events and local surrogate BPTT for short CUDA sequences."""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _local_slope(margin, use_atan: tl.constexpr):
    if use_atan:
        scaled = 3.141592653589793 * margin
        return tl.div_rn(1., 1. + scaled * scaled)
    return tl.maximum(1. - tl.abs(margin), 0.)


@triton.jit
def _events_and_slopes(
    currents, threshold, outputs, slopes, neurons,
    steps: tl.constexpr, block: tl.constexpr, save_slopes: tl.constexpr,
    use_atan: tl.constexpr,
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < neurons
    theta = tl.load(threshold)
    membrane = tl.full((block,), 0, tl.float32) + theta * 0.5
    count = tl.full((block,), 0, tl.float32)
    for t in tl.static_range(steps):
        offset = index + t * neurons
        membrane = membrane + tl.load(currents + offset, valid, 0)
        eligible = count >= 1
        event = (membrane > theta).to(tl.float32) - (
            (membrane <= -1.0e-3) & eligible
        ).to(tl.float32)
        if save_slopes:
            positive = _local_slope(tl.div_rn(membrane - theta, theta), use_atan)
            negative = _local_slope(tl.div_rn(-1.0e-3 - membrane, theta), use_atan)
            slope = tl.div_rn(positive + eligible.to(tl.float32) * negative, theta)
            tl.store(slopes + offset, slope, valid)
        output = event * theta
        tl.store(outputs + offset, output, valid)
        membrane = membrane - output
        count = count + event


@triton.jit
def _surrogate_bptt(
    gradient, threshold, slopes, input_gradient, neurons,
    steps: tl.constexpr, block: tl.constexpr,
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < neurons
    theta = tl.load(threshold)
    carry = tl.full((block,), 0, tl.float32)
    for t in tl.static_range(steps - 1, -1, -1):
        offset = index + t * neurons
        direct = tl.load(gradient + offset, valid, 0)
        slope = tl.load(slopes + offset, valid, 0)
        # The reset subtracts the emitted spike from the next membrane state.
        event_gradient = (direct - carry) * theta
        carry = carry + event_gradient * slope
        tl.store(input_gradient + offset, carry, valid)


class _SurrogateSequenceCUDA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, currents, threshold, steps, use_atan):
        outputs = torch.empty_like(currents)
        slopes = torch.empty_like(currents)
        neurons = currents.numel() // steps
        _events_and_slopes[(triton.cdiv(neurons, 256),)](
            currents, threshold, outputs, slopes, neurons, steps, 256, True, use_atan,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(threshold, slopes)
        ctx.steps = steps
        return outputs

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        threshold, slopes = ctx.saved_tensors
        gradient = gradient.contiguous()
        input_gradient = torch.empty_like(gradient)
        neurons = gradient.numel() // ctx.steps
        _surrogate_bptt[(triton.cdiv(neurons, 256),)](
            gradient, threshold, slopes, input_gradient, neurons, ctx.steps, 256,
            enable_fp_fusion=False,
        )
        return input_gradient, None, None, None


def triangular_sequence_cuda(currents, threshold, steps):
    return _SurrogateSequenceCUDA.apply(currents, threshold, steps, False)


def atan_sequence_cuda(currents, threshold, steps):
    return _SurrogateSequenceCUDA.apply(currents, threshold, steps, True)


def hard_sequence_cuda(currents, threshold, *, output_dtype=None):
    steps = len(currents)
    outputs = torch.empty_like(currents, dtype=output_dtype)
    neurons = currents.numel() // steps
    _events_and_slopes[(triton.cdiv(neurons, 256),)](
        currents, threshold, outputs, outputs, neurons, steps, 256, False, False,
        enable_fp_fusion=False,
    )
    return outputs
