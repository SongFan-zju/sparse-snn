"""Fused CUDA Group Neuron hard forward and local VJPs for T=2/4, group size 4."""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from .ecl_triangular_triton import _local_slope
from .paper_surrogates_triton import _slope as _paper_slope


@triton.jit
def _delta(theta, index, valid, channels: tl.constexpr, spatial: tl.constexpr,
           nhwc: tl.constexpr, scalar: tl.constexpr):
    if scalar:
        value = tl.load(theta).to(tl.float32) + tl.full(index.shape, 0., tl.float32)
    else:
        channel = index % channels if nhwc else (index // spatial) % channels
        value = tl.load(theta + channel, valid, other=1.).to(tl.float32)
    return value * 0.25


@triton.jit
def _fire(u, delta, left, right, with_slope: tl.constexpr, method: tl.constexpr,
          dspike_peak: tl.constexpr):
    count = tl.full(u.shape, 0, tl.float32)
    slope = tl.full(u.shape, 0, tl.float32)
    for member in tl.static_range(1, 5):
        margin = u - member * delta
        count += (margin >= 0).to(tl.float32)
        if with_slope:
            if method == 'gn_sigmoid':
                p = tl.sigmoid(4 * margin)
                slope += 4 * p * (1 - p)
            else:
                relative = tl.div_rn(margin, delta)
                if method == 'gn_dspike':
                    slope += _paper_slope(relative, .5, dspike_peak, 0., 0., False)
                elif method == 'gn_adali':
                    slope += _paper_slope(relative, left, right, tl.div_rn(.5, left),
                                          tl.div_rn(.5, right), True)
                else:
                    slope += _local_slope(relative, method == 'gn_atan')
    return count * delta, slope * delta if method == 'gn_sigmoid' else slope


@triton.jit
def _advance(x, offset, valid, voltage, delta, left, right, backward: tl.constexpr,
             method: tl.constexpr, dspike_peak: tl.constexpr):
    voltage = voltage + tl.load(x + offset, valid, other=0).to(tl.float32)
    charge, slope = _fire(voltage, delta, left, right, backward, method, dspike_peak)
    return voltage - charge, charge, slope


@triton.jit
def _bptt(grad, out_grad, offset, valid, carry, slope):
    adjoint = tl.load(grad + offset, valid, other=0).to(tl.float32)
    carry = carry + (adjoint - carry) * slope
    tl.store(out_grad + offset, carry, valid)
    return carry


@triton.jit
def _hard_or_bptt(x, theta, grad, out, out_grad, window, neurons, channels: tl.constexpr,
                     spatial: tl.constexpr, nhwc: tl.constexpr, scalar: tl.constexpr,
                     steps: tl.constexpr, block: tl.constexpr, backward: tl.constexpr,
                     method: tl.constexpr, dspike_peak: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < neurons
    delta = _delta(theta, index, valid, channels, spatial, nhwc, scalar)
    voltage = 0.5 * delta + tl.full((block,), 0, tl.float32)
    if backward:
        left, right = 1., 1.
        if method == 'gn_adali':
            left, right = tl.load(window), tl.load(window + 1)
        voltage, _, slope0 = _advance(x, index, valid, voltage, delta, left, right, True, method, dspike_peak)
        voltage, _, slope1 = _advance(x, index + neurons, valid, voltage, delta, left, right,
                                      True, method, dspike_peak)
        carry = tl.full((block,), 0, tl.float32)
        if steps == 4:
            voltage, _, slope2 = _advance(x, index + 2 * neurons, valid, voltage, delta, left,
                                          right, True, method, dspike_peak)
            _, _, slope3 = _advance(x, index + 3 * neurons, valid, voltage, delta, left,
                                    right, True, method, dspike_peak)
            carry = _bptt(grad, out_grad, index + 3 * neurons, valid, carry, slope3)
            carry = _bptt(grad, out_grad, index + 2 * neurons, valid, carry, slope2)
        carry = _bptt(grad, out_grad, index + neurons, valid, carry, slope1)
        _bptt(grad, out_grad, index, valid, carry, slope0)
    else:
        for t in tl.static_range(steps):
            offset = index + t * neurons
            voltage, charge, _ = _advance(x, offset, valid, voltage, delta, 1., 1., False, method, dspike_peak)
            tl.store(out + offset, charge, valid)


@triton.jit
def _boundary(upper, upper_origin, lower, lower_origin, candidate, time: tl.constexpr):
    raised = tl.maximum(lower, candidate)
    origin = tl.where(raised <= upper, tl.where(lower >= candidate, lower_origin, time), upper_origin)
    return tl.minimum(raised, upper), origin


@triton.jit
def _density(boundary, delta):
    phase = tl.div_rn(boundary, delta)
    return tl.maximum(1 - tl.abs(phase - 0.5), 0.)


@triton.jit
def _full_j(x, theta, grad, out_grad, neurons, channels: tl.constexpr, spatial: tl.constexpr,
            nhwc: tl.constexpr, scalar: tl.constexpr, steps: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < neurons
    delta = _delta(theta, index, valid, channels, spatial, nhwc, scalar)
    # k and k-4 share a lane. Each lane keeps one boundary per group of four counts.
    k = (tl.arange(0, 4)[:, None] + 1).to(tl.float32)
    infinity = tl.full((4, block), float('inf'), tl.float32)
    no_origin = tl.full((4, block), -1, tl.int32)
    b0, b1, b2, b3 = infinity, infinity, infinity, infinity
    o0, o1, o2, o3 = no_origin, no_origin, no_origin, no_origin
    total = tl.full((block,), 0, tl.float32)
    zero = tl.full((4, block), 0, tl.float32)
    result0, result1, result2, result3 = zero, zero, zero, zero
    adjoint = tl.load(grad + index, valid, other=0).to(tl.float32)
    for t in tl.static_range(steps):
        total += tl.load(x + index + t * neurons, valid, other=0).to(tl.float32)
        if t >= 3:
            b3, o3 = _boundary(b3, o3, b2, o2, (k + 12) * delta[None, :] - total[None, :], t)
        if t >= 2:
            b2, o2 = _boundary(b2, o2, b1, o1, (k + 8) * delta[None, :] - total[None, :], t)
        if t >= 1:
            b1, o1 = _boundary(b1, o1, b0, o0, (k + 4) * delta[None, :] - total[None, :], t)
        b0, o0 = _boundary(b0, o0, -infinity, no_origin, k * delta[None, :] - total[None, :], t)
        if t < steps - 1:
            next_adjoint = tl.load(grad + index + (t + 1) * neurons, valid, other=0).to(tl.float32)
        else:
            next_adjoint = tl.full((block,), 0, tl.float32)
        weight = (adjoint - next_adjoint)[None, :]
        w0 = _density(b0, delta[None, :]) * weight
        w1 = _density(b1, delta[None, :]) * weight if t >= 1 else zero
        w2 = _density(b2, delta[None, :]) * weight if t >= 2 else zero
        w3 = _density(b3, delta[None, :]) * weight if t >= 3 else zero
        result0 += w0 + w1 + w2 + w3
        if t >= 1:
            result1 += (tl.where(o0 >= 1, w0, 0.) + tl.where(o1 >= 1, w1, 0.)
                        + tl.where(o2 >= 1, w2, 0.) + tl.where(o3 >= 1, w3, 0.))
        if t >= 2:
            result2 += (tl.where(o0 >= 2, w0, 0.) + tl.where(o1 >= 2, w1, 0.)
                        + tl.where(o2 >= 2, w2, 0.) + tl.where(o3 >= 2, w3, 0.))
        if t >= 3:
            result3 += (tl.where(o0 >= 3, w0, 0.) + tl.where(o1 >= 3, w1, 0.)
                        + tl.where(o2 >= 3, w2, 0.) + tl.where(o3 >= 3, w3, 0.))
        adjoint = next_adjoint
    tl.store(out_grad + index, tl.sum(result0, axis=0), valid)
    tl.store(out_grad + index + neurons, tl.sum(result1, axis=0), valid)
    if steps == 4:
        tl.store(out_grad + index + 2 * neurons, tl.sum(result2, axis=0), valid)
        tl.store(out_grad + index + 3 * neurons, tl.sum(result3, axis=0), valid)


def supports(currents, threshold):
    if currents.ndim not in (2, 4):
        return False
    threshold_shape = (currents.shape[1],) + (1,) * (currents.ndim - 2)
    return (currents.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and (currents.is_contiguous() or currents.is_contiguous(memory_format=torch.channels_last))
            and threshold.dtype == torch.float32 and threshold.is_contiguous()
            and (threshold.numel() == 1 or threshold.shape in (threshold_shape, (1, *threshold_shape))))


def _layout(currents, threshold, steps):
    channels = currents.shape[1]
    spatial = currents.shape[2] * currents.shape[3] if currents.ndim == 4 else 1
    return (currents.numel() // steps, channels, spatial,
            currents.is_contiguous(memory_format=torch.channels_last), threshold.numel() == 1)


def hard_forward(currents, threshold, steps):
    layout = _layout(currents, threshold, steps)
    output = torch.empty_like(currents)
    block = 256
    _hard_or_bptt[(triton.cdiv(layout[0], block),)](
        currents, threshold, output, output, output, threshold, *layout, steps, block, False,
        'gn_sigmoid', 0., enable_fp_fusion=False)
    return output


def vjp(currents, threshold, gradient, method, steps, adali_window):
    layout = _layout(currents, threshold, steps)
    gradient = gradient.contiguous(memory_format=torch.channels_last if layout[3] else torch.contiguous_format)
    result = torch.empty_like(currents)
    if method == 'gn_full_j':
        block = 64
        _full_j[(triton.cdiv(layout[0], block),)](
            currents, threshold, gradient, result, *layout, steps, block, enable_fp_fusion=False)
    else:
        block = 256
        window = threshold if adali_window is None else adali_window
        peak = .25 / math.tanh(.5) if method == 'gn_dspike' else 0.
        _hard_or_bptt[(triton.cdiv(layout[0], block),)](
            currents, threshold, gradient, result, result, window, *layout, steps, block, True,
            method, peak, enable_fp_fusion=False)
    return result
