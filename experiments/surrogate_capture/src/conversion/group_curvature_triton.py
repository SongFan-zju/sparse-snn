"""Fused diagonal moment correction for the four-step Group Neuron."""
import torch
import triton
import triton.language as tl

from src.conversion.group_neuron_triton import _boundary, _delta, _density, _layout


@triton.jit
def _rank_boundary(rank, nominal, below, below_origin, above, above_origin):
    value = tl.where(rank < nominal, -float('inf'), float('inf'))
    value = tl.where(rank == nominal, below, value)
    value = tl.where(rank == nominal + 1, above, value)
    origin = tl.where(rank == nominal, below_origin, -1)
    origin = tl.where(rank == nominal + 1, above_origin, origin)
    return value, origin


@triton.jit
def _advance_boundary(rank, nominal, below, below_origin, above, above_origin,
                      delta, total, time: tl.constexpr):
    upper, upper_origin = _rank_boundary(rank, nominal, below, below_origin, above, above_origin)
    lower, lower_origin = _rank_boundary(rank - 4, nominal, below, below_origin, above, above_origin)
    cut, origin = _boundary(upper, upper_origin, lower, lower_origin,
                            rank.to(tl.float32) * delta - total, time)
    left = (rank <= 0) | (cut <= -.5 * delta)
    right = (rank > 4 * (time + 1)) | (cut >= 1.5 * delta)
    return tl.where(left, -float('inf'), tl.where(right, float('inf'), cut)), tl.where(left | right, -1, origin)


@triton.jit
def _earlier(other, other_origin, boundary, origin, include_equal: tl.constexpr):
    return (other < boundary) | ((other == boundary) & (
        (other_origin > origin) | (include_equal & (other_origin == origin))))


@triton.jit
def _count_before(nominal, below, below_origin, above, above_origin, boundary, origin,
                  include_equal: tl.constexpr):
    left = _earlier(below, below_origin, boundary, origin, include_equal)
    right = _earlier(above, above_origin, boundary, origin, include_equal)
    return nominal - 1 + left.to(tl.int32) + right.to(tl.int32)


@triton.jit
def _jump_weights(boundary, origin, rank, other_nominal, other_below, other_below_origin,
                  other_above, other_above_origin, gradient, center, scale, delta,
                  rise: tl.constexpr):
    other_count = _count_before(other_nominal, other_below, other_below_origin,
                                other_above, other_above_origin, boundary, origin, rise)
    if rise:
        before = rank - 1 - other_count
        weight = gradient + scale * (2 * (before - center) + 1)
    else:
        before = other_count - (rank - 1)
        weight = -gradient + scale * (1 - 2 * (before - center))
    return _density(boundary, delta) * weight


@triton.jit
def _corrected(x, theta, grad, hard, probe, dx, neurons, strength,
               channels: tl.constexpr, spatial: tl.constexpr, nhwc: tl.constexpr,
               scalar: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < neurons
    delta = _delta(theta, index, valid, channels, spatial, nhwc, scalar)
    total = tl.full((block,), 0., tl.float32)
    nominal = tl.full((block,), 0, tl.int32)
    below = tl.full((block,), -float('inf'), tl.float32)
    above = tl.full((block,), float('inf'), tl.float32)
    below_origin = tl.full((block,), -1, tl.int32)
    above_origin = below_origin
    result0, result1, result2, result3 = total, total, total, total
    for time in tl.static_range(4):
        offset = index + time * neurons
        total += tl.load(x + offset, valid, other=0).to(tl.float32)
        phase = .5 * delta
        k = tl.floor(tl.div_rn(phase + total, delta))
        k = tl.minimum(tl.maximum(k, nominal), nominal + 4).to(tl.int32)
        # Resolve the floor against the same boundary arithmetic as Full J.
        at_k = k.to(tl.float32) * delta - total
        at_next = (k + 1).to(tl.float32) * delta - total
        k = k - (at_k > phase).to(tl.int32) + (at_next <= phase).to(tl.int32)
        next_nominal = tl.minimum(tl.maximum(k, nominal), nominal + 4)
        # Adjacent cumulative count boundaries are at least one delta apart.
        # Only the two bracketing the nominal phase can contribute inside
        # the triangular support; the others have zero density.
        lo, lo_origin = _advance_boundary(next_nominal, nominal, below, below_origin,
                                           above, above_origin, delta, total, time)
        hi, hi_origin = _advance_boundary(next_nominal + 1, nominal, below, below_origin,
                                           above, above_origin, delta, total, time)
        task = tl.load(grad + offset, valid, other=0).to(tl.float32)
        center = tl.div_rn(tl.load(hard + offset, valid, other=0).to(tl.float32), delta)
        v = tl.load(probe + offset, valid, other=0).to(tl.float32)
        scale = .5 * strength * v * v * delta
        r0 = _jump_weights(lo, lo_origin, next_nominal, nominal, below, below_origin,
                           above, above_origin, task, center, scale, delta, True)
        r1 = _jump_weights(hi, hi_origin, next_nominal + 1, nominal, below, below_origin,
                           above, above_origin, task, center, scale, delta, True)
        f0 = _jump_weights(below, below_origin, nominal, next_nominal, lo, lo_origin,
                           hi, hi_origin, task, center, scale, delta, False)
        f1 = _jump_weights(above, above_origin, nominal + 1, next_nominal, lo, lo_origin,
                           hi, hi_origin, task, center, scale, delta, False)
        result0 += (tl.where(lo_origin >= 0, r0, 0.) + tl.where(hi_origin >= 0, r1, 0.)
                    + tl.where(below_origin >= 0, f0, 0.) + tl.where(above_origin >= 0, f1, 0.))
        if time >= 1:
            result1 += (tl.where(lo_origin >= 1, r0, 0.) + tl.where(hi_origin >= 1, r1, 0.)
                        + tl.where(below_origin >= 1, f0, 0.) + tl.where(above_origin >= 1, f1, 0.))
        if time >= 2:
            result2 += (tl.where(lo_origin >= 2, r0, 0.) + tl.where(hi_origin >= 2, r1, 0.)
                        + tl.where(below_origin >= 2, f0, 0.) + tl.where(above_origin >= 2, f1, 0.))
        if time >= 3:
            result3 += (tl.where(lo_origin >= 3, r0, 0.) + tl.where(hi_origin >= 3, r1, 0.)
                        + tl.where(below_origin >= 3, f0, 0.) + tl.where(above_origin >= 3, f1, 0.))
        nominal = next_nominal
        below, below_origin, above, above_origin = lo, lo_origin, hi, hi_origin
    tl.store(dx + index, result0, valid)
    tl.store(dx + index + neurons, result1, valid)
    tl.store(dx + index + 2 * neurons, result2, valid)
    tl.store(dx + index + 3 * neurons, result3, valid)


def corrected_vjp(currents, threshold, upstream, hard, probe, strength):
    layout = _layout(currents, threshold, 4)
    memory = torch.channels_last if layout[3] else torch.contiguous_format
    gradient = upstream.contiguous(memory_format=memory)
    probe = probe.contiguous(memory_format=memory)
    result = torch.empty_like(currents)
    block = 128
    _corrected[(triton.cdiv(layout[0], block),)](
        currents, threshold, gradient, hard, probe, result, layout[0], strength,
        *layout[1:], block, num_warps=4, enable_fp_fusion=False)
    return result
