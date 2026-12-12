"""General-horizon signed ECL with a shared triangular-phase local VJP.

Backward integrates initial membrane a in [-theta/2, 3*theta/2], with density
rho(a/theta)/theta and rho(z)=max(1-abs(z-1/2),0). A min/max recurrence tracks
the initial-membrane boundaries of cumulative count C_t >= k. Integrating
their CDFs gives the full emitted-charge mean without sorting phase cells.
This count-threshold recurrence applies to arbitrary initial-phase CDFs;
it is distinct from the special uniform-[0,1] scalar charge recurrence.

Hard forward preserves ECL's ordered floating-point operations and theta/2
initialization. At coincident boundaries, a deterministic one-sided Jacobian
is selected by the limit of adding the same positive perturbation to all
currents: max ties choose earlier origins, min ties later origins. This can differ from the retained
closed-form T2 implementation's tie convention. Neither surrogate is an exact hard
loss gradient or an unbiased whole-network stochastic-loss gradient.
"""
from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from src.conversion.general_phase_adjoint import (
    _positive_integer, _threshold_chunk, hard_sequence,
)
from src.conversion.qcfs_ecl_resnet18 import DualThresholdSequence, ECLResNet18
from src.conversion.triangular_density_phase import triangular_density_cdf


# An implementation memory bound, not a neuron/model hyperparameter.
_CHUNK_NEURONS = 4194304


def _partition_chunk(currents, theta, gradient, *, remove_negative_cross_time=False,
                     max_future_steps=None):
    """Count-threshold recurrence, retaining only one horizon slice of state.

    b[t,k] = min(b[t-1,k+1], max(b[t-1,k], k*theta-S[t]-epsilon),
                 max(b[t-1,k-1], k*theta-S[t])).
    b[t,0]=-inf and b[0,k>=1]=+inf. A finite selected boundary has
    derivative -1 for input times <= its origin, and zero thereafter.
    """
    boundaries = currents.new_empty((0, len(theta)))
    origins = torch.empty((0, len(theta)), dtype=torch.int32, device=currents.device)
    infinity = torch.full_like(theta[None], float('inf'))
    constant_origin = torch.full((1, len(theta)), -1, dtype=torch.int32,
                                 device=currents.device)
    total = torch.zeros_like(theta)
    previous_charge = torch.zeros_like(theta)
    result = torch.empty_like(currents) if gradient is None else torch.zeros_like(currents)
    redistribute = remove_negative_cross_time or max_future_steps is not None
    if redistribute:
        previous_sensitivity = torch.zeros_like(currents)
    for t, current in enumerate(currents):
        total = total + current
        padded = torch.cat((-infinity, boundaries, infinity, infinity), dim=0)
        lower, same, higher = padded[:t+1], padded[1:t+2], padded[2:t+3]
        levels = torch.arange(1, t + 2, dtype=currents.dtype,
                              device=currents.device)[:, None]
        positive = levels * theta - total
        negative = positive - 1e-3
        hold_or_retract = torch.maximum(same, negative)
        emit = torch.maximum(lower, positive)
        candidate = torch.minimum(hold_or_retract, emit)
        boundaries = torch.minimum(higher, candidate)
        if gradient is None:
            charge = theta * (1 - triangular_density_cdf(boundaries / theta)).sum(dim=0)
            result[t] = charge - previous_charge
            previous_charge = charge
        else:
            padded_origins = torch.cat((constant_origin, origins,
                                        constant_origin, constant_origin), dim=0)
            lo_origin = padded_origins[:t+1]
            same_origin = padded_origins[1:t+2]
            hi_origin = padded_origins[2:t+3]
            # Old origins precede t, so max ties select the old candidate.
            hold_origin = torch.where(same >= negative, same_origin, t)
            emit_origin = torch.where(lower >= positive, lo_origin, t)
            choose_hold = ((hold_or_retract < emit)
                           | ((hold_or_retract == emit) & (hold_origin >= emit_origin)))
            candidate_origin = torch.where(choose_hold, hold_origin, emit_origin)
            choose_higher = ((higher < candidate)
                             | ((higher == candidate) & (hi_origin >= candidate_origin)))
            origins = torch.where(choose_higher, hi_origin, candidate_origin)
            density = (1 - (boundaries / theta - .5).abs()).clamp_min(0)
            if redistribute:
                for input_time in range(t + 1):
                    sensitivity = torch.where(origins >= input_time, density, 0.).sum(dim=0)
                    entry = sensitivity - previous_sensitivity[input_time]
                    # Move excluded entries to the diagonal of their input column.
                    if max_future_steps is not None and t - input_time > max_future_steps:
                        adjoint = gradient[input_time]
                    elif remove_negative_cross_time:
                        adjoint = torch.where(entry < 0, gradient[input_time], gradient[t])
                    else:
                        adjoint = gradient[t]
                    result[input_time].add_(entry * adjoint)
                    previous_sensitivity[input_time].copy_(sensitivity)
            else:
                # Sum_t g[t]*mu[t] = theta*sum_t (g[t]-g[t+1])*E[C_t].
                adjoint = gradient[t] - gradient[t+1] if t+1 < len(currents) else gradient[t]
                weighted = density * adjoint
                for input_time in range(t + 1):
                    result[input_time].add_(torch.where(
                        origins >= input_time, weighted, 0.).sum(dim=0))
    return result


def _partition(currents, threshold, gradient, *, remove_negative_cross_time=False,
               max_future_steps=None):
    if currents.ndim < 2 or currents.shape[0] < 1 or not currents.is_floating_point():
        raise ValueError('Expected floating currents shaped [T, *neuron_shape]')
    shape = tuple(currents.shape[1:])
    if threshold.ndim > len(shape) or torch.broadcast_shapes(shape, threshold.shape) != shape:
        raise ValueError('Threshold must broadcast to the neuron shape')
    if gradient is not None and (gradient.shape != currents.shape
            or gradient.device != currents.device or gradient.dtype != currents.dtype):
        raise ValueError('Output gradient must match currents')
    threshold = threshold.to(device=currents.device, dtype=currents.dtype)
    flat = currents.reshape(currents.shape[0], -1)
    weights = None if gradient is None else gradient.reshape_as(flat)
    result = torch.empty_like(flat)
    for start in range(0, flat.shape[1], _CHUNK_NEURONS):
        stop = min(start + _CHUNK_NEURONS, flat.shape[1])
        theta = _threshold_chunk(threshold, shape, start, stop)
        result[:, start:stop] = _partition_chunk(
            flat[:, start:stop], theta,
            None if weights is None else weights[:, start:stop],
            remove_negative_cross_time=remove_negative_cross_time,
            max_future_steps=max_future_steps)
    return result.reshape_as(currents)


@torch.no_grad()
def triangle_density_partition_mean(currents, threshold):
    """Conditional emitted-charge means; threshold broadcasts over neurons."""
    return _partition(currents, threshold, None)


@torch.no_grad()
def triangle_density_partition_vjp(currents, threshold, output_gradient, *,
                                   remove_negative_cross_time=False, max_future_steps=None):
    """Local VJP with optional column-sum-preserving ablations.

    Move negative cross-time entries or entries outside the specified window
    onto their column's diagonal. Fused ablations are available at T4.
    """
    # Retain the original validation before selecting either implementation.
    if currents.ndim < 2 or currents.shape[0] < 1 or not currents.is_floating_point():
        raise ValueError('Expected floating currents shaped [T, *neuron_shape]')
    shape = tuple(currents.shape[1:])
    if threshold.ndim > len(shape) or torch.broadcast_shapes(shape, threshold.shape) != shape:
        raise ValueError('Threshold must broadcast to the neuron shape')
    if (output_gradient.shape != currents.shape or output_gradient.device != currents.device
            or output_gradient.dtype != currents.dtype):
        raise ValueError('Output gradient must match currents')
    if max_future_steps is not None:
        if type(max_future_steps) is not int or max_future_steps < 0:
            raise ValueError('max_future_steps must be a nonnegative integer')
        if max_future_steps >= len(currents) - 1:
            max_future_steps = None
    from .triangular_density_triton import is_supported, triton_density_vjp
    ablated = remove_negative_cross_time or max_future_steps is not None
    if (not ablated or len(currents) == 4) and is_supported(currents, threshold):
        return triton_density_vjp(
            currents, threshold, output_gradient,
            remove_negative_cross_time=remove_negative_cross_time, max_future_steps=max_future_steps)
    return _partition(currents, threshold, output_gradient,
                      remove_negative_cross_time=remove_negative_cross_time,
                      max_future_steps=max_future_steps)


class _TriangularDensityHorizonEvent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, currents, threshold, remove_negative_cross_time, max_future_steps, fused_events):
        ctx.save_for_backward(currents, threshold)
        ctx.remove_negative_cross_time = remove_negative_cross_time
        ctx.max_future_steps = max_future_steps
        if (fused_events and len(currents) in (2, 4) and currents.is_cuda
                and currents.dtype == threshold.dtype == torch.float32
                and currents.is_contiguous() and currents.numel() and threshold.numel() == 1):
            try:
                from .ecl_triangular_triton import hard_sequence_cuda
            except ImportError:
                pass
            else:
                return hard_sequence_cuda(currents, threshold)
        return hard_sequence(currents, threshold)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        currents, threshold = ctx.saved_tensors
        result = triangle_density_partition_vjp(
            currents, threshold, gradient,
            remove_negative_cross_time=ctx.remove_negative_cross_time,
            max_future_steps=ctx.max_future_steps)
        return result, None, None, None, None


class _CompactBF16DensityEvent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, currents, threshold, output_bf16):
        from .ecl_triangular_triton import hard_sequence_cuda

        ctx.save_for_backward(currents, threshold)
        # Compute the recurrence in FP32 and round the charge only when the next convolution needs BF16.
        dtype = torch.bfloat16 if output_bf16 else torch.float32
        return hard_sequence_cuda(currents, threshold, output_dtype=dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        from .triangular_density_triton import triton_density_vjp

        currents, threshold = ctx.saved_tensors
        # The FP32 VJP is rounded once when stored in the original current dtype.
        return triton_density_vjp(currents, threshold, gradient), None, None


class _RepeatedT2DensityEvent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, current, threshold, output_bf16):
        from .ecl_triangular_triton import hard_repeated_t2_cuda

        ctx.save_for_backward(current, threshold)
        dtype = torch.bfloat16 if output_bf16 else torch.float32
        return hard_repeated_t2_cuda(current, threshold, dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        from .triangular_density_triton import triton_density_repeated_t2_vjp

        current, threshold = ctx.saved_tensors
        return triton_density_repeated_t2_vjp(current, threshold, gradient), None, None


class _ResidualDensityEvent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, skip, threshold):
        from .ecl_triangular_triton import hard_residual_cuda

        ctx.save_for_backward(residual, skip, threshold)
        return hard_residual_cuda(residual, skip, threshold)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        from .triangular_density_triton import triton_density_residual_vjp

        residual, skip, threshold = ctx.saved_tensors
        residual_grad, skip_grad = triton_density_residual_vjp(residual, skip, threshold, gradient)
        return residual_grad, skip_grad, None


class TriangularDensityHorizonSequence(DualThresholdSequence):
    def __init__(self, threshold, timesteps=4, *, remove_negative_cross_time=False,
                 max_future_steps=None, fused_events=False, compact_bf16_currents=False):
        _positive_integer(timesteps, 'timesteps')
        super().__init__(threshold, timesteps=timesteps, signed=True)
        self.remove_negative_cross_time = remove_negative_cross_time
        self.max_future_steps = max_future_steps
        self.fused_events = fused_events
        self.compact_bf16_currents = compact_bf16_currents
        self.channels_last_currents = False
        self.conv_consumes_charge = False
        self.fuse_residual_add = False

    def forward(self, x, *, output_bf16=False):
        if not torch.is_grad_enabled():
            return super().forward(x)
        if self.conv_consumes_charge and torch.is_autocast_enabled():
            output_bf16 = output_bf16 or torch.get_autocast_dtype('cuda') == torch.bfloat16
        if self.channels_last_currents and x.ndim == 4 and self.threshold.numel() == 1:
            # The scalar time recurrence has no dependence on the spatial layout.
            packed = x.permute(0, 2, 3, 1).contiguous()
            return self._surrogate(packed, output_bf16).permute(0, 3, 1, 2)
        return self._surrogate(x, output_bf16)

    def _compact_supported(self, x):
        if not (self.compact_bf16_currents and x.dtype == torch.bfloat16 and self.fused_events
                and x.is_cuda and x.is_contiguous() and x.numel() and self.timesteps in (2, 4)
                and self.threshold.dtype == torch.float32 and self.threshold.numel() == 1
                and not self.threshold.requires_grad and not self.remove_negative_cross_time
                and self.max_future_steps is None):
            return False
        try:
            import triton
        except ImportError:
            return False
        return True

    def forward_repeated(self, current, *, output_bf16=False):
        if self.timesteps == 2 and torch.is_grad_enabled() and self._compact_supported(current):
            output = _RepeatedT2DensityEvent.apply(current, self.threshold, output_bf16)
            return output.flatten(0, 1)
        packed = current.unsqueeze(0).expand(self.timesteps, *current.shape).flatten(0, 1)
        return self(packed, output_bf16=output_bf16)

    def forward_residual(self, residual, skip):
        if (torch.is_grad_enabled() and residual.ndim == 4 and residual.shape == skip.shape
                and residual.is_contiguous(memory_format=torch.channels_last)
                and skip.is_contiguous(memory_format=torch.channels_last)
                and skip.dtype == torch.float32):
            packed = residual.permute(0, 2, 3, 1)
            if self._compact_supported(packed):
                other = skip.permute(0, 2, 3, 1)
                output = _ResidualDensityEvent.apply(
                    packed.unflatten(0, (self.timesteps, -1)),
                    other.unflatten(0, (self.timesteps, -1)), self.threshold)
                return output.flatten(0, 1).permute(0, 3, 1, 2)
        return self(residual + skip)

    def _surrogate(self, x, output_bf16):
        if self._compact_supported(x):
            currents = x.unflatten(0, (self.timesteps, -1))
            output = _CompactBF16DensityEvent.apply(currents, self.threshold, output_bf16)
            return output.flatten(0, 1)
        if self.compact_bf16_currents and x.dtype == torch.bfloat16:
            x = x.float()
        currents = x.unflatten(0, (self.timesteps, -1))
        return _TriangularDensityHorizonEvent.apply(
            currents, self.threshold, self.remove_negative_cross_time,
            self.max_future_steps, self.fused_events).flatten(0, 1)


class TriangularDensityHorizonResNet18(ECLResNet18):
    """ECL-compatible state and forward, including standard CIFAR ResNet20."""
    def __init__(self, source, timesteps=4):
        _positive_integer(timesteps, 'timesteps')
        super().__init__(source, timesteps=timesteps, signed=True)
        for name, node in list(self.source.named_modules()):
            if isinstance(node, DualThresholdSequence):
                parent, _, child = name.rpartition('.')
                setattr(self.source.get_submodule(parent), child,
                        TriangularDensityHorizonSequence(node.threshold, timesteps))
        self.requires_grad_(True)
