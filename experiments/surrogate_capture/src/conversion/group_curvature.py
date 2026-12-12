"""Diagonal Gauss–Newton correction for the GN mean-trajectory backward."""
import torch
from torch.autograd.function import once_differentiable

from src.conversion.curvature_phase import CurvaturePhaseController, _Call
from src.conversion.group_neuron import (
    MEMBERS, GroupResNet18, GroupSequence, _GroupEvent, cumulative_boundaries,
)


def _count_before(other, other_origins, boundary, origin, include_equal):
    earlier = (other[:, None] < boundary[None]) | (
        (other[:, None] == boundary[None])
        & ((other_origins[:, None] > origin[None])
           | (include_equal & (other_origins[:, None] == origin[None])))
    )
    return earlier.sum(0)


def diagonal_curvature_vjp(currents, delta, upstream, hard, diagonal, strength):
    """Differentiate the mean charge and its second moment around fixed hard charge.

    Each cumulative count boundary moves with an input prefix. Positive and
    negative charge jumps come from the current and previous time's counts,
    respectively. Simultaneous jumps with the same origin telescope.
    """
    result = torch.zeros_like(currents)
    previous = currents[:0]
    previous_origins = torch.empty_like(previous, dtype=torch.int32)
    for t, (boundary, origin) in enumerate(cumulative_boundaries(currents, delta)):
        count = torch.arange(len(boundary), device=currents.device).view(
            -1, *([1] * (currents.ndim - 1)))
        center = hard[t] / delta
        scale = strength * .5 * diagonal[t] * delta
        count_before = count - _count_before(previous, previous_origins, boundary, origin, True)
        rise = upstream[t] + scale * (2 * (count_before - center) + 1)
        count_before = _count_before(boundary, origin, previous, previous_origins, False) - count[:len(previous)]
        fall = -upstream[t] + scale * (1 - 2 * (count_before - center))
        rising = (1 - (boundary / delta - .5).abs()).clamp_min(0) * rise
        falling = (1 - (previous / delta - .5).abs()).clamp_min(0) * fall
        for j in range(t + 1):
            result[j] += torch.where(origin >= j, rising, 0.).sum(0)
            result[j] += torch.where(previous_origins >= j, falling, 0.).sum(0)
        previous, previous_origins = boundary, origin
    return result


class GroupCurvatureController(CurvaturePhaseController):
    def __init__(self, strength, seed):
        super().__init__(seed)
        self.strength = strength

    def backward(self, logits, loss, kd_weight, temperature):
        """Estimate the diagonal from one probe VJP on the current hard graph."""
        try:
            if self.mode != 'forward' or not self.calls or len(logits) != self.batch_size:
                raise RuntimeError('Expected the registered hard forward for this minibatch')
            scores = logits.detach().float()
            tangent = self.probe_root(scores)
            if kd_weight:
                # The temperature squared in KD cancels the logits Hessian scaling.
                tangent = tangent + kd_weight**.5 * self.probe_root(scores / temperature)
            outputs = tuple(call.output for call in self.calls)
            self.mode = 'probe'
            probes = torch.autograd.grad(logits, outputs, tangent.to(logits.dtype), retain_graph=True)
            for call, value in zip(self.calls, probes):
                call.probe_v = value
            del probes
            self.mode = 'main'
            loss.backward()
        finally:
            self.clear()


class _GroupCurvatureEvent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, currents, threshold, timesteps, use_triton, controller, call):
        ctx.controller, ctx.call = controller, call
        return _GroupEvent.forward(ctx, currents, threshold, timesteps, 'gn_full_j', use_triton, None)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        controller, call = ctx.controller, ctx.call
        if controller.mode == 'probe':
            return _GroupEvent.backward(ctx, upstream)[0], None, None, None, None, None
        if controller.mode != 'main' or call.probe_v is None:
            raise RuntimeError('Use the curvature training entry point for the task backward')
        currents, threshold, _ = ctx.saved_tensors
        strength = controller.strength / controller.batch_size
        if ctx.kernels is not None:
            from src.conversion.group_curvature_triton import corrected_vjp
            grad = corrected_vjp(currents, threshold, upstream, call.output, call.probe_v, strength)
        else:
            dtype = torch.float64 if currents.dtype == torch.float64 else torch.float32
            inputs, task, hard, probe = (
                value.to(dtype).unflatten(0, (ctx.timesteps, -1))
                for value in (currents, upstream, call.output, call.probe_v))
            grad = diagonal_curvature_vjp(
                inputs, threshold.to(dtype) / MEMBERS, task, hard, probe.square(), strength
            ).flatten(0, 1).to(currents.dtype)
        return grad, None, None, None, None, None


class CurvatureGroupSequence(GroupSequence):
    def __init__(self, node, controller):
        super().__init__(node.threshold, node.timesteps, 'gn_full_j', use_triton=node.use_triton)
        self.controller = controller

    def forward(self, currents):
        if not torch.is_grad_enabled() or not currents.requires_grad:
            return super().forward(currents)
        if self.controller.mode != 'forward':
            raise RuntimeError('Curvature registration must begin with the minibatch forward')
        call = _Call()
        output = _GroupCurvatureEvent.apply(currents, self.threshold, self.timesteps,
                                            self.use_triton, self.controller, call)
        call.output = output
        self.controller.calls.append(call)
        return output


class CurvatureGroupResNet18(GroupResNet18):
    def __init__(self, source, *, strength, seed, use_triton, channels_last):
        super().__init__(source, 4, 'gn_full_j', use_triton=use_triton, channels_last=channels_last)
        self.curvature_controller = GroupCurvatureController(strength, seed)
        for name, node in list(self.source.named_modules()):
            if isinstance(node, GroupSequence):
                parent, _, child = name.rpartition('.')
                setattr(self.source.get_submodule(parent), child,
                        CurvatureGroupSequence(node, self.curvature_controller))

    def forward(self, images, **options):
        if torch.is_grad_enabled():
            self.curvature_controller.begin(len(images))
        try:
            return super().forward(images, **options)
        except BaseException:
            self.curvature_controller.clear()
            raise

    def curvature_backward(self, logits, loss, kd_weight, temperature):
        self.curvature_controller.backward(logits, loss, kd_weight, temperature)

    def get_probe_rng_state(self):
        return self.curvature_controller.get_probe_rng_state()

    def set_probe_rng_state(self, state):
        self.curvature_controller.set_probe_rng_state(state)
