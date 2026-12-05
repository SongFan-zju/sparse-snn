"""T2 hard ECL with a training-only local Gauss--Newton jump correction.

One hard forward is followed by a pure-phase probe VJP and a corrected CE
backward on the same graph. This is a biased, local curvature approximation,
not an exact hard-network Hessian or a globally unbiased loss gradient.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from src.conversion.joint_phase_adjoint import hard_pair
from src.conversion.phase_moments import conditional_event_moments
from src.conversion.qcfs_ecl_resnet18 import DualThresholdSequence, ECLResNet18


PROBE_SEED = 2026100321


def phase_curvature_vjp(currents, threshold, gradient, *, probe_v=None,
                        hard_charge=None, batch_size=1):
    """Local derivative of E[g.dq + .5*(v.dq)^2/B], with g/v/h detached.

    ``gradient`` is the arriving cotangent of a *mean* CE. The probe is the
    unscaled logits-Hessian square-root VJP, so only its quadratic term is
    divided by the actual image batch size. All temporal cross terms remain.
    No network second derivatives or higher-order autograd graph are built.
    """
    if currents.shape[0] != 2 or gradient.shape != currents.shape:
        raise ValueError("Expected matching T2 currents and output gradient")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive image count")
    if probe_v is not None and probe_v.shape != currents.shape:
        raise ValueError("probe_v must match the T2 emitted-charge shape")
    theta = threshold.detach()
    g = gradient.detach()
    with torch.enable_grad():
        first, second = (x.detach().requires_grad_(True) for x in currents.unbind(0))
        m0, m1, m00, m11, m01 = conditional_event_moments(first, second, theta, 1.)
        mu0, mu1 = theta * m0, theta * m1
        score = (g[0] * mu0 + g[1] * mu1).sum()
        if probe_v is not None:
            v0, v1 = probe_v.detach().unbind(0)
            if hard_charge is None:
                hard_charge = torch.stack(hard_pair(currents[0].detach(),
                                                    currents[1].detach(), theta))
            if hard_charge.shape != currents.shape:
                raise ValueError("hard_charge must match currents")
            h0, h1 = hard_charge.detach().unbind(0)
            center = (v0 * h0 + v1 * h1).detach()
            # E[(v.dq)^2]; the center^2 constant can be omitted from its I derivative.
            second_moment = theta.square() * (v0.square() * m00 + v1.square() * m11
                                              + 2 * v0 * v1 * m01)
            second_moment = second_moment - 2 * center * (v0 * mu0 + v1 * mu1)
            score = score + second_moment.sum() / (2 * batch_size)
        gradients = torch.autograd.grad(score, (first, second), create_graph=False)
    return torch.stack(gradients).detach()


@dataclass
class _Call:
    output: torch.Tensor | None = None
    probe_v: torch.Tensor | None = None


class CurvaturePhaseController:
    """Ephemeral graph registry plus a checkpointable, independent CPU RNG.

    This is deliberately not an nn.Module: graph references and RNG state do
    not enter model.state_dict(). Use the explicit RNG get/set methods when
    saving/resuming training. A controller is for one device and one batch.
    """
    def __init__(self, probe_seed=PROBE_SEED):
        self.generator = torch.Generator(device="cpu").manual_seed(probe_seed)
        self.calls = []
        self.batch_size = None
        self.mode = "idle"

    def begin(self, batch_size):
        if self.calls or self.mode != "idle":
            raise RuntimeError("Previous curvature graph is pending; finish backward or clear it")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("A positive image batch size is required")
        self.batch_size = batch_size
        self.mode = "forward"

    def clear(self):
        # Break output -> grad_fn -> ctx -> call -> output cycles explicitly.
        for call in self.calls:
            call.output = None
            call.probe_v = None
        self.calls.clear()
        self.batch_size = None
        self.mode = "idle"

    def get_probe_rng_state(self):
        return self.generator.get_state().clone()

    def set_probe_rng_state(self, state):
        if self.calls:
            raise RuntimeError("Cannot replace probe RNG while a forward graph is pending")
        self.generator.set_state(state.detach().cpu())

    def probe_root(self, logits):
        """Sample r with E[rr.T]=diag(p)-pp.T, without touching global RNG."""
        p = logits.detach().softmax(-1)
        xi = torch.randint(0, 2, logits.shape, generator=self.generator,
                           device="cpu", dtype=torch.int8)
        xi = xi.to(device=logits.device, dtype=logits.dtype).mul_(2).sub_(1)
        root = p.sqrt() * xi
        return (root - p * root.sum(-1, keepdim=True)).detach()

    def backward(self, logits, mean_ce_loss):
        """Consume this graph using one probe VJP then mean-CE backward.

        Caller supplies unscaled mean CE (including mixed-target CE), zeros
        parameter grads beforehand, and calls optimizer.step() afterwards.
        AMP, gradient accumulation, DP/DDP, and higher-order gradients are not
        supported in this initial implementation. CE reduction cannot be
        inferred from a scalar tensor and is an explicit API contract.
        """
        try:
            if self.mode != "forward" or not self.calls:
                raise RuntimeError("A registered grad-enabled curvature forward is required")
            if logits.ndim != 2 or logits.shape[0] != self.batch_size:
                raise ValueError("Expected [actual_image_batch, classes] logits")
            if logits.dtype not in (torch.float32, torch.float64):
                raise ValueError("Curvature training requires float32/float64; AMP is unsupported")
            if mean_ce_loss.ndim != 0 or not mean_ce_loss.requires_grad:
                raise ValueError("Provide the unscaled scalar mean CE from this forward")
            self.mode = "probe"
            outputs = tuple(call.output for call in self.calls)
            probes = torch.autograd.grad(logits, outputs,
                                         grad_outputs=self.probe_root(logits),
                                         retain_graph=True, create_graph=False,
                                         allow_unused=False)
            for call, value in zip(self.calls, probes):
                call.probe_v = value.detach()
            self.mode = "main"
            mean_ce_loss.backward()
        finally:
            self.clear()


class _CurvaturePhaseEvent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, currents, threshold, controller, call):
        hard = torch.stack(hard_pair(currents[0], currents[1], threshold))
        ctx.save_for_backward(currents, threshold, hard)
        ctx.controller, ctx.call = controller, call
        return hard

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        currents, threshold, hard = ctx.saved_tensors
        controller = ctx.controller
        if controller.mode not in ("probe", "main"):
            raise RuntimeError("Use curvature_backward(), not loss.backward(), for this model")
        probe = None if controller.mode == "probe" else ctx.call.probe_v
        if controller.mode == "main" and probe is None:
            raise RuntimeError("Main backward requires the completed pure-phase probe pass")
        result = phase_curvature_vjp(currents, threshold, gradient,
                                     probe_v=probe, hard_charge=hard,
                                     batch_size=controller.batch_size)
        return result, None, None, None


class CurvaturePhaseSequence(DualThresholdSequence):
    def __init__(self, threshold, controller):
        super().__init__(threshold, timesteps=2, signed=True)
        self.controller = controller

    def forward(self, x):
        if not torch.is_grad_enabled():
            return super().forward(x)
        if self.controller.mode != "forward":
            raise RuntimeError("Call controller.begin(actual_image_batch) before forward")
        currents = x.unflatten(0, (2, -1))
        if currents.shape[1] != self.controller.batch_size:
            raise ValueError("Temporal batch does not match the registered image count")
        call = _Call()
        output = _CurvaturePhaseEvent.apply(currents, self.threshold, self.controller, call)
        call.output = output
        self.controller.calls.append(call)
        return output.flatten(0, 1)


class CurvaturePhaseResNet18(ECLResNet18):
    """Existing ResNet18/author ResNet20 temporal interface, fixed at T2."""
    def __init__(self, source, probe_seed=PROBE_SEED):
        super().__init__(source, timesteps=2, signed=True)
        self.curvature_controller = CurvaturePhaseController(probe_seed)
        for name, node in list(self.source.named_modules()):
            if isinstance(node, DualThresholdSequence):
                parent, _, child = name.rpartition(".")
                setattr(self.source.get_submodule(parent), child,
                        CurvaturePhaseSequence(node.threshold, self.curvature_controller))
        self.requires_grad_(True)

    def forward(self, images):
        if torch.is_grad_enabled():
            self.curvature_controller.begin(len(images))
        try:
            return super().forward(images)
        except BaseException:
            self.curvature_controller.clear()
            raise

    def curvature_backward(self, logits, mean_ce_loss):
        self.curvature_controller.backward(logits, mean_ce_loss)

    def get_probe_rng_state(self):
        return self.curvature_controller.get_probe_rng_state()

    def set_probe_rng_state(self, state):
        self.curvature_controller.set_probe_rng_state(state)


def curvature_backward(model, logits, mean_ce_loss):
    """Training-loop entry point; initial implementation is single-device only."""
    if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        raise ValueError("Curvature phase currently supports neither DP nor DDP")
    model.curvature_backward(logits, mean_ce_loss)
