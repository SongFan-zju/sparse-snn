"""Learn the physical event cap together with sparse quantized weights.

Forward preserves signed M3/T2 (historical ResNet18) or M1/T4 (ResNet20).
Input gradients retain the corresponding existing conditional-phase VJP.
The threshold gradient differentiates that phase mean and adds the
hard-minus-mean charge residual divided by the threshold, as in step-size
learning. This is a local surrogate, not a deterministic-loss gradient or
a claim that learnable SNN thresholds are new.
"""
import torch
from torch import nn
from torch.autograd.function import once_differentiable

from src.conversion.channel_qcfs_source import MIN_THRESHOLD
from src.conversion.integer_cap_phase import (
    IntegerCapPhaseResNet18, IntegerCapSequence, integer_cap_hard_sequence,
)
from src.conversion.phase_moments import conditional_event_moments
from src.conversion.general_phase_adjoint import hard_sequence
from src.conversion.qcfs_ecl_resnet18 import DualThresholdSequence, ECLResNet18
from src.conversion.recursive_phase_adjoint import _recurrence, _coefficient_vjp


class _LearnedCapEvent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, current0, current1, threshold):
        outputs = integer_cap_hard_sequence(torch.stack((current0, current1)), threshold / 3, 3)
        ctx.save_for_backward(current0, current1, threshold)
        return outputs.unbind(0)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad0, grad1):
        current0, current1, threshold = ctx.saved_tensors
        # Recompute only this node's cheap hard events instead of keeping an
        # additional full activation tensor at every layer through backward.
        outputs = integer_cap_hard_sequence(torch.stack((current0, current1)), threshold / 3, 3)
        with torch.enable_grad():
            first = current0.detach().requires_grad_(True)
            second = current1.detach().requires_grad_(True)
            cap = threshold.detach().requires_grad_(True)
            mean0, mean1, *_ = conditional_event_moments(first, second, cap, 1.)
            charge0, charge1 = cap * mean0, cap * mean1
            gradients = torch.autograd.grad((charge0, charge1), (first, second, cap),
                                             grad_outputs=(grad0, grad1), create_graph=False)
        residual = (grad0 * (outputs[0] - charge0.detach())
                    + grad1 * (outputs[1] - charge1.detach())) / threshold
        cap_gradient = gradients[2] + residual.sum_to_size(threshold.shape)
        return gradients[0], gradients[1], cap_gradient


class LearnedCapSequence(IntegerCapSequence):
    def __init__(self, threshold, timesteps=2, max_count=3):
        if timesteps != 2 or max_count != 3:
            raise ValueError('Learned event caps currently require M3/T2')
        super().__init__(threshold, timesteps, max_count)
        value = self.threshold
        del self.threshold
        self.register_parameter('threshold', nn.Parameter(value))

    def forward(self, x):
        if not torch.is_grad_enabled():
            return super().forward(x)
        first, second = x.unflatten(0, (2, -1)).unbind(0)
        return torch.stack(_LearnedCapEvent.apply(first, second, self.threshold)).flatten(0, 1)


class LearnedCapResNet18(IntegerCapPhaseResNet18):
    node_type = LearnedCapSequence


class _LearnedRecursivePhaseEvent(torch.autograd.Function):
    """M1 hard ECL with the existing input VJP and a learned charge scale.

    dR_t/dtheta = a_t dR_(t-1)/dtheta + c_t. When a_t is true,
    the state either holds (c=0) or moves by +/-theta (c=+/-1).
    Thus c_t = a_t sign(mu_t), with the same branch-tie convention
    as the fixed-threshold recurrence. The extra hard-minus-mean
    term is a step-size surrogate, not a hard-loss derivative.
    """
    @staticmethod
    def forward(ctx, currents, threshold):
        means, a, b = _recurrence(currents, threshold, mean=True, coefficients=True)
        outputs = hard_sequence(currents, threshold)
        derivative = torch.zeros_like(currents[0])
        scale_jacobian = torch.empty_like(currents)
        for t in range(len(currents)):
            next_derivative = torch.where(a[t], derivative + means[t].sign(), 0.)
            scale_jacobian[t] = (next_derivative - derivative
                                 + (outputs[t] - means[t]) / threshold)
            derivative = next_derivative
        ctx.threshold_shape = threshold.shape
        ctx.save_for_backward(a, b, scale_jacobian)
        return outputs

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        a, b, scale_jacobian = ctx.saved_tensors
        scale_gradient = (gradient * scale_jacobian).sum(0).sum_to_size(ctx.threshold_shape)
        return _coefficient_vjp(a, b, gradient), scale_gradient


class LearnedPhaseSequence(DualThresholdSequence):
    def __init__(self, threshold, timesteps=4):
        if timesteps != 4:
            raise ValueError('The learned M1 threshold comparison uses T4')
        super().__init__(threshold, timesteps=timesteps, signed=True)
        value = self.threshold
        del self.threshold
        self.register_parameter('threshold', nn.Parameter(value))

    def forward(self, x):
        if not torch.is_grad_enabled():
            return super().forward(x)
        currents = x.unflatten(0, (self.timesteps, -1))
        return _LearnedRecursivePhaseEvent.apply(currents, self.threshold).flatten(0, 1)


class LearnedPhaseResNet20(ECLResNet18):
    def __init__(self, source, timesteps=4):
        super().__init__(source, timesteps=timesteps, signed=True)
        for name, node in list(self.source.named_modules()):
            if isinstance(node, DualThresholdSequence):
                parent, _, child = name.rpartition('.')
                setattr(self.source.get_submodule(parent), child,
                        LearnedPhaseSequence(node.threshold, timesteps))
        self.requires_grad_(True)


def event_threshold_parameters(model):
    return [node.threshold for node in model.modules()
            if isinstance(node, (LearnedCapSequence, LearnedPhaseSequence))]


@torch.no_grad()
def project_event_thresholds(model):
    for threshold in event_threshold_parameters(model):
        threshold.clamp_min_(MIN_THRESHOLD)
