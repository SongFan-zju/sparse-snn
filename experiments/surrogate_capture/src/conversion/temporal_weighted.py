"""Online binary-weighted integration with signed M3 packets, at T=2.

Temporal weighted coding is established (e.g. TWE, ICML 2026). This candidate
adds the retained signed-burst capacity and withdrawal bound to radix-two
integration. It is not a reproduction of TWE's binary/delay protocol.
The local VJP follows a bounded continuous-charge proxy, not an exact gradient
or a claim about a uniform phase expectation under changing significance.
"""
import torch
from torch.autograd.function import once_differentiable

from src.conversion.integer_cap_phase import IntegerCapResNet18, IntegerCapSequence
from src.conversion.recursive_phase_adjoint import _validate_inputs


@torch.no_grad()
def weighted_hard_sequence(currents, unit, max_count=3):
    unit = _validate_inputs(currents, unit)
    if currents.shape[0] != 2 or max_count != 3:
        raise ValueError('This weighted-coding comparison requires T=2 and M=3')
    membrane = torch.zeros_like(currents[0])
    count = torch.zeros_like(membrane)
    outputs = []
    for current in currents:
        membrane = 2 * membrane + current
        available = 2 * count
        # Half-threshold relaxation: nearest integer, exact half ties upward.
        proposal = (membrane / unit + .5).floor().clamp(-max_count, max_count)
        event = torch.maximum(proposal, -available)
        output = event * unit
        membrane = membrane - output
        count = available + event
        outputs.append(output)
    return torch.stack(outputs)


@torch.no_grad()
def weighted_proxy_coefficients(currents, threshold):
    """R[t] = clip(S[t], max(0, 2R[t-1]-theta), 2R[t-1]+theta).

    S[t]=2S[t-1]+current[t], emitted proxy charge R[t]-2R[t-1].
    Boolean a selects a state-controlled bound; b selects the input branch.
    At ties use the clipped branch; a zero lower bound has zero derivative.
    """
    threshold = _validate_inputs(currents, threshold)
    total = torch.zeros_like(currents[0])
    charge = torch.zeros_like(total)
    a, b = [], []
    for current in currents:
        total = 2 * total + current
        previous = 2 * charge
        lower, upper = (previous - threshold).clamp_min(0), previous + threshold
        below, above = total <= lower, total >= upper
        a.append(above | (below & (previous > threshold)))
        b.append((~below) & (~above))
        charge = torch.where(below, lower, torch.where(above, upper, total))
    return torch.stack(a), torch.stack(b)


class _WeightedEvent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, currents, threshold, max_count):
        ctx.save_for_backward(*weighted_proxy_coefficients(currents, threshold))
        return weighted_hard_sequence(currents, threshold / max_count, max_count)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        a, b = ctx.saved_tensors
        result = torch.empty_like(gradient)
        adjoint = torch.zeros_like(gradient[0])
        suffix = torch.zeros_like(adjoint)
        for t in range(len(gradient) - 1, -1, -1):
            value = adjoint + gradient[t]
            direct = torch.where(b[t], value, 0.)
            adjoint = 2 * (torch.where(a[t], value, 0.) - gradient[t])
            suffix = direct + 2 * suffix
            result[t] = suffix
        return result, None, None


class TemporalWeightedSequence(IntegerCapSequence):
    def __init__(self, threshold, timesteps=2, max_count=3):
        if timesteps != 2 or max_count != 3:
            raise ValueError('This weighted-coding comparison requires T=2 and M=3')
        super().__init__(threshold, timesteps, max_count)

    def forward(self, x):
        currents = x.unflatten(0, (self.timesteps, -1))
        if torch.is_grad_enabled() and x.requires_grad:
            output = _WeightedEvent.apply(currents, self.threshold, self.max_count)
        else:
            output = weighted_hard_sequence(currents, self.unit, self.max_count)
        return output.flatten(0, 1)


class TemporalWeightedResNet18(IntegerCapResNet18):
    node_type = TemporalWeightedSequence

    def __init__(self, source, timesteps=2, max_count=3, *, training=False):
        super().__init__(source, timesteps, max_count)
        self.requires_grad_(training)

    def forward(self, images):
        net = self.source
        x = images.unsqueeze(0).expand(self.timesteps, *images.shape).flatten(0, 1)
        x = net.relu(net.bn1(net.conv1(x)))
        x = net.layer4(net.layer3(net.layer2(net.layer1(x))))
        features = net.avgpool(x).flatten(1).unflatten(0, (self.timesteps, len(images)))
        return net.fc((2 * features[0] + features[1]) / 3)
