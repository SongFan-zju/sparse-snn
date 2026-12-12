"""Dspike and AdaLi gradients on the signed ECL hard events."""
from __future__ import annotations

import math
import os

import torch
from torch.autograd.function import once_differentiable

from .qcfs_ecl_resnet18 import DualThresholdSequence, channel_threshold_layout


PAPER_SURROGATES = ('dspike', 'adali')


def dspike_slope(margin, temperature=1.0):
    """Derivative of Dspike Eq. (12) in threshold-relative coordinates."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Dspike temperature must be finite and positive')
    # x = (margin + 1)/2 maps the threshold to x=.5 and preserves
    # the paper's range of zero to twice the firing threshold.
    half_temperature = temperature / 2
    norm = math.tanh(half_temperature)
    peak = (temperature / norm) / 4 if norm else .5
    inside = margin.abs() <= 1
    shape = 1 - (half_temperature * margin).tanh().square()
    return (peak * shape).masked_fill(~inside, 0)


def adali_slope(margin, left, right, alpha=.5, beta=.5):
    """AdaLi Eq. (16), with the authors' inclusive support mask."""
    slope = torch.full_like(margin, beta / right)
    slope.masked_fill_(margin < 0, alpha / left)
    return slope.masked_fill_((margin < -left) | (margin > right), 0)


def adali_widths(epoch, epochs, schedule='log', initial=(1.5, 1.5), final=(.3, .3)):
    """AdaLi Eqs. (17–19) on the distance from the threshold."""
    if not 1 <= epoch <= epochs:
        raise ValueError('AdaLi epoch must be within the one-based training schedule')
    if schedule not in ('log', 'linear', 'fixed'):
        raise ValueError(f'Unsupported AdaLi schedule: {schedule}')
    if epoch == 1 or schedule == 'fixed':
        return initial
    if epoch == epochs:
        return final
    if schedule == 'log':
        progress = math.log(epoch) / math.log(epochs)
        return tuple(start * (end / start) ** progress for start, end in zip(initial, final))
    progress = (epoch - 1) / (epochs - 1)
    return tuple(start + (end - start) * progress for start, end in zip(initial, final))


class _SignedPaperEvent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, membrane, threshold, eligible, slope, parameters, observe=None):
        event = (membrane > threshold).to(membrane.dtype)
        event -= ((membrane <= -1e-3) & eligible).to(membrane.dtype)
        if ctx.needs_input_grad[0]:
            positive = (membrane - threshold) / threshold
            negative = (-1e-3 - membrane) / threshold
            # Retraction has two sign changes: the event sign and the
            # negative margin's derivative. Eligibility stays discrete.
            positive_slope = slope(positive, *parameters)
            negative_slope = slope(negative, *parameters)
            derivative = (positive_slope + eligible * negative_slope) / threshold
            ctx.save_for_backward(derivative)
            if observe is not None:
                observe(membrane, eligible, event, positive_slope, negative_slope, derivative)
        return event

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_event):
        if not ctx.needs_input_grad[0]:
            return (None,) * len(ctx.needs_input_grad)
        (derivative,) = ctx.saved_tensors
        return (grad_event * derivative,) + (None,) * (len(ctx.needs_input_grad) - 1)


class _SignedPaperSequence(DualThresholdSequence):
    trace_observer = None
    fused_events = os.environ.get('SPARSE_SNN_PAPER_SG_TRITON') == '1'
    fused_channel_events = os.environ.get('SPARSE_SNN_PER_CHANNEL_SG_TRITON') == '1'

    def forward(self, x):
        if (self.fused_events and self.trace_observer is None and torch.is_grad_enabled()
                and x.is_cuda and x.device == self.threshold.device and x.is_contiguous() and x.numel()
                and x.dtype in (torch.float32, torch.bfloat16)
                and self.threshold.dtype == torch.float32
                and (self.threshold.numel() == 1 or self.fused_channel_events
                     and channel_threshold_layout(x, self.threshold))
                and self.timesteps in (2, 4) and x.shape[0] % self.timesteps == 0):
            try:
                from .paper_surrogates_triton import signed_events_cuda
            except ImportError:
                pass
            else:
                return signed_events_cuda(
                    x, self.threshold, self.timesteps, self.method_name, self.parameters_for_slope)
        return super().forward(x)

    def advance(self, current, state=None):
        if not torch.is_grad_enabled():
            return super().advance(current, state)
        if state is None:
            membrane = .5 * self.threshold
            count = torch.zeros_like(current)
        else:
            membrane, count = state
        observer = self.trace_observer
        if observer is not None:
            observer.before_step(membrane, count)
        membrane = membrane + current
        event = _SignedPaperEvent.apply(
            membrane, self.threshold, count >= 1, self.slope, self.parameters_for_slope, observer)
        event = event.to(current.dtype)
        emitted = event * self.threshold
        state = membrane - emitted, count + event
        if observer is not None:
            observer.after_step(*state)
        return emitted, state


class DSpikeSequence(_SignedPaperSequence):
    """Fixed-temperature Dspike shape with ECL's positive and negative events."""

    method_name = 'dspike'
    slope = staticmethod(dspike_slope)

    def __init__(self, threshold, timesteps, *, temperature=1.0):
        super().__init__(threshold, timesteps=timesteps, signed=True)
        self.parameters_for_slope = (temperature,)


class AdaLiSequence(_SignedPaperSequence):
    """AdaLi gradient with the authored logarithmic shrinkage by default."""

    method_name = 'adali'
    slope = staticmethod(adali_slope)

    def __init__(self, threshold, timesteps, *, schedule='log'):
        super().__init__(threshold, timesteps=timesteps, signed=True)
        self.schedule = schedule
        self.set_epoch(1, 1)

    def set_epoch(self, epoch, epochs):
        self.parameters_for_slope = adali_widths(epoch, epochs, self.schedule)
        self.schedule_epoch, self.schedule_epochs = epoch, epochs


def paper_surrogate(method, threshold, timesteps, *, dspike_temperature=1.):
    if method == 'dspike':
        return DSpikeSequence(threshold, timesteps, temperature=dspike_temperature)
    if method == 'adali':
        return AdaLiSequence(threshold, timesteps)
    raise ValueError(f'Unknown paper surrogate: {method}')


def set_adali_epoch(model, epoch, epochs):
    """Set adaptive windows from the absolute epoch, including after resume."""
    for node in model.modules():
        if isinstance(node, AdaLiSequence):
            node.set_epoch(epoch, epochs)


def surrogate_state(model):
    """Snapshot the exact Python-side backward settings, deduplicated by value."""
    states, layers = [], {}
    for name, node in model.named_modules():
        if isinstance(node, AdaLiSequence):
            left, right = node.parameters_for_slope
            state = dict(method='adali', left=left, right=right, alpha=.5, beta=.5,
                         schedule=node.schedule, epoch=node.schedule_epoch, epochs=node.schedule_epochs,
                         scope='epoch', timing='applied before forward/backward')
        elif isinstance(node, DSpikeSequence):
            state = dict(method='dspike', temperature=node.parameters_for_slope[0],
                         threshold_relative_halfwidth=1., temperature_policy='fixed',
                         scope='run', timing='fixed at initialization')
        else:
            continue
        if state not in states:
            states.append(state)
        layers[name] = states.index(state)
    return dict(states=states, layers=layers)


def restore_surrogate_state(model, saved):
    modules = dict(model.named_modules())
    if saved['layers'].keys() != surrogate_state(model)['layers'].keys():
        raise ValueError('Surrogate checkpoint layer mapping differs')
    for name, i in saved['layers'].items():
        node, state = modules[name], saved['states'][i]
        if isinstance(node, AdaLiSequence) and state['method'] == 'adali':
            node.schedule = state['schedule']
            node.schedule_epoch, node.schedule_epochs = state['epoch'], state['epochs']
            node.parameters_for_slope = (state['left'], state['right'])
        elif isinstance(node, DSpikeSequence) and state['method'] == 'dspike':
            node.parameters_for_slope = (state['temperature'],)
        else:
            raise ValueError(f'Surrogate checkpoint method differs at {name}')
    if saved != surrogate_state(model):
        raise ValueError('Surrogate state contains unsupported settings')


def paper_surrogate_recipe(method, *, dspike_temperature=1.):
    if method == 'dspike':
        return {'temperature': dspike_temperature, 'temperature_policy': 'fixed',
                'threshold_relative_halfwidth': 1.}
    if method == 'adali':
        return {'schedule': 'log', 'alpha': .5, 'beta': .5,
                'initial_widths': [1.5, 1.5], 'final_widths': [.3, .3]}
    raise ValueError(f'Unknown paper surrogate: {method}')
