"""Group Neuron hard events and alternative backward rules on the same currents."""
from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from src.conversion.arctan_surrogate import atan_slope
from src.conversion.paper_surrogates import adali_widths, dspike_slope
from src.conversion.qcfs_ecl_resnet18 import DualThresholdSequence, ECLResNet18
from src.conversion.qcfs_ecl_vgg16 import ECLVGG16


GROUP_METHODS = ('gn_sigmoid', 'gn_full_j', 'gn_triangular', 'gn_atan', 'gn_dspike', 'gn_adali')
MEMBERS = 4


def _charge_slope(margin, delta, method, window):
    if method == 'gn_sigmoid':
        probability = (4 * margin).sigmoid()
        return 4 * probability * (1 - probability)
    # Each event carries delta. Normalizing the margin by delta cancels this
    # factor in the derivative of emitted charge with respect to the voltage.
    relative = margin / delta
    if method == 'gn_triangular':
        return (1 - relative.abs()).clamp_min(0.)
    if method == 'gn_atan':
        return atan_slope(relative)
    if method == 'gn_dspike':
        return dspike_slope(relative)
    left, right = window.unbind()
    slope = torch.where(relative < 0, .5 / left, .5 / right)
    return torch.where((relative >= -left) & (relative <= right), slope, 0.)


def hard_group(currents, delta, *, backward_rule=None, window=None):
    """Upstream GN shares the same voltage across all four members."""
    voltage = 0.5 * delta
    charges, slopes = [], []
    for current in currents:
        voltage = voltage + current
        count = torch.zeros_like(current)
        slope = torch.zeros_like(current) if backward_rule else None
        for member in range(1, MEMBERS + 1):
            margin = voltage - member * delta
            count = count + (margin >= 0)
            if backward_rule:
                slope = slope + _charge_slope(margin, delta, backward_rule, window)
        charge = count * delta
        charges.append(charge)
        if backward_rule:
            slopes.append(slope * delta if backward_rule == 'gn_sigmoid' else slope)
        voltage = voltage - charge
    return torch.stack(charges), slopes


def cumulative_boundaries(currents, delta):
    """Yield each cumulative count boundary and the current prefix that moves it."""
    infinity = torch.full((MEMBERS, *currents.shape[1:]), float('inf'),
                          device=currents.device, dtype=currents.dtype)
    boundaries = infinity[:0]
    no_origin = torch.full_like(infinity, -1, dtype=torch.int32)
    origins = no_origin[:0]
    total = torch.zeros_like(currents[0])
    for t, current in enumerate(currents):
        total = total + current
        levels = torch.arange(1, MEMBERS * (t + 1) + 1, device=currents.device,
                              dtype=currents.dtype).view(-1, *([1] * total.ndim))
        lower, upper = torch.cat((-infinity, boundaries)), torch.cat((boundaries, infinity))
        candidate = levels * delta - total
        # A common positive shift of the currents selects the one-sided derivative.
        take_lower = lower >= candidate
        raised = torch.maximum(lower, candidate)
        take_raised = raised <= upper
        boundaries = torch.minimum(raised, upper)
        lower_origin, upper_origin = torch.cat((no_origin, origins)), torch.cat((origins, no_origin))
        origins = torch.where(take_raised, torch.where(take_lower, lower_origin, t), upper_origin)
        yield boundaries, origins


def full_j_vjp(currents, delta, upstream):
    """Integrate cumulative count boundaries under the shared triangular phase."""
    result = torch.zeros_like(currents)
    for t, (boundaries, origins) in enumerate(cumulative_boundaries(currents, delta)):
        density = (1 - (boundaries / delta - 0.5).abs()).clamp_min(0)
        adjoint = upstream[t] - upstream[t + 1] if t + 1 < len(currents) else upstream[t]
        for j in range(t + 1):
            result[j] += torch.where(origins >= j, density * adjoint, 0.).sum(0)
    return result


class _GroupEvent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, currents, threshold, timesteps, method, use_triton, adali_window):
        ctx.timesteps, ctx.method = timesteps, method
        ctx.save_for_backward(currents, threshold, adali_window)
        ctx.kernels = None
        dtype = currents.dtype if currents.dtype in (torch.float32, torch.float64) else torch.float32
        if use_triton and currents.is_cuda and timesteps in (2, 4) and currents.numel():
            try:
                from src.conversion import group_neuron_triton as kernels
            except ImportError:
                pass
            else:
                if kernels.supports(currents, threshold):
                    ctx.kernels = kernels
                    return kernels.hard_forward(currents, threshold, timesteps)
        delta = threshold.to(dtype) / MEMBERS
        output, _ = hard_group(currents.to(dtype).unflatten(0, (timesteps, -1)), delta)
        return output.flatten(0, 1).to(currents.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        currents, threshold, adali_window = ctx.saved_tensors
        if ctx.kernels is not None:
            result = ctx.kernels.vjp(currents, threshold, upstream, ctx.method, ctx.timesteps, adali_window)
            return result, None, None, None, None, None
        dtype = currents.dtype if currents.dtype in (torch.float32, torch.float64) else torch.float32
        inputs = currents.to(dtype).unflatten(0, (ctx.timesteps, -1))
        upstream = upstream.to(dtype).reshape_as(inputs)
        delta = threshold.to(dtype) / MEMBERS
        if ctx.method == 'gn_full_j':
            result = full_j_vjp(inputs, delta, upstream)
        else:
            _, slopes = hard_group(inputs, delta, backward_rule=ctx.method, window=adali_window)
            result = torch.empty_like(inputs)
            carry = torch.zeros_like(inputs[0])
            for t in range(ctx.timesteps - 1, -1, -1):
                carry = carry + (upstream[t] - carry) * slopes[t]
                result[t] = carry
        return result.flatten(0, 1).to(currents.dtype), None, None, None, None, None


class GroupSequence(DualThresholdSequence):
    def __init__(self, threshold, timesteps, method, *, use_triton=True):
        super().__init__(threshold, timesteps, signed=False)
        if method not in GROUP_METHODS:
            raise ValueError(f'Unknown Group Neuron backward rule {method}')
        self.method, self.use_triton = method, use_triton
        window = torch.tensor([1.5, 1.5], device=threshold.device) if method == 'gn_adali' else None
        self.register_buffer('adali_window', window)

    def forward(self, currents):
        return _GroupEvent.apply(currents, self.threshold, self.timesteps, self.method, self.use_triton,
                                 self.adali_window)


@torch.no_grad()
def set_gn_adali_epoch(model, epoch, epochs):
    widths = adali_widths(epoch, epochs)
    for node in model.modules():
        if isinstance(node, GroupSequence) and node.adali_window is not None:
            node.adali_window.copy_(node.adali_window.new_tensor(widths))


def pack_group_time(values, timesteps):
    """Repeat time-constant input directly into a channels-last buffer."""
    packed = torch.empty((timesteps * len(values), *values.shape[1:]),
                         device=values.device, dtype=values.dtype, memory_format=torch.channels_last)
    packed.unflatten(0, (timesteps, len(values))).copy_(values)
    return packed


class _GroupBackbone:
    def _configure_group(self, method, use_triton, channels_last):
        sites = [(name, node) for name, node in self.source.named_modules()
                 if isinstance(node, DualThresholdSequence)]
        for name, node in sites:
            parent, _, child = name.rpartition('.')
            setattr(self.source.get_submodule(parent), child,
                    GroupSequence(node.threshold, self.timesteps, method, use_triton=use_triton))
        self.channels_last = channels_last
        if channels_last:
            self.to(memory_format=torch.channels_last)

    def _pack_images(self, images):
        if self.channels_last:
            return pack_group_time(images, self.timesteps)
        return super()._pack_images(images)


class GroupResNet18(_GroupBackbone, ECLResNet18):
    def __init__(self, source, timesteps, method, *, use_triton=True, channels_last=True):
        super().__init__(source, timesteps)
        self._configure_group(method, use_triton, channels_last)


class GroupVGG16(_GroupBackbone, ECLVGG16):
    def __init__(self, source, timesteps, method, *, use_triton=True, channels_last=True):
        super().__init__(source, timesteps)
        self._configure_group(method, use_triton, channels_last)
