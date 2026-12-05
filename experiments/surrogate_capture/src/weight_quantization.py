"""Learned low-bit weight steps and lossless sparse checkpoint packing.

LSQ (Esser et al., ICLR 2020) provides the quantizer and step-gradient scaling.
Here each output channel has a step; activations retain the existing SNN code.
Packed artifacts store a bitmap, nonzero values, scales and remaining tensors.
They demonstrate storage, not integer-kernel speed or measured device energy.
"""
import math

import numpy as np
import torch
from torch import nn

MIN_STEP = 1e-8


class _LearnedQuantization(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, step, bits):
        low, high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        normalized = weight / step
        codes = normalized.round().clamp(low, high)
        ctx.save_for_backward(normalized, codes)
        ctx.low, ctx.high = low, high
        ctx.factor = 1 / math.sqrt((weight.numel() / len(weight)) * high)
        return codes * step

    @staticmethod
    def backward(ctx, gradient):
        normalized, codes = ctx.saved_tensors
        # At a clipping boundary use the saturated side of the surrogate.
        inside = (normalized > ctx.low) & (normalized < ctx.high)
        weight_gradient = gradient * inside
        step_gradient = (gradient * (codes - normalized * inside)).sum(
            tuple(range(1, gradient.ndim)), keepdim=True) * ctx.factor
        return weight_gradient, step_gradient, None


class LearnedWeightQuantizer(nn.Module):
    def __init__(self, weight, bits=4):
        super().__init__()
        if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 8:
            raise ValueError('Weight precision must be an integer from 2 through 8')
        if weight.ndim < 2:
            raise ValueError('Expected output channels and at least one weight dimension')
        self.bits = bits
        high = 2 ** (bits - 1) - 1
        initial = 2 * weight.detach().abs().mean(tuple(range(1, weight.ndim)), keepdim=True) / math.sqrt(high)
        self.step = nn.Parameter(initial.clamp_min(MIN_STEP))

    def forward(self, weight):
        return _LearnedQuantization.apply(weight, self.step.clamp_min(MIN_STEP), self.bits)

    @torch.no_grad()
    def project(self):
        self.step.clamp_(min=MIN_STEP)

    def specification(self):
        return dict(bits=self.bits, step=self.step.detach().cpu().clone())


class _CodebookQuantization(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, step, levels):
        normalized = weight / step
        # Nearest centre; an exact midpoint belongs to the lower centre.
        indices = torch.bucketize(normalized, (levels[:-1] + levels[1:]) * .5)
        codes = levels[indices]
        ctx.save_for_backward(normalized, indices, levels, step)
        ctx.step_factor = 1 / math.sqrt((weight.numel() / len(weight)) * 7)
        ctx.level_factor = 1 / math.sqrt(weight.numel() * 7)
        return codes * step

    @staticmethod
    def backward(ctx, gradient):
        normalized, indices, levels, step = ctx.saved_tensors
        inside = (normalized > levels[0]) & (normalized < levels[-1])
        weight_gradient = gradient * inside
        step_gradient = (gradient * (levels[indices] - normalized * inside)).sum(
            tuple(range(1, gradient.ndim)), keepdim=True) * ctx.step_factor
        # Explicit reductions avoid nondeterministic CUDA scatter-add in a
        # shared-codebook gather backward. The small codebook has 16 entries.
        contribution = gradient * step
        level_gradient = torch.stack([
            contribution.masked_fill(indices != index, 0).sum() for index in range(16)
        ]) * ctx.level_factor
        return weight_gradient, step_gradient, level_gradient


class LearnedCodebookQuantizer(LearnedWeightQuantizer):
    """Sixteen layer-shared centres, channel steps, and an exact fixed zero.

    Positive gaps parameterize ordered centres on either side of zero; their
    normalized endpoints remain -8 and +7. Gaps start in weight units, at the
    mean channel step, so SGD does not have to learn order-one logits with a
    learning rate intended for small weights. Both steps and gaps omit decay.
    This is a weight-sharing experiment, not an integer arithmetic kernel.
    """
    def __init__(self, weight, bits=4):
        if bits != 4:
            raise ValueError('Learned codebooks currently require four-bit indices')
        super().__init__(weight, bits)
        self.gaps = nn.Parameter(self.step.detach().mean().expand(15).clone())

    def levels(self):
        def interior(gaps):
            # Ratios make the uniform initialization exactly integral. Use a
            # short recurrence: CUDA floating cumsum is not deterministic.
            ratios = gaps.clamp_min(MIN_STEP) / gaps[0].clamp_min(MIN_STEP)
            unit = ratios / ratios.mean()
            partial = unit.new_zeros(())
            values = []
            for gap in unit[:-1]:
                partial = partial + gap
                values.append(partial)
            return torch.stack(values)
        negative, positive = interior(self.gaps[:8]), interior(self.gaps[8:])
        return torch.cat((self.gaps.new_tensor([-8.]), -negative.flip(0),
                          self.gaps.new_zeros(1), positive, self.gaps.new_tensor([7.])))

    def forward(self, weight):
        return _CodebookQuantization.apply(weight, self.step.clamp_min(MIN_STEP), self.levels())

    @torch.no_grad()
    def project(self):
        super().project()
        self.gaps.clamp_(min=MIN_STEP)

    def specification(self):
        return dict(**super().specification(), levels=self.levels().detach().cpu().clone())


def quantization_parameters(model):
    return [parameter for module in model.modules() if isinstance(module, LearnedWeightQuantizer)
            for parameter in module.parameters(recurse=False)]


def _pack_unsigned(values, bits):
    values = np.asarray(values, dtype=np.uint16).reshape(-1)
    binary = ((values[:, None] >> np.arange(bits)) & 1).astype(np.uint8).reshape(-1)
    return torch.from_numpy(np.packbits(binary, bitorder='little').copy())


def _unpack_unsigned(packed, bits, count):
    binary = np.unpackbits(packed.cpu().numpy(), bitorder='little')[:count * bits].reshape(count, bits)
    return (binary.astype(np.int64) * (1 << np.arange(bits))).sum(axis=1)


def pack_sparse_state(state, weight_names, specifications=None):
    """Pack selected weights and retain every other tensor exactly.

    A missing quantization specification means FP32 sparse values. Quantized
    input weights must already be materialized on the declared grid; packing
    never rounds a previously floating checkpoint or changes its predictions.
    """
    specifications = specifications or {}
    names = set(weight_names)
    if not names <= state.keys() or not specifications.keys() <= names:
        raise ValueError('Unknown sparse or quantized weight name')
    version = 2 if any('levels' in spec for spec in specifications.values()) else 1
    result = dict(packed_sparse_format_version=version, tensors={}, weights={})
    for name, value in state.items():
        value = value.detach().cpu().contiguous()
        if name not in names:
            result['tensors'][name] = value.clone()
            continue
        if value.dtype != torch.float32:
            raise ValueError('The current sparse payload expects FP32 source tensors')
        mask = value.flatten() != 0
        bitmap = _pack_unsigned(mask.numpy(), 1)
        item = dict(shape=list(value.shape), bitmap=bitmap, nonzero=int(mask.sum()))
        if name not in specifications:
            item.update(bits=32, values=value.flatten()[mask].clone())
        else:
            spec = specifications[name]
            bits, step = spec['bits'], spec['step'].detach().cpu()
            if not 2 <= bits <= 8 or step.shape != (value.shape[0], *([1] * (value.ndim - 1))):
                raise ValueError('Invalid per-output-channel quantizer specification')
            if not torch.isfinite(step).all() or bool((step <= 0).any()):
                raise ValueError('Quantizer steps must be finite and positive')
            if 'levels' in spec:
                levels = spec['levels'].detach().cpu()
                if (bits != 4 or levels.shape != (16,) or levels.dtype != value.dtype
                        or not torch.isfinite(levels).all() or not bool((levels[1:] > levels[:-1]).all())
                        or levels[8] != 0 or levels[0] != -8 or levels[-1] != 7):
                    raise ValueError('Invalid ordered four-bit codebook with fixed zero/endpoints')
                codes = torch.bucketize(value / step, (levels[:-1] + levels[1:]) * .5)
                if not torch.equal(levels[codes] * step, value):
                    raise ValueError(f'{name} is not exactly materialized on its codebook')
                unsigned = codes.flatten()[mask].numpy()
                item['levels'] = levels.clone()
            else:
                low, high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
                codes = (value / step).round()
                if bool(((codes < low) | (codes > high)).any()) or not torch.equal(codes * step, value):
                    raise ValueError(f'{name} is not exactly materialized on its quantization grid')
                unsigned = (codes.flatten()[mask].to(torch.int16) - low).numpy()
            item.update(bits=bits, values=_pack_unsigned(unsigned, bits), step=step.clone())
        result['weights'][name] = item
    result['payload_bytes'] = sum(value.numel() * value.element_size() for value in result['tensors'].values())
    for item in result['weights'].values():
        result['payload_bytes'] += sum(value.numel() * value.element_size()
                                       for value in item.values() if isinstance(value, torch.Tensor))
    return result


def unpack_sparse_state(packed):
    if packed.get('packed_sparse_format_version') not in (1, 2):
        raise ValueError('Unsupported sparse payload')
    state = {name: value.clone() for name, value in packed['tensors'].items()}
    for name, item in packed['weights'].items():
        count = math.prod(item['shape'])
        mask = torch.from_numpy(_unpack_unsigned(item['bitmap'], 1, count).astype(bool))
        if int(mask.sum()) != item['nonzero']:
            raise ValueError('Sparse bitmap and nonzero count disagree')
        if item['bits'] == 32:
            value = torch.zeros(count, dtype=torch.float32)
            value[mask] = item['values']
            value = value.reshape(item['shape'])
        elif 'levels' in item:
            codes = torch.full((count,), 8, dtype=torch.int64)
            codes[mask] = torch.from_numpy(_unpack_unsigned(item['values'], item['bits'], item['nonzero']))
            value = item['levels'][codes].reshape(item['shape']) * item['step']
        else:
            codes = torch.zeros(count, dtype=torch.int16)
            unsigned = _unpack_unsigned(item['values'], item['bits'], item['nonzero'])
            codes[mask] = torch.from_numpy(unsigned + -(2 ** (item['bits'] - 1))).to(torch.int16)
            value = codes.reshape(item['shape']).to(item['step'].dtype) * item['step']
        state[name] = value
    return state
