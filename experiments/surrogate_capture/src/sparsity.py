"""Budgeted weight sparsification on one hard SNN trajectory.

``unisparse_budget`` ports UniSparse's soft threshold + identity surrogate and
presynaptic spatial-area weighting. A prescribed density schedule replaces its
lambda-driven threshold evolution: this is a weight-only matched-budget adapter,
NOT a reproduction of the full UniSparse energy objective.

``phase_sensitivity`` uses theta^2 * EMA(task_gradient^2) for hard topology
selection. The gradients come from the existing temporal phase surrogate. This
is a first-order research candidate, not a claimed new pruning primitive.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from src.weight_quantization import LearnedCodebookQuantizer, LearnedWeightQuantizer
from src.low_rank import factor_weights, residual_current


def sparse_initialization_spec(cfg):
    result = dict(format_version=1, pruning_method=cfg['pruning_method'],
                  weight_bits=cfg.get('weight_bits'), target_sparsity=cfg['target_sparsity'])
    if cfg.get('lowrank_rank'):
        result.update(lowrank_rank=cfg['lowrank_rank'], lowrank_bits=cfg['lowrank_bits'])
    if cfg.get('weight_quantizer', 'lsq') != 'lsq':
        result['weight_quantizer'] = cfg['weight_quantizer']
    if cfg.get('temporal_encoding', 'rate') != 'rate':
        result['temporal_encoding'] = cfg['temporal_encoding']
    if cfg.get('train_event_thresholds', False):
        result['train_event_thresholds'] = True
    if 'weight_bits_by_layer' in cfg:
        result['weight_bits_by_layer'] = dict(cfg['weight_bits_by_layer'])
    if cfg.get('static_qcfs_source', False):
        result['static_qcfs_source'] = True
    return result


class _Regrow(torch.autograd.Function):
    @staticmethod
    def forward(ctx, shadow, effective):
        return effective

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


class SparseConv2d(nn.Conv2d):
    def __init__(self, original, method, weight_bits=None, weight_quantizer='lsq'):
        if weight_quantizer not in ('lsq', 'codebook'):
            raise ValueError('Unknown weight quantizer')
        if weight_quantizer == 'codebook' and (method != 'fixed' or weight_bits != 4):
            raise ValueError('Codebook comparison requires fixed four-bit sparse weights')
        if original.groups != 1 or original.padding_mode != 'zeros':
            raise ValueError('Sparse experiment supports ordinary zero-padded convolutions')
        super().__init__(original.in_channels, original.out_channels, original.kernel_size,
                         original.stride, original.padding, original.dilation,
                         original.groups, original.bias is not None,
                         device=original.weight.device, dtype=original.weight.dtype)
        self.weight = original.weight
        self.bias = original.bias
        self.method = method
        self.register_buffer('mask', self.weight.detach() != 0 if method in ('fixed', 'zero_rewire') else
                             torch.ones_like(self.weight, dtype=torch.bool))
        self.register_buffer('gradient_square', torch.zeros_like(self.weight))
        self.register_buffer('threshold', self.weight.new_zeros(()))
        self.register_buffer('input_area', self.weight.new_zeros(()))
        self.register_buffer('frozen', torch.tensor(method == 'fixed', device=self.weight.device))
        quantizer = LearnedCodebookQuantizer if weight_quantizer == 'codebook' else LearnedWeightQuantizer
        self.quantizer = quantizer(self.weight, weight_bits) if weight_bits is not None else None
        if hasattr(original, 'lowrank_down'):
            if method != 'fixed' or weight_bits is None:
                raise ValueError('Low-rank comparison requires a fixed quantized main convolution')
            self.lowrank_rank, self.lowrank_bits = original.lowrank_rank, original.lowrank_bits
            self.lowrank_down, self.lowrank_up = original.lowrank_down, original.lowrank_up
            self.lowrank_down_quantizer = LearnedWeightQuantizer(self.lowrank_down, self.lowrank_bits)
            self.lowrank_up_quantizer = LearnedWeightQuantizer(self.lowrank_up, self.lowrank_bits)
        self._effective_gradient = None

    def masked_weight(self):
        if self.method == 'unisparse_budget' and not bool(self.frozen):
            return self.weight.sign() * (self.weight.abs() - self.threshold).clamp_min(0) * self.mask
        return self.weight * self.mask

    def effective_weight(self):
        weight = self.masked_weight()
        return self.quantizer(weight) if self.quantizer is not None else weight

    def candidate_weight(self):
        # Score the unmasked shadow so an inactive connection can re-enter.
        return self.quantizer(self.weight) if self.quantizer is not None else self.weight

    def forward(self, x):
        if not bool(self.input_area):
            self.input_area.fill_(x.shape[-2] * x.shape[-1])
        effective = self.masked_weight()
        weight = effective if bool(self.frozen) else _Regrow.apply(self.weight, effective.detach())
        if self.quantizer is not None:
            weight = self.quantizer(weight)
            if self.method == 'phase_sensitivity' and not bool(self.frozen) and weight.requires_grad:
                weight.register_hook(self._capture_effective_gradient)
        output = F.conv2d(x, weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return output + residual_current(self, x) if hasattr(self, 'lowrank_down') else output

    def _capture_effective_gradient(self, gradient):
        self._effective_gradient = gradient.detach()


def budget_at(epoch, target, start, end):
    if not 0 <= target < 1 or not 0 <= start < end:
        raise ValueError('Invalid sparsity schedule')
    fraction = min(1., max(0., (epoch - start) / (end - start)))
    return target * (1 - (1 - fraction)**3)


def exact_keep(scores, keep):
    """Exact global budget with stable index tie-breaking (including zero scores)."""
    scores = scores.flatten()
    if not torch.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Pruning scores must be finite and nonnegative')
    if not 0 <= keep <= scores.numel():
        raise ValueError('Invalid retained weight count')
    if keep == scores.numel():
        return torch.ones_like(scores, dtype=torch.bool), scores.new_zeros(())
    if keep == 0:
        return torch.zeros_like(scores, dtype=torch.bool), scores.max()
    # CPU kthvalue avoids a nondeterministic CUDA kthvalue implementation.
    cutoff = scores.kthvalue(scores.numel() - keep + 1).values
    mask = scores > cutoff
    ties = scores == cutoff
    needed = keep - int(mask.sum())
    mask |= ties & (ties.to(torch.int64).cumsum(0) <= needed)
    return mask, cutoff


def lamp_scores(weight):
    """ICLR 2021 LAMP: w_i^2 / sum of not-smaller squared weights.

    CPU float64 and reverse cumulative sums avoid subtractive cancellation.
    Used as a magnitude control in the same mask-search/freeze training recipe.
    """
    squared = weight.detach().flatten().cpu().double().square()
    values, indices = squared.sort(stable=True)
    tail = values.flip(0).cumsum(0).flip(0)
    normalized = torch.where(tail > 0, values / tail.clamp_min(torch.finfo(tail.dtype).tiny), 0.)
    result = torch.empty_like(normalized)
    result[indices] = normalized
    return result.reshape(weight.shape)


class WeightSparsifier:
    def __init__(self, model, method, decay=.95, weight_bits=None, weight_quantizer='lsq',
                 weight_bits_by_layer=None):
        if method not in ('unisparse_budget', 'phase_sensitivity', 'lamp', 'fixed', 'zero_rewire'):
            raise ValueError(method)
        if not 0 <= decay < 1:
            raise ValueError('EMA decay must lie in [0, 1)')
        if weight_bits is not None and method not in ('lamp', 'phase_sensitivity', 'fixed', 'zero_rewire'):
            raise ValueError('Quantized weight training currently supports hard-mask methods')
        if method == 'zero_rewire' and (weight_bits != 4 or weight_quantizer != 'lsq'):
            raise ValueError('Zero-slot rewiring requires uniform four-bit weights')
        if weight_bits_by_layer is not None:
            hidden = {name for name, module in model.named_modules()
                      if isinstance(module, nn.Conv2d) and name != 'source.conv1'}
            if (method != 'fixed' or weight_quantizer != 'lsq'
                    or set(weight_bits_by_layer) != hidden
                    or any(type(bits) is not int or not 2 <= bits <= 8
                           for bits in weight_bits_by_layer.values())):
                raise ValueError('Mixed precision requires one valid bit width for every fixed-mask hidden convolution')
        self.model, self.method, self.decay = model, method, decay
        self.collect_rewire_gradients = False
        self._rewire_gradients = {}
        self.layers = {}
        # Both arms keep the analog stem and final readout dense. All residual
        # path and projection convolutions are included in the pruning budget.
        for name, module in list(model.named_modules()):
            if isinstance(module, nn.Conv2d) and name != 'source.conv1':
                parent, _, child = name.rpartition('.')
                bits = weight_bits_by_layer[name] if weight_bits_by_layer is not None else weight_bits
                layer = SparseConv2d(module, method, bits, weight_quantizer)
                setattr(model.get_submodule(parent), child, layer)
                self.layers[name] = layer
        if not self.layers:
            raise ValueError('No hidden convolutions found')

    @torch.no_grad()
    def observe_gradients(self):
        if self.method == 'zero_rewire':
            for name, layer in self.layers.items():
                if not bool(layer.frozen):
                    if layer.weight.grad is None:
                        raise RuntimeError('Missing task gradient for zero-slot rewiring')
                    if self.collect_rewire_gradients:
                        self._rewire_gradients[name] = layer.weight.grad.detach().cpu().clone()
                    # Match fixed-mask QAT's optimizer update and clipping norm.
                    # Inactive gradients are used only to propose new slots.
                    layer.weight.grad.mul_(layer.mask)
            return
        if self.method != 'phase_sensitivity':
            return
        for layer in self.layers.values():
            if not bool(layer.frozen):
                gradient = layer._effective_gradient if layer.quantizer is not None else layer.weight.grad
                if gradient is None:
                    raise RuntimeError('Missing task gradient')
                layer.gradient_square.mul_(self.decay).addcmul_(
                    gradient, gradient, value=1 - self.decay)
                layer._effective_gradient = None

    @torch.no_grad()
    def update(self, sparsity, *, freeze=False):
        if self.method == 'zero_rewire':
            raise RuntimeError('Use rewire_zero_slots for the fixed-budget quantized topology')
        if not math.isfinite(sparsity) or not 0 <= sparsity < 1:
            raise ValueError('Sparsity must lie in [0, 1)')
        if any(bool(layer.frozen) for layer in self.layers.values()):
            raise RuntimeError('Topology has already been frozen')
        values = []
        for layer in self.layers.values():
            if not bool(layer.input_area):
                raise RuntimeError('A model forward must precede pruning')
            if self.method == 'unisparse_budget':
                score = layer.weight.abs() / layer.input_area
            elif self.method == 'lamp':
                score = lamp_scores(layer.candidate_weight())
            else:
                score = layer.candidate_weight().square() * layer.gradient_square
                if sparsity > 0 and not bool(score.sum()):
                    raise RuntimeError('Collect task gradients before sensitivity pruning')
            values.append(score.flatten().cpu())
        scores = torch.cat(values)
        keep = scores.numel() - round(scores.numel() * sparsity)
        mask, cutoff = exact_keep(scores, keep)
        offset = 0
        changes = 0
        for layer in self.layers.values():
            count = layer.weight.numel()
            proposed = mask[offset:offset + count].reshape_as(layer.mask).to(layer.mask.device)
            changes += int((proposed != layer.mask).sum())
            layer.mask.copy_(proposed)
            if self.method == 'unisparse_budget':
                # Slightly below the boundary so retained tied weights remain
                # nonzero; the exact hard mask settles all budget-boundary ties.
                threshold = cutoff.to(layer.weight) * layer.input_area
                layer.threshold.copy_(torch.nextafter(threshold, threshold.new_zeros(())))
            if freeze:
                # Keep the full-precision latent values for subsequent QAT.
                layer.weight.copy_(layer.masked_weight())
                layer.threshold.zero_()
                layer.frozen.fill_(True)
            offset += count
        return dict(target_sparsity=sparsity, retained=keep, eligible=scores.numel(),
                    changed_connections=changes, topology_frozen=freeze)

    @torch.no_grad()
    def rewire_zero_slots(self, optimizer, *, freeze=False):
        from src.zero_rewire import zero_bin_edge, zero_slot_proposal

        if self.method != 'zero_rewire' or any(bool(layer.frozen) for layer in self.layers.values()):
            raise RuntimeError('Zero-slot topology is unavailable or already frozen')
        if set(self._rewire_gradients) != set(self.layers):
            raise RuntimeError('Collect the current task gradient before rewiring')
        rows = {}
        for name, layer in self.layers.items():
            effective = layer.effective_weight()
            gradient = self._rewire_gradients[name]
            step = layer.quantizer.step.detach()
            proposed, grown = zero_slot_proposal(layer.mask, effective, gradient, step)
            zero_count = int((layer.mask & (effective == 0)).sum())
            proposed, grown = proposed.to(layer.mask.device), grown.to(layer.mask.device)
            changed = proposed != layer.mask
            replacement = zero_bin_edge(gradient.to(layer.weight.device), step)
            layer.weight[grown] = replacement[grown]
            layer.mask.copy_(proposed)
            layer.weight.mul_(layer.mask)
            momentum = optimizer.state.get(layer.weight, {}).get('momentum_buffer')
            if momentum is not None:
                momentum[changed | ~layer.mask] = 0
            if freeze:
                layer.frozen.fill_(True)
            rows[name] = dict(retained=int(proposed.sum()), available_zero_slots=zero_count,
                              grown=int(grown.sum()))
        self._rewire_gradients.clear()
        self.collect_rewire_gradients = False
        return dict(retained=sum(row['retained'] for row in rows.values()),
                    grown=sum(row['grown'] for row in rows.values()),
                    available_zero_slots=sum(row['available_zero_slots'] for row in rows.values()),
                    topology_frozen=freeze, layers=rows)

    @torch.no_grad()
    def enforce(self, optimizer):
        for layer in self.layers.values():
            if layer.quantizer is not None:
                layer.quantizer.project()
            if hasattr(layer, 'lowrank_down'):
                layer.lowrank_down_quantizer.project()
                layer.lowrank_up_quantizer.project()
            if bool(layer.frozen) or self.method == 'zero_rewire':
                layer.weight.mul_(layer.mask)
                state = optimizer.state.get(layer.weight, {})
                if 'momentum_buffer' in state:
                    state['momentum_buffer'].mul_(layer.mask)

    @torch.no_grad()
    def export(self):
        """Plain original-format weights: deployment has no masks or shadow state."""
        state = {name: value.detach().cpu().clone() for name, value in self.model.state_dict().items()}
        for name, layer in self.layers.items():
            for key in ('mask', 'gradient_square', 'threshold', 'input_area', 'frozen'):
                state.pop(name + '.' + key)
            if layer.quantizer is not None:
                for key in layer.quantizer.state_dict():
                    state.pop(name + '.quantizer.' + key)
            state[name + '.weight'] = layer.effective_weight().detach().cpu().clone()
            if hasattr(layer, 'lowrank_down'):
                for direction, weight in zip(('down', 'up'), factor_weights(layer)):
                    state.pop(name + '.lowrank_' + direction + '_quantizer.step')
                    state[name + '.lowrank_' + direction] = weight.detach().cpu().clone()
        return state

    def quantization_specifications(self):
        result = {name + '.weight': layer.quantizer.specification()
                  for name, layer in self.layers.items() if layer.quantizer is not None}
        for name, layer in self.layers.items():
            if hasattr(layer, 'lowrank_down'):
                for direction in ('down', 'up'):
                    result[name + '.lowrank_' + direction] = getattr(layer, 'lowrank_' + direction + '_quantizer').specification()
        return result

    def packed_weight_names(self):
        return list(dict.fromkeys([*(name + '.weight' for name in self.layers),
                                   *self.quantization_specifications()]))

    @torch.no_grad()
    def statistics(self):
        rows = {name: dict(weights=layer.weight.numel(),
                          retained=int(layer.mask.sum()),
                          nonzero=int(torch.count_nonzero(layer.effective_weight())))
                for name, layer in self.layers.items()}
        total = sum(row['weights'] for row in rows.values())
        nonzero = sum(row['nonzero'] for row in rows.values())
        all_weights, all_nonzero = 0, 0
        factor_count, factor_nonzero = 0, 0
        for module in self.model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                weight = module.effective_weight() if isinstance(module, SparseConv2d) else module.weight
                all_weights += weight.numel()
                all_nonzero += int(torch.count_nonzero(weight))
                if hasattr(module, 'lowrank_down'):
                    for factor in factor_weights(module):
                        factor_count += factor.numel()
                        factor_nonzero += int(factor.count_nonzero())
        all_weights += factor_count
        all_nonzero += factor_nonzero
        return dict(eligible_weights=total, eligible_nonzero=nonzero,
                    eligible_sparsity=1 - nonzero / total,
                    eligible_mask_sparsity=1 - sum(row['retained'] for row in rows.values()) / total,
                    all_conv_linear_weights=all_weights, all_conv_linear_nonzero=all_nonzero,
                    all_conv_linear_sparsity=1 - all_nonzero / all_weights,
                    lowrank_weights=factor_count, lowrank_nonzero=factor_nonzero, layers=rows)
