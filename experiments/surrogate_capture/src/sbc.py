"""SBC paper implementation for existing BasicBlock ResNet IF checkpoints.

Reference: Shi et al., arXiv:2506.03996v3, Algorithms 1/2 and Appendix B.
Uses the IF limit M=lower-triangular ones, LAMP module budgets, grouped OBS
ordering and exact constrained least-squares compensation. Conv/BN folding and
joint main/projection residual modules are included. This ports the algorithm;
it does not claim to reproduce the paper's different native model/dataset runs.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from src.sparsity import exact_keep, lamp_scores


@dataclass
class ModuleGroup:
    name: str
    branches: list
    output_node: nn.Module

    def folded_weight(self):
        return torch.cat([(conv.weight.detach() * self.scale(bn)[:, None, None, None]).flatten(1)
                          for conv, bn in self.branches], dim=1)

    @staticmethod
    def scale(bn):
        scale = bn.weight.detach() / (bn.running_var + bn.eps).sqrt()
        if not torch.isfinite(scale).all() or bool((scale.abs() < 1e-12).any()):
            raise ValueError('Cannot unfold a zero/near-zero BN scale')
        return scale

    @torch.no_grad()
    def install(self, weight):
        offset = 0
        for conv, bn in self.branches:
            width = conv.weight[0].numel()
            value = weight[:, offset:offset + width].reshape_as(conv.weight)
            conv.weight.copy_(value / self.scale(bn)[:, None, None, None])
            offset += width
        if offset != weight.shape[1]:
            raise ValueError('Incorrect joint module width')


def basicblock_groups(model):
    groups = []
    for stage_id in range(1, getattr(model.source, 'num_stages', 4) + 1):
        stage = getattr(model.source, f'layer{stage_id}')
        for block_id, block in enumerate(stage):
            if hasattr(block, 'conv3'):
                raise ValueError('This SBC entry targets BasicBlock ResNets')
            name = f'source.layer{stage_id}.{block_id}'
            groups.append(ModuleGroup(name + '.relu1', [(block.conv1, block.bn1)], block.relu1))
            branches = [(block.conv2, block.bn2)]
            if len(block.shortcut):
                if len(block.shortcut) != 2 or not isinstance(block.shortcut[0], nn.Conv2d):
                    raise ValueError('Unsupported projection shortcut')
                branches.append((block.shortcut[0], block.shortcut[1]))
            groups.append(ModuleGroup(name + '.relu2', branches, block.relu2))
    return groups


# Keep existing experiment imports working without changing their snapshots.
resnet18_groups = basicblock_groups


def allocate_modules(groups, sparsity):
    if not 0 < sparsity < 1:
        raise ValueError('Sparsity must lie in (0, 1)')
    scores = [lamp_scores(group.folded_weight()).flatten() for group in groups]
    total = sum(score.numel() for score in scores)
    mask, _ = exact_keep(torch.cat(scores), total - round(sparsity * total))
    result, offset = {}, 0
    for group, score in zip(groups, scores):
        result[group.name] = int(mask[offset:offset + score.numel()].sum())
        offset += score.numel()
    return result


def fanout_quotas(model, groups, reference_state):
    """Read nonzero outgoing counts per input channel and kernel offset."""
    names = {module: name for name, module in model.named_modules()}
    quotas = {}
    for group in groups:
        columns = []
        for conv, _ in group.branches:
            name = names[conv] + '.weight'
            value = reference_state.get(name)
            if value is None or value.shape != conv.weight.shape or not torch.isfinite(value).all():
                raise ValueError(f'Invalid fanout reference weight: {name}')
            columns.append(value.flatten(1).count_nonzero(dim=0).cpu())
        quotas[group.name] = torch.cat(columns)
    return quotas


def temporal_filter(patches, decay=1.):
    """Patches are [T, N, K]; unit current gain is harmless to relative OBS scores."""
    if not 0 <= decay <= 1:
        raise ValueError('Decay must lie in [0, 1]')
    filtered, state = [], torch.zeros_like(patches[0])
    for current in patches:
        state = decay * state + current
        filtered.append(state)
    return torch.stack(filtered)


@torch.inference_mode()
def collect_hessian(model, group, batches, timesteps, *, decay=1.):
    """Sequential calibration: stop after all branches reach this spike node."""
    captures = {}

    class ReachedModule(Exception):
        pass

    def capture(conv, args):
        x = args[0]
        patch = F.unfold(x, conv.kernel_size, dilation=conv.dilation,
                         padding=conv.padding, stride=conv.stride)
        captures[conv] = patch.unflatten(0, (timesteps, -1)).permute(0, 1, 3, 2).flatten(1, 2)

    def stop(*unused):
        raise ReachedModule()

    handles = [conv.register_forward_pre_hook(capture) for conv, _ in group.branches]
    handles.append(group.output_node.register_forward_pre_hook(stop))
    hessian, observations = None, 0
    try:
        for batch in batches:
            captures.clear()
            try:
                model(batch)
            except ReachedModule:
                pass
            else:
                raise RuntimeError('Target module was not reached')
            if len(captures) != len(group.branches):
                raise RuntimeError('Missing branch input at residual merge')
            patches = torch.cat([captures[conv] for conv, _ in group.branches], dim=-1)
            x = temporal_filter(patches, decay).flatten(0, 1).double()
            if hessian is None:
                hessian = torch.zeros(x.shape[1], x.shape[1], device=x.device, dtype=x.dtype)
            hessian.addmm_(x.T, x)
            observations += x.shape[0]
    finally:
        for handle in handles:
            handle.remove()
    if not observations:
        raise ValueError('Calibration is empty')
    return hessian * (2 / observations), observations


@torch.inference_mode()
def collect_reference_reconstruction(model, reference, group, reference_group,
                                     batches, timesteps, *, decay=1.):
    """Student-input Hessian and cross moment of the reference current error.

    The reference retains the original upstream network. Capturing total
    pre-spike currents includes BN offsets and identity/projection shortcuts.
    The correction is 2/N * [M(I_reference - I_student)]^T * M X_student.
    It changes the quadratic's linear term, not its temporal Hessian.
    """
    captures, currents = {}, {}

    class ReachedModule(Exception):
        pass

    def capture(conv, args):
        patch = F.unfold(args[0], conv.kernel_size, dilation=conv.dilation,
                         padding=conv.padding, stride=conv.stride)
        captures[conv] = patch.unflatten(0, (timesteps, -1)).permute(0, 1, 3, 2).flatten(1, 2)

    def stop(name):
        def hook(module, args):
            value = args[0].unflatten(0, (timesteps, -1))
            currents[name] = value.permute(0, 1, 3, 4, 2).flatten(1, 3)
            raise ReachedModule()
        return hook

    handles = [conv.register_forward_pre_hook(capture) for conv, _ in group.branches]
    handles.append(group.output_node.register_forward_pre_hook(stop('student')))
    handles.append(reference_group.output_node.register_forward_pre_hook(stop('reference')))
    hessian, correction, observations = None, None, 0
    try:
        for batch in batches:
            captures.clear()
            currents.clear()
            for network in (model, reference):
                try:
                    network(batch)
                except ReachedModule:
                    pass
                else:
                    raise RuntimeError('Target module was not reached')
            if len(captures) != len(group.branches) or set(currents) != {'student', 'reference'}:
                raise RuntimeError('Missing reference or student module input')
            patches = torch.cat([captures[conv] for conv, _ in group.branches], dim=-1)
            x = temporal_filter(patches, decay).flatten(0, 1).double()
            delta = currents['reference'].double() - currents['student'].double()
            error = temporal_filter(delta, decay).flatten(0, 1)
            if error.shape[0] != x.shape[0]:
                raise ValueError('Reference and student observation layouts disagree')
            if hessian is None:
                hessian = x.new_zeros(x.shape[1], x.shape[1])
                correction = x.new_zeros(error.shape[1], x.shape[1])
            hessian.addmm_(x.T, x)
            correction.addmm_(error.T, x)
            observations += x.shape[0]
    finally:
        for handle in handles:
            handle.remove()
    if not observations:
        raise ValueError('Calibration is empty')
    return hessian * (2 / observations), correction * (2 / observations), observations


def regularize_hessian(hessian, damping=.01):
    if damping <= 0 or hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1]:
        raise ValueError('Expected a square Hessian and positive damping')
    if not torch.isfinite(hessian).all():
        raise ValueError('Hessian contains nonfinite values')
    hessian = (hessian.double() + hessian.double().T) * .5
    diagonal_mean = hessian.diagonal().mean()
    # All-silent modules have no data-defined preferred mask. An identity ridge
    # then gives a deterministic magnitude ordering instead of a singular solve.
    ridge = damping * diagonal_mean if diagonal_mean > 0 else hessian.new_tensor(damping)
    hessian.diagonal().add_(ridge)
    return hessian, float(ridge)


@torch.inference_mode()
def obs_ordering(weight, hessian, *, input_block=32, output_batch=8):
    """Algorithm 1, retaining one inverse Hessian per concurrently handled row."""
    if input_block < 1 or output_batch < 1:
        raise ValueError('OBS batch sizes must be positive')
    weight = weight.double()
    rows, width = weight.shape
    if hessian.shape != (width, width):
        raise ValueError('Hessian and weights disagree')
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(hessian))
    losses = torch.empty_like(weight)
    for start in range(0, rows, output_batch):
        w = weight[start:start + output_batch].clone()
        count = len(w)
        hinv = inverse.expand(count, -1, -1).clone()
        available = torch.ones_like(w, dtype=torch.bool)
        batch = torch.arange(count, device=w.device)[:, None]
        for offset in range(0, width, input_block):
            diagonal = hinv.diagonal(dim1=1, dim2=2)
            if bool(((diagonal <= 0) & available).any()):
                raise RuntimeError('OBS inverse lost positive definiteness')
            scores = (w.square() / diagonal.clamp_min(torch.finfo(w.dtype).tiny)).masked_fill(~available, float('inf'))
            block = min(input_block, width - offset)
            selected = scores.argsort(dim=1, stable=True)[:, :block]
            losses[start:start + count].scatter_(1, selected, scores.gather(1, selected))
            columns = hinv.gather(2, selected[:, None, :].expand(-1, width, -1))
            pivot = columns.gather(1, selected[:, :, None].expand(-1, -1, block))
            coefficients = torch.linalg.solve(pivot, w.gather(1, selected).unsqueeze(-1))
            w.sub_(torch.bmm(columns, coefficients).squeeze(-1))
            w.scatter_(1, selected, 0.)
            available.scatter_(1, selected, False)
            if offset + block < width:
                hinv.sub_(torch.bmm(columns, torch.linalg.solve(pivot, columns.transpose(1, 2))))
                # Removed coordinates remain inert, while the remaining block
                # is exactly the inverse of the surviving principal Hessian.
                hinv[batch, selected, :] = 0
                hinv[batch, :, selected] = 0
                hinv[batch, selected, selected] = 1
    if not torch.isfinite(losses).all():
        raise RuntimeError('Nonfinite OBS importance')
    return losses


@torch.inference_mode()
def compensate(weight, hessian, mask):
    """Exact group OBS via the equivalent retained-coordinate normal equations.

    Solving on retained weights is especially cheaper at high sparsity. This
    solves the same quadratic as the paper's inverse-Hessian removed-set form.
    """
    original = weight.double()
    target = original @ hessian
    result = torch.zeros_like(original)
    for row in range(len(original)):
        keep = mask[row].nonzero().flatten()
        if len(keep):
            system = hessian[keep[:, None], keep[None, :]]
            result[row, keep] = torch.linalg.solve(system, target[row, keep])
    return result.to(weight.dtype)


@torch.inference_mode()
def prune_module(weight, hessian, keep, *, damping=.01, input_block=32, output_batch=8,
                 reference_correction=None, column_quotas=None):
    hessian, ridge = regularize_hessian(hessian, damping)
    center = weight
    if reference_correction is not None:
        if reference_correction.shape != weight.shape or not torch.isfinite(reference_correction).all():
            raise ValueError('Invalid reference reconstruction cross moment')
        # Minimize ||(W-W0) X - error||^2/N + ridge/2 * ||W-W0||^2.
        # Completing the square gives this center and the usual OBS Hessian.
        center = weight.double() + torch.linalg.solve(hessian, reference_correction.double().T).T
    losses = obs_ordering(center, hessian, input_block=input_block, output_batch=output_batch)
    if column_quotas is None:
        mask, _ = exact_keep(losses.flatten().cpu(), keep)
        mask = mask.reshape_as(weight).to(weight.device)
    else:
        rows, width = losses.shape
        if (column_quotas.dtype != torch.int64 or column_quotas.shape != (width,)
                or bool(((column_quotas < 0) | (column_quotas > rows)).any())
                or int(column_quotas.sum()) != keep):
            raise ValueError('Invalid per-column fanout quotas')
        ranking = losses.argsort(dim=0, descending=True, stable=True)
        active_ranks = torch.arange(rows, device=weight.device)[:, None] < column_quotas.to(weight.device)
        mask = torch.zeros_like(losses, dtype=torch.bool).scatter_(0, ranking, active_ranks)
    pruned = compensate(center, hessian, mask).to(weight.dtype)
    delta = pruned.double() - center.double()
    loss = float(((delta @ hessian) * delta).sum() * .5)
    stats = dict(ridge=ridge, quadratic_error=loss,
                 target_retained=keep, nonzero=int(pruned.count_nonzero()))
    if reference_correction is not None:
        stats['reference_shift_squared'] = float((center - weight.double()).square().sum())
    return pruned, mask, stats
