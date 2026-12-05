"""Redistribute only zero-code slots of a fixed-budget quantized convolution.

Nonzero deployed weights stay untouched. Existing zero slots and inactive
positions compete by |task gradient| * channel step, a first-order estimate of
the effect of one quantization-code change. Ties prefer existing slots.
"""
import torch


@torch.no_grad()
def zero_slot_proposal(mask, effective, gradient, step):
    """Return an exact-budget CPU mask and the newly activated positions."""
    # CPU selection is deterministic, including equal/zero gradient scores.
    from src.sparsity import exact_keep

    mask = mask.detach().cpu().bool()
    effective, gradient, step = (x.detach().cpu() for x in (effective, gradient, step))
    if effective.shape != mask.shape or gradient.shape != mask.shape:
        raise ValueError('Mask, deployed weight and task gradient must have the same shape')
    if not torch.isfinite(gradient).all() or not torch.isfinite(effective).all():
        raise ValueError('Rewiring requires finite weights and task gradients')
    if (step.shape != (mask.shape[0], *([1] * (mask.ndim - 1)))
            or not torch.isfinite(step).all() or bool((step <= 0).any())):
        raise ValueError('Expected positive per-output-channel quantization steps')
    if bool(effective[~mask].count_nonzero()):
        raise ValueError('Inactive connections must have zero effective weights')
    zero = mask & (effective == 0)
    count = int(zero.sum())
    # Existing zero positions precede inactive positions to avoid gratuitous
    # mask changes when scores are tied. Nonzero codes are never candidates.
    positions = torch.cat((zero.flatten().nonzero().flatten(),
                           (~mask).flatten().nonzero().flatten()))
    proposed = mask.clone()
    if count:
        scores = (gradient.abs() * step).flatten()[positions]
        keep, _ = exact_keep(scores, count)
        proposed.flatten()[positions] = keep
    grown = proposed & ~mask
    return proposed, grown


@torch.no_grad()
def zero_bin_edge(gradient, step):
    """Initialize inside the zero bin, toward the negative task gradient.

    The nearest representable value below half a step avoids a rounding-boundary
    dependence while allowing subsequent SGD to activate a code promptly.
    """
    edge = torch.nextafter(step * .5, torch.zeros_like(step))
    return -gradient.sign() * edge
