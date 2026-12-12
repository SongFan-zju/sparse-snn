"""Optional equivalent full-boundary Triton VJP kernels for T2/T3/T4/T7/T15.

Validated with optional triton==3.1.0 on Torch 2.5.1 / CUDA 11.8. This module
never imports the public VJP: the caller retains the original Torch fallback.
Generated modules are cached outside src and frozen snapshots. Actual JIT or
kernel execution errors propagate; only missing optional Triton is bypassed.
"""
from __future__ import annotations
import hashlib
import os
import importlib.util
from pathlib import Path
import sys

import torch

_KERNELS = {}
_GENERATOR_VERSION = 2


def _generated_unrolled_source(steps, *, remove_negative_cross_time=False,
                               max_future_steps=None, channelwise=False, repeated=False, residual=False):
    if steps not in (2, 3, 4, 7, 15):
        raise ValueError('Only T2, T3, T4, T7 and T15 are generated')
    channel_args = ', CHANNELS: tl.constexpr, SPATIAL: tl.constexpr' if channelwise else ''
    skip_arg = ', SKIP, RES_GRAD' if residual else ''
    load_threshold = ('tl.load(TH + (j // SPATIAL) % CHANNELS, active, other=1.)'
                      if channelwise else 'tl.load(TH)')
    lines = ['import triton', 'import triton.language as tl', '', '@triton.jit',
             f'def kernel(X, TH, G, Y, N{skip_arg}, BLOCK: tl.constexpr{channel_args}):',
             '    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)',
             '    active = j < N', f'    theta = {load_threshold}',
             '    prefix = tl.full((BLOCK,), 0., tl.float32)']
    redistribute = remove_negative_cross_time or max_future_steps is not None
    for s in range(steps):
        lines.append(f'    out_{s} = tl.full((BLOCK,), 0., tl.float32)')
        lines.append(f'    g_{s} = tl.load(G + {s} * N + j, active, other=0.).to(tl.float32)')
        if redistribute:
            lines.append(f'    previous_{s} = tl.full((BLOCK,), 0., tl.float32)')
    for t in range(steps):
        input_index = 'j' if repeated else f'{t} * N + j'
        if residual:
            lines.append(f'    x = tl.load(X + {input_index}, active, other=0.).to(tl.float32)')
            lines.append(f'    skip = tl.load(SKIP + {input_index}, active, other=0.)')
            lines.append('    prefix = prefix + (x + skip)')
        else:
            lines.append(f'    prefix = prefix + tl.load(X + {input_index}, active, other=0.)')
        if not redistribute:
            lines.append(f'    adj_{t} = g_{t} - g_{t+1}' if t+1 < steps else f'    adj_{t} = g_{t}')
        weight = '' if redistribute else f' * adj_{t}'
        for k in range(1,t+2):
            def prev(rank, origin=False):
                if rank == 0:
                    return '-1' if origin else '-float("inf")'
                if rank > t:
                    return '-1' if origin else 'float("inf")'
                return f'{"o" if origin else "b"}_{t-1}_{rank}'
            stem=f'v_{t}_{k}'
            lines.extend([
                f'    {stem}_p = {float(k)!r} * theta - prefix',
                f'    {stem}_n = {stem}_p - 0.001',
                f'    {stem}_hold = tl.maximum({prev(k)}, {stem}_n)',
                f'    {stem}_emit = tl.maximum({prev(k-1)}, {stem}_p)',
                f'    {stem}_candidate = tl.minimum({stem}_hold, {stem}_emit)',
                f'    b_{t}_{k} = tl.minimum({prev(k+1)}, {stem}_candidate)',
                f'    {stem}_ho = tl.where({prev(k)} >= {stem}_n, {prev(k,True)}, {t})',
                f'    {stem}_eo = tl.where({prev(k-1)} >= {stem}_p, {prev(k-1,True)}, {t})',
                f'    {stem}_choose_hold = ({stem}_hold < {stem}_emit) | (({stem}_hold == {stem}_emit) & ({stem}_ho >= {stem}_eo))',
                f'    {stem}_co = tl.where({stem}_choose_hold, {stem}_ho, {stem}_eo)',
                f'    {stem}_choose_hi = ({prev(k+1)} < {stem}_candidate) | (({prev(k+1)} == {stem}_candidate) & ({prev(k+1,True)} >= {stem}_co))',
                f'    o_{t}_{k} = tl.where({stem}_choose_hi, {prev(k+1,True)}, {stem}_co)',
                f'    w_{t}_{k} = tl.maximum(1. - tl.abs(tl.div_rn(b_{t}_{k}, theta) - 0.5), 0.){weight}',
            ])
        for s in range(t+1):
            # Keep the old outer-time accumulation: sum rank contributions,
            # then add this prefix's sum to its input-time gradient.
            terms=[f'tl.where(o_{t}_{k} >= {s}, w_{t}_{k}, 0.)' for k in range(1,t+2)]
            if redistribute:
                lines.append(f'    sensitivity_{s} = ' + ' + '.join(terms))
                lines.append(f'    entry_{s} = sensitivity_{s} - previous_{s}')
                if max_future_steps is not None and t - s > max_future_steps:
                    adjoint = f'g_{s}'
                elif remove_negative_cross_time and t != s:
                    adjoint = f'tl.where(entry_{s} < 0., g_{s}, g_{t})'
                else:
                    adjoint = f'g_{t}'
                lines.append(f'    out_{s} = out_{s} + entry_{s} * {adjoint}')
                lines.append(f'    previous_{s} = sensitivity_{s}')
            else:
                lines.append(f'    out_{s} = out_{s} + (' + ' + '.join(terms) + ')')
    if repeated:
        # The explicit expand path rounds each temporal VJP to BF16 before sum(dim=0).
        lines.append('    a = out_0.to(tl.bfloat16).to(tl.float32)')
        lines.append('    b = out_1.to(tl.bfloat16).to(tl.float32)')
        lines.append('    tl.store(Y + j, a + b, active)')
    else:
        for s in range(steps):
            lines.append(f'    tl.store(Y + {s} * N + j, out_{s}, active)')
            if residual:
                lines.append(f'    tl.store(RES_GRAD + {s} * N + j, out_{s}, active)')
    return '\n'.join(lines)+'\n'


def _generated_loop_source(steps):
    # A carried-state time loop prevents a large SSA kernel's late compiler
    # scheduler from keeping every prefix live and spilling to local memory.
    # All ranks are retained, including unreachable +inf ranks; no mobile
    # boundary reduction, clipped approximation, or derivative change occurs.
    lines=['import triton', 'import triton.language as tl', '', '@triton.jit',
           'def kernel(X, TH, G, Y, N, BLOCK: tl.constexpr):',
           '    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)',
           '    active = j < N', '    theta = tl.load(TH)',
           '    prefix = tl.full((BLOCK,), 0., tl.float32)']
    for k in range(1,steps+1):
        lines.extend([f'    b_{k} = tl.full((BLOCK,), float("inf"), tl.float32)',
                      f'    o_{k} = tl.full((BLOCK,), -1, tl.int32)'])
    for i in range(steps):
        lines.append(f'    out_{i} = tl.full((BLOCK,), 0., tl.float32)')
    lines.extend([f'    for t in tl.range(0, {steps}, num_stages=1):',
                  '        prefix = prefix + tl.load(X + t * N + j, active, other=0.)',
                  '        g = tl.load(G + t * N + j, active, other=0.)',
                  f'        next_g = tl.load(G + (t+1) * N + j, active & (t+1 < {steps}), other=0.)',
                  '        adj = g - next_g'])
    for k in range(1,steps+1):
        lo='-float("inf")' if k==1 else f'b_{k-1}'
        low_o='-1' if k==1 else f'o_{k-1}'
        hi='float("inf")' if k==steps else f'b_{k+1}'
        hi_o='-1' if k==steps else f'o_{k+1}'
        lines.extend([
            f'        p_{k} = {float(k)!r} * theta - prefix',
            f'        n_{k} = p_{k} - 0.001',
            f'        hold_{k} = tl.maximum(b_{k}, n_{k})',
            f'        emit_{k} = tl.maximum({lo}, p_{k})',
            f'        candidate_{k} = tl.minimum(hold_{k}, emit_{k})',
            f'        nb_{k} = tl.minimum({hi}, candidate_{k})',
            f'        ho_{k} = tl.where(b_{k} >= n_{k}, o_{k}, t)',
            f'        eo_{k} = tl.where({lo} >= p_{k}, {low_o}, t)',
            f'        choose_hold_{k} = (hold_{k} < emit_{k}) | ((hold_{k} == emit_{k}) & (ho_{k} >= eo_{k}))',
            f'        co_{k} = tl.where(choose_hold_{k}, ho_{k}, eo_{k})',
            f'        choose_high_{k} = ({hi} < candidate_{k}) | (({hi} == candidate_{k}) & ({hi_o} >= co_{k}))',
            f'        no_{k} = tl.where(choose_high_{k}, {hi_o}, co_{k})',
            f'        w_{k} = tl.maximum(1. - tl.abs(tl.div_rn(nb_{k}, theta) - 0.5), 0.) * adj'])
    for i in range(steps):
        terms=[f'tl.where(no_{k} >= {i}, w_{k}, 0.)' for k in range(1,steps+1)]
        lines.append(f'        out_{i} = out_{i} + ('+' + '.join(terms)+')')
    for k in range(1,steps+1):
        lines.extend([f'        b_{k} = nb_{k}',f'        o_{k} = no_{k}'])
    for i in range(steps):
        lines.append(f'    tl.store(Y + {i} * N + j, out_{i}, active)')
    return '\n'.join(lines)+'\n'


def generated_source(steps):
    if steps not in (2, 3, 4, 7, 15):
        raise ValueError('Only T2, T3, T4, T7 and T15 are generated')
    return _generated_loop_source(steps) if steps==15 else _generated_unrolled_source(steps)


def _kernel(steps, *, remove_negative_cross_time=False, max_future_steps=None,
            channelwise=False, repeated=False, residual=False):
    key = (steps, remove_negative_cross_time, max_future_steps, channelwise, repeated, residual)
    if key in _KERNELS:
        return _KERNELS[key]
    import triton
    if remove_negative_cross_time or max_future_steps is not None or channelwise or repeated or residual:
        source = _generated_unrolled_source(steps, remove_negative_cross_time=remove_negative_cross_time,
                                            max_future_steps=max_future_steps, channelwise=channelwise,
                                            repeated=repeated, residual=residual)
    else:
        source = generated_source(steps)
    fingerprint=hashlib.sha256(source.encode()).hexdigest()[:16]
    name=f'_detection_density_t{steps}_v{_GENERATOR_VERSION}_{fingerprint}'
    default_cache=Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'sparse_snn'/'triton_density_sources'
    destination=Path(os.environ.get('SPARSE_SNN_TRITON_SOURCE_CACHE',default_cache))
    destination.mkdir(parents=True,exist_ok=True)
    path=destination/(name+'.py')
    if not path.exists() or path.read_text()!=source:
        # Atomic deterministic source cache; separate processes can generate
        # identical modules without exposing a partially written Python file.
        temporary=destination/(name+f'.{os.getpid()}.pending')
        temporary.write_text(source)
        temporary.replace(path)
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    _KERNELS[key]=module.kernel
    return module.kernel


def is_supported(currents, threshold):
    """Metadata-only eligibility; importing the optional package can fail."""
    if (currents.device.type != 'cuda' or currents.dtype != torch.float32
            or currents.shape[0] not in (2, 3, 4, 7, 15)):
        return False
    # T4 convolutional currents have shape [T, B, C, H, W].
    channelwise = (len(currents.shape) == 5 and currents.shape[0] == 4 and
                   tuple(threshold.shape) in ((currents.shape[2], 1, 1),
                                              (1, currents.shape[2], 1, 1)))
    if threshold.numel() != 1 and not channelwise:
        return False
    try:
        import triton
    except ImportError:
        return False
    return True


@torch.no_grad()
def triton_density_vjp(currents, threshold, output_gradient, *, remove_negative_cross_time=False,
                       max_future_steps=None):
    """Launch on eligible, already validated inputs; no hidden fallback.

    Explicit contiguity handles input views and stride-zero cotangents. The
    caller validates shape/device/dtype and preserves the old Torch path.
    """
    import triton
    x = currents.contiguous()
    g = output_gradient.contiguous()
    theta_dtype = torch.float32 if x.dtype == torch.bfloat16 else x.dtype
    theta = threshold.to(device=x.device, dtype=theta_dtype).contiguous()
    output = torch.empty_like(x)
    neurons = x.numel() // len(x)
    if neurons:
        channelwise = threshold.numel() != 1
        kernel = _kernel(len(x), remove_negative_cross_time=remove_negative_cross_time,
                         max_future_steps=max_future_steps, channelwise=channelwise)
        spatial_args = (x.shape[2], x.shape[3] * x.shape[4]) if channelwise else ()
        kernel[(triton.cdiv(neurons, 128),)](
            x, theta, g, output, neurons, 128, *spatial_args, num_warps=4,
            enable_fp_fusion=False)
    return output


def triton_density_repeated_t2_vjp(current, threshold, gradient):
    import triton

    gradient = gradient.contiguous()
    output = torch.empty_like(current)
    neurons = current.numel()
    _kernel(2, repeated=True)[(triton.cdiv(neurons, 128),)](
        current, threshold, gradient, output, neurons, 128, num_warps=4, enable_fp_fusion=False)
    return output


def triton_density_residual_vjp(residual, skip, threshold, gradient):
    import triton

    gradient = gradient.contiguous()
    skip_gradient = torch.empty_like(skip)
    residual_gradient = torch.empty_like(residual)
    steps = len(residual)
    neurons = residual.numel() // steps
    _kernel(steps, residual=True)[(triton.cdiv(neurons, 128),)](
        residual, threshold, gradient, skip_gradient, neurons, skip, residual_gradient,
        128, num_warps=4, enable_fp_fusion=False)
    return residual_gradient, skip_gradient
