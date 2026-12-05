"""Replay charge VJPs and paired time-shift perturbations on CPU or CUDA."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.conversion.general_phase_adjoint import TriangularHorizonSequence
from src.conversion.paper_surrogates import AdaLiSequence, DSpikeSequence, PAPER_SURROGATES, adali_widths
from src.conversion.qcfs_ecl_resnet18 import DualThresholdSequence
from src.conversion.triangular_density_horizon import TriangularDensityHorizonSequence
from src.jacobian_capture import load_layer_step
from src.runtime import digest


METHODS = ('adali', 'dspike', 'triangular', 'J')


def registry_for(shard):
    shard = Path(shard)
    candidates = (shard.parent/'method_states.json', shard.parent.parent/'method_states.json')
    return next((p for p in candidates if p.is_file()), candidates[0])


def read_trace(path, layer=None, step=None):
    path = Path(path)
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as archive:
            record = {k:v.item() if v.ndim == 0 else v for k,v in archive.items()}
    elif path.suffix == '.h5':
        if layer is None or step is None:
            raise ValueError('HDF5 input needs --layer and --step')
        record = load_layer_step(path, layer, step)
    else:
        raise ValueError('Expected a completed HDF5 shard or an archive NPZ')
    if record.get('kind') not in ('snn_temporal', 'snn_surrogate'):
        raise ValueError('Expected temporal SNN records')
    record['source'] = str(path.resolve())
    record['source_sha256'] = digest(path)
    if record['kind'] == 'snn_surrogate':
        registry = registry_for(path)
        if not registry.is_file():
            raise FileNotFoundError(f'Missing recorded method state registry {registry}')
        record['native_state'] = lookup_layer(json.loads(registry.read_text())[record['method_state_id']],
                                             str(record['layer']))
        record['native_parameter_source'] = f'{registry.resolve()}#{record["method_state_id"]}'
    return record


def lookup_layer(snapshot, layer):
    key = layer if layer in snapshot['layers'] else f'source.{layer}'
    return snapshot['states'][snapshot['layers'][key]]


def state_from_file(path, layer, step=None):
    path = Path(path)
    if path.suffix in ('.h5', '.npz'):
        if step is None and path.suffix == '.h5':
            import h5py
            with h5py.File(path, 'r') as file:
                ids = {g.attrs['method_state_id'] for g in file['steps'].values()}
            if len(ids) != 1:
                raise ValueError(f'{path} needs an explicit state step')
            snapshot_id = ids.pop()
            registry = registry_for(path)
            snapshot = json.loads(registry.read_text())[snapshot_id]
            return lookup_layer(snapshot, layer), f'{registry.resolve()}#{snapshot_id}'
        trace = read_trace(path, layer, step)
        return trace['native_state'], trace['native_parameter_source']
    if path.suffix == '.pt':
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        if 'surrogate_state' not in checkpoint:
            raise ValueError(f'{path} has no saved adaptive backward state')
        return lookup_layer(checkpoint['surrogate_state'], layer), f'{path.resolve()}#epoch{checkpoint["epoch"]}'
    raise ValueError('State source must be a captured shard or a trusted full checkpoint')


def scheduled_state(method, epoch, epochs):
    if method == 'dspike':
        return dict(method=method, temperature=1.), 'explicit counterfactual: fixed configured temperature 1'
    left, right = adali_widths(max(1, epoch), epochs)
    return dict(method=method, left=left, right=right, alpha=.5, beta=.5), (
        f'explicit counterfactual: deterministic log schedule at epoch {max(1, epoch)}/{epochs}')


def trace_tensors(record, limit=None):
    dtypes = json.loads(record.get('dtypes', '{}'))

    def tensor(name):
        return torch.tensor(record[name][:limit], dtype=getattr(torch, dtypes.get(name,'float32').split('.')[-1]))

    current, theta = tensor('currents').T, tensor('theta').reshape(-1)
    initial = tensor('initial_membrane').reshape(-1) if 'initial_membrane' in record else theta * .5
    count = tensor('initial_count').reshape(-1) if 'initial_count' in record else torch.zeros_like(current[0])
    return current, theta, (initial, count)


@torch.no_grad()
def hard_trace(current, theta, initial):
    module = DualThresholdSequence(theta, len(current), signed=True)
    state = initial
    observed = {k:[] for k in ('output','spike','pre_reset_membrane','post_reset_membrane',
                               'count_before','count_after','negative_gate')}
    for item in current:
        membrane, count = state
        before = membrane + item
        gate = count >= 1
        spike = (before > theta).to(item.dtype) - ((before <= -1e-3) & gate).to(item.dtype)
        charge, state = module.advance(item, state)
        for key, value in zip(observed, (charge, spike, before, state[0], count, state[1], gate)):
            observed[key].append(value)
    return {key:torch.stack(values) for key,values in observed.items()}


def local_module(method, theta, T, state=None):
    if method == 'adali':
        node = AdaLiSequence(theta, T)
        node.parameters_for_slope = (state['left'], state['right'], state['alpha'], state['beta'])
        return node
    if method == 'dspike':
        return DSpikeSequence(theta, T, temperature=state['temperature'])
    if method == 'triangular':
        return TriangularHorizonSequence(theta, T)
    if method == 'J':
        return TriangularDensityHorizonSequence(theta, T)
    raise ValueError(method)


def local_vjp(method, currents, theta, initial, g, *, parameters=None, matrix=False, scale=1.):
    if method in PAPER_SURROGATES and (parameters is None or parameters['method'] != method):
        raise ValueError(f'Need actual or explicitly configured {method} state')
    module = local_module(method, theta, len(currents), parameters)
    x = currents.detach().clone().requires_grad_()
    if method in PAPER_SURROGATES:
        state = initial
        parts = []
        for item in x:
            output, state = module.advance(item, state)
            parts.append(output)
        y = torch.stack(parts)
    else:
        if not torch.equal(initial[0], theta*.5) or torch.count_nonzero(initial[1]):
            raise ValueError(f'{method} requires its training forward initial state u0=theta/2, c0=0')
        y = module(x)
    h, = torch.autograd.grad(y, x, (g * scale).to(y.dtype), retain_graph=matrix)
    B = None
    if matrix:
        rows = []
        for t in range(len(x)):
            basis = torch.zeros_like(y)
            basis[t] = 1
            row, = torch.autograd.grad(y, x, basis, retain_graph=t + 1 < len(x))
            rows.append(row.float().T)
        B = torch.stack(rows, dim=1)
    return y.detach(), h.float()/scale, B


def errors(candidate, expected):
    residual = candidate - expected
    if not bool(torch.isfinite(residual).all()):
        return dict(max_abs=None, relative_l2=None, nonfinite=int((~torch.isfinite(residual)).sum()))
    norm = torch.linalg.vector_norm(expected.double())
    return dict(max_abs=float(residual.abs().max()),
                relative_l2=float(torch.linalg.vector_norm(residual.double())/max(float(norm), 1e-30)))


def trajectory_ids(record, limit=None):
    n = len(record['theta'][:limit])
    features = np.asarray(record['feature_indices'])
    slots, f = np.divmod(np.arange(n), len(features))
    ids = np.asarray(record['sample_ids'])[slots]
    run = record.get('run_id') or record['source_sha256']
    return np.asarray([f'{run}/{record.get("trajectory_type","train")}/e{record["epoch"]}/'
                       f'step{record["global_step"]}/{record["layer"]}/b{b}/sample{s}/f{i}'
                       for b,s,i in zip(slots,ids,features[f])])


def compare_trace(record, states, *, matrix=False, limit=None):
    x, theta, initial = trace_tensors(record, limit)
    g = torch.from_numpy(np.asarray(record['output_adjoint'][:limit], dtype=np.float32)).T
    recorded_h = torch.from_numpy(np.asarray(record['input_adjoint'][:limit], dtype=np.float32)).T
    hard = hard_trace(x, theta, initial)
    hard_checks = {k:bool(torch.equal(v.T.float(), torch.from_numpy(record[k][:limit]).float()))
                   for k,v in hard.items() if k in record}
    if not all(hard_checks.values()):
        raise ValueError(f'Hard trajectory differs from captured data: {hard_checks}')
    arrays = dict(trajectory_id=trajectory_ids(record, limit), currents=x.T.float().numpy(),
                  theta=theta.float().numpy(), initial_membrane=initial[0].float().numpy(),
                  initial_count=initial[1].float().numpy(), output=hard['output'].T.float().numpy(),
                  spike=hard['spike'].T.int().numpy(), output_adjoint=g.T.numpy(),
                  native_input_adjoint=recorded_h.T.numpy())
    summary = dict(axes='B[trajectory,output_time,input_time]', units='charge / input current',
                   hard_replay=hard_checks, source=record['source'], source_sha256=record['source_sha256'],
                   native={}, shared_trace={}, shared_trace_compute_dtype='float32')
    native = record.get('method', 'J')
    options = dict(states)
    if 'native_state' in record and native not in options:
        options[native] = record['native_state'], record['native_parameter_source']
    scale = float(record.get('loss_scale', 1.))
    share_in_native_precision = x.dtype == theta.dtype == torch.float32 and scale == 1.
    shared_x, shared_theta = x.float(), theta.float()
    shared_initial = tuple(value.float() for value in initial)

    def native_result(h, B, provenance):
        arrays['native_replayed_h'] = h.T.numpy()
        summary['native'] = dict(method=native, source=provenance, loss_scale=scale,
                                 h_replay_vs_recorded=errors(h, recorded_h))
        if B is not None:
            arrays['native_B'] = B.numpy()
            summary['native']['B_transpose_g_vs_recorded'] = errors(
                torch.einsum('ntj,tn->jn', B, g), recorded_h)

    for method in METHODS:
        parameter, provenance = options.get(method, (None, 'fixed repository rule'))
        if method in PAPER_SURROGATES and parameter is None:
            summary['shared_trace'][method] = dict(status='missing', reason='No method state for this epoch and layer')
            continue
        y, h, B = local_vjp(method, shared_x, shared_theta, shared_initial, g,
                            parameters=parameter, matrix=matrix)
        if not torch.equal(y, hard['output']):
            raise ValueError(f'{method} changed the hard output on the shared trace')
        arrays[f'shared_trace_{method}_h'] = h.T.numpy()
        entry = dict(status='available', source=provenance, parameters=parameter)
        if B is not None:
            arrays[f'shared_trace_{method}_B'] = B.numpy()
            approx = torch.einsum('ntj,tn->jn', B, g)
            entry['B_transpose_g_vs_VJP'] = errors(approx, h)
        summary['shared_trace'][method] = entry
        if method == native and share_in_native_precision and (
                'native_state' not in record or parameter == record['native_state']):
            native_result(h, B, record.get('native_parameter_source', provenance))
    if not summary['native'] and 'native_state' in record:
        _, h, B = local_vjp(native, x, theta, initial, g, parameters=record['native_state'],
                            matrix=matrix, scale=scale)
        native_result(h, B, record['native_parameter_source'])
    return arrays, summary


def figure3(record, arrays, alpha):
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError('alpha must be finite and positive')
    x, theta, initial = trace_tensors(record, len(arrays['theta']))
    x, theta = x.float(), theta.float()
    initial = tuple(value.float() for value in initial)
    if len(x) < 2:
        raise ValueError('Adjacent perturbations require T >= 2')
    g = torch.from_numpy(arrays['output_adjoint']).T
    rows = []
    for j in range(len(x)-1):
        delta = torch.zeros_like(x)
        delta[j], delta[j+1] = alpha*theta, -alpha*theta
        plus, minus = (hard_trace(x+sign*delta, theta, initial) for sign in (1, -1))
        count_difference = plus['count_after'] != minus['count_after']
        observed = (g * (plus['output'] - minus['output'])).sum(dim=0)
        time = torch.arange(len(x))[:, None]
        first = torch.where(count_difference, time, len(x)).amin(dim=0)
        recovery = torch.where(~count_difference & (time > first), time, len(x)).amin(dim=0)
        delay = torch.where(recovery < len(x), recovery-first, -1)
        values = dict(trajectory_id=arrays['trajectory_id'], j=np.full(len(theta),j,dtype=np.int32),
                      observed=observed.numpy(), equal_final_net_count=(~count_difference[-1]).numpy(),
                      compensation_delay_steps=delay.numpy(), delta_current=delta[j].float().numpy())
        for method in METHODS:
            key = f'shared_trace_{method}_h'
            if key in arrays:
                values[f'predicted_{method}'] = (2 * torch.from_numpy(arrays[key]) * delta.T.float()).sum(1).numpy()
        rows.append(values)
    return {key:np.concatenate([row[key] for row in rows]) for key in rows[0]}
