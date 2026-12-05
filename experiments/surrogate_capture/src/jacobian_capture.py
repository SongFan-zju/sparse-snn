"""Observational, losslessly compressed local-Jacobian capture.

SNN: J[t,s]=d E[emitted_charge[t]]/d current[s], holding theta fixed.
Two stored factors are triangular phase density and integer boundary origin.
QCFS: a static input slope and a per-output threshold derivative, not a
temporal Jacobian. Hooks never replace a forward value or a backward gradient.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.conversion.qcfs_ecl_resnet18 import AuthorQCFS
from src.conversion.triangular_density_horizon import TriangularDensityHorizonSequence


def fixed_features(name, shape, seed, features):
    layer_seed = seed + int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little')
    rng = np.random.default_rng(layer_seed)
    count = int(np.prod(shape))
    return dict(shape=shape, indices=np.sort(rng.choice(count, min(features, count), replace=False)))


@torch.no_grad()
def trajectory_factors(currents, theta):
    """[T,N] currents -> [N,T(T+1)/2] density and signed int8 origin.

    Uses the actual horizon implementation's origin/tie convention. Pack
    (t,k) lexicographically for t=0..T-1, k=1..t+1. Inf boundaries have
    density zero. A boundary's derivative is -1 for input times <=origin.
    """
    T, count = currents.shape
    if not 1 <= T <= 127:
        raise ValueError('int8 origin requires 1<=T<=127')
    theta = torch.broadcast_to(theta, (count,))
    boundaries = currents.new_empty((0, count))
    origins = torch.empty((0, count), dtype=torch.int32, device=currents.device)
    inf = torch.full_like(theta[None], float('inf'))
    const = torch.full((1, count), -1, dtype=torch.int32, device=currents.device)
    total = torch.zeros_like(theta)
    all_density, all_origin = [], []
    for t, current in enumerate(currents):
        total = total + current
        padded = torch.cat((-inf, boundaries, inf, inf))
        lower, same, higher = padded[:t+1], padded[1:t+2], padded[2:t+3]
        levels = torch.arange(1, t+2, dtype=currents.dtype, device=currents.device)[:, None]
        positive = levels * theta - total
        negative = positive - 1e-3
        hold = torch.maximum(same, negative)
        emit = torch.maximum(lower, positive)
        candidate = torch.minimum(hold, emit)
        boundaries = torch.minimum(higher, candidate)
        old = torch.cat((const, origins, const, const))
        lo, eq, hi = old[:t+1], old[1:t+2], old[2:t+3]
        hold_origin = torch.where(same >= negative, eq, t)
        emit_origin = torch.where(lower >= positive, lo, t)
        choose_hold = (hold < emit) | ((hold == emit) & (hold_origin >= emit_origin))
        candidate_origin = torch.where(choose_hold, hold_origin, emit_origin)
        choose_higher = (higher < candidate) | ((higher == candidate) & (hi >= candidate_origin))
        origins = torch.where(choose_higher, hi, candidate_origin)
        all_density.append((1 - (boundaries / theta - .5).abs()).clamp_min(0))
        all_origin.append(origins.to(torch.int8))
    return torch.cat(all_density).T.contiguous(), torch.cat(all_origin).T.contiguous()


def reconstruct_jacobian(density, origin, T, *, split=False):
    """NumPy only: restore [N,T,T]; optionally return diagonal and off-diagonal.

    K[t,s]=sum_k density[t,k] * 1{s<=origin[t,k]}; J[t,s]=K[t,s]-K[t-1,s].
    This is the local charge Jacobian, not a network/parameter/loss Jacobian.
    """
    density, origin = np.asarray(density), np.asarray(origin)
    if density.shape != origin.shape or density.shape[-1] != T*(T+1)//2:
        raise ValueError('Invalid packed factor shapes')
    shape = density.shape[:-1]
    cumulative = np.zeros((*shape, T, T), dtype=density.dtype)
    offset = 0
    for t in range(T):
        end = offset + t + 1
        for s in range(t+1):
            cumulative[..., t, s] = np.where(origin[..., offset:end] >= s,
                density[..., offset:end], 0).sum(-1)
        offset = end
    J = cumulative.copy()
    J[..., 1:, :] -= cumulative[..., :-1, :]
    if not split:
        return J
    diagonal = np.zeros_like(J)
    i = np.arange(T)
    diagonal[..., i, i] = J[..., i, i]
    return diagonal, J - diagonal


def split_column_sum(J):
    """J=M+R: M=diag(J^T1), each column of R sums to zero.

    This differs from diag(J) plus the off-diagonal entries. R contains a
    diagonal adjustment as well as cross-time terms. R^T g depends only on
    the time-varying part of g; all temporal-constant adjoints are annihilated.
    """
    J = np.asarray(J)
    if J.ndim < 2 or J.shape[-1] != J.shape[-2]:
        raise ValueError('Expected square temporal Jacobians')
    M = np.zeros_like(J)
    i = np.arange(J.shape[-1])
    M[..., i, i] = J.sum(axis=-2)
    return M, J - M


def load_layer_step(path, layer, step):
    """Load one layer/step without loading the epoch or other layers."""
    import h5py
    with h5py.File(path, 'r') as file:
        group = file['layers'][layer]
        locations = group['offsets'][:]
        matches = np.flatnonzero(locations[:, 0] == step)
        if len(matches) != 1:
            raise KeyError(step)
        _, start, count, batch_slots = locations[matches[0]]
        record = {name: value[int(start):int(start+count)] for name, value in group.items()
                  if name not in ('offsets', 'feature_indices')}
        record.update(feature_indices=group['feature_indices'][:], batch_slots=int(batch_slots),
                      feature_shape=tuple(group.attrs['feature_shape']))
        context = file['steps'][f'{step:08d}']
        record.update(epoch=int(file.attrs['epoch']),global_step=step,layer=layer,
                      temporal_dimension=int(file.attrs['T']),kind=str(file.attrs['kind']),
                      full_batch_size=len(context['sample_ids']),
                      sample_ids=context['sample_ids'][:int(batch_slots)],
                      feature_coordinates=np.column_stack(np.unravel_index(
                          record['feature_indices'],record['feature_shape'])))
        for key in ('labels1','labels2'):
            if key in context: record[key]=context[key][:int(batch_slots)]
        for key in ('weights_before_update','mixing_lambda','augmentation','learning_rate',
                    'method_state_id','loss_scale','loss_reduction','gradient_accumulation',
                    'optimizer_update','optimizer_update_attempt','optimizer_update_applied',
                    'weights_after_update','captured_before_optimizer','split','cutmix_box'):
            if key in context.attrs: record[key]=context.attrs[key]
            if key in context: record[key]=context[key][:]
        if 'mix_sample_ids' in context:
            record['mix_sample_ids'] = context['mix_sample_ids'][:int(batch_slots)]
        for key in ('schema','trajectory_type','run_id','method','epoch','metadata'):
            if key in file.attrs: record[key]=file.attrs[key]
        if 'dtypes' in group.attrs:
            record['dtypes'] = str(group.attrs['dtypes'])
        if file.attrs['kind'] == 'snn_temporal':
            record['J_diagonal'], record['J_temporal'] = reconstruct_jacobian(
                record['density'], record['origin'], int(file.attrs['T']), split=True)
            record['M_column_sum'], record['J_redistribution'] = split_column_sum(
                record['J_diagonal'] + record['J_temporal'])
        return record


class JacobianCapture:
    schema = 'local_jacobian_v1'

    def __init__(self, model, root, *, stage, T, seed=2026100321,
                 examples=4, features=128, verify=True, node_type=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.stage, self.T, self.seed = stage, T, seed
        self.examples, self.features, self.verify = examples, features, verify
        self.kind = 'snn_temporal' if stage == 'snn' else 'qcfs_static'
        self.handles, self.selection, self.records = [], {}, {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='jacobian-h5')
        self.future = self.file = self.context = None
        self.worst_vjp_error = 0.
        self.layers = []
        cls = node_type or (TriangularDensityHorizonSequence if stage == 'snn' else AuthorQCFS)
        for name, node in model.named_modules():
            if isinstance(node, cls):
                key = name.removeprefix('source.')
                self.layers.append(key)
                self.handles.append(node.register_forward_hook(self._hook(key)))
        if not self.layers:
            raise ValueError('No supported neuron sites')

    def _hook(self, name):
        def capture(node, inputs, output):
            if self.context is None or not torch.is_grad_enabled():
                return
            x = inputs[0]
            T = self.T if self.stage == 'snn' else 1
            B = x.shape[0] // T
            shape = tuple(x.shape[1:])
            if name not in self.selection:
                self.selection[name] = fixed_features(name, shape, self.seed, self.features)
            select = self.selection[name]
            if select['shape'] != shape:
                raise ValueError('Neuron feature geometry changed')
            slots = min(self.examples, B)
            coords = torch.as_tensor(select['indices'], device=x.device)

            def sample(value):
                return value.detach().reshape(T, B, -1)[:, :slots, coords].reshape(T, -1)

            currents = sample(x)
            threshold = node.threshold if self.stage == 'snn' else node.thresh
            # Scalar or per-channel thresholds retain their broadcasting semantics.
            theta = torch.broadcast_to(threshold, (1, *shape)).reshape(-1)[coords].repeat(slots)
            record = dict(currents=currents, theta=theta.detach(), output=sample(output), slots=slots)
            if self.stage == 'snn':
                record['density'], record['origin'] = trajectory_factors(currents, theta)
            else:
                ratio = currents[0] / theta.detach()
                slope = ((ratio >= 0) & (ratio <= 1)).to(torch.uint8)
                record['input_slope'] = slope
                record['threshold_slope'] = output.detach().reshape(B, -1)[:slots, coords].reshape(-1) / theta.detach() - ratio * slope
            self.records[name] = record
            def grad_input(g):
                record['input_adjoint'] = sample(g)
            def grad_output(g):
                record['output_adjoint'] = sample(g)
            if not x.requires_grad or not output.requires_grad:
                raise RuntimeError('Captured training neuron is detached')
            x.register_hook(grad_input)
            output.register_hook(grad_output)
        return capture

    def start_epoch(self, epoch, *, root=None, attrs=None):
        import h5py
        if self.file is not None:
            raise RuntimeError('Previous capture shard is not closed')
        self.path = (root or self.root) / f'epoch_{epoch:04d}.h5.partial'
        if self.path.exists() or self.path.with_suffix('').exists():
            raise FileExistsError(self.path)
        self.file = h5py.File(self.path, 'w')
        self.file.attrs.update(schema=self.schema, kind=self.kind, epoch=epoch,
                               T=self.T if self.stage == 'snn' else 1, seed=self.seed,
                               compression='gzip level1 + shuffle; lossless', committed_steps=0)
        if attrs:
            self.file.attrs.update(attrs)
        self.file.create_group('layers')
        self.file.create_group('steps')
        self.epoch_steps = self.epoch_trajectories = 0

    def begin_step(self, **context):
        if self.context is not None:
            raise RuntimeError('Previous step was not closed')
        self.context = context
        self.records = {}

    def end_step(self):
        if set(self.records) != set(self.layers):
            raise RuntimeError('Missing or duplicated neuron sites')
        payload = {}
        worst = 0.
        for name, record in self.records.items():
            for key in ('input_adjoint', 'output_adjoint'):
                if key not in record:
                    raise RuntimeError(f'Missing backward hook {name}: {key}')
            arrays = {}
            for key, value in record.items():
                if isinstance(value, torch.Tensor):
                    value = value.detach().cpu().numpy()
                    arrays[key] = value if key in ('density', 'origin') else value.T.copy()
            if self.verify:
                if self.stage == 'snn':
                    J = reconstruct_jacobian(arrays['density'], arrays['origin'], self.T)
                    expected = np.einsum('nts,nt->ns', J, arrays['output_adjoint'])
                else:
                    expected = arrays['input_slope'][:, None] * arrays['output_adjoint']
                actual = arrays['input_adjoint']
                err = float(np.max(np.abs(expected-actual)))
                worst = max(worst, err)
                if not np.allclose(expected, actual, rtol=5e-4, atol=2e-6):
                    raise RuntimeError(f'Saved J does not reconstruct actual training VJP: {name}, {err}')
            arrays['theta'] = arrays['theta'].reshape(-1, 1)
            if self.stage == 'qcfs':
                arrays['input_slope'] = arrays['input_slope'].reshape(-1, 1)
                arrays['threshold_slope'] = arrays['threshold_slope'].reshape(-1, 1)
            payload[name] = dict(arrays=arrays, slots=record['slots'], selection=self.selection[name])
        if self.future is not None:
            self.future.result()
        context = self.context
        self.future = self.pool.submit(self._append, payload, context, worst)
        self.worst_vjp_error = max(self.worst_vjp_error, worst)
        self.epoch_steps += 1
        self.epoch_trajectories += sum(len(r['arrays']['theta']) for r in payload.values())
        self.context, self.records = None, {}

    def _append(self, payload, context, error):
        def append(group, name, rows):
            rows = np.ascontiguousarray(rows)
            if name not in group:
                group.create_dataset(name, shape=(0, *rows.shape[1:]), maxshape=(None, *rows.shape[1:]),
                    dtype=rows.dtype, chunks=(min(max(1, len(rows)), 1024), *rows.shape[1:]),
                    compression='gzip', compression_opts=1, shuffle=True)
            dset = group[name]
            offset = len(dset)
            dset.resize(offset+len(rows), axis=0)
            dset[offset:] = rows
            return offset
        for name, record in payload.items():
            group = self.file['layers'].require_group(name)
            if 'feature_indices' not in group:
                group.create_dataset('feature_indices', data=record['selection']['indices'].astype(np.int32))
                group.attrs['feature_shape'] = record['selection']['shape']
            if 'dtypes' in record:
                dtypes = json.dumps(record['dtypes'], sort_keys=True)
                if 'dtypes' in group.attrs and group.attrs['dtypes'] != dtypes:
                    raise RuntimeError('Neuron compute precision changed within a shard')
                group.attrs['dtypes'] = dtypes
            count = len(record['arrays']['theta'])
            start = len(group['theta']) if 'theta' in group else 0
            for key, rows in record['arrays'].items():
                if rows.ndim == 1:
                    rows = rows[:, None]
                if len(rows) != count:
                    raise RuntimeError('Captured array geometry mismatch')
                append(group, key, rows)
            append(group, 'offsets', np.array([[context['step'], start, count, record['slots']]], dtype=np.int64))
        group = self.file['steps'].create_group(f"{context['step']:08d}")
        for key, value in context.items():
            if key == 'cutmix_box':
                group.attrs[key] = value
            elif isinstance(value, (np.ndarray, list, tuple)):
                group.create_dataset(key, data=np.asarray(value))
            else:
                group.attrs[key] = value
        group.attrs['maximum_reconstructed_vjp_error'] = error
        self.file.attrs.modify('committed_steps', int(self.file.attrs['committed_steps'])+1)
        self.file.flush()

    def finish_epoch(self):
        if self.context is not None:
            raise RuntimeError('Cannot finalize an incomplete backward capture')
        if self.future is not None:
            self.future.result()
            self.future = None
        self.file.attrs['complete'] = True
        self.file.attrs['trajectories'] = self.epoch_trajectories
        self.file.close()
        self.file = None
        target = self.path.with_suffix('')
        self.path.replace(target)
        return dict(path=str(target), bytes=target.stat().st_size, steps=self.epoch_steps,
                    sampled_trajectories=self.epoch_trajectories,
                    maximum_reconstructed_vjp_error=self.worst_vjp_error)

    def close(self):
        if self.future is not None:
            self.future.result()
        if self.file is not None:
            self.file.close()
            self.file = None
        self.pool.shutdown(wait=True)
        for handle in self.handles:
            handle.remove()
