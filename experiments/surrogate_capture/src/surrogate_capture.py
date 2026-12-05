"""Sample actual task VJPs and signed ECL state at the neuron boundary."""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import torch
from torch.nn import functional as F

from src.conversion.paper_surrogates import _SignedPaperSequence, surrogate_state
from src.data import normalize
from src.jacobian_capture import JacobianCapture, fixed_features
from src.runtime import restore_rng, rng_state, save


class SampledTrajectory:
    def __init__(self, current, threshold, T, selection, slots, scale):
        self.T, self.slots, self.scale = T, slots, scale
        self.shape = tuple(current.shape[1:])
        self.batch = current.shape[0] // T
        self.indices = tuple(torch.as_tensor(i, device=current.device) for i in
                             np.unravel_index(selection['indices'], self.shape))
        self.arrays, self.steps, self.dtypes = {}, {}, {}
        self.threshold = self.sample_step(threshold)
        self.dtypes['theta'] = str(self.threshold.dtype)
        self.arrays['theta'] = self.threshold.float()
        self.boundary('currents', current)

    def sample_step(self, value):
        view = torch.broadcast_to(value.detach(), (self.batch, *self.shape))
        return view[(slice(self.slots), *self.indices)].reshape(-1)

    def boundary(self, key, value, *, scaled=False):
        self.dtypes[key] = str(value.dtype)
        view = value.detach().unflatten(0, (self.T, self.batch))
        sample = view[(slice(None), slice(self.slots), *self.indices)].flatten(1).T
        self.arrays[key] = sample.float() / self.scale if scaled else sample.float()

    def store(self, key, value):
        self.dtypes.setdefault(key, str(value.dtype))
        self.steps.setdefault(key, []).append(self.sample_step(value))

    def before_step(self, membrane, count):
        if not self.steps:
            self.dtypes.update(initial_membrane=str(membrane.dtype), initial_count=str(count.dtype))
            self.arrays['initial_membrane'] = self.sample_step(membrane).float()
            self.arrays['initial_count'] = self.sample_step(count).int()
        self.store('count_before', count)

    def __call__(self, membrane, gate, event, positive, negative, derivative):
        self.store('pre_reset_membrane', membrane)
        self.store('negative_gate', gate)
        self.store('spike', event)
        self.store('positive_branch_active', positive != 0)
        self.store('negative_branch_active', gate & (negative != 0))
        for key, slope in (('positive_spike_slope', positive), ('negative_spike_slope', negative)):
            sampled_slope = self.sample_step(slope) / self.threshold
            self.dtypes.setdefault(key, str(sampled_slope.dtype))
            self.steps.setdefault(key, []).append(sampled_slope)
        self.store('effective_spike_slope', derivative)

    def after_step(self, membrane, count):
        self.store('post_reset_membrane', membrane)
        self.store('count_after', count)

    def pack(self, selection):
        for key, values in self.steps.items():
            if len(values) != self.T:
                raise RuntimeError(f'Incomplete trajectory for {key}')
            time_series = torch.stack(values, dim=1)
            if key in ('count_before','count_after','spike'):
                time_series = time_series.to(torch.int32)
            elif time_series.is_floating_point():
                time_series = time_series.float()
            self.arrays[key] = time_series
        if {'input_adjoint','output_adjoint'} - self.arrays.keys():
            raise RuntimeError('Missing task-loss gradient at a neuron boundary')
        arrays = {key: value.detach().cpu().numpy() for key, value in self.arrays.items()}
        return dict(arrays=arrays, slots=self.slots, selection=selection, dtypes=self.dtypes)


class SurrogateCapture(JacobianCapture):
    schema = 'signed_surrogate_trajectory_v1'

    def __init__(self, model, root, *, cfg, inputs, code_version, settings, resume_epoch=None):
        self.model, self.settings = model, settings
        self.registry = Path(root)/'method_states.json'
        self.metadata_file = Path(root)/'run.json'
        super().__init__(model, root, stage='snn', T=cfg['timesteps'], seed=cfg['seed'],
                         examples=settings['examples'], features=settings['features'],
                         node_type=_SignedPaperSequence, verify=False)
        self.kind = 'snn_surrogate'
        self.nodes = {}
        for name, node in model.named_modules():
            if isinstance(node, _SignedPaperSequence):
                key = name.removeprefix('source.')
                self.nodes[key] = node
                self.handles.append(node.register_forward_pre_hook(self._pre_hook(key)))
        self.probes = self.root/'probes'
        self.probes.mkdir(exist_ok=True)
        self.states = json.loads(self.registry.read_text()) if self.registry.exists() else {}
        if resume_epoch is not None:
            self.metadata = json.loads(self.metadata_file.read_text())
            self._recover(resume_epoch)
        else:
            self.metadata = dict(run_id=uuid.uuid4().hex, recipe=cfg, inputs=inputs,
                                 code_version=code_version, sampling=settings, schema=self.schema,
                                 hard_rule=dict(initial_membrane_fraction=.5, initial_count=0,
                                                positive='u > theta', negative='u <= -epsilon and count >= 1',
                                                epsilon=.001, reset='v = u - y', leak=1.,
                                                count_rule='c = c + signed_spike',
                                                reset_detach=False, gate_differentiable=False))
            save(self.metadata_file, self.metadata, json_format=True)
        self.state_id = None

    def _recover(self, last_epoch):
        for root in (self.root, self.probes):
            stale = [path for path in root.glob('epoch_*.h5*')
                     if path.suffix == '.partial' or int(path.name.split('.')[0][6:]) > last_epoch]
            if stale:
                quarantine = root/'interrupted'/uuid.uuid4().hex
                quarantine.mkdir(parents=True)
                for path in stale:
                    path.replace(quarantine/path.name)

    def _pre_hook(self, name):
        def prepare(node, inputs):
            if self.context is None:
                return
            if name in self.records:
                raise RuntimeError(f'Multiple calls to captured neuron site {name}')
            current = inputs[0]
            shape = tuple(current.shape[1:])
            if name not in self.selection:
                self.selection[name] = fixed_features(name, shape, self.seed, self.features)
            selection = self.selection[name]
            if shape != selection['shape']:
                raise ValueError(f'Neuron feature shape changed at {name}')
            slots = min(self.examples, current.shape[0] // self.T)
            if not current.requires_grad:
                raise RuntimeError(f'Captured current is detached at {name}')
            record = SampledTrajectory(current, node.threshold, self.T, selection, slots,
                                       self.context['loss_scale'])
            self.records[name] = node.trace_observer = record
        return prepare

    def _hook(self, name):
        def capture(node, inputs, output):
            record = node.trace_observer
            if record is None:
                return
            node.trace_observer = None
            record.boundary('output', output)
            def output_gradient(grad):
                record.boundary('output_adjoint', grad, scaled=True)
            def input_gradient(grad):
                record.boundary('input_adjoint', grad, scaled=True)
            output.register_hook(output_gradient)
            inputs[0].register_hook(input_gradient)
        return capture

    def start_epoch(self, epoch, *, probe=False):
        self.active_epoch, self.is_probe = epoch, probe
        self.trajectory_type = 'probe' if probe else 'train'
        self.state_id = None
        self.epoch_steps, self.epoch_trajectories = 0, 0

    def wants(self, step):
        return step == 1 or step % self.settings['every'] == 0

    def begin_step(self, **context):
        state = surrogate_state(self.model)
        encoded = json.dumps(state, sort_keys=True, separators=(',', ':'))
        self.state_id = hashlib.sha256(encoded.encode()).hexdigest()
        if self.state_id not in self.states:
            self.states[self.state_id] = state
            save(self.registry, self.states, json_format=True)
        if self.file is None:
            super().start_epoch(self.active_epoch, root=self.probes if self.is_probe else self.root,
                attrs=dict(trajectory_type=self.trajectory_type, run_id=self.metadata['run_id'],
                           method=self.metadata['recipe']['method'],
                           metadata=json.dumps(self.metadata, sort_keys=True)))
        context.update(method_state_id=self.state_id, captured_before_optimizer=True)
        super().begin_step(**context)

    def end_step(self):
        if set(self.records) != set(self.layers):
            raise RuntimeError('Missing or duplicated neuron sites')
        payload = {key: record.pack(self.selection[key]) for key, record in self.records.items()}
        if self.future is not None:
            self.future.result()
        self.future = self.pool.submit(self._append, payload, self.context, 0.)
        self.epoch_steps += 1
        self.epoch_trajectories += sum(len(record['arrays']['theta']) for record in payload.values())
        self.context, self.records = None, {}

    def finish_epoch(self):
        if self.file is None:
            return dict(steps=0, bytes=0, sampled_trajectories=0)
        report = super().finish_epoch()
        report.pop('maximum_reconstructed_vjp_error')
        return report

    def close(self):
        for node in self.nodes.values():
            node.trace_observer = None
        super().close()

    def run_probe(self, raw, labels, device, epoch, step, streams, autocast=None, *, optimizer_updates=0):
        path = self.root/'probe_input.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                ids, images, targets = (data[key] for key in ('sample_ids','images','targets'))
        else:
            rng = np.random.default_rng(self.seed + 3079)
            ids = rng.choice(len(raw), self.settings['probe_examples'], replace=False)
            images = normalize(raw[ids], self.metadata['recipe']['dataset']).numpy()
            targets = labels[ids]
            temporary = path.with_suffix('.partial')
            with temporary.open('wb') as handle:
                np.savez_compressed(handle, sample_ids=ids, images=images, targets=targets)
            temporary.replace(path)
        previous_modes = {node: node.training for node in self.model.modules()}
        random_state = rng_state(streams)
        self.start_epoch(epoch, probe=True)
        self.model.eval()
        try:
            inputs = torch.from_numpy(images).to(device).requires_grad_()
            targets_tensor = torch.from_numpy(targets).to(device)
            self.begin_step(step=step, sample_ids=ids, labels1=targets, labels2=targets,
                mixing_lambda=1., augmentation='fixed_normalization', split='train',
                weights_before_update=optimizer_updates, loss_reduction='mean cross entropy',
                gradient_accumulation=1, loss_scale=1., optimizer_update=False)
            with (autocast() if autocast is not None else nullcontext()):
                loss = F.cross_entropy(self.model(inputs), targets_tensor)
            torch.autograd.grad(loss, inputs)
            self.end_step()
            return self.finish_epoch()
        finally:
            for node, was_training in previous_modes.items():
                node.training = was_training
            restore_rng(random_state, streams)
