"""Exact, opt-in CIFAR KD targets shared between matched training runs."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import torch


class TeacherTargetCache:
    def __init__(self, root, cfg, teacher_cfg, teacher_digest, raw, labels, device):
        data_digest = hashlib.sha256(memoryview(raw))
        data_digest.update(memoryview(labels))
        source = Path(__file__).resolve().parent
        signature = {
            'format': 1,
            'dataset': data_digest.hexdigest(),
            'teacher': teacher_digest,
            'architecture': teacher_cfg['architecture'],
            'base_width': teacher_cfg['base_width'],
            'dataset_name': cfg['dataset'],
            'seed': cfg['seed'],
            'temperature': cfg['temperature'],
            'batch_size': cfg['batch_size'],
            'teacher_chunk': cfg['teacher_chunk'],
            'augmentation': cfg.get('augmentation') or 'mixup_cutmix',
            'torch': str(torch.__version__),
            'numpy': np.__version__,
            'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(),
            'device': (device.type, torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device))
                      if device.type == 'cuda' else (device.type, torch.get_num_threads()),
            'deterministic': torch.are_deterministic_algorithms_enabled(),
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'tf32': (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32),
            'matmul_precision': torch.get_float32_matmul_precision(),
            'cublas_workspace': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'code': {str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in [source/'data.py', source/'training.py', *sorted((source/'models').glob('*.py'))]},
        }
        encoded = json.dumps(signature, sort_keys=True)
        self.key = hashlib.sha256(encoded.encode()).hexdigest()
        self.root = Path(root) / self.key
        self.root.mkdir(parents=True, exist_ok=True)
        self.mixed = signature['augmentation'] != 'crop_flip'

    @contextmanager
    def epoch(self, epoch, count, batch_size):
        shard = self.root / f'epoch{epoch:04d}.npz'
        batches = (count + batch_size - 1) // batch_size
        with shard.with_suffix('.lock').open('a') as lock:
            cached = None
            previous = None
            try:
                if shard.is_file():
                    previous = shard.stat().st_ino
                    with np.load(shard, allow_pickle=False) as data:
                        targets, tags = data['targets'], data['tags']
                    if (targets.shape == (count, 100) and targets.dtype == np.float32
                            and tags.shape == (batches,) and tags.dtype == 'S64'):
                        cached = (targets, tags)
            except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                pass
            writer = False
            if cached is None:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    writer = not shard.exists() or shard.stat().st_ino == previous
                except BlockingIOError:
                    pass
            session = _EpochTargets(shard, count, batches, cached, writer, self.mixed)
            yield session


class _EpochTargets:
    def __init__(self, path, count, batches, cached, writer, mixed):
        self.path = path
        self.cached = cached
        self.mixed = mixed
        self.targets = np.empty((count, 100), dtype=np.float32) if writer else None
        self.tags = np.zeros(batches, dtype='S64') if writer else None
        self.hits = self.online = 0

    def tag(self, chosen, streams):
        key = hashlib.sha256(chosen.tobytes())
        key.update(streams['augment'].get_state().numpy().tobytes())
        if self.mixed:
            key.update(json.dumps(streams['mix'].bit_generator.state, sort_keys=True).encode())
        return key.hexdigest().encode('ascii')

    def lookup(self, step, offset, size, tag, device):
        if self.cached is not None:
            targets, tags = self.cached
            if tags[step] == tag:
                self.hits += 1
                return torch.from_numpy(targets[offset:offset + size]).to(device)
        self.online += 1
        return None

    def store(self, step, offset, tag, probabilities):
        if self.targets is not None and probabilities.dtype == torch.float32:
            self.targets[offset:offset + len(probabilities)] = probabilities.detach().cpu().numpy()
            self.tags[step] = tag

    def finish(self):
        published = self.tags is not None and bool(np.all(self.tags != b''))
        if published:
            with NamedTemporaryFile(dir=self.path.parent, prefix='.pending-', delete=False) as handle:
                tmp = Path(handle.name)
                try:
                    np.savez(handle, targets=self.targets, tags=self.tags)
                    handle.flush()
                    tmp.replace(self.path)
                finally:
                    tmp.unlink(missing_ok=True)
        return dict(teacher_cache_hit_batches=self.hits, teacher_online_batches=self.online,
                    teacher_cache_epoch_written=published)
