"""Overlap the existing KD teacher with the student forward on a second CUDA device."""
from concurrent.futures import ThreadPoolExecutor

import torch


class TeacherStream:
    def __init__(self, device):
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.device)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))

    def submit(self, inputs, targets, *, bf16):
        with torch.cuda.stream(self.stream), torch.no_grad(), torch.autocast(
                'cuda', dtype=torch.bfloat16, enabled=bf16):
            return targets(inputs.to(self.device, non_blocking=True))

    def receive(self, targets, student_device):
        # Targets are small. Stage through host memory to avoid dependencies on
        # CUDA peer-copy paths between devices.
        self.stream.synchronize()
        return tuple(t.cpu().to(student_device) if t is not None else None for t in targets)

    def _host_targets(self, inputs, targets, bf16):
        device_targets = self.submit(inputs, targets, bf16=bf16)
        with torch.cuda.stream(self.stream):
            host_targets = []
            for target in device_targets:
                host = None
                if target is not None:
                    host = torch.empty_like(target, device='cpu', pin_memory=True)
                    host.copy_(target, non_blocking=True)
                host_targets.append(host)
            self.stream.synchronize()
        return tuple(host_targets)

    def prefetch(self, batches, targets, *, bf16):
        """Submit at most one batch in advance, in the original loader order."""
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='imagenet-teacher') as worker:
            pending = None
            for batch in batches:
                ready = worker.submit(self._host_targets, batch[0], targets, bf16)
                if pending is not None:
                    yield pending
                pending = batch, ready
            if pending is not None:
                yield pending

    @staticmethod
    def receive_prefetched(pending, student_device):
        return tuple(value.to(student_device, non_blocking=True) if value is not None else None
                     for value in pending.result())
