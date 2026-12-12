"""Single-host DDP for ImageNet SNN training with exact sample accounting."""
from dataclasses import dataclass
from datetime import timedelta
import os

import torch
from torch import distributed as dist


class EpochBatchShard:
    """Split each global batch into disjoint rank batches without padding."""

    def __init__(self, order, batch_per_rank, rank, world_size):
        if len(order) < world_size or batch_per_rank < 2:
            raise ValueError('DDP needs at least one sample per rank and batch-per-rank >= 2')
        self.order = order
        self.rank = rank
        self.world_size = world_size
        size = batch_per_rank * world_size
        ends = list(range(size, len(order), size)) + [len(order)]
        if len(ends) > 1 and ends[-1] - ends[-2] < world_size:
            # Move enough samples from the penultimate batch to keep all ranks active.
            ends[-2] = ends[-1] - world_size
        self.boundaries = tuple(zip([0, *ends[:-1]], ends))

    def __len__(self):
        return len(self.boundaries)

    def __iter__(self):
        for low, high in self.boundaries:
            yield self.order[low+self.rank:high:self.world_size].tolist()

    def global_count(self, step):
        low, high = self.boundaries[step]
        return high - low


@dataclass(frozen=True)
class ImageNetRanks:
    rank: int = 0
    world_size: int = 1

    @classmethod
    def initialize(cls):
        world_size = int(os.environ.get('WORLD_SIZE', '1'))
        if world_size == 1:
            return cls()
        rank = int(os.environ['RANK'])
        if rank != int(os.environ['LOCAL_RANK']):
            raise ValueError('This runner supports single-host DDP')
        torch.cuda.set_device(rank)
        dist.init_process_group('nccl', timeout=timedelta(minutes=45))
        return cls(rank, world_size)

    @property
    def parallel(self):
        return self.world_size > 1

    @property
    def primary(self):
        return self.rank == 0

    def sum_metrics(self, device, count, correct, *losses):
        if not self.parallel:
            return int(count), int(correct), *(float(value) for value in losses)
        totals = torch.stack([torch.as_tensor(value, device=device, dtype=torch.float64)
                              for value in (count, correct, *losses)])
        dist.all_reduce(totals)
        count, correct, *losses = totals.tolist()
        return int(count), int(correct), *losses

    def gather_rng(self, local_state):
        if not self.parallel:
            return None
        states = [None] * self.world_size if self.primary else None
        dist.gather_object(local_state, states, dst=0)
        return states

    def barrier(self):
        if self.parallel:
            dist.barrier(device_ids=[self.rank])
