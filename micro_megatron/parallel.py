"""Ranks vary fastest over tensor shards, then pipeline stages, then replicas."""

import os
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Mesh:
    tp: int = 1
    pp: int = 1
    world: int = 1
    rank: int = 0

    def __post_init__(self):
        if min(self.tp, self.pp, self.world) < 1 or self.world % (self.tp * self.pp):
            raise ValueError("world size must be a positive multiple of tp * pp")
        elif not 0 <= self.rank < self.world:
            raise ValueError("rank outside world")
        else:
            return

    @property
    def dp(self):
        return self.world // (self.tp * self.pp)

    @property
    def shard(self):
        return self.rank % self.tp

    @property
    def stage(self):
        return (self.rank // self.tp) % self.pp

    @property
    def replica(self):
        return self.rank // (self.tp * self.pp)

    @property
    def first(self):
        return self.stage == 0

    @property
    def last(self):
        return self.stage == self.pp - 1

    def groups(self, axis):
        shape = (self.dp, self.pp, self.tp)
        ranks = product(*(range(size) for size in shape))
        groups = {}
        for rank, coords in enumerate(ranks):
            key = coords[:axis] + coords[axis + 1 :]
            groups.setdefault(key, []).append(rank)
        return groups.values()


def make_group(mesh, axis):
    # All ranks must create subgroups in the same order.
    groups = [(ranks, dist.new_group(ranks)) for ranks in mesh.groups(axis)]
    return next(group for ranks, group in groups if mesh.rank in ranks)


class Parallel:
    def __init__(self, mesh):
        self.mesh = mesh
        self.tensor = make_group(mesh, 2) if mesh.tp > 1 else None
        self.data = make_group(mesh, 0) if mesh.dp > 1 else None

    def average_gradients(self, model):
        if self.mesh.dp > 1:
            for param in model.parameters():
                dist.all_reduce(param.grad, group=self.data)
                param.grad.div_(self.mesh.dp)
        else:
            return

    def mean_loss(self, loss):
        if self.mesh.world > 1:
            dist.all_reduce(loss)
            return loss / (self.mesh.dp * self.mesh.tp)
        else:
            return loss


def initialize(tp, pp, device):
    mesh = Mesh(tp, pp, int(os.getenv("WORLD_SIZE", 1)), int(os.getenv("RANK", 0)))
    if device == "cuda":
        torch.cuda.set_device(int(os.getenv("LOCAL_RANK", 0)))
    else:
        torch.set_num_threads(1)
    if mesh.world == 1:
        return Parallel(mesh)
    else:
        dist.init_process_group("nccl" if device == "cuda" else "gloo")
        return Parallel(mesh)


@contextmanager
def runtime(args):
    parallel = initialize(args.tp, args.pp, args.device)
    if parallel.mesh.world == 1:
        yield parallel
    else:
        try:
            yield parallel
        finally:
            dist.destroy_process_group()


class Copy(torch.autograd.Function):
    """Replicate the input. Sum contributions to its gradient."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, grad):
        result = grad.contiguous().clone()
        dist.all_reduce(result, group=ctx.group)
        return result, None


class Reduce(torch.autograd.Function):
    """Sum partial outputs. Each shard receives the same upstream gradient."""

    @staticmethod
    def forward(ctx, x, group):
        result = x.clone()
        dist.all_reduce(result, group=group)
        return result

    @staticmethod
    def backward(ctx, grad):
        return grad, None
