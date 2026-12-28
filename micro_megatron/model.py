"""A pre-norm GPT. Only the interiors of attention and MLP are sharded."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .parallel import Copy, Mesh, Reduce


@dataclass(frozen=True)
class Config:
    layers: int = 4
    heads: int = 4
    width: int = 128
    context: int = 64
    seed: int = 42

    def validate(self, mesh):
        if min(self.layers, self.heads, self.width, self.context) < 1:
            raise ValueError("model dimensions must be positive")
        elif self.width % self.heads or self.heads % mesh.tp:
            raise ValueError(
                "width must divide evenly into heads and heads into tp shards"
            )
        elif self.layers % mesh.pp:
            raise ValueError("layers must be divisible by pp")
        else:
            return


def weight(rows, cols, rng, mesh, axis):
    # Draw one logical matrix at a time so initialization is topology independent.
    full = torch.randn(rows, cols, generator=rng) * 0.02
    local = full.chunk(mesh.tp, dim=axis)[mesh.shard]
    return nn.Parameter(local.clone())


class ColumnParallelLinear(nn.Module):
    def __init__(self, width, out, rng, mesh, group):
        super().__init__()
        self.weight = weight(out, width, rng, mesh, 0)
        self.group = group

    def forward(self, x):
        replicated = Copy.apply(x, self.group) if self.group is not None else x
        return F.linear(replicated, self.weight)


class RowParallelLinear(nn.Module):
    def __init__(self, inp, width, rng, mesh, group):
        super().__init__()
        self.weight = weight(width, inp, rng, mesh, 1)
        self.group = group

    def forward(self, x):
        partial = F.linear(x, self.weight)
        return Reduce.apply(partial, self.group) if self.group is not None else partial


class Attention(nn.Module):
    def __init__(self, cfg, rng, mesh, group):
        super().__init__()
        d = cfg.width
        self.head_size = d // cfg.heads
        self.qkv = ColumnParallelLinear(d, 3 * d, rng, mesh, group)
        self.out = RowParallelLinear(d, d, rng, mesh, group)

    def forward(self, x):
        b, t, _ = x.shape
        # Interleave Q,K,V by head so a contiguous shard owns complete heads.
        packed = self.qkv(x).view(b, t, -1, 3, self.head_size)
        q, k, v = packed.transpose(1, 2).unbind(3)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(b, t, -1))


class Block(nn.Module):
    def __init__(self, cfg, index, mesh, group):
        super().__init__()
        rng = torch.Generator().manual_seed(cfg.seed + index + 1)
        d = cfg.width
        self.norm1 = nn.LayerNorm(d)
        self.attn = Attention(cfg, rng, mesh, group)
        self.norm2 = nn.LayerNorm(d)
        self.up = ColumnParallelLinear(d, 4 * d, rng, mesh, group)
        self.down = RowParallelLinear(4 * d, d, rng, mesh, group)

    def forward(self, x):
        hidden = x + self.attn(self.norm1(x))
        return hidden + self.down(F.gelu(self.up(self.norm2(hidden))))


class GPT(nn.Module):
    def __init__(self, cfg, mesh=Mesh(), group=None):
        super().__init__()
        cfg.validate(mesh)
        self.cfg = cfg
        self.mesh = mesh
        if mesh.first:
            rng = torch.Generator().manual_seed(cfg.seed)
            self.token = weight(256, cfg.width, rng, Mesh(), 0)
            self.position = weight(cfg.context, cfg.width, rng, Mesh(), 0)
        else:
            self.register_parameter("token", None)
            self.register_parameter("position", None)

        count = cfg.layers // mesh.pp
        start = mesh.stage * count
        self.blocks = nn.ModuleDict(
            {str(i): Block(cfg, i, mesh, group) for i in range(start, start + count)}
        )
        if mesh.last:
            self.norm = nn.LayerNorm(cfg.width)
            rng = torch.Generator().manual_seed(cfg.seed + cfg.layers + 1)
            self.head = weight(256, cfg.width, rng, Mesh(), 0)
        else:
            self.register_parameter("head", None)

    def forward(self, x):
        if self.mesh.first:
            hidden = F.embedding(x, self.token) + self.position[: x.size(1)]
        else:
            hidden = x
        for block in self.blocks.values():
            hidden = block(hidden)
        if self.mesh.last:
            return F.linear(self.norm(hidden), self.head)
        else:
            return hidden
