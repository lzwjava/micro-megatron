"""Measure end-to-end optimizer throughput on synthetic bytes."""

import argparse
from time import perf_counter

import torch

from micro_megatron import Config, GPT, train_step
from micro_megatron.__main__ import positive
from micro_megatron.parallel import runtime


def benchmark(args, parallel):
    mesh = parallel.mesh
    cfg = Config(context=args.context)
    model = GPT(cfg, mesh, parallel.tensor).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters())
    size = args.accum * args.micro_batch
    rng = torch.Generator().manual_seed(cfg.seed + mesh.replica)
    tokens = torch.randint(256, (size, cfg.context + 1), generator=rng).to(args.device)
    for _ in range(args.warmup):
        train_step(model, parallel, optimizer, tokens, args.micro_batch)
    start = perf_counter()
    for _ in range(args.steps):
        loss = train_step(model, parallel, optimizer, tokens, args.micro_batch)
    elapsed = perf_counter() - start
    total = size * mesh.dp * cfg.context * args.steps
    if mesh.rank == 0:
        print(f"tp={mesh.tp} pp={mesh.pp} dp={mesh.dp} loss={loss:.4f}")
        print(
            f"{elapsed * 1000 / args.steps:.2f} ms/step  {total / elapsed:,.0f} tok/s"
        )
    else:
        return


def main():
    parser = argparse.ArgumentParser()
    for name, default in dict(
        tp=1, pp=1, context=64, accum=2, warmup=3, steps=20
    ).items():
        parser.add_argument("--" + name, type=positive, default=default)
    parser.add_argument("--micro-batch", type=positive, default=4)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    with runtime(args) as parallel:
        benchmark(args, parallel)


if __name__ == "__main__":
    main()
