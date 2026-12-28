import argparse
import logging
from pathlib import Path
from time import perf_counter

import torch

from .checkpoint import generate, load_model, restore, save
from .model import Config, GPT
from .parallel import Mesh, runtime
from .training import batch, train_step


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("must be positive")
    else:
        return int(value)


def arguments():
    parser = argparse.ArgumentParser(prog="micro_megatron")
    commands = parser.add_subparsers(dest="command", required=True)
    layout = commands.add_parser(
        "layout", help="show rank groups without launching workers"
    )
    layout.add_argument("--world-size", type=positive, default=8)
    train = commands.add_parser("train", help="train a byte-level GPT")
    for cmd in (layout, train):
        cmd.add_argument("--tp", type=positive, default=1)
        cmd.add_argument("--pp", type=positive, default=1)
    for name in ("layers", "heads", "width", "context"):
        train.add_argument("--" + name, type=positive, default=getattr(Config, name))
    train.add_argument("--seed", type=int, default=Config.seed)
    train.add_argument("--data", type=Path, required=True)
    train.add_argument(
        "--steps", type=positive, default=100, help="total optimizer steps"
    )
    train.add_argument("--micro-batch", type=positive, default=4)
    train.add_argument("--accum", type=positive, default=2)
    train.add_argument("--lr", type=float, default=0.001)
    train.add_argument("--save", type=Path)
    train.add_argument("--save-every", type=positive)
    train.add_argument("--resume", type=Path)
    sample = commands.add_parser("generate", help="merge checkpoint shards and sample")
    sample.add_argument("--checkpoint", type=Path, required=True)
    sample.add_argument("--prompt", required=True)
    sample.add_argument("--max-tokens", type=int, default=128)
    sample.add_argument("--temperature", type=float, default=0.8)
    for cmd in (train, sample):
        cmd.add_argument(
            "--device",
            choices=["cpu", "cuda"],
            default="cuda" if torch.cuda.is_available() else "cpu",
        )
    return parser.parse_args()


def train(args, parallel):
    mesh = parallel.mesh
    cfg = Config(args.layers, args.heads, args.width, args.context, args.seed)
    model = GPT(cfg, mesh, parallel.tensor).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start = restore(args.resume, model, optimizer) if args.resume else 0
    if args.save_every and not args.save:
        raise ValueError("--save-every requires --save")
    elif start >= args.steps:
        raise ValueError("--steps must exceed the saved step")
    else:
        data = torch.frombuffer(bytearray(args.data.read_bytes()), dtype=torch.uint8)
    size = args.micro_batch * args.accum
    total = size * mesh.dp * cfg.context
    level = logging.INFO if mesh.rank == 0 else logging.WARNING
    logging.basicConfig(level=level, format="%(message)s")
    logging.info(f"tp={mesh.tp} pp={mesh.pp} dp={mesh.dp} tokens/step={total}")
    for step in range(start + 1, args.steps + 1):
        before = perf_counter()
        tokens = batch(data, cfg, mesh, step, size).to(args.device)
        loss = train_step(model, parallel, optimizer, tokens, args.micro_batch)
        rate = total / (perf_counter() - before)
        logging.info(f"step {step:5d}  loss {loss:.4f}  {rate:,.0f} tok/s")
        periodic = args.save_every and step % args.save_every == 0
        if args.save and (periodic or step == args.steps):
            path = save(args.save, step, model, optimizer)
            logging.info(f"saved {path}")
        else:
            logging.debug("skipping checkpoint")


def main():
    args = arguments()
    if args.command == "layout":
        mesh = Mesh(args.tp, args.pp, args.world_size)
        for axis, name in enumerate(("data", "pipeline", "tensor")):
            print(name, list(mesh.groups(axis)))
    elif args.command == "generate":
        torch.set_num_threads(1)
        model = load_model(args.checkpoint).to(args.device)
        print(generate(model, args.prompt, args.max_tokens, args.temperature))
    else:
        with runtime(args) as parallel:
            train(args, parallel)


if __name__ == "__main__":
    main()
