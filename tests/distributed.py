"""Run with torchrun. Compare a distributed SGD step with one dense global batch."""

import argparse
import tempfile

import torch
import torch.distributed as dist

from micro_megatron import Config, GPT, Mesh, Parallel, load_model, train_step
from micro_megatron.checkpoint import save
from micro_megatron.parallel import initialize
from micro_megatron.training import batch


def check(parallel, directory):
    mesh = parallel.mesh
    cfg = Config(layers=4, heads=4, width=32, context=8)
    data = torch.arange(200)
    model = GPT(cfg, mesh, parallel.tensor)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    tokens = batch(data, cfg, mesh, 1, 6)
    loss = train_step(model, parallel, optimizer, tokens, 2)
    checkpoint = save(directory, 1, model, optimizer)

    dense = GPT(cfg)
    reference = torch.optim.SGD(dense.parameters(), lr=0.1)
    size = 6 * mesh.dp
    full = batch(data, cfg, Mesh(), 1, size)
    expected = train_step(dense, Parallel(Mesh()), reference, full, size)
    torch.testing.assert_close(loss, expected, atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(
        load_model(checkpoint).state_dict(), dense.state_dict(), atol=1e-6, rtol=1e-5
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=1)
    args = parser.parse_args()
    parallel = initialize(args.tp, args.pp, "cpu")
    with tempfile.TemporaryDirectory() as directory:
        paths = [directory]
        dist.broadcast_object_list(paths, src=0)
        check(parallel, paths[0])
        dist.barrier()
        print(f"rank {parallel.mesh.rank} matches dense training")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
