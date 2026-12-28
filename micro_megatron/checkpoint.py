"""One file per model shard. Only data replica zero writes."""

from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist

from .model import Config, GPT, RowParallelLinear, ColumnParallelLinear


def save(root, step, model, optimizer):
    mesh = model.mesh
    directory = Path(root) / f"step-{step:06d}"
    write_shard(directory, step, model, optimizer)
    if mesh.world > 1:
        dist.barrier()
        return directory
    else:
        return directory


def write_shard(directory, step, model, optimizer):
    mesh = model.mesh
    if mesh.replica != 0:
        return
    else:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                config=asdict(model.cfg),
                tp=mesh.tp,
                pp=mesh.pp,
                step=step,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
            ),
            directory / f"rank-{mesh.rank}.pt",
        )


def read(directory, rank=0):
    return torch.load(
        Path(directory) / f"rank-{rank}.pt", map_location="cpu", weights_only=True
    )


def restore(directory, model, optimizer):
    mesh = model.mesh
    state = read(directory, mesh.rank % (mesh.tp * mesh.pp))
    if (state["tp"], state["pp"]) != (mesh.tp, mesh.pp) or state["config"] != asdict(
        model.cfg
    ):
        raise ValueError("resume requires the original model configuration, tp and pp")
    else:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        return state["step"]


def merge(model, shards):
    result = {}
    for key, tensor in shards[0].items():
        module = model.get_submodule(key.rpartition(".")[0])
        if isinstance(module, (ColumnParallelLinear, RowParallelLinear)):
            axis = 0 if isinstance(module, ColumnParallelLinear) else 1
            result[key] = torch.cat([shard[key] for shard in shards], dim=axis)
        else:
            result[key] = tensor
    return result


def load_model(directory):
    first = read(directory)
    model = GPT(Config(**first["config"]))
    tp = first["tp"]
    weights = {}
    for stage in range(first["pp"]):
        ranks = range(stage * tp, (stage + 1) * tp)
        shards = [
            first["model"] if rank == 0 else read(directory, rank)["model"]
            for rank in ranks
        ]
        weights.update(merge(model, shards))
    model.load_state_dict(weights)
    return model.eval()


@torch.inference_mode()
def generate(model, prompt, length, temperature=0.8):
    if not prompt or temperature < 0 or length < 0:
        raise ValueError("use a nonempty prompt and nonnegative temperature and length")
    else:
        tokens = list(prompt.encode())
    for _ in range(length):
        window = torch.tensor([tokens[-model.cfg.context :]], device=model.token.device)
        logits = model(window)[0, -1]
        if temperature == 0:
            token = logits.argmax()
        else:
            token = torch.multinomial((logits / temperature).softmax(0), 1)
        tokens.append(token.item())
    return bytes(tokens).decode(errors="replace")
