"""One optimizer step using a fill-drain pipeline schedule."""

import torch
import torch.distributed as dist
from torch.nn import functional as F


def batch(data, cfg, mesh, step, size):
    if len(data) <= cfg.context:
        raise ValueError("corpus must contain at least context + 1 bytes")
    else:
        rng = torch.Generator().manual_seed(cfg.seed + step)
        starts = torch.randint(len(data) - cfg.context, (mesh.dp, size), generator=rng)
        positions = starts[mesh.replica, :, None] + torch.arange(cfg.context + 1)
        return data[positions].long()


def forward(model, tokens, count):
    mesh = model.mesh
    if mesh.first:
        inputs = tokens[:, :-1]
    else:
        inputs = torch.empty(
            len(tokens), model.cfg.context, model.cfg.width, device=tokens.device
        )
        dist.recv(inputs, src=mesh.rank - mesh.tp)
        inputs.requires_grad_()
    output = model(inputs)
    if mesh.last:
        targets = tokens[:, 1:].reshape(-1)
        loss = F.cross_entropy(output.flatten(0, 1), targets) / count
        return inputs, loss
    else:
        dist.send(output.detach().contiguous(), dst=mesh.rank + mesh.tp)
        return inputs, output


def backward(mesh, inputs, output):
    if mesh.last:
        output.backward()
    else:
        grad = torch.empty_like(output)
        dist.recv(grad, src=mesh.rank + mesh.tp)
        output.backward(grad)
    if mesh.first:
        return
    else:
        dist.send(inputs.grad.contiguous(), dst=mesh.rank - mesh.tp)


def train_step(model, parallel, optimizer, tokens, micro_batch):
    if micro_batch <= 0 or len(tokens) % micro_batch:
        raise ValueError("micro batch must be positive and divide the local batch")
    else:
        chunks = tokens.split(micro_batch)
    optimizer.zero_grad(set_to_none=True)
    loss = torch.zeros((), device=tokens.device)
    pending = []
    for chunk in chunks:
        inputs, output = forward(model, chunk, len(chunks))
        loss.add_(output.detach() if model.mesh.last else 0)
        if model.mesh.pp == 1:
            backward(model.mesh, inputs, output)
        else:
            pending.append((inputs, output))
    for inputs, output in reversed(pending):
        backward(model.mesh, inputs, output)
    parallel.average_gradients(model)
    optimizer.step()
    return parallel.mean_loss(loss).item()
