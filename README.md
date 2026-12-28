# micro-megatron

A small, from-scratch implementation of the training ideas behind
[Megatron-LM](https://github.com/NVIDIA/Megatron-LM). Train a GPT on a laptop,
then split the same training step across workers with PyTorch distributed.

The sibling projects [micro-vllm](https://github.com/lzwjava/micro-vllm) and
[micro-sglang](https://github.com/lzwjava/micro-sglang) focus on serving.
Here the question is how to divide a transformer and its training batch
across devices while preserving the update you'd get on one device.

## Run locally

Python 3.10+ and PyTorch are enough. No model or dataset download is needed.

```bash
python3 -m pip install -r requirements.txt
python3 -m micro_megatron train --data examples/tiny.txt \
    --steps 400 --save checkpoints --save-every 200
python3 -m micro_megatron generate --checkpoint checkpoints/step-000400 \
    --prompt "The sun" --temperature 0 --max-tokens 128
```

The demo deliberately overfits a few lines. On one CPU run, cross-entropy
fell from 5.60 to 0.071 nats per byte. Swap in your own text with
`--data path/to/file.txt`. The trainer reads the file into memory and samples
random windows of `--context` bytes plus one next-byte target. The default
GPT has four pre-norm blocks, four attention heads, width 128, learned
positions, and a 64-byte context. Each generated token is one byte.
Temperature zero selects the most likely byte.

Resume with the same model flags, seed, TP and PP. The optimizer restores its
saved learning rate and moments. Steps count from the beginning of training.
Keep the same data, batch size and replica count to reproduce the data stream.

```bash
python3 -m micro_megatron train --data examples/tiny.txt \
    --resume checkpoints/step-000400 --steps 500 --save checkpoints
```

## Three ways to split a training step

Inspect the rank layout without starting any workers.

```bash
python3 -m micro_megatron layout --world-size 8 --tp 2 --pp 2
```

```text
               stage 0       stage 1
replica 0      [0, 1]  --->  [2, 3]
replica 1      [4, 5]  --->  [6, 7]
```

- **Tensor parallelism (TP)** splits each attention layer by head and each
  MLP by intermediate features. Ranks 0 and 1 start with the same hidden
  states. Each computes a slice of the QKV and MLP expansion projections.
  Row-parallel output projections sum their partial results with all-reduce.
  On the backward pass, the input gradients are summed instead. Embeddings,
  layer norms and the vocabulary projection stay replicated within a stage.
- **Pipeline parallelism (PP)** assigns contiguous blocks to stages.
  Rank 0 sends activations to rank 2 and receives their gradients back.
  The GPipe schedule runs all microbatches forward, then drains them in
  reverse order. Each stage retains its local graphs until backward.
- **Data parallelism (DP)** gives each replica different examples. Ranks
  0 and 4 own the same parameters and average their gradients once per
  optimizer step. Every worker then updates its own parameters with AdamW.

```text
DP = world size / (TP × PP)
global batch = micro-batch × accum × DP
tokens per step = global batch × context
```

Width must be divisible by heads, heads by TP, and layers by PP.
The world size must be divisible by TP × PP.

## Launch workers

```bash
# Two CPU workers, each owning half of every attention and MLP
torchrun --standalone --nproc-per-node=2 -m micro_megatron train \
    --device cpu --tp 2 --data examples/tiny.txt --steps 10

# Two stages with four microbatches per step
torchrun --standalone --nproc-per-node=2 -m micro_megatron train \
    --pp 2 --accum 4 --data examples/tiny.txt --steps 10

# Eight GPUs, two replicas of a four-GPU model
torchrun --standalone --nproc-per-node=8 -m micro_megatron train \
    --device cuda --tp 2 --pp 2 --accum 8 --data examples/tiny.txt \
    --steps 100 --save checkpoints/parallel
```

CPU uses Gloo. CUDA uses NCCL with one GPU per local rank. For pure DP,
omit both parallelism flags under torchrun. All workers need access to the
same input and checkpoint paths. Only replica zero writes shards.
The ordinary single-process generate command merges the shards on CPU.

## Benchmark and tests

```bash
python3 bench.py --warmup 3 --steps 20
torchrun --standalone --nproc-per-node=2 bench.py --tp 2
python3 -m unittest -v
torchrun --standalone --nproc-per-node=2 -m tests.distributed --tp 2
torchrun --standalone --nproc-per-node=8 -m tests.distributed --tp 2 --pp 2
```

The benchmark times forward, backward, communication and optimizer updates
on a fixed synthetic batch. It excludes setup, data loading and checkpoint I/O.
The distributed test compares loss and every merged weight after one SGD
step against a dense model trained on the same global batch.

## Reading order

| File | What to look for |
| --- | --- |
| `micro_megatron/parallel.py` | Rank groups and the two autograd collectives |
| `micro_megatron/model.py` | Sharded linear layers, causal attention and stage boundaries |
| `micro_megatron/training.py` | Microbatches, activation sends, gradient returns and averaging |
| `micro_megatron/checkpoint.py` | Rank-local state, merging and sampling |
| `micro_megatron/__main__.py` | Command line and optimizer loop |

This is an educational FP32 trainer. It uses blocking communication,
materializes one full projection at a time during initialization and
recomputes the context when sampling. It omits mixed precision, fused
optimizers, activation recomputation and communication overlap.
