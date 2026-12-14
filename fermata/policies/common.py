"""Training plumbing shared by the policy families: batch split, seeded weighted sampling, logging."""

import json
import os
import time
from pathlib import Path

import torch


def distributed():
    """(rank, world, local_rank); torchrun sets these, a plain launch is the single-GPU case."""
    return tuple(int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))


def split_batch(batch, micro, gpus):
    """Per-GPU micro-batch and accumulation that keep the global batch on `gpus` GPUs."""
    micro = max(1, min(micro, batch // gpus))
    return micro, max(1, batch // (micro * gpus))


def sampled_indices(weights, steps, batch, seed, rank=0, world=1):
    """The global weighted draw (same on every GPU count); each rank takes an interleaved share of every update."""
    draw = torch.multinomial(torch.as_tensor(weights), steps * batch, replacement=True, generator=torch.Generator().manual_seed(seed))
    return draw.tolist()[rank::world]


class Run:
    """metrics.jsonl + status.json in the output directory (rank 0 only)."""

    def __init__(self, output, rank=0):
        self.output, self.rank, self.started = Path(output), rank, time.monotonic()
        self.output.mkdir(parents=True, exist_ok=True)
        self.metrics = (self.output / "metrics.jsonl").open("a", buffering=1) if not rank else None

    def log(self, row):
        if self.metrics:
            self.metrics.write(json.dumps({**row, "elapsed_seconds": time.monotonic() - self.started}) + "\n")

    def status(self, **values):
        if self.rank:
            return
        temporary = self.output / "status.json.tmp"
        temporary.write_text(json.dumps(values, indent=2) + "\n")
        temporary.replace(self.output / "status.json")
        print(json.dumps(values), flush=True)


def wsd_scheduler(optimizer, total, warmup, decay_fraction):
    """Linear warmup, constant peak, linear decay to zero over the last `decay_fraction` of `total`."""
    from torch.optim.lr_scheduler import LambdaLR

    decay = max(1, int(total * decay_fraction))

    def multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        return min(1.0, max(0.0, (total - step) / decay))

    return LambdaLR(optimizer, lr_lambda=[multiplier] * len(optimizer.param_groups))
