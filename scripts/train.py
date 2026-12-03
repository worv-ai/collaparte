"""Train a policy from a recipe in configs/train/.

  python scripts/train.py configs/train/pi05_A_M1_wsd20k.json --output runs/a-m1 \\
      --set manifest='"A/manifest.json"' statistics='"stats.json"' tokenizer='"paligemma.model"' init='"pi05_base"' \\
            held_pose='"timing_sidecar.json"'

Multi-GPU: `torchrun --nproc-per-node N scripts/train.py ...` (pi05) or `accelerate launch ... scripts/train.py ...`
(fastwam / vpp2, DeepSpeed ZeRO-1). `--set key=<json>` overrides a config key (e.g. steps=1 for a smoke run). Every
config marks the paths you must set as "REQUIRED". Global batch, steps and schedule are fixed by the recipe; the
per-GPU micro-batch is split from `batch` on the launched GPUs (paper runs: pi05 A 8 GPUs, A-M1 / AC-M1 7 GPUs,
DP 1, FastWAM 16, VPP2 32).
"""

import argparse
import importlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=JSON")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    for item in args.set:
        key, value = item.split("=", 1)
        cfg[key] = json.loads(value)
    if args.resume:
        cfg["resume"] = True
    missing = [k for k, v in cfg.items() if v == "REQUIRED"]
    if missing:
        parser.error(f"set these config keys: {missing}")
    if cfg["steps"] < max(cfg.get("checkpoint_steps", [0])):
        cfg["checkpoint_steps"] = []  # a short smoke run only checkpoints at its final update
    importlib.import_module(f"fermata.policies.{cfg['policy']}").train(cfg, args.output)


if __name__ == "__main__":
    main()
