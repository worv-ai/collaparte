"""Train the Fermata-gate binary wait head from a recipe in configs/train/ (single GPU).

  python scripts/train_gate.py configs/train/gate_binary_wait.json --output runs/gate --set manifest='"gate_manifest.json"'

The manifest lists per episode: task, scene_seed, partition (fit / tune / test), frames, features (DINO patch cache .npy, see
fermata.gate.encode) and labels (.npz, see fermata/gate.py). Scenes must not cross partitions.
"""

import argparse
import json
from pathlib import Path

from fermata.gate import train


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=JSON")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    for item in args.set:
        key, value = item.split("=", 1)
        cfg[key] = json.loads(value)
    missing = [k for k, v in cfg.items() if v == "REQUIRED"]
    if missing:
        parser.error(f"set these config keys: {missing}")
    train(cfg, args.output)


if __name__ == "__main__":
    main()
