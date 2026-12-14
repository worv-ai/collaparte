"""Collect episodes through the single loop (``fermata.collect``); the simulator-backed families need the simulator environment (README).

python scripts/collect.py --task handover_block --mixture C --seeds 8002 --out runs/collect --config data/corpora/collect/collect.json
python scripts/collect.py --task hanging_mug --condition Demo --seeds 620095 --out runs/collect --config data/corpora/collect/collect.json

``--mixture`` is the paper's A / B / C data (clean / fixed pause / sampled pause); ``--condition`` is one evaluation-style condition
(``Demo``, ``Pause1`` ...). ``--config`` is a JSON file with the inputs of the task's family (see ``fermata/experts/families.py``)."""
import argparse
import json
from pathlib import Path

from fermata import collect as C
from fermata.experts import families
from fermata.tasks import CONDITIONS, spec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--mixture", choices="ABC")
    what.add_argument("--condition", choices=CONDITIONS)
    p.add_argument("--split", choices=("train", "validation"), default="train")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, help="JSON: inputs of the task's family")
    a = p.parse_args()
    a.out, a.config = a.out.resolve(), a.config and a.config.resolve()  # the simulator chdirs into RoboTwin
    task = spec(a.task)
    config = json.loads(a.config.read_text()) if a.config else {}
    families.register(task.family, config.get(task.family, config), a.out / "work", base=a.config.parent if a.config else ".")
    rows = C.condition_rows(a.condition, a.seeds) if a.condition else None
    print(*C.collect(task, a.seeds, a.mixture, a.split, a.out, rows=rows), sep="\n")


if __name__ == "__main__":
    main()
