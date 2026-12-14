"""Evaluate a chunk policy on one (task, condition) unit of a frozen eval manifest.

    python scripts/evaluate.py --manifest <frozen>/<task>/eval-manifest.json --condition Pause2 --policy pkg.mod:Class \\
        --out results.jsonl [--config configs/eval/prefix4.yaml | configs/eval/gate.yaml --gate selected.pt] [--seeds 8070000,8070001] [--robotwin DIR --assets DIR]

``--policy`` is ``module:factory``; ``factory(task, instruction)`` returns a ``fermata.policies.Policy`` with ``predict(obs)`` ->
(H, 7). ``--policy recorded:<trace.jsonl>`` replays recorded actions. One JSON line per episode is appended (resumable; ``eval_episode_id`` = the manifest episode, ``episode_id`` = its partner tape).
``scripts/summarize.py`` turns result files into the success table.
"""
import argparse
import importlib
import json
from pathlib import Path

import yaml

from fermata.evaluate import RecordedPolicy, evaluate_episode
from fermata.execution import Rule
from fermata.remote import RemotePolicy
from fermata.sim.physics import verify_loaded
from fermata.sim.tape import Tape
from fermata.tasks import spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(Path(__file__).parents[1] / "configs/eval/prefix4.yaml"))
    ap.add_argument("--seeds", default="")
    ap.add_argument("--robotwin"), ap.add_argument("--assets")
    ap.add_argument("--gate", help="trained wait-gate checkpoint (scripts/train_gate.py); needed by the gate rule (configs/eval/gate.yaml)")
    a = ap.parse_args()
    for k in ("manifest", "out", "robotwin", "assets"):  # absolute: building a scene chdirs into RoboTwin
        if getattr(a, k):
            setattr(a, k, str(Path(getattr(a, k)).resolve()))
    if a.policy.startswith("recorded:"):
        a.policy = "recorded:" + str(Path(a.policy[9:]).resolve())
    cfg = yaml.safe_load(Path(a.config).read_text())
    manifest = json.loads(Path(a.manifest).read_text())
    seeds = {int(s) for s in a.seeds.split(",") if s}
    rows = [r for r in manifest["episodes"] if r["condition"] == a.condition and (not seeds or r["scene_seed"] in seeds)]
    out = Path(a.out)
    done = {json.loads(line)["eval_episode_id"] for line in out.read_text().splitlines()} if out.exists() else set()
    verify_loaded(cfg["gjk_triangle_threshold"])
    lift = json.loads((Path(__file__).parents[1] / cfg["lift_level_profile"]).read_text())
    rule = Rule.from_config(cfg["execution"])
    remote = gate = None
    if rule.mode == "gate":
        from fermata.gate import GatePredictor
        gate = GatePredictor(a.gate)
    for row in rows:
        if row["episode_id"] in done:
            continue
        tape = Tape.load(Path(a.manifest).parent / row["tape_source"]["directory"], row["source_episode_id"], speed=row["partner_playback_speed"])
        instruction = tape.meta.get("full_task_prompt", "")
        if a.policy.startswith("remote:"):
            policy = remote = remote or RemotePolicy(int(a.policy[7:]))
        elif a.policy.startswith("recorded:"):
            acts = [json.loads(line)["left_action_target"] for line in Path(a.policy[9:]).read_text().splitlines()]
            policy = RecordedPolicy(acts)
        else:
            module, factory = a.policy.split(":")
            policy = getattr(importlib.import_module(module), factory)(row["task"], instruction)
        result = evaluate_episode(row["task"], tape, policy, deadline_seconds=row["time_budget"]["deadline_seconds"], rule=rule,
                                  lift_profile=lift if spec(row["task"]).lift_level else None, robotwin=a.robotwin, assets=a.assets, gate=gate)
        with out.open("a") as f:
            f.write(json.dumps({"condition": a.condition, "eval_episode_id": row["episode_id"], **result}) + "\n")
    if remote:
        remote.close()


if __name__ == "__main__":
    main()
