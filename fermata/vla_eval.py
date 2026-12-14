"""CollaParte on vla-eval: ``CollaParteBenchmark`` (simulator side) and ``FermataServer`` (model side).

The benchmark runs the frozen evaluation episodes through ``fermata.evaluate.Episode``, one 60 ms LEFT7 target per vla-eval
step, and reports the same result dict as ``scripts/evaluate.py``. Execution rules (prefix4, K32, TE, RTC, gate) belong to
the model side: ``FermataServer`` wraps a fermata chunk policy with ``ChunkExecutor``; any other vla-eval model server works
too if it returns absolute LEFT7 targets (6 joints + gripper in [0, 1]).

Observation keys: images{head, wrist_left}, state (commanded LEFT7), measured_left7, prompt / task_description, step,
physics_tick, task_name, episode_id. See configs/vla_eval/ for a run config.
"""
from __future__ import annotations

import copy
import importlib
import json
from pathlib import Path

import numpy as np
import yaml
from vla_eval.benchmarks.base import StepBenchmark, StepResult
from vla_eval.model_servers.base import ModelServer
from vla_eval.specs import IMAGE_RGB, LANGUAGE, STATE_JOINT, DimSpec

from fermata.execution import ChunkExecutor, Rule
from fermata.sim import clock
from fermata.tasks import spec

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/eval/prefix4.yaml"
LEFT7 = DimSpec("left7", 7, "joint_positions", description="LEFT arm 6 joint targets + gripper fraction in [0, 1]")


class CollaParteBenchmark(StepBenchmark):
    """``eval_root`` holds ``<task>/eval-manifest.json`` (the collaparte-eval release); ``tasks``/``conditions``/``episode_ids``
    narrow it. Each frozen episode is one vla-eval task named ``<task>/<condition>`` (suite = condition); run with
    ``episodes_per_task: 1``."""

    def __init__(self, eval_root: str, tasks: list[str] | None = None, conditions: list[str] | None = None,
                 episode_ids: list[str] | None = None, config: str = str(DEFAULT_CONFIG), robotwin: str | None = None,
                 assets: str | None = None):
        super().__init__()
        cfg = yaml.safe_load(Path(config).read_text())
        self.gjk = cfg["gjk_triangle_threshold"]
        self.lift = json.loads((ROOT / cfg["lift_level_profile"]).read_text())
        self.robotwin, self.assets, self.ep, self.verified = robotwin, assets, None, False
        self.rows = []
        for manifest in sorted(Path(eval_root).resolve().glob("*/eval-manifest.json")):
            for r in json.loads(manifest.read_text())["episodes"]:
                if (tasks and r["task"] not in tasks) or (conditions and r["condition"] not in conditions) \
                        or (episode_ids and r["episode_id"] not in episode_ids):
                    continue
                self.rows.append({"name": f"{r['task']}/{r['condition']}", "suite": r["condition"], "task": r["task"],
                                  "condition": r["condition"], "episode_id": r["episode_id"], "scene_seed": r["scene_seed"],
                                  "tape_dir": str(manifest.parent / r["tape_source"]["directory"]),
                                  "source_episode_id": r["source_episode_id"], "speed": r["partner_playback_speed"],
                                  "deadline_seconds": r["time_budget"]["deadline_seconds"]})
        if not self.rows:
            raise ValueError(f"no evaluation episodes under {eval_root} match the filters")

    def get_tasks(self):
        return self.rows

    def reset(self, task):
        from fermata.evaluate import open_episode
        from fermata.sim.physics import verify_loaded
        from fermata.sim.tape import Tape

        self.cleanup()
        self.task = task
        if not self.verified:
            verify_loaded(self.gjk)
            self.verified = True
        tape = Tape.load(task["tape_dir"], task["source_episode_id"], speed=task["speed"])
        self.ep = open_episode(task["task"], tape, deadline_seconds=task["deadline_seconds"],
                               lift_profile=self.lift if spec(task["task"]).lift_level else None,
                               robotwin=self.robotwin, assets=self.assets)
        return self.ep.observation(images=True, measured=True)

    def step(self, action):
        self.ep.act(np.asarray(action.get("actions", action.get("action")), np.float64).reshape(-1))
        done = not self.ep.running
        success = bool(self.ep.env.eval_success)
        return StepResult(obs=None if done else self.ep.observation(images=True, measured=True), reward=float(success),
                          done=done, info={"success": success})

    def make_obs(self, raw_obs, task):
        return {**raw_obs, "task_description": raw_obs["prompt"]}

    def get_step_result(self, step_result):
        return {"condition": self.task["condition"], "eval_episode_id": self.task["episode_id"], **self.ep.result()}

    def cleanup(self):
        if self.ep is not None:
            from fermata.evaluate import close_episode

            ep, self.ep = self.ep, None
            close_episode(ep)

    def get_metadata(self):
        return {"max_steps": max(clock.deadline(r["deadline_seconds"])["actions"] for r in self.rows), "action_dim": 7}

    def get_action_spec(self):
        return {"left7": LEFT7}

    def get_observation_spec(self):
        return {"head": IMAGE_RGB, "wrist_left": IMAGE_RGB, "state": STATE_JOINT, "language": LANGUAGE}


class FermataServer(ModelServer):
    """A fermata chunk policy behind vla-eval: ``policy`` is ``remote:<port>`` (a ``fermata.remote`` server, e.g.
    tools/serve.py) or ``module:factory`` with ``factory(task, instruction)`` as in scripts/evaluate.py. ``config``
    supplies the execution rule; ``gate`` is the wait-gate checkpoint for configs/eval/gate.yaml."""

    def __init__(self, policy: str, config: str = str(DEFAULT_CONFIG), gate: str | None = None):
        import anyio

        self.spec, self.rule = policy, Rule.from_config(yaml.safe_load(Path(config).read_text())["execution"])
        self.gate = None
        if self.rule.mode == "gate":
            from fermata.gate import GatePredictor

            self.gate = GatePredictor(gate)
        self.remote = None
        if policy.startswith("remote:"):
            from fermata.remote import RemotePolicy

            self.remote = RemotePolicy(int(policy[7:]))
        self.sessions, self.lock = {}, anyio.Lock()  # one predict at a time: the GPU and the remote socket are shared

    def _executor(self, obs):
        if self.remote is not None:
            policy = self.remote
        else:
            module, factory = self.spec.split(":")
            policy = getattr(importlib.import_module(module), factory)(obs["task_name"], obs["prompt"])
        if hasattr(policy, "reset"):
            policy.reset(obs["episode_id"])
        gate = None
        if self.gate is not None:
            gate = copy.copy(self.gate)  # per-session history, shared weights
            gate.reset()
        return ChunkExecutor(self.rule, policy, gate)

    async def on_episode_start(self, config, ctx):
        self.sessions.pop(ctx.session_id, None)

    async def on_episode_end(self, result, ctx):
        self.sessions.pop(ctx.session_id, None)

    async def on_observation(self, obs, ctx):
        from anyio.to_thread import run_sync

        async with self.lock:
            if ctx.session_id not in self.sessions:
                self.sessions[ctx.session_id] = await run_sync(self._executor, obs)
            target, _ = await run_sync(self.sessions[ctx.session_id].next_target, obs, int(obs["step"]))
        await ctx.send_action({"actions": np.asarray(target, np.float64)})

    def get_action_spec(self):
        return {"left7": LEFT7}

    def get_observation_spec(self):
        return {"head": IMAGE_RGB, "wrist_left": IMAGE_RGB, "state": STATE_JOINT, "language": LANGUAGE}


if __name__ == "__main__":
    from vla_eval.model_servers.serve import run_server

    run_server(FermataServer)
