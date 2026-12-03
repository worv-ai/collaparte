"""ONE in-process evaluation loop: scene -> partner tape -> policy chunks -> execution rule -> scorer -> result dict.

Per episode: build the frozen scene, install the Scorer as ``env.check_success``, replace ``env.scene`` by the
``Partner`` (the RIGHT arm replays the tape on the same physics tick), then run 60 ms control steps (15 ticks each)
until success, the task deadline or the policy stops. For the mug a 500-tick passive tail follows the first success and
must keep the goal supported for the last 250 ticks. Termination reasons: success | action_limit | simulation_time_limit
| terminal_reserve_limit | terminal_settle_failure | policy_stop.

A ``Policy`` (see ``fermata.policies.Policy``) has ``predict(obs) -> (H, 7)`` absolute LEFT7 targets (6 joints + gripper in
[0,1]). ``obs`` = {images{head, wrist_left uint8 HxWx3}, state (7,) commanded LEFT7, prompt, step (control step; seeds
sampling noise), plus task_name, physics_tick, episode_id; under RTC also ``guide=(previous chunk, offset)``; under the
gate rule also measured_left7 (7,) at every step}.
"""
from __future__ import annotations

import numpy as np

from fermata.execution import ChunkExecutor, Rule
from fermata.sim import clock
from fermata.sim.partner import Partner
from fermata.sim.scene import (MUG_SETTLE_TICKS, MUG_SUPPORT_TICKS, make_env, recorded_mug_reset, setup_from_tape,
                               verify_mug_reset)
from fermata.sim.success import Scorer
from fermata.tasks import spec as task_spec


def render_obs(env):
    """Head + left wrist RGB with the native render cadence (right camera is a zero placeholder)."""
    env._update_render()
    cams = env.cameras
    head = cams.static_camera_list[cams.static_camera_name.index("head_camera")]
    cams.left_camera.take_picture()
    head.take_picture()
    rgb = lambda c: (c.get_picture("Color") * 255).clip(0, 255).astype("uint8")[..., :3]  # noqa: E731
    left, head_rgb = rgb(cams.left_camera), rgb(head)
    return {"head": head_rgb, "wrist_left": left}


def _state(env):
    """Commanded LEFT7 (6 joint targets + gripper) read from the robot's drive state."""
    return np.asarray(env.robot.get_left_arm_jointState(), dtype=np.float64)


def _measured_left7(env):
    """Measured LEFT7: left arm joint positions + gripper fraction (the gate's proprioception, not the commanded state)."""
    from fermata.sim.record import measured

    return np.asarray(measured(env)[0][:7], np.float32)


def verify_assembly_scene(env, meta):
    """Fabrica factory geometry must equal the recorded initial scene before any policy call."""
    setup = meta.get("collection_scene_setup")
    if setup is None:
        return
    for label, expected in setup["initial_object_positions"].items():
        part = label.removeprefix("parts[").removesuffix("]")
        if np.max(np.abs(np.asarray(env.parts[part].get_pose().p, float) - expected)) > 1e-4:
            raise ValueError(f"assembly factory differs from the recorded initial scene at part {part}")


class Episode:
    """One episode as reset/step: the partner drives ``env.scene`` until ``close()``. ``run_episode`` and the vla-eval
    benchmark (``fermata.vla_eval``) both step through it."""

    def __init__(self, env, tape, *, deadline_seconds: float, instruction: str, scorer: Scorer, terminal: bool = False,
                 record_actions: bool = False):
        self.env, self.tape, self.scorer, self.terminal, self.instruction = env, tape, scorer, terminal, instruction
        self.dl = clock.deadline(deadline_seconds)
        self.step_lim, self.max_ticks = self.dl["actions"], self.dl["physics_ticks"]
        self.cand_max = self.max_ticks - MUG_SETTLE_TICKS if terminal else self.max_ticks
        if self.cand_max < clock.ACTION_TICKS:
            raise ValueError("deadline must reserve the 500 terminal ticks before any policy action")
        env.take_action_cnt, env.eval_success = 0, False
        self.scene = env.scene
        self.part = Partner(env, tape, on_physics_step=scorer.on_step if scorer.handover is not None else None)
        self.durations, self.actions = [], [] if record_actions else None
        self.stop, self.terminal_report = "action_limit", None
        env.scene = self.part

    @property
    def running(self) -> bool:
        env = self.env
        return env.take_action_cnt < self.step_lim and not env.eval_success and self.part.steps + clock.ACTION_TICKS <= self.cand_max

    def observation(self, images: bool, measured: bool = False) -> dict:
        env = self.env
        obs = {"state": _state(env), "prompt": self.instruction, "step": env.take_action_cnt, "task_name": self.scorer.spec.name,
               "physics_tick": self.part.steps, "episode_id": self.tape.episode_id}
        if measured:
            obs["measured_left7"] = _measured_left7(env)
        if images:
            obs["images"] = render_obs(env)
        return obs

    def act(self, target):
        """Execute one LEFT7 target for one 60 ms control step (then the mug's terminal settling if it just succeeded)."""
        env, part = self.env, self.part
        if target.shape != (7,) or not np.isfinite(target).all():
            raise ValueError("native target dimensions must be a finite LEFT7")
        before = part.steps
        clock.source_action(env, target)
        self.durations.append(part.steps - before)
        if self.actions is not None:
            self.actions.append(target.tolist())
        if self.terminal and env.eval_success:
            for joint in part.handles["left"]["arm"]:
                joint.set_drive_velocity_target(0.0)
            for joint, _, _ in part.handles["left"]["grip"]:
                joint.set_drive_velocity_target(0.0)
            start, supported = part.steps, 0
            for _ in range(MUG_SETTLE_TICKS):
                part.step()
                supported = supported + 1 if self.scorer.terminal_support() else 0
            final = bool(env.check_success())
            env.eval_success = final and supported >= MUG_SUPPORT_TICKS
            self.terminal_report = {"start_tick": start, "end_tick": part.steps, "final_goal_success": final,
                                    "trailing_support_ticks": supported, "passed": bool(env.eval_success)}
            if not env.eval_success:
                self.stop = "terminal_settle_failure"

    def close(self):
        self.env.scene = self.scene

    def result(self) -> dict:
        env, part, tape, stop = self.env, self.part, self.tape, self.stop
        if not env.eval_success and stop == "action_limit" and part.steps + clock.ACTION_TICKS > self.max_ticks:
            stop = "simulation_time_limit"
        if self.terminal and not env.eval_success and stop == "action_limit" and part.steps + clock.ACTION_TICKS > self.cand_max:
            stop = "terminal_reserve_limit"
        meta, n, pause = tape.meta, tape.n_samples, tape.pause
        result = {
            "episode_id": tape.episode_id, "task": self.scorer.spec.name, "kind": meta.get("kind"), "scene_seed": meta.get("scene_seed"),
            "success": bool(env.eval_success), "termination_reason": "success" if env.eval_success else stop,
            "phys_steps": part.steps, "simulation_time_seconds": part.steps * 0.004, "action_budget": self.step_lim,
            "exact_deadline": self.dl, "n_actions": len(self.durations), "action_physics_steps": self.durations,
            "partner_speed": tape.speed, "partner_tape_finished": part.steps * tape.speed >= n - 1,
            "tail_steps": max(0, part.steps - int(np.ceil((n - 1) / tape.speed))),
            "pause_executed_steps": min(int(pause.get("pause_steps", 0)), max(0, part.steps - int(pause.get("anchor_tick", 0)))),
            "native_task_success": self.scorer.native_seen, "scoring": self.scorer.summary(),
        }
        if self.terminal_report:
            result["terminal_settling"] = self.terminal_report
        if self.actions is not None:
            result["actions"] = self.actions
        return result


def run_episode(ep: Episode, policy, *, rule: Rule, gate=None) -> dict:
    """Drive an open ``Episode`` with a chunk policy under an execution rule (the env is restored, not closed)."""
    env = ep.env
    try:
        if hasattr(policy, "reset"):
            policy.reset(ep.tape.episode_id)
        if gate is not None:
            gate.reset()
        ex = ChunkExecutor(rule, policy, gate)
        while ep.running:
            obs = ep.observation(ex.needs_images(env.take_action_cnt), measured=rule.mode == "gate")
            try:
                target, _ = ex.next_target(obs, env.take_action_cnt)
            except StopIteration:
                ep.stop = "policy_stop"
                break
            ep.act(target)
    finally:
        ep.close()
    return {**ep.result(), "policy_queries": ex.queries, "short_chunks": ex.short_chunks}


def open_episode(task: str, tape, *, deadline_seconds: float, setup: dict | None = None, goal: str | None = None,
                 lift_profile: dict | None = None, instruction: str | None = None, robotwin: str | None = None,
                 assets: str | None = None, meta_overrides: dict | None = None, record_actions: bool = False) -> Episode:
    """Build the scene a tape was recorded in and start an ``Episode`` on it; ``close_episode`` closes the env."""
    ts = task_spec(task)
    meta = {**tape.meta, **(meta_overrides or {})}  # explicit overrides win
    if ts.family == "mug" and meta_overrides is None:
        meta = recorded_mug_reset(meta)  # corrected reset records of the frozen scenes
    setup = setup if setup is not None else setup_from_tape(meta, goal or (ts.assembly_goal or "full"))
    env = make_env(task, int(meta["scene_seed"]), setup, robotwin=robotwin, assets=assets)
    try:
        if ts.assembly:
            verify_assembly_scene(env, meta)
        if setup.get("mug") and meta.get("mug_layout_effective"):
            verify_mug_reset(meta, env.setup_receipts["mug"])
        scorer = Scorer(env, ts, lift_profile=lift_profile if ts.lift_level else None,
                        cooperation=bool(meta.get("cooperation_protocol")))
        env.check_success = scorer
        return Episode(env, tape, deadline_seconds=deadline_seconds, instruction=instruction or meta.get("full_task_prompt", ""),
                       scorer=scorer, terminal=bool(setup.get("mug")), record_actions=record_actions)
    except BaseException:
        env.close_env()
        raise


def close_episode(ep: Episode):
    ep.close()
    del ep.env.check_success
    ep.env.close_env()


def evaluate_episode(task: str, tape, policy, *, deadline_seconds: float, rule: Rule | None = None, gate=None, **scene) -> dict:
    """Build the scene a tape was recorded in, score ``policy`` against it, close the env. ``scene`` are the keyword
    arguments of ``open_episode`` (setup, goal, lift_profile, instruction, robotwin, assets, meta_overrides, record_actions);
    ``goal`` defaults to the task's intermediate Fabrica goal."""
    ep = open_episode(task, tape, deadline_seconds=deadline_seconds, **scene)
    try:
        return run_episode(ep, policy, rule=rule or Rule(), gate=gate)
    finally:
        close_episode(ep)


class RecordedPolicy:
    """Replays recorded per-step LEFT7 targets as chunks: ``chunk[i] = actions[t + i]`` for the current control step ``t``
    (padded with the last row). Any execution rule therefore executes exactly the recorded actions."""

    def __init__(self, actions, horizon: int = 32):
        self.actions, self.horizon = np.asarray(actions, np.float32), horizon

    def predict(self, obs):
        t = int(obs["step"])
        idx = np.minimum(np.arange(t, t + self.horizon), len(self.actions) - 1)
        return self.actions[idx]
