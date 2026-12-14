"""Fabrica collection = the evaluation replay with the LEFT teacher in place of the policy.

``tape_from_controls`` turns a fresh-native source (both-arm ``controls.npz``) into the RIGHT partner tape;
``fermata.sim.tape`` applies the pause (``Tape.with_pause(anchor, s, mode='both_arms')``); ``run_prefix`` builds nothing itself:
it replays the tape through ``sim.partner.Partner`` while ``FixedPrefixLeft.tick`` owns LEFT's drive targets, sampling the
actual physical state every 15 ticks (``sim.record.Recorder``; the family renders those states afterwards).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from fermata.sim.partner import Partner
from fermata.sim.record import SAMPLE, Recorder
from fermata.sim.success import entity_ids, finger_forces
from fermata.sim.tape import Tape

PAUSE_ACTIONS = lambda seconds: math.ceil(seconds / 0.06 - 1e-9)


def tape_arrays(control_path, layout):
    """RIGHT 250 Hz tape arrays from recorded native controls; row 0 is the initial state (= row 0 of the controls)."""
    control_path = Path(control_path)
    names = json.loads(control_path.with_suffix(".json").read_text())["joint_names"]
    arm = [names.index(n) for n in layout["arm_joints"]]
    fingers = [names.index(n) for n in layout["grip_joints"]]
    with np.load(control_path) as s:
        targets, velocities = s["targets"], s["velocities"]
    if targets.shape != velocities.shape or not np.isfinite(targets).all() or len(targets) < 2:
        raise ValueError("Native source control trace is invalid")
    lo, hi = layout["grip_scale"]
    grip = np.clip((targets[:, fingers[0]] - lo) / (hi - lo), 0, 1)
    first = lambda v: np.concatenate((v[:1], v), axis=0)
    n = len(grip) + 1
    return {"fps": np.array([250]), "right_arm_250hz_f64": first(targets[:, arm]), "right_grip_250hz_f64": first(grip),
            "right_arm_vel_250hz_f64": first(velocities[:, arm]),
            "right_grip_joint_250hz_f64": first(targets[:, fingers]),
            "right_grip_joint_vel_250hz_f64": first(velocities[:, fingers]), "right_phi_250hz_f64": first(grip),
            "right_qf_250hz": np.ones(n, bool), "right_exact_250hz": np.zeros(n, bool)}


def drive_changes(control):
    """Right-joint drive gains as recorded (cap insertion ramps them); tape index = tick + 1."""
    out, previous = [], None
    for row in control["drive_changes"]:
        right = [j for j in row["joints"] if j[0].startswith("right_")]
        if right != previous:
            out.append({"index": row["tick"] + 1, "joints": right})
            previous = right
    return out


class _Before:
    """env.scene stand-in under the partner: LEFT's teacher sets its targets just before every physics step."""

    def __init__(self, scene, teacher):
        self.scene, self.teacher, self.partner = scene, teacher, None

    def __getattr__(self, name):
        return getattr(self.scene, name)

    def step(self):
        self.teacher.tick(self.partner.steps)
        self.scene.step()


def partner_signals(env, partner):
    """Inputs of the partner exit predicate (``data.events.GATES``) at the current tick. ``("support", part)``: RIGHT's weakest fingertip
    force on the part it supports; ``("mates", pairs)``: every listed mate is within pose tolerance AND in actual contact."""
    kind, arg = partner or (None, None)
    if kind == "support":
        return {"support_min_finger_force_N": min(finger_forces(env, env.parts[arg]).values())}
    if kind != "mates":
        return {}
    state, ids, touching = env.assembly_state(), {}, set()
    for pair in arg:
        ids.update({p: entity_ids(env.parts[p]) for p in pair.split("|")})
    for contact in env.scene.get_contacts():
        if any(p.separation <= 0 or np.linalg.norm(p.impulse) > 1e-6 for p in contact.points):
            hit = {p for e in contact.bodies for p, i in ids.items() if e.entity.per_scene_id in i}
            touching.update(f"{a}|{b}" for a in hit for b in hit if a != b)
    return {"mates_aligned": all(state[pair]["effective_position_error_m"] < 0.0015 and state[pair]["rotation_error_rad"] < 0.0873
                                 and pair in touching for pair in arg)}


def run_prefix(env, tape: Tape, teacher, scorer, *, action_limit: int, partner=None):
    """Replay ``tape`` with ``teacher`` as LEFT until the goal is reached, the teacher fails or the budget ends.

    ``partner``: (kind, argument) of the partner exit signal recorded with every frame, see ``partner_signals``.
    Returns dict(success, phys_steps, recorder (physical states + teacher gate samples every 15 ticks), left_expert, termination_reason).
    Budget: ``action_limit`` 60 ms actions of 15 ticks each (the task step limit plus the granted pause actions).
    """
    def sample():
        return {"wait_label": bool(teacher.wait_label), "gate_label_valid": getattr(teacher, "gate_label_valid", True),
                "teacher_gate_open": not bool(teacher.wait_label), "wait_reason": teacher.wait_reason,
                "phase_part": teacher.phases[-1].get("part") if teacher.phases else None,
                "phase": teacher.phases[-1]["stage_id"] if teacher.phases else None, "left_source_tick": teacher.left_source_tick,
                "partner": partner_signals(env, partner)}

    recorder = Recorder(env, render=False, extra=sample)
    scene = env.scene
    wrapper = _Before(scene, teacher)
    part = Partner(env, tape, on_physics_step=recorder.on_step)
    wrapper.partner = part
    part.scene = wrapper                              # Partner steps the wrapper, which ticks the teacher first
    env.take_action_cnt, env.eval_success = 0, False
    recorder.capture(0)
    try:
        env.scene = part
        while env.take_action_cnt < action_limit and not env.eval_success:
            if teacher.error:
                break
            env.take_action_cnt += 1
            for _ in range(SAMPLE):
                env.scene.step()
                if env.check_success():
                    env.eval_success = True
                    break
        recorder.capture(part.steps)
    finally:
        env.scene = scene
        report = teacher.summary()
        teacher.close()
    return {"success": bool(env.eval_success), "phys_steps": part.steps, "action_budget": action_limit,
            "termination_reason": "success" if env.eval_success else ("teacher_error" if teacher.error else "action_limit"),
            "recorder": recorder, "left_expert": report}


def action_limit(robotwin, task, pause_seconds=0.0):
    """RoboTwin's per-task step limit (1000 for the Fabrica tasks, which it does not list) plus whole 60 ms actions for the pause."""
    import yaml

    limits = yaml.safe_load((Path(robotwin) / "task_config/_eval_step_limit.yml").read_text())
    return int(limits.get(task, 1000)) + (PAUSE_ACTIONS(pause_seconds) if pause_seconds else 0)
