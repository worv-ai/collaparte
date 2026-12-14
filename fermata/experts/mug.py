"""hanging_mug: gated LEFT teacher over a recorded YAM source, perturbed RIGHT clock, labels and episode driver.

Paper data (A/B/C) are produced in two stages:
  1. source: the YAM expert plans both arms live and records 250 Hz drive controls (``controls.npz/json``,
     ``result.json``, events). Loaded here from a source directory (``load_source``).
  2. run: ``MugTeacher`` replays those controls. RIGHT follows a warped clock (pause = rate 0 for ``seconds`` at
     ``anchor``); LEFT follows its recorded program but is held by observed gates (mug presented, giver withdrawn
     from the *measured* pose, rack geometry). A 500-tick passive tail follows.

Only the protocol used for the recorded data is kept (``mug-observed-native-withdraw-ready-v5-pilot``): no
wait-skipping, no release-ready overlap, no release/withdraw-only domain.
Simulator-side measurements are injected (``make_scoring``: ``fermata.experts.mug_expert.scoring.SimScoring``).
"""
from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections import deque
from itertools import pairwise
from pathlib import Path

import numpy as np

from fermata import text

PROTOCOL = "mug-observed-native-withdraw-ready-v5-pilot"
TASK = "hanging_mug"
HZ, SAMPLE = 250, 15
TERMINAL_TICKS, SUPPORT_TICKS = 500, 250
NATIVE_ACTIONS = 900          # RoboTwin _eval_step_limit.yml: hanging_mug
CONTRACT = "leftright-p1-subtasks-v2"
ROLES = ("airborne receiver and rack hanger", "airborne giver")
BASE_TEXT = {  # LEFT-arm stages of hanging_mug
    "wait": "Keep the left hand clear and wait for the right hand to present the mug.",
    "approach_mug": "Approach the exposed grasp surface of the mug held by the right hand.",
    "receive_mug": "Grasp the exposed surface of the mug while the right hand still supports it.",
    "wait_giver_release": "Maintain the left mug grasp and wait for the right hand to release and withdraw.",
    "carry_mug": "Carry the received mug toward the rack while retaining the grasp.",
    "hang_mug": "Place the mug onto the rack hook.",
    "release_mug": "Release the mug after the rack supports it.",
    "withdraw": "Withdraw the left hand from the hanging mug.",
}


def warp_clock(length, anchor=None, steps=0, rate=1.0):
    """Source index and rate per physics tick; ``rate`` applies on [anchor, anchor+steps)."""
    if not (length > 1 and rate >= 0 and steps >= 0):
        raise ValueError("Invalid right clock")
    if steps and not (0 <= anchor < length - 1):
        raise ValueError("The perturbation must start within the right trajectory")
    values, rates, source, tick = [], [], 0.0, 0
    while source < length:
        speed = rate if steps and anchor <= tick < anchor + steps else 1.0
        values.append(min(source, length - 1))
        rates.append(speed)
        source += speed
        tick += 1
        if tick > length + steps + 2:
            raise RuntimeError("Right clock failed to advance")
    return np.asarray(values), np.asarray(rates)



class Source:
    """A recorded native source: controls, joint order/drive properties, executed events, reference report."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.result = json.loads((self.folder / "result.json").read_text())
        self.control = json.loads((self.folder / "controls.json").read_text())
        with np.load(self.folder / "controls.npz", allow_pickle=False) as d:
            self.targets, self.velocities, self.efforts = (np.asarray(d[k]) for k in ("targets", "velocities", "efforts"))
        path = Path(self.result.get("subtask_events") or "")
        local = self.folder / "events.json"
        self.events = (json.loads(path.read_text()) if path.is_file() else json.loads(local.read_text())
                       if local.is_file() else self.result["expert_events"])
        self.seed = int(self.result["seed"])

    def start(self, arm, stage):
        return next(e["start_tick"] for e in self.events if e["arm"] == arm and e["stage_id"] == stage)



class MugTeacher:
    def __init__(self, env, source: Source, scoring, *, anchor=None, seconds=0., rate=0., gates=True):
        self.env, self.src, self.scoring, self.gates = env, source, scoring, gates
        ref = self.reference = source.result
        if not ref["success"] or ref["role_variant"] != "main":
            raise ValueError("Mug teacher needs a successful Main source")
        for name, expected in ref["initial_object_positions"].items():
            if not np.allclose(np.asarray(getattr(env, name).get_pose().p, float), expected, rtol=0, atol=1e-7):
                raise ValueError(f"Frozen Mug initial geometry differs for {name}")
        after = ref["mug_factory_after_layout"]
        if not np.allclose(env.robot.left_entity.get_qpos(), np.asarray(after["qpos"], float), rtol=0, atol=1e-6):
            raise ValueError("Frozen Mug post-layout articulation differs")
        if not np.allclose(env.mug.get_pose().to_transformation_matrix(), np.asarray(after["mug_world"], float),
                           rtol=0, atol=1e-7):
            raise ValueError("Frozen Mug post-layout object orientation differs")
        self.control = source.control
        self.targets, self.velocities, self.efforts = source.targets, source.velocities, source.efforts
        self.joints = env.robot.left_entity.get_active_joints()
        self.names = [j.name for j in self.joints]
        if self.names != self.control["joint_names"] or self.control["hz"] != HZ:
            raise ValueError("Source joint order or physical clock differs")
        if ref["terminal_settling"]["actual_physics_ticks"] != TERMINAL_TICKS:
            raise ValueError("Only the 500-tick Mug terminal contract is supported")
        self.length = len(self.targets) - TERMINAL_TICKS
        self.event_steps = round(seconds * HZ)
        self.total_budget_ticks = NATIVE_ACTIONS * SAMPLE + (self.event_steps if rate == 0 else 0)
        self.phi, self.rates = warp_clock(self.length, anchor, self.event_steps, rate)
        self.events = source.events
        self.right_active_end = max(e["end_tick"] for e in self.events
                                    if e["arm"] == "right" and e["stage_id"] not in ("hold", "wait"))
        self.receive, self.carry, self.release = (source.start("left", s) for s in ("receive_mug", "carry_mug", "release_mug"))
        snap = next(e for e in ref["mug_phase_snapshots"] if e["event"]["arm"] == "left" and e["event"]["stage_id"] == "receive_mug")
        self.presentation = np.asarray(snap["mug_world"], float)[:3, 3]
        self.left = [i for i, n in enumerate(self.names) if n.startswith("left_")]
        self.right = [i for i, n in enumerate(self.names) if n.startswith("right_")]
        idle = self.targets[self.right_active_end:self.length, self.right]
        if not len(idle) or not np.allclose(idle, idle[0], rtol=0, atol=1e-9):
            raise ValueError("Mug right idle tail contains an unmodelled action")
        if not np.allclose(self.velocities[self.right_active_end:self.length, self.right], 0, rtol=0, atol=1e-9):
            raise ValueError("Mug right idle tail contains a velocity command")
        idx = self.names.index
        self.arm_left = [idx(f"left_joint{i}") for i in range(1, 7)]
        self.arm_right = [idx(f"right_joint{i}") for i in range(1, 7)]
        self.giver_fingers = [idx(f"right_joint{i}") for i in (7, 8)]
        giver_release = next(e for e in self.events if e["arm"] == "right" and e["stage_id"] == "release_mug")
        self.giver_open_target = self.targets[giver_release["end_tick"] - 1, self.giver_fingers]
        self.final_giver_open_target = self.targets[self.right_active_end - 1, self.giver_fingers].copy()
        self.right_withdraw_goal_q = self.targets[self.right_active_end - 1, self.arm_right]
        final = next(e for e in ref["mug_phase_snapshots"] if e["event"]["arm"] == "left" and e["event"]["stage_id"] == "release_mug")
        self.right_withdraw_goal_tcp = np.asarray(final["right_tcp"][:3], float)
        self.safe_wait_intervals = []
        for e in self.events:
            if e["arm"] != "left" or e["stage_id"] not in ("wait", "wait_giver_release"):
                continue
            a, b = e["start_tick"], e["end_tick"]
            seg = self.targets[a:b, self.left]
            static = (len(seg) and np.allclose(seg, seg[0], rtol=0, atol=1e-9)
                      and np.allclose(self.velocities[a:b, self.left], 0, rtol=0, atol=1e-9))
            self.safe_wait_intervals.append({**e, "static_arm_and_gripper_targets": bool(static)})
        self.now, self.left_index = 0, 0
        self.trace, self.history, self.transitions = [], deque(), []
        self.safety_events, self.last_safety_state = [], None
        self.active = {"left": None, "right": None}
        self.start_mug = np.asarray(env.mug.get_pose().p, float)
        self.release_ready_since = self.withdraw_ready_since = None
        self.observed_giver_grasp = self.observed_receiver_grasp = False
        self.confirm_ticks = math.ceil(.060 / float(env.scene.get_timestep()))
        self.protocol = PROTOCOL
        self.sampling = {
            "anchor_tick": anchor, "requested_seconds": seconds, "requested_rate": rate,
            "requested_steps": self.event_steps, "physics_hz": HZ, "right_active_source_end": self.right_active_end,
            "recorded_core_end": self.length, "shorten_observed_waits": False, "shorten_giver_wait": False,
            "require_observed_release": False, "gates_enabled": bool(gates), "source": str(source.folder),
            "right_clock_only": True, "require_withdrawn_pose": True, "native_static_waits_preserved": True,
            "withdraw_exit_rule": {
                "actual_arm_max_error_rad": .01, "actual_final_open_error_fraction": .02, "no_actual_right_contact": True,
                "confirmation_seconds": .060, "final_open_target": self.final_giver_open_target.tolist(),
                "narrow_release_target_not_used": self.giver_open_target.tolist(),
                "native_withdraw_goal_q": self.right_withdraw_goal_q.tolist()},
            "first_withdraw_ready_tick": None}

    def observe(self):
        env = self.env
        evidence = self.scoring.observe()
        item = evidence["objects"]["mug"]
        force = item["finger_force_N"]
        grasp = {s: len(f := list(force[s].values())) == 2 and all(float(x) >= 0.1 for x in f) for s in ("left", "right")}
        right_touch = item["robot_contact_by_arm"]["right"]
        left_touch = item["robot_contact_by_arm"]["left"]
        rack = "rack" in item["nonrobot_neighbors"]
        pos = np.asarray(env.mug.get_pose().p, float)
        self.history.append((self.now, pos.copy()))
        while len(self.history) > 1 and self.history[1][0] <= self.now - 125:
            self.history.popleft()
        settled = self.history[0][0] <= self.now - 125 and all(np.linalg.norm(p - pos) < .006 for _, p in self.history)
        presented = bool(grasp["right"] and pos[2] > self.start_mug[2] + .02 and settled
                         and np.linalg.norm(pos - self.presentation) < .02)
        tcp = np.asarray(env.robot.get_right_tcp_pose()[:3], float)
        clear = not right_touch and np.linalg.norm(tcp - pos) > .06
        own = np.asarray(env.robot.left_entity.get_qpos(), float)
        target = self.targets[max(0, self.left_index - 1)]
        arrived = float(np.max(np.abs(own[self.arm_left] - target[self.arm_left]))) <= .01
        stroke = abs(float(env.robot.right_gripper_scale[1] - env.robot.right_gripper_scale[0]))
        open_err = float(np.max(np.abs(own[self.giver_fingers] - self.giver_open_target))) / stroke
        unloaded = bool(grasp["left"] and not right_touch and open_err <= .02)
        self.release_ready_since = (None if not unloaded else self.now if self.release_ready_since is None
                                   else self.release_ready_since)
        release_ready = bool(unloaded and self.now - self.release_ready_since >= 15)
        geometry = bool(env.check_success())
        load_supported = self.scoring.support(geometry, evidence, self.now)
        state = {"left_grasp": bool(grasp["left"]), "right_grasp": bool(grasp["right"]), "right_hand_clear": bool(clear),
                 "right_contact": bool(right_touch), "mug_world_xyz": pos.tolist(),
                 "giver_release_opening_error_fraction": open_err, "giver_release_observed_ready": release_ready,
                 "right_tcp_xyz": tcp.tolist(),
                 "right_withdraw_joint_max_error_rad": float(np.max(np.abs(own[self.arm_right] - self.right_withdraw_goal_q))),
                 "right_withdraw_tcp_position_error_m": float(np.linalg.norm(tcp - self.right_withdraw_goal_tcp)),
                 "mug_presented": presented, "rack_supports_mug": bool(rack), "native_hanging_geometry": geometry,
                 "release_ready_geometry": geometry, "actual_rack_load_support": bool(load_supported),
                 "actual_rack_contact": bool(rack),
                 "released_onto_rack": bool(rack and not left_touch and not right_touch),
                 "left_own_arrived": bool(arrived),
                 "min_finger_force_N": {s: min(force[s].values()) for s in ("left", "right")}}
        sig = tuple(state[k] for k in ("left_grasp", "right_grasp", "right_contact"))
        if sig != self.last_safety_state:
            self.safety_events.append({"physics_step": self.now, "left_source_tick": self.left_index,
                                       "right_source_tick": float(self.phi[min(self.now, len(self.phi) - 1)]), **state})
            self.last_safety_state = sig
        # measured withdrawal of the giver: armed only by actual giver grasp, then actual receiver grasp
        fin_err = float(np.max(np.abs(own[self.giver_fingers] - self.final_giver_open_target))) / stroke
        self.observed_giver_grasp |= state["right_grasp"]
        self.observed_receiver_grasp |= bool(self.observed_giver_grasp and state["left_grasp"])
        armed = self.observed_giver_grasp and self.observed_receiver_grasp
        measured = bool(armed and state["right_withdraw_joint_max_error_rad"] <= .01 and not state["right_contact"]
                        and fin_err <= .02)
        if not measured:
            self.withdraw_ready_since = None
        elif self.withdraw_ready_since is None:
            self.withdraw_ready_since = self.now
        ready = bool(measured and self.now - self.withdraw_ready_since >= self.confirm_ticks)
        state.update(withdraw_observer_armed=bool(armed), giver_grasp_observed=bool(self.observed_giver_grasp),
                     receiver_grasp_observed=bool(self.observed_receiver_grasp),
                     giver_final_opening_error_fraction=fin_err, right_withdraw_measured_condition=measured,
                     right_withdraw_observed_ready=ready,
                     right_withdraw_confirmed_for_seconds=0. if self.withdraw_ready_since is None else
                     (self.now - self.withdraw_ready_since) * float(self.env.scene.get_timestep()))
        if ready and self.sampling["first_withdraw_ready_tick"] is None:
            self.sampling.update(
                first_withdraw_ready_tick=self.now,
                right_source_tick_at_first_withdraw_ready=float(self.phi[min(self.now, len(self.phi) - 1)]),
                first_withdraw_ready_evidence={k: state[k] for k in (
                    "right_withdraw_joint_max_error_rad", "right_withdraw_tcp_position_error_m", "right_contact",
                    "giver_final_opening_error_fraction", "right_withdraw_confirmed_for_seconds",
                    "withdraw_observer_armed", "giver_grasp_observed", "receiver_grasp_observed")})
        return state

    def stage(self, side, index):
        return next((e["stage_id"] for e in self.events if e["arm"] == side and e["start_tick"] <= index < e["end_tick"]), "hold")

    def static_wait(self):
        return any(e["start_tick"] <= self.left_index < e["end_tick"] and e["static_arm_and_gripper_targets"]
                   for e in self.safe_wait_intervals)

    def decision(self, state):
        """(blocked, waiting, reason): ``blocked`` freezes LEFT's source clock, ``waiting`` is the WAIT label."""
        s = state
        blocked, reason = False, None
        if self.gates:
            if self.left_index == self.receive and not s["mug_presented"]:
                blocked, reason = True, "await_presented_mug"
            elif self.left_index == self.carry and not (s["left_grasp"] and not s["right_grasp"] and s["right_hand_clear"]):
                blocked, reason = True, "await_giver_release"
            elif self.left_index == self.release and not s["native_hanging_geometry"]:
                blocked, reason = True, "await_native_hanging_geometry"
        phase, static = self.stage("left", self.left_index), self.static_wait()
        waiting = blocked and s["left_own_arrived"] and reason != "await_native_hanging_geometry"
        if self.gates and phase == "wait" and static and s["left_own_arrived"] and not s["mug_presented"]:
            waiting, reason = True, "await_presented_mug"
        if self.gates and phase == "wait_giver_release" and static and s["left_own_arrived"] and s["left_grasp"] \
                and not s["right_hand_clear"]:
            waiting, reason = True, "await_giver_release"
        if self.gates:  # measured-withdraw exit replaces the giver-release rules above
            if self.left_index == self.carry:
                blocked = not (s["left_grasp"] and s["right_withdraw_observed_ready"])
                waiting = bool(blocked and s["left_own_arrived"] and s["left_grasp"])
                reason = "await_giver_release" if blocked else None
            if phase == "wait_giver_release" and static:
                waiting = bool(s["left_own_arrived"] and s["left_grasp"] and not s["right_withdraw_observed_ready"])
                reason = "await_giver_release" if waiting else None
        return blocked, bool(waiting), reason

    def run(self, callback=None):
        env = self.env
        old_qf = env.robot._entity_qf
        effort = self.efforts[0].copy()
        env.robot._entity_qf = lambda entity: entity.set_qf(effort)
        max_ticks = self.total_budget_ticks - TERMINAL_TICKS

        def row(now, left_index, right_tick, rate, blocked, waiting, reason, state, **extra):
            return {"physics_step": now, "left_source_tick": left_index, "right_source_tick": right_tick,
                    "right_rate": rate, "wait_label": waiting, "gate_label_valid": reason != "await_native_hanging_geometry",
                    "teacher_gate_open": not (blocked or waiting), "gate_reason": reason,
                    "actual_left_hold": blocked or waiting, "left_source_clock_paused": blocked, **extra, **state,
                    "actual_qpos": list(map(float, env.robot.left_entity.get_qpos()))}

        state = self.observe()
        b, w, r = self.decision(state)
        self.trace.append(row(0, 0, 0., 1., b, w, r, state))
        try:
            while self.now < max_ticks and (self.left_index < self.length or
                                            self.phi[min(self.now, len(self.phi) - 1)] < self.right_active_end):
                state = self.observe()
                blocked, waiting, reason = self.decision(state)
                left_tick = min(max(0, self.left_index - int(blocked)), self.length - 1)
                right_tick = self.phi[min(self.now, len(self.phi) - 1)]
                lo, hi = int(right_tick), min(int(right_tick) + 1, self.length - 1)
                weight = right_tick - lo
                position, velocity = self.targets[left_tick].copy(), self.velocities[left_tick].copy()
                effort = self.efforts[left_tick].copy()
                R = self.right
                position[R] = (1 - weight) * self.targets[lo, R] + weight * self.targets[hi, R]
                speed = self.rates[min(self.now, len(self.rates) - 1)]
                velocity[R] = ((1 - weight) * self.velocities[lo, R] + weight * self.velocities[hi, R]) * speed
                effort[R] = (1 - weight) * self.efforts[lo, R] + weight * self.efforts[hi, R]
                if blocked:
                    velocity[self.left] = 0
                for side, index in (("left", self.left_index), ("right", right_tick)):
                    phase = ("wait" if side == "left" and waiting and reason == "await_presented_mug" else
                             "wait_giver_release" if side == "left" and waiting and reason == "await_giver_release"
                             else self.stage(side, index))
                    if phase != self.active[side]:
                        if callback:
                            callback("start", {"arm": side, "stage_id": phase, "object_id": "mug"})
                        self.active[side] = phase
                        self.transitions.append({"physics_step": self.now, "side": side, "stage": phase})
                for i, joint in enumerate(self.joints):
                    # frozen native joint-drive properties are part of the recorded expert
                    tick = left_tick if i in self.left else right_tick
                    props = max((p for p in self.control["drive_changes"] if p["tick"] <= tick), key=lambda p: p["tick"])
                    _, stiffness, damping, force, mode = next(p for p in props["joints"] if p[0] == joint.name)
                    joint.set_drive_property(stiffness, damping, force_limit=force, mode=mode)
                    joint.set_drive_target(float(position[i]))
                    joint.set_drive_velocity_target(float(velocity[i]))
                for side in ("left", "right"):
                    lo_, hi_ = getattr(env.robot, f"{side}_gripper_scale")
                    value = float(np.clip((position[self.names.index(side + "_joint7")] - lo_) / (hi_ - lo_), 0, 1))
                    setattr(env.robot, side + "_gripper_val", value)
                env.robot._entity_qf(env.robot.left_entity)
                env.scene.step()
                self.now += 1
                if not blocked:
                    self.left_index += 1
                if self.now % SAMPLE == 0:
                    cur = self.observe()
                    nb, nw, nr = self.decision(cur)
                    self.trace.append(row(self.now, self.left_index, float(right_tick), float(speed), nb, nw, nr, cur,
                                          previous_interval_left_hold=blocked or waiting,
                                          previous_interval_source_clock_paused=blocked))
            if self.left_index < self.length:
                raise RuntimeError(f"Mug dependency gate did not open: {self.active}")
            # install the first terminal target/velocity/effort; the 500-tick passive tail is run by the caller
            for i, joint in enumerate(self.joints):
                joint.set_drive_target(float(self.targets[self.length][i]))
                joint.set_drive_velocity_target(float(self.velocities[self.length][i]))
            env.robot.left_entity.set_qf(self.efforts[self.length].copy())
            if callback:
                for side in ("left", "right"):
                    callback("start", {"arm": side, "stage_id": "hold", "object_id": None})
            return env.info
        finally:
            anchor = self.sampling["anchor_tick"]
            applied = max(0, min(self.event_steps, self.now - anchor)) if anchor is not None else 0
            self.sampling.update(actual_applied_steps=applied, actual_applied_seconds=applied / HZ,
                                 actual_start_tick=anchor if applied else None,
                                 actual_end_tick=anchor + applied if applied else None,
                                 fully_applied=applied == self.event_steps, actual_teacher_end_tick=self.now)
            env.robot._entity_qf = old_qf



def base_text(stage):
    return BASE_TEXT.get(stage, "Keep the {arm} arm in its current position.").format(arm="left").strip().lower()


def entry_predicates(stage):
    if stage in ("receive_mug", "approach_mug"):
        return {"right_grasp": True, "mug_presented": True}
    if stage in ("carry_mug", "hang_mug"):
        return {"left_grasp": True, "right_grasp": False, "right_hand_clear": True}
    return {"rack_supports_mug": True} if stage == "release_mug" else {}


def completion_predicates(stage, obj):
    o = str(obj) if obj is not None else stage.split("_", 1)[-1]
    if stage.startswith("approach"):
        return {f"left_at_pregrasp_{o}": True}
    if stage.startswith(("grasp", "receive")):
        return {"left_grasp": True}
    if stage.startswith(("support_", "takeover_support_")):
        return {f"left_supports_{o}": True}
    if stage.startswith("release_"):
        return {f"left_released_{o}": True}
    if stage.startswith("withdraw"):
        return {f"left_clear_of_{o}": True}
    if stage in ("wait", "wait_object", "wait_object_placement", "wait_giver_release"):
        return {"partner_dependency_complete": True}
    return {f"left_{stage}_complete": True}


def complete_events(events, total, episode_id):
    """Per-arm half-open spans covering [0, total): gaps become hold/wait from the executed grasp history."""
    out = []
    for arm in ("left", "right"):
        spans = sorted((dict(e) for e in events if e["arm"] == arm and e["end_tick"] > e["start_tick"]),
                       key=lambda e: e["start_tick"])
        cursor, held = 0, None

        def gap(a, b):
            stage = "hold"
            if held == "mug":
                stage = "wait_giver_release" if arm == "left" else "wait"
            elif a == 0 and arm == "left":
                stage = "wait"
            return {"task": TASK, "episode_id": episode_id, "arm": arm, "stage_id": stage, "object_id": held,
                    "start_tick": a, "end_tick": b, "physics_hz": HZ, "contract_version": CONTRACT,
                    "role_variant": "main", "completion_evidence": {}, "gap_command_from_expert_held_object": held}

        for e in spans:
            if e["start_tick"] < cursor or e["end_tick"] > total:
                raise ValueError("Expert spans overlap or exceed physical duration")
            if e["start_tick"] > cursor:
                out.append(gap(cursor, e["start_tick"]))
            e.update(task=TASK, episode_id=episode_id, physics_hz=HZ, contract_version=CONTRACT, role_variant="main")
            out.append(e)
            if e["stage_id"].startswith(("grasp_", "receive_", "support_", "takeover_support_")):
                held = e.get("object_id")
            elif e["stage_id"].startswith("release_"):
                held = None
            cursor = e["end_tick"]
        if cursor < total:
            out.append(gap(cursor, total))
    return sorted(out, key=lambda e: (e["start_tick"], e["arm"]))


def annotate(frame_ticks, events, episode_id):
    """LEFT label per sampled frame from the executed per-arm spans, with the reviewed instruction text."""
    ticks = list(map(int, frame_ticks))
    by_arm = {"left": [], "right": []}
    for e in events:
        by_arm[e["arm"]].append(dict(e))
    for spans in by_arm.values():
        spans.sort(key=lambda s: s["start_tick"])
        if any(a["end_tick"] > b["start_tick"] for a, b in pairwise(spans)):
            raise ValueError("Overlapping expert labels on one arm")

    def at(arm, tick):
        spans = by_arm[arm]
        i = bisect_right([s["start_tick"] for s in spans], tick) - 1
        if i < 0:
            return None, None
        if tick >= spans[i]["end_tick"]:
            return (i, spans[i]) if tick == ticks[-1] and tick == spans[-1]["end_tick"] else (None, None)
        return i, spans[i]

    rows = []
    for n, tick in enumerate(ticks):
        index, ev = at("left", tick)
        if ev is None:
            raise ValueError(f"Missing explicit left hold/wait/action event at tick {tick}")
        ri, right = at("right", tick)
        stage, obj = ev["stage_id"], ev.get("object_id")
        following = ticks[n + 1] if n + 1 < len(ticks) else tick
        same = following - tick == SAMPLE and (following < ev["end_tick"] or following == ticks[-1] == ev["end_tick"])
        rows.append({
            "task": TASK, "episode_id": episode_id, "arm": "left", "frame_index": n, "physics_step": tick,
            "seconds": tick / HZ, "contract_version": CONTRACT, "role_variant": "main",
            "label_source": "executed-expert-events-v2", "subtask": stage, "instruction": text.instruction(TASK, stage, obj),
            "object": obj, "segment_id": index, "physical_label_valid": True, "next_action_valid": bool(same),
            "next_action_dt_seconds": SAMPLE / HZ if same else None,
            "completion_evidence": ev.get("completion_evidence", {}), "entry_predicates": entry_predicates(stage),
            "completion_predicates": completion_predicates(stage, obj),
            "right_subtask": None if right is None else right["stage_id"], "right_segment_id": ri,
            "source_instruction": base_text(stage), "task_instruction_version": text.VERSION})
    return rows


def merge_gate_labels(rows, teacher_json, trace):
    """Attach the teacher's per-frame WAIT/gate labels (``export_rgb`` of the recorded pipeline)."""
    by_tick = {r["physics_step"]: r for r in trace}
    for row in rows:
        tick = row["physics_step"]
        if tick <= teacher_json["steps"]:
            t = by_tick[tick]
            row.update({k: t[k] for k in ("wait_label", "gate_label_valid", "teacher_gate_open", "gate_reason",
                                          "actual_left_hold", "left_source_clock_paused")})
            row["gate_label_source"] = teacher_json["protocol"]
            native_wait = not row["wait_label"] and any(
                e["stage_id"] == "wait_giver_release" and e["static_arm_and_gripper_targets"]
                and e["start_tick"] <= t["left_source_tick"] < e["end_tick"] for e in teacher_json["safe_wait_intervals"])
            if native_wait:
                row.update(gate_label_valid=False, gate_mask_reason=
                           "native giver withdrawal wait: immediate carry readiness unverified")
        else:
            row.update(wait_label=False, gate_label_valid=True, teacher_gate_open=True, gate_reason=None,
                       actual_left_hold=False, left_source_clock_paused=False,
                       gate_label_source="official-passive-terminal-tail")
    return rows


def episode_labels(res, teacher, episode_id):
    """Per-frame LEFT label rows and the executed events of one teacher episode: executed spans, the teacher's gate labels and the
    frame signals."""
    events = complete_events([e for e in res["stage_events"] if e["end_tick"] > e["start_tick"]], res["ticks"], episode_id)
    rows = merge_gate_labels(annotate(res["sample_ticks"], events, episode_id),
                             {"protocol": teacher.protocol, "steps": teacher.now, "safe_wait_intervals": teacher.safe_wait_intervals},
                             teacher.trace)
    for row, signals in zip(rows, res["signals"], strict=True):
        row["signals"] = signals
        row.update(signals)
    armed, by_tick = False, {r["physics_step"]: r for r in teacher.trace}
    for row in rows:   # partner exit inputs (data.events.GATES): the presented mug; the giver withdrawn after it grasped, hand clear and open
        t = by_tick.get(row["physics_step"])
        armed = armed or bool(t and t["right_grasp"])
        row["partner"] = {} if t is None else {"mug_presented": t["mug_presented"], "withdraw_measured": bool(
            armed and not t["right_contact"] and t["giver_final_opening_error_fraction"] <= .02)}
    return rows, events



def run_episode(env, source: Source, make_scoring, *, anchor=None, seconds=0., rate=0., recorder=None):
    """Run one teacher episode on ``env`` (a built, laid-out hanging_mug scene) and return its recorded arrays.

    ``make_scoring()`` returns a fresh ``SimScoring`` (the teacher, the cooperation tracker and the terminal scorer are
    independent stateful observers, as recorded).
    """
    teacher = MugTeacher(env, source, make_scoring(), anchor=anchor, seconds=seconds, rate=rate)
    out = drive(env, teacher.run, make_scoring, recorder=recorder)
    out["teacher"] = teacher
    return out


def mug_state(env):
    return {"mug_world": env.mug.get_pose().to_transformation_matrix().tolist(),
            "left_tcp": list(map(float, env.robot.get_left_tcp_pose())),
            "right_tcp": list(map(float, env.robot.get_right_tcp_pose())),
            "joint_names": [j.name for j in env.robot.left_entity.get_active_joints()],
            "qpos": env.robot.left_entity.get_qpos().tolist(),
            "drive_targets": [float(j.get_drive_target()[0]) for j in env.robot.left_entity.get_active_joints()]}


def drive(env, play, make_scoring, *, recorder=None):
    """Execute ``play(callback)`` (the teacher's run, or the YAM expert's play_once) on ``env``: record the per-tick drive
    controls, 15-tick samples, executed stage events and cooperation evidence, then the 500-tick passive tail and scoring.
    Returns dict(controls, sample_ticks, signals, stage_events, snapshots, success, ticks, cooperation, terminal,
    completion)."""
    coop_scoring = make_scoring()
    tracker = Cooperation()
    original_step, original_picture = env.scene.step, env._take_picture
    joints = env.robot.left_entity.get_active_joints()
    targets, velocities, efforts, props = [], [], [], []
    stage_events, active, snapshots = [], {}, []
    sample_ticks, signals = [], []
    state = {"tick": 0, "prev_props": None, "coop": {}}

    def capture():
        if recorder:
            recorder.capture(state["tick"])
        sample_ticks.append(state["tick"])
        signals.append({**coop_scoring.signals(), **state["coop"]})

    def step():
        targets.append([float(j.get_drive_target()[0]) for j in joints])
        velocities.append([float(j.get_drive_velocity_target()[0]) for j in joints])
        efforts.append(env.robot.left_entity.get_qf().copy())
        cur = [(j.name, float(j.stiffness), float(j.damping), float(j.force_limit), j.drive_mode) for j in joints]
        if cur != state["prev_props"]:
            props.append({"tick": state["tick"], "joints": cur})
            state["prev_props"] = cur
        original_step()
        state["tick"] += 1
        state["coop"] = handover_observation(env, coop_scoring.observe())
        tracker.observe(state["tick"], state["coop"])
        if state["tick"] % SAMPLE == 0:
            capture()

    def callback(kind_, event):
        arm = event["arm"]
        if kind_ == "start":
            if event["stage_id"] in ("receive_mug", "release_mug"):
                snapshots.append({"event": dict(event), "tick": state["tick"], **mug_state(env)})
            if arm in active:
                active.pop(arm)["end_tick"] = state["tick"]
            row = {**event, "start_tick": state["tick"]}
            stage_events.append(row)
            active[arm] = row
        elif kind_ == "end" and arm in active:
            active.pop(arm)["end_tick"] = state["tick"]

    env._take_picture, env.scene.step = (lambda: None), step
    capture()
    try:
        play(callback)
        support = []
        for _ in range(TERMINAL_TICKS):
            env.scene.step()
            support.append(bool(coop_scoring.support(bool(env.check_success()), None, state["tick"])))
    finally:
        env.scene.step, env._take_picture = original_step, original_picture
    tick = state["tick"]
    terminal = make_scoring()
    native = bool(env.check_success())
    physical = bool(terminal(native))
    stable = len(support) >= SUPPORT_TICKS and all(support[-SUPPORT_TICKS:])
    coop = tracker.evidence()
    success = bool(env.plan_success and physical and cooperation_complete(coop) and stable)
    for e in active.values():
        e["end_tick"] = tick
    return {"controls": {"targets": np.asarray(targets), "velocities": np.asarray(velocities),
                         "efforts": np.asarray(efforts), "drive_changes": props, "joint_names": [j.name for j in joints]},
            "sample_ticks": sample_ticks, "signals": signals, "stage_events": stage_events,
            "snapshots": snapshots, "success": success, "ticks": tick, "cooperation": coop,
            "terminal": {"protocol": "mug-passive500-final250-v1", "actual_physics_ticks": len(support),
                         "native_physical_released_support_last250": stable},
            "completion": terminal.summary()}


def handover_observation(env, evidence):
    item = evidence["objects"]["mug"]
    obs = {"object_position": list(map(float, env.mug.get_pose().p)),
           "object_target_contact": "rack" in item["nonrobot_neighbors"],
           "object_airborne": not item["nonrobot_neighbors"]}
    for side in ("left", "right"):
        f = list(item["finger_force_N"][side].values())
        obs[side + "_grasp"] = len(f) == 2 and all(float(x) >= 0.1 for x in f)
        obs[side + "_contact"] = item["robot_contact_by_arm"][side]
    return obs


class Cooperation:
    """Causal handover evidence (giver = right, receiver = left, airborne): HandoverProgress for hanging_mug."""

    def __init__(self, retained_ticks=25, transport_m=0.02):
        self.retained, self.transport = retained_ticks, transport_m
        self.prev_tick = None
        self.giver_seen = self.bilateral = self.excl = self.excl_air = False
        self.since = self.origin = None
        self.verified = self.carried = self.placed = False
        self.prev_receiver = self.pending = False
        self.events = {}

    def observe(self, tick, o):
        if self.prev_tick is not None and tick < self.prev_tick:
            raise ValueError("Handover observations must preserve physical time")
        self.prev_tick = tick
        giver, receiver = o.get("right_grasp") is True, o.get("left_grasp") is True
        released = o.get("right_contact") is False
        pos = o.get("object_position")
        self.giver_seen |= giver
        if giver and not receiver:
            self.excl = True
            if o.get("object_airborne") is True:
                self.excl_air = True
        if giver and receiver and self.excl_air:
            self.bilateral = True
            self.events.setdefault("receiver_acquired_before_giver_release_tick", tick)
        if self.bilateral and released and receiver:
            if self.since is None:
                self.since = tick
                self.origin = None if pos is None else list(pos)
                self.events.setdefault("giver_release_with_receiver_contact_tick", tick)
            if tick - self.since >= self.retained:
                self.verified = True
                self.events.setdefault("receiver_retained_load_tick", tick)
            if self.origin is not None and pos is not None and math.dist(self.origin, pos) >= self.transport:
                self.carried = True
                self.events.setdefault("receiver_exclusive_transport_tick", tick)
        else:
            self.since = self.origin = None
        if giver or o.get("right_contact") is True:
            self.pending = False
        if self.verified and self.carried and released and not receiver and self.prev_receiver:
            self.pending = True
        if self.pending and released and not receiver and o.get("object_target_contact") is True:
            self.placed = True
            self.events.setdefault("receiver_target_release_tick", tick)
        self.prev_receiver = receiver

    def evidence(self):
        return {"protocol": "physical-handover-cooperation-v2", "task": TASK, "role_variant": "main",
                "require_release_evidence": True, "require_airborne": True, "giver": "right", "receiver": "left",
                "giver_grasp_observed": self.giver_seen, "giver_exclusive_grasp_observed": self.excl,
                "giver_exclusive_airborne_grasp_observed": self.excl_air, "bilateral_handover_observed": self.bilateral,
                "handover_verified": self.verified, "receiver_carried": self.carried, "receiver_placed": self.placed,
                "retained_ticks": self.retained, "transport_threshold_m": self.transport, "events": dict(self.events),
                "meaning": "measured cooperation milestones; combine with terminal native and physical success"}


def cooperation_complete(e):
    return (e["protocol"] == "physical-handover-cooperation-v2" and e["require_release_evidence"] is True
            and e["require_airborne"] is True
            and all(e[k] is True for k in ("handover_verified", "receiver_carried", "receiver_placed")))
