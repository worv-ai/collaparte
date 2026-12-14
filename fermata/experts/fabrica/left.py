"""Fabrica LEFT teacher: the recorded fresh-native LEFT path replayed against the (perturbed) RIGHT tape.

The source path is never replanned, skipped or rewound; LEFT's source clock is only *held* while an observed
dependency is unresolved (RIGHT base support not yet stable before pickup; support lost during an insert; beam cap not
seated+mated before LEFT's release). ``tick(now)`` runs before each physics step, ``now`` counted as in the recording
(drive target applied after t steps = source row t-1-held).

Plumbers' block replaces the replay by a native local-alignment planner at its insertion checkpoint (``feedback``, default ``insertion.factory``).
"""
from __future__ import annotations

import json
import re
from collections import deque
from pathlib import Path

import numpy as np

PROTOCOL = "fabrica-fixed-left-prefix-v1"
DEBOUNCE = 50                      # ticks of lost RIGHT support before an insert waits
GOALS = {"fabrica_beam": "beam-column-cap-v1", "fabrica_stool": "stool-first-leg-v1",
         "fabrica_plumbers_block": "plumber-first-tube-v1"}


def holds(env, part, side):
    """Both fingertips of ``side`` touch ``part`` with >= 0.01 N (the experts' grasp criterion)."""
    name, tips, touched = env.parts[part].actor.get_name(), {f"{side}_tip_left", f"{side}_tip_right"}, set()
    scene = getattr(env.scene, "_scene", env.scene)
    dt = float(scene.get_timestep())
    for contact in scene.get_contacts():
        names = {body.entity.name for body in contact.bodies}
        if name in names and names & tips:
            if np.linalg.norm(sum(np.asarray(p.impulse, float) for p in contact.points)) / dt >= 0.01:
                touched |= names & tips
    return touched == tips


def seated(env, part):
    parent = next((a for a, b in env.mates if b == part), None)
    return parent is not None and bool(env.mate_passes(f"{parent}|{part}"))


class FixedPrefixLeft:
    def __init__(self, env, control_path, source_report, *, feedback=None):
        self.env, self.control_path, self.feedback_factory = env, Path(control_path), feedback
        self.source = (json.loads(Path(source_report).read_text()) if isinstance(source_report, (str, Path))
                       else source_report)
        self.task, self.role = self.source["task"], self.source.get("role_variant", "main")
        if self.task not in GOALS or self.role != "main" or not self.source.get("success"):
            raise ValueError("Fixed LEFT requires a successful fresh-native Main prefix source")
        if getattr(env.completion, "goal", None) != GOALS[self.task]:
            raise ValueError("Fixed LEFT requires the configured selected physical prefix goal")
        control = json.loads(self.control_path.with_suffix(".json").read_text())
        if control.get("hz", 250) != 250:
            raise ValueError("The source control tape must use its native 250 Hz clock")
        self.names = control["joint_names"]
        active = list(env.robot.left_entity.get_active_joints())
        self.joints = {j.name: j for j in active}
        self.left = [(i, self.joints[n]) for i, n in enumerate(self.names) if n.startswith("left_")]
        index = {j.name: i for i, j in enumerate(active)}
        self.left_efforts = [(i, index[n]) for i, n in enumerate(self.names) if n.startswith("left_")]
        self.arm_source = [self.names.index(f"left_joint{i}") for i in range(1, 7)]
        self.arm_actual = [index[f"left_joint{i}"] for i in range(1, 7)]
        self.right_arm_source = [self.names.index(f"right_joint{i}") for i in range(1, 7)]
        self.right_arm_actual = [index[f"right_joint{i}"] for i in range(1, 7)]
        self.first_finger = self.names.index("left_joint7")
        with np.load(self.control_path, allow_pickle=False) as d:
            self.targets, self.velocities, self.efforts = (d[k].copy() for k in ("targets", "velocities", "efforts"))
        self.last_index = len(self.targets) - 1
        self.changes = iter(control["drive_changes"])
        self.next_change = next(self.changes, None)
        events = self.source["expert_events"]
        if isinstance(events, str):
            events = json.loads(Path(events).read_text())
        self.source_phases = sorted((dict(e) for e in events if e.get("arm") == "left"), key=lambda e: e["start_tick"])
        if not self.source_phases:
            raise ValueError("The fixed source has no LEFT phase events")
        self.base = "6" if self.task == "fabrica_beam" else "2"     # the part RIGHT supports
        self.part = "1" if self.task == "fabrica_stool" else "0"
        self.pickup_tick = self.beam_release_tick = None
        self._beam_release_allowed = False
        if self.task == "fabrica_beam":
            self.beam_release_tick = int(next(e["start_tick"] for e in self.source_phases
                if e["stage_id"].startswith("release_support") and str(e.get("object_id")) == "6"))
        else:
            self.pickup_tick = min(e["start_tick"] for e in self.source_phases
                if str(e.get("object_id")) == self.part and e["stage_id"].startswith(("approach", "grasp")))
            support = [e for e in events if e.get("arm") == "right" and str(e.get("object_id")) == "2"
                       and e["stage_id"].startswith("support")]
            if not support:
                raise ValueError("The source must define the completed RIGHT base support configuration")
            self.support_goal_q = self.targets[int(support[0]["start_tick"]), self.right_arm_source].copy()
        self.insertion_source_tick = (min(e["start_tick"] for e in self.source_phases if e["stage_id"] == "insert_tube0")
                                      if self.task == "fabrica_plumbers_block" and feedback is not False else None)   # feedback=False: plain fixed-prefix replay
        self._feedback = self.feedback_start_tick = None
        self.now = self.left_source_tick = self._previous_now = self._held_source_ticks = 0.
        self._pickup_passed = self._insert_started = self._loss_wait = False
        self._support_history, self._support_history_tick, self._support_lost_since = deque(), None, None
        self.support_readiness = {}
        self._last_target, self._last_phase = self.targets[0].copy(), None
        self.phases, self.wait_events = [], []
        self.wait_label, self.wait_reason, self.gate_label_valid = False, None, True
        self.error, self.done, self.closed = None, False, False
        self.checkpoint_physics_exit_tick = None
        self._ticks = self._hold_steps = 0
        self._maximum_source_step = 0.

    def _stable_right_support(self):
        """RIGHT holds the base and it has been still (0.5 mm / 0.0087 rad) for 50 ticks, from real contacts/poses."""
        if self.now != self._support_history_tick:
            self._support_history_tick = self.now
            if not holds(self.env, "2", "right"):
                self._support_history.clear()
            else:
                self._support_history.append((self.now, self.env.parts["2"].get_pose().to_transformation_matrix()))
                while self._support_history and self._support_history[0][0] < self.now - 50:
                    self._support_history.popleft()
        h = self._support_history
        if not h:
            return False
        first = h[0][1]
        translation = max(float(np.linalg.norm(p[:3, 3] - first[:3, 3])) for _, p in h)
        angle = max(float(np.arccos(np.clip((np.trace(p[:3, :3] @ first[:3, :3].T) - 1) / 2, -1, 1))) for _, p in h)
        ready = self.now - h[0][0] >= 50 and translation < .0005 and angle < .0087
        self.support_readiness = {"physics_tick": self.now, "window_ticks": self.now - h[0][0],
                                  "max_translation_m": translation, "max_angle_rad": angle, "ready": ready,
                                  "settling_source": "native compact grasp50ticks; prefix quiet0.5mm/0.0087rad"}
        return ready

    def _phase(self, stage, part, source_tick):
        if (stage, part) == self._last_phase:
            return
        if self.phases:
            self.phases[-1]["ticks"] = self.now - self.phases[-1]["start_tick"]
        self.phases.append({"arm": "left", "stage_id": stage, "part": part, "start_tick": self.now,
                            "left_source_tick": source_tick})
        self._last_phase = (stage, part)

    def _source_phase(self, tick):
        e = next((e for e in reversed(self.source_phases) if e["start_tick"] <= tick), None)
        if e is None:
            return "wait", self.base
        stage = e["stage_id"]
        if self.task == "fabrica_stool":
            stage = re.sub(r"_(\d+)$", r"_part\1", stage)
        return stage, str(e.get("object_id"))

    def _set_wait(self, reason, own_arrived, *, valid=True):
        positive = bool(reason and own_arrived and valid)
        if self.wait_label and (not positive or reason != self.wait_reason):
            self.wait_events[-1]["end_tick"] = self.now
        if positive and (not self.wait_label or reason != self.wait_reason):
            self.wait_events.append({"start_tick": self.now, "reason": reason, "left_source_tick": self.left_source_tick})
        self.wait_label, self.wait_reason, self.gate_label_valid = positive, reason, bool(valid)

    def tick(self, now):
        try:
            return self._tick(now)
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            raise

    def _tick(self, now):
        if self.closed:
            raise RuntimeError("Fixed LEFT was closed")
        now = float(now)
        delta = now - self._previous_now
        if delta < 0:
            raise ValueError("Elapsed physics clock moved backwards")
        self.now, self._previous_now = now, now
        env = self.env
        candidate = min(max(0., now - 1. - self._held_source_ticks), self.last_index)
        stage, _ = self._source_phase(candidate)
        if self.insertion_source_tick is not None and (self._feedback is not None or candidate >= self.insertion_source_tick):
            if self.feedback_factory is None:   # the native local-alignment insertion (imported lazily: it needs the planner stack)
                from .insertion import factory
                self.feedback_factory = factory
            if self._feedback is None:
                self.feedback_start_tick = now
                self._feedback = self.feedback_factory(self, now)
            self._feedback.tick(now)
            self.wait_label, self.wait_reason = self._feedback.wait_label, self._feedback.wait_reason
            self.gate_label_valid, self.error = self._feedback.gate_label_valid, self._feedback.error
            self.done = bool(env.completion.completed)
            self.phases = [p for p in self.phases if p["start_tick"] < self.feedback_start_tick] + self._feedback.phases
            return
        reason, valid = None, True
        complete = bool(env.completion.completed)
        if self.task == "fabrica_beam":
            if candidate >= self.beam_release_tick and not self._beam_release_allowed:
                # native LEFT releases after the cap is seated, before RIGHT releases it
                if bool(env.completion.last.get("mated")) and holds(env, "6", "left"):
                    if self.checkpoint_physics_exit_tick is None:
                        self.checkpoint_physics_exit_tick = now
                    self._beam_release_allowed = True
                else:
                    reason = "selected_column_cap_geometry_and_mating_contacts_before_left_release"
                    valid = bool(holds(env, "6", "left"))
        else:
            stable = self._stable_right_support()
            if self.task == "fabrica_plumbers_block":
                actual = np.asarray(env.robot.left_entity.get_qpos(), float)[self.right_arm_actual]
                err = float(np.max(np.abs(actual - self.support_goal_q)))
                self.support_readiness.update(native_support_joint_error_rad=err, native_support_joint_tolerance_rad=.01)
                stable = bool(stable and err <= .01)
            if stable and self.checkpoint_physics_exit_tick is None:
                self.checkpoint_physics_exit_tick = now
            supported = bool(holds(env, "2", "right"))
            if not self._pickup_passed and candidate >= self.pickup_tick:
                if stable:
                    self._pickup_passed = True
                else:
                    reason = "right_base2_stable_support_before_pickup"
            self._insert_started |= stage.startswith("insert")
            if supported:
                self._support_lost_since, self._loss_wait = None, False
            elif self._insert_started and not seated(env, self.part):
                if self._support_lost_since is None:
                    self._support_lost_since = now
                self._loss_wait |= now - self._support_lost_since > DEBOUNCE
            if self._loss_wait:
                reason = "right_receiver_support_lost"
        blocked = bool(reason)
        used = self.left_source_tick if blocked else candidate
        actual = np.asarray(env.robot.left_entity.get_qpos(), float)
        arrived = bool(np.max(np.abs(actual[self.arm_actual] - self._last_target[self.arm_source])) <= .01)
        self._set_wait(reason, arrived, valid=valid)
        if reason:
            self._phase("wait_support_ready" if "before_pickup" in reason else "wait", self.base, used)
        else:
            self._phase(*self._source_phase(used), used)
        self._apply(used, blocked)
        if blocked:
            self._held_source_ticks += delta
            self._hold_steps += 1
        else:
            if used < self.left_source_tick:
                raise RuntimeError("LEFT source path rewound")
            self._maximum_source_step = max(self._maximum_source_step, used - self.left_source_tick)
            self.left_source_tick = used
        self._ticks += 1
        self.done = complete

    def _apply(self, source_tick, blocked):
        i = int(source_tick)
        j = min(i + 1, self.last_index)
        f = source_tick - i

        def sample(values):
            return values[i] if f == 0 else (1 - f) * values[i] + f * values[j]

        while self.next_change is not None and self.next_change["tick"] <= i:
            for name, stiffness, damping, force, mode in self.next_change["joints"]:
                if name.startswith("left_"):
                    self.joints[name].set_drive_property(stiffness=stiffness, damping=damping, force_limit=force, mode=mode)
            self.next_change = next(self.changes, None)
        targets, velocities, efforts = sample(self.targets), sample(self.velocities), sample(self.efforts)
        for k, joint in self.left:
            joint.set_drive_target(float(targets[k]))
            joint.set_drive_velocity_target(0. if blocked else float(velocities[k]))
        # one shared articulation: holding LEFT must not replay RIGHT's recorded effort
        shared = self.env.robot.left_entity.get_qf().copy()
        for src, act in self.left_efforts:
            shared[act] = efforts[src]
        self.env.robot.left_entity.set_qf(shared)
        lo, hi = self.env.robot.left_gripper_scale
        self.env.robot.left_gripper_val = float(np.clip((targets[self.first_finger] - lo) / (hi - lo), 0, 1))
        self._last_target = np.asarray(targets).copy()

    def summary(self):
        return {"protocol": PROTOCOL, "task": self.task, "role_variant": self.role, "pickup_source_tick": self.pickup_tick,
                "beam_release_source_tick": self.beam_release_tick,
                "beam_release_allowed_by_actual_mating": self._beam_release_allowed,
                "checkpoint_physics_exit_tick": self.checkpoint_physics_exit_tick, "left_source_tick": self.left_source_tick,
                "physics_tick": self.now, "held_source_ticks": self._held_source_ticks, "held_physics_steps": self._hold_steps,
                "ticks": self._ticks, "maximum_source_step": self._maximum_source_step,
                "support_readiness": self.support_readiness, "phases": self.phases, "wait_events": self.wait_events,
                "error": self.error, "sequence_finished": bool(self.env.completion.completed)}

    def close(self):
        if self._feedback is not None:
            self._feedback.close()
        if self.wait_label and self.wait_events and "end_tick" not in self.wait_events[-1]:
            self.wait_events[-1]["end_tick"] = self.now
        self.closed = True
