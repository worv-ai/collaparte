"""Plumbers' native local-alignment insertion (``native-local-alignment-feedback-v1``): at the source insertion checkpoint LEFT stops replaying
the fixed source path and resumes the held tube with the native Cartesian alignment/IK loop (``variants.pickup(..., resume_insert=...)``),
observing the real scene every step.

``pickup`` plans and moves with blocking ``env.move`` calls, so it runs in a worker thread; every physics step it requests is handed to the
evaluation clock (``tick(now)`` resumes the worker until its next ``env.scene.step()``, the driver then steps physics once)."""
from __future__ import annotations

import tempfile
import traceback
import threading
from pathlib import Path

import mplib
import numpy as np

from . import grasp
from .grasp import paired_planners
from .left import holds
from .variants import pickup

HOOKS = ("move", "take_dense_action", "leftright_stage_callback", "leftright_phase_epoch", "variant_clock", "physics_only", "variant_output",
         "assembly_supports", "plan_success", "variant_active_part", "variant_finishing", "assembly_grasp_ratios", "assembly_seated_pairs",
         "assembly_support_homes", "left_joint_path", "right_joint_path", "leftright_native_insert_entry", "leftright_native_observed_supports",
         "leftright_native_peer_grasps")
_MISSING = object()
DEBOUNCE = 50                      # ticks of lost RIGHT base support before the insertion stops


class _Clock:
    """The expert's ``env.scene``: SAPIEN scene attributes, but ``step`` hands the tick to the evaluation clock."""

    def __init__(self, scene, owner):
        self._scene, self._owner = scene, owner

    def step(self):
        self._owner._yield()

    def __getattr__(self, name):
        return getattr(self._scene, name)


class InsertionLeft:
    def __init__(self, env, *, planner_seed, command_tool):
        self.env, self.planner_seed, self.command_tool = env, planner_seed, command_tool
        self.task, self.role = "fabrica_plumbers_block", "main"
        self.now = 0
        self.phases, self.wait_events, self.prefix_report = [], [], {}
        self.wait_label, self.wait_reason, self.gate_label_valid, self.error = False, None, True, None
        self.done = self.started = False
        self.insert_part, self.support_lost = None, 0
        self._go, self._back = threading.Semaphore(0), threading.Semaphore(0)
        self._thread = threading.Thread(target=self._main, name="insertion-left", daemon=True)
        self._tmp = tempfile.TemporaryDirectory(prefix="insertion-left-")
        self._saved = {k: env.__dict__.get(k, _MISSING) for k in HOOKS}
        self.xscene = _Clock(env.scene, self)
        env.move, env.take_dense_action = self._move, self._dense
        env.leftright_stage_callback = self._on_phase
        env.leftright_phase_epoch = env.completion.tick
        env.variant_clock = lambda: self.now
        env.variant_output = Path(self._tmp.name)
        self._native_move, self._native_dense = type(env).move.__get__(env), type(env).take_dense_action.__get__(env)
        env.leftright_native_insert_entry = self._insert_entry
        env.leftright_native_observed_supports = self._observed_supports
        env.leftright_native_peer_grasps = [("2", "right")]

    def tick(self, now):
        """Run the worker until it requests the next physics step (called once per evaluation physics tick)."""
        self.now = now
        if self.done:
            return
        env, scene, physics_only = self.env, self.env.scene, self.env.physics_only
        env.scene, env.physics_only = self.xscene, True
        try:
            if self.started:
                self._go.release()
            else:
                self.started = True
                self._thread.start()
            self._back.acquire()
        finally:
            env.scene, env.physics_only = scene, physics_only

    def _yield(self):
        if self.insert_part is not None and not self.wait_label and self.now % 5 == 0 and not self._seated(self.insert_part):
            self.support_lost = 0 if holds(self.env, "2", "right") else self.support_lost + 5
            if self.support_lost > DEBOUNCE:
                raise NotImplementedError("RIGHT base support lost during insertion (hold-and-resume is not ported)")
        self._back.release()
        self._go.acquire()

    def _main(self):
        native_world = grasp.live_planning_world
        bvh = bool(getattr(getattr(self.env, "variant_args", None), "planner_source_bvh", False))
        cache = {}

        def world_with_bvh(scene, entity):   # the planning worlds built on entry carry every part as its source-mesh BVH
            world = native_world(scene, entity)
            if bvh:
                add_source_bvh(self.env, world, cache)
            return world

        grasp.live_planning_world = world_with_bvh
        try:
            with paired_planners(self.env, []):
                grasp.live_planning_world = native_world   # later worlds (pickup planning) are plain
                env = self.env
                if not holds(env, "0", "left") or not holds(env, "2", "right"):
                    raise RuntimeError("Native insertion resume requires the source grasp and RIGHT base support")
                mplib.set_global_seed(self.planner_seed)
                env.assembly_supports = self._supports()
                env.variant_active_part = "0"
                pickup(env, "0", "left", self.prefix_report, insert=True, resume_insert={"command_tool": self.command_tool})
        except BaseException as err:   # noqa: BLE001 - reported through ``error``; the episode ends as a failed teacher
            self.error = repr(err)
            traceback.print_exc()
        finally:
            grasp.live_planning_world = native_world
            self.done = True
            self._back.release()

    def close(self):
        env = self.env
        for key, value in self._saved.items():
            if value is _MISSING:
                env.__dict__.pop(key, None)
            else:
                setattr(env, key, value)
        self._tmp.cleanup()

    def _move(self, actions_by_arm1, actions_by_arm2=None, save_freq=-1):
        groups = [g for g in (actions_by_arm1, actions_by_arm2) if g is not None]
        if any(g[0] != "left" for g in groups):
            raise ValueError("the insertion teacher moves only the left arm")
        return self._native_move(*groups, save_freq=save_freq) if groups else True

    def _dense(self, control_seq, save_freq=-1):
        if control_seq.get("right_arm") is not None or control_seq.get("right_gripper") is not None:
            raise ValueError("the insertion teacher moves only the left arm")
        return self._native_dense(control_seq, save_freq)

    def _supports(self):
        env = self.env
        return [(env.parts[p], side) for side in ("left", "right") for p in env.parts if holds(env, p, side)]

    def _observed_supports(self, side, part):
        return [(actor, holder) for actor, holder in self._supports() if not (actor is self.env.parts[part] and holder == side)]

    def _seated(self, part):
        parent = next((a for a, b in self.env.mates if b == part), None)
        return parent is not None and bool(self.env.mate_passes(f"{parent}|{part}"))

    def _insert_entry(self, side, part):
        self._left_phase("insert_tube0", part)
        self.insert_part = part
        self.env.assembly_supports = [(a, h) for a, h in self._supports() if not (a is self.env.parts[part] and h == "left")]

    def _on_phase(self, kind, event):
        if kind == "start" and event.get("arm") == "left":
            self._left_phase(event["stage_id"], str(event.get("object_id")))

    def _left_phase(self, stage, part):
        if self.phases and "ticks" not in self.phases[-1]:
            self.phases[-1]["ticks"] = self.now - self.phases[-1]["start_tick"]
        self.phases.append({"stage_id": stage, "part": part, "start_tick": self.now, "arm": "left"})
        if stage.startswith("insert"):   # entry predicate of the insert stage: RIGHT supports the base (subtask contract)
            if not holds(self.env, part, "left"):
                raise RuntimeError("LEFT must hold the tube at the insert stage")
            self._dependency_wait(lambda: holds(self.env, "2", "right"), stage + ":{'right_supports_base2': True}")

    def _dependency_wait(self, predicate, reason):
        event = {"start_tick": self.now, "reason": reason}
        self.gate_label_valid = True
        self.wait_label, self.wait_reason = not predicate(), reason
        if self.wait_label:
            self.wait_events.append(event)
        try:
            while not predicate():
                self._yield()
        finally:
            event["end_tick"] = self.now
            self.wait_label, self.wait_reason, self.gate_label_valid = False, None, True

    def summary(self):
        return {"protocol": "native-left-prefix-reactive-v1", "task": self.task, "role_variant": self.role, "planning_scope": "native_local_cartesian_alignment_only",
                "error": self.error, "phases": self.phases, "wait_events": self.wait_events}


def factory(left, now):
    """``FixedPrefixLeft(..., feedback=factory)``: build the insertion teacher at the checkpoint, with the source's planner seed and the last
    commanded LEFT tool pose (forward kinematics of the source drive targets)."""
    env = left.env
    entity = env.robot.left_entity
    model = entity.create_pinocchio_model()
    q = entity.get_qpos().copy()
    q[left.arm_actual] = left._last_target[left.arm_source]
    model.compute_forward_kinematics(q)
    tool_index = list(entity.get_links()).index(entity.find_link_by_name("left_tool"))
    tool = (entity.get_root_pose().to_transformation_matrix() @ model.get_link_pose(tool_index).to_transformation_matrix()).tolist()
    return InsertionLeft(env, planner_seed=int(left.source.get("expert_planner_seed") or 1), command_tool=np.asarray(tool, float))


def add_source_bvh(env, world, cache):
    """The assembly variant's planning geometry: every part as its source-mesh BVH (dynamic collisions unchanged)."""
    import trimesh
    from mplib.collision_detection import fcl
    from mplib.sapien_utils.conversion import FCLObject, Pose, convert_object_name

    for part, actor in env.parts.items():
        if part not in cache:
            source = trimesh.load(env.assets / f"{part}.obj", force="mesh")
            geometry = fcl.BVHModel()
            geometry.begin_model(len(source.faces), len(source.vertices))
            geometry.add_sub_model(source.vertices * 0.01 - env.centers[part], source.faces.astype(np.int32))
            geometry.end_model()
            cache[part] = geometry
        world.add_object(FCLObject(convert_object_name(actor.actor), world.world_to_base * Pose(actor.get_pose()), [fcl.CollisionObject(cache[part])], [Pose()]))
