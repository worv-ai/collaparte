"""Make RoboTwin plan with mplib for both arms (no CUDA/curobo): ``Robot.set_planner`` is replaced before the scene is built."""
from __future__ import annotations

import sys
import types

import numpy as np


def _curobo_stub():
    """RoboTwin's planner module wraps its curobo imports in try/except; stubs let it define ``CuroboPlanner`` (never used)."""
    def mod(name):
        m = types.ModuleType(name)
        sys.modules[name] = m
        return m

    class Unused:
        def __init__(self, *a, **k):
            raise NotImplementedError("curobo is not available")

    root, types_mod, math_mod, robot_mod = mod("curobo"), mod("curobo.types"), mod("curobo.types.math"), mod("curobo.types.robot")
    wrap, reacher, motion_gen, util = mod("curobo.wrap"), mod("curobo.wrap.reacher"), mod("curobo.wrap.reacher.motion_gen"), mod("curobo.util")
    math_mod.Pose, robot_mod.JointState = Unused, Unused
    for n in ("MotionGen", "MotionGenConfig", "MotionGenPlanConfig", "PoseCostMetric"):
        setattr(motion_gen, n, Unused)

    class Logger:
        @staticmethod
        def setup_logger(*a, **k):
            return None

    util.logger = Logger
    sys.modules["curobo.util.logger"] = Logger
    root.types, root.wrap, root.util = types_mod, wrap, util
    types_mod.math, types_mod.robot = math_mod, robot_mod
    wrap.reacher, reacher.motion_gen = reacher, motion_gen


def annotate_trajectory_clock(result):
    """Carry the backend's existing time grid; never alter its positions or velocities."""
    if result.get("status") != "Success":
        return result
    n = len(result["position"])
    times = result.get("time")
    if n and times is not None:
        times = np.asarray(times, dtype=float).reshape(-1)
        if len(times) == n and np.isfinite(times).all() and (n < 2 or np.all(np.diff(times) > 0)):
            result["time"] = times - times[0]
            result["trajectory_clock"] = {"source": "backend.time", "duration_seconds": float(times[-1] - times[0]),
                                          "sample_period_seconds": None if n < 2 else float(np.median(np.diff(times)))}
    return result


class MplibAdapter:
    """The call surface robot.py expects of its planner, backed by RoboTwin's ``MplibPlanner``."""

    def __init__(self, planner, entity, joint_names):
        self._p = planner
        self._entity = entity
        self._joint_names = list(joint_names)
        self._p.planner_type = "mplib_RRT"
        self.allow_screw_fallback = True
        self.screw_fallback_uses = 0
        self.rrt_calls = 0

    def _full_qpos(self, now_qpos, base=None):
        """mplib clips the start state against every active joint: expand a move-group-sized vector against the live state."""
        q = np.asarray(now_qpos, dtype=np.float32).reshape(-1)
        names = self._joint_names
        if not names or self._entity is None:
            return q
        if q.size >= len(names):
            return q[: len(names)]
        out = np.asarray(self._entity.get_qpos() if base is None else base, dtype=np.float32).reshape(-1).copy()
        group = list(getattr(self._p.planner, "move_group_joint_indices", []) or [])
        index = group[: q.size] if len(group) >= q.size else list(range(q.size))
        for k, joint in enumerate(index):
            if k < q.size and joint < out.size:
                out[joint] = q[k]
        return out

    def plan_path(self, now_qpos, target_pose, constraint_pose=None, arms_tag=None, **kw):
        """RRT plan; falls back to a screw motion only when ``allow_screw_fallback`` (a curobo path constraint is ignored)."""
        self.rrt_calls += 1
        now_qpos = self._full_qpos(now_qpos)
        res = self._p.plan_path(now_qpos, target_pose, arms_tag=arms_tag, log=False)
        if res.get("status") == "Success" or not self.allow_screw_fallback:
            return annotate_trajectory_clock(res)
        previous = self._p.planner_type
        try:
            self._p.planner_type = "mplib_screw"
            alt = self._p.plan_path(now_qpos, target_pose, arms_tag=arms_tag, log=False)
        finally:
            self._p.planner_type = previous
        if alt.get("status") == "Success":
            self.screw_fallback_uses += 1
            alt["planner"] = "mplib_screw_fallback"
            return annotate_trajectory_clock(alt)
        return annotate_trajectory_clock(res)

    def plan_batch(self, now_qpos, target_pose_list, constraint_pose=None, arms_tag=None, **kw):
        """Alternative grasp poses, all planned from the same live state."""
        out = {"status": [], "position": [], "velocity": [], "acceleration": [], "duration": []}
        qpos = self._full_qpos(now_qpos)
        for pose in target_pose_list:
            r = self.plan_path(qpos, pose, arms_tag=arms_tag)
            ok = r.get("status") == "Success"
            out["status"].append(r.get("status", "Fail"))
            for key in ("position", "velocity", "acceleration", "duration"):
                out[key].append(r.get(key) if ok else None)
        return out

    def plan_grippers(self, now_val, target_val):
        steps = 200
        return {"num_step": steps, "per_step": (target_val - now_val) / steps, "result": np.linspace(now_val, target_val, steps)}

    def __getattr__(self, name):
        return getattr(self._p, name)


def install_mplib():
    _curobo_stub()
    import envs.robot.robot as rr
    from envs.robot.planner import MplibPlanner

    class Unused:
        def __init__(self, *a, **k):
            raise NotImplementedError

    rr.CuroboPlanner = Unused

    def set_planner(self, scene=None):
        self.communication_flag = False
        self.left_mplib_planner = MplibPlanner(self.left_urdf_path, self.left_srdf_path, self.left_move_group,
                                               self.left_entity_origion_pose, self.left_entity, "mplib_RRT", scene)
        self.right_mplib_planner = MplibPlanner(self.right_urdf_path, self.right_srdf_path, self.right_move_group,
                                                self.right_entity_origion_pose, self.right_entity, "mplib_RRT", scene)
        names = lambda entity: [j.get_name() for j in entity.get_active_joints()]  # noqa: E731
        self.left_planner = MplibAdapter(self.left_mplib_planner, self.left_entity, names(self.left_entity))
        self.right_planner = MplibAdapter(self.right_mplib_planner, self.right_entity, names(self.right_entity))

    rr.Robot.set_planner = set_planner


def make_planned_env(task, seed, setup, **kw):
    """``sim.scene.make_env`` with live mplib planners (collection teachers that plan, e.g. the plumbers insertion); evaluation builds inert planners."""
    from fermata.sim import scene as sim_scene

    import tempfile

    from fermata.tasks import spec

    from .variants import argument_parser, configure_variant

    original = sim_scene.install_planner
    sim_scene.install_planner = lambda backend: install_mplib()
    try:
        env = sim_scene.make_env(task, seed, setup, planner="mplib", **kw)
    finally:
        sim_scene.install_planner = original
    variant = spec(task).assembly_variant
    if variant is not None:
        args = argument_parser().parse_args(["--task", variant, "--output", tempfile.mkdtemp(prefix="fermata-variant-")])
        for key, value in env.variant_options.items():
            if hasattr(args, key):
                setattr(args, key, value)
        env.variant_args = args
        configure_variant(env, args, env.expert_report)
    return env
