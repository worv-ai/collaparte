"""hanging_mug fresh-native source: run the YAM expert (live mplib planning, both arms) on the frozen mug scene and record the
250 Hz drive controls (``controls.npz/json``) and the report the teacher (``fermata.experts.mug``) replays (``result.json``)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import mplib
import numpy as np

from fermata.experts.fabrica.planner_patch import install_mplib
from fermata.experts.mug import TASK, drive, mug_state
from fermata.sim import scene as sim_scene

from .grasp import install_grasp_validation
from .scoring import SimScoring
from .speed import collection_trajectory_speed
from .yam import install_yam_expert


def build_env(seed, setup, recipe, *, robotwin=None, assets=None, render=False):
    """Planner patch -> seeded planner RNG -> frozen mug scene (layout, controller profile) -> expert installed.
    ``render=False`` skips the renderer update (physics-only source collection); the recorded episodes are rendered."""
    os.environ.update({k: str(v) for k, v in recipe.get("expert_environment", {}).items() if k.startswith("W2_")})
    os.environ["W2_PLANNER"] = "mplib"
    rt = robotwin or os.environ["FERMATA_ROBOTWIN"]
    if rt not in sys.path:
        sys.path.insert(0, rt)
    if recipe.get("expert_planner_seed") is not None:
        mplib.set_global_seed(int(recipe["expert_planner_seed"]))
    original, original_setup = sim_scene.install_planner, sim_scene.apply_mug_setup
    sim_scene.install_planner = lambda backend: install_mplib()

    def setup_with_grasp_validation(env, task, mug_setup, seed):
        if task in os.environ.get("W2_VALIDATE_GRASP_TASKS", "").split():
            install_grasp_validation(env, task)
        return original_setup(env, task, mug_setup, seed)

    sim_scene.apply_mug_setup = setup_with_grasp_validation
    try:
        env = sim_scene.make_env(TASK, seed, setup, robotwin=rt, assets=assets, planner="mplib")
    finally:
        sim_scene.install_planner, sim_scene.apply_mug_setup = original, original_setup
    install_yam_expert(env, TASK, **recipe["expert_options"])
    if not render:
        env._update_render = lambda: None
    return env


def collect_source(seed, setup, recipe, out, *, robotwin=None, assets=None) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = build_env(seed, setup, recipe, robotwin=robotwin, assets=assets)
    after_layout = mug_state(env)
    initial = {n: getattr(env, n).get_pose().p.tolist() for n in ("mug", "rack")}
    ticks, active, speed_report = [0], {}, {}
    count_step = env.scene.step

    def counted():
        count_step()
        ticks[0] += 1

    env.scene.step = counted
    filt = recipe.get("expert_trajectory_stage_filter")

    def play(callback):
        def cb(kind, event):
            if kind == "start":
                active[event["arm"]] = event["stage_id"]
            elif kind == "end":
                active.pop(event["arm"], None)
            callback(kind, event)

        env.leftright_stage_callback = cb
        with collection_trajectory_speed(env, recipe["expert_trajectory_speed"], speed_report,
                                         recipe["expert_trajectory_profile"], clock=lambda: ticks[0],
                                         enabled=(lambda: any(s in filt for s in active.values())) if filt else None):
            return env.play_once()

    res = drive(env, play, lambda: SimScoring(env))
    env.scene.step = count_step
    c = res["controls"]
    np.savez_compressed(out / "controls.npz", targets=c["targets"], velocities=c["velocities"], efforts=c["efforts"])
    (out / "controls.json").write_text(json.dumps({"joint_names": c["joint_names"], "hz": 250, "drive_changes": c["drive_changes"]}, indent=2) + "\n")
    result = {"task": TASK, "seed": seed, "success": res["success"] and bool(env.plan_success), "role_variant": "main",
              "physics_hz": 250, "physical_seconds": res["ticks"] / 250, "initial_object_positions": initial,
              "mug_factory_after_layout": after_layout, "terminal_settling": res["terminal"],
              "expert_events": res["stage_events"], "mug_phase_snapshots": res["snapshots"],
              "cooperation": res["cooperation"], "expert_trajectory_speed": speed_report,
              "task_setup": setup["mug"], "completion": res["completion"]}
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    env.close_env()
    return result
