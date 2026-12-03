"""Fabrica fresh-native source: run the live both-arm planner on the Fabrica scene and record the 250 Hz drive controls.

Output (``out``): ``controls.npz`` (targets/velocities/efforts per physics tick, joint order of the left entity),
``controls.json`` (joint names, drive-property changes) and ``result.json`` (success, executed per-arm stage events). The RIGHT
arm's part of these controls is the partner tape (``run.tape_arrays``); LEFT's is what ``left.FixedPrefixLeft`` replays.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from fermata.sim import assembly as sim_assembly
from fermata.sim import scene as sim_scene
from fermata.tasks import spec as task_spec

from .beam import execute_plan
from .grasp import paired_planners
from .planner_patch import install_mplib
from .variants import argument_parser, assemble_variant, configure_variant


PREFIX_STEPS = {  # (part, arm, role) of the reduced prefix scenes (assembly_asset_profile prefix-assets-main-v1)
    "fabrica_beam": (("6", "left", "support"), ("3", "right", "insert"), ("1", "right", "insert")),
    "fabrica_stool": (("2", "right", "support"), ("1", "left", "insert")),
    "fabrica_plumbers_block": (("2", "right", "support"), ("0", "left", "insert")),
}


def _play_once(env, out: Path):
    if env.task_name == "fabrica_beam":
        env.expert_report = execute_plan(env, env.assembly_order, out)
        return
    ticks, previous = 0, env.scene.step

    def step():
        nonlocal ticks
        previous()
        ticks += 1

    env.scene.step = step
    try:
        with paired_planners(env, []):
            assemble_variant(env, env.variant_args, env.expert_report, lambda: ticks)
    finally:
        env.scene.step = previous
        env.expert_report["physical_seconds"] = ticks / 250
        (out / "plan.json").write_text(json.dumps(env.expert_report, indent=2) + "\n")


def build_env(task, seed, setup, out: Path, *, robotwin=None, assets=None):
    """The Fabrica scene with live mplib planners: planner patch -> seeded planner RNG -> setup_demo -> planner/variant setup."""
    import importlib

    import mplib

    ts = task_spec(task)
    rt = robotwin or os.environ["FERMATA_ROBOTWIN"]
    assets = assets or os.environ["FERMATA_ASSETS"]
    if rt not in sys.path:
        sys.path.insert(0, rt)
    os.chdir(rt)
    install_mplib()
    profile = json.loads(sim_assembly.PROFILES.read_text())[task]
    mplib.set_global_seed(profile["planner_seed"])
    args = sim_scene._build_args(rt, task, "demo_clean", None, setup.get("embodiment", "yam"),
                                 str(Path(assets) / Path(setup["embodiment_dir"]).name) if setup.get("embodiment_dir") else None)
    overrides = dict(setup["assembly"])
    if overrides.get("assembly_assets"):
        overrides["assembly_assets"] = str(Path(assets) / Path(overrides["assembly_assets"]).name)
    scratch = tempfile.mkdtemp(prefix="fermata-fabrica-")
    args.update(overrides)
    args.update(assembly_role="native", assembly_random_xy=0, assembly_role_variant="main", save_path=scratch, render_freq=0,
                save_freq=None, save_data=False, data_type={"rgb": True, "qpos": True, "endpose": True},
                assembly_output=str(out), assembly_layout_offset=(0.0, 0.0), assembly_physics_only=os.environ.get("FERMATA_PHYSICS_ONLY", "1") == "1", fermata_assets=assets)
    if args["assembly_physics_only"] and args.get("assembly_disable_pcm"):
        import sapien

        config = sapien.physx.get_scene_config()
        config.enable_pcm = False
        sapien.physx.set_scene_config(config)
    sim_scene._register_assembly_task(task)
    env = getattr(importlib.import_module(f"envs.{task}"), task)()
    env.task_name = task
    env.setup_demo(now_ep_num=0, seed=seed, is_test=False, **args)
    env.assembly_asset_profile.update(task=task, expert_steps=PREFIX_STEPS[task])
    if ts.assembly_variant is None:
        for side in ("left", "right"):
            getattr(env.robot, f"{side}_planner").allow_screw_fallback = False
    else:
        variant_args = argument_parser().parse_args(["--task", ts.assembly_variant, "--output", str(out)])
        for key, value in env.variant_options.items():
            if hasattr(variant_args, key):
                setattr(variant_args, key, value)
        env.variant_args = variant_args
        configure_variant(env, variant_args, env.expert_report)
    return env


def collect_source(task, seed, setup, out, *, robotwin=None, assets=None) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = build_env(task, seed, setup, out, robotwin=robotwin, assets=assets)
    joints = env.robot.left_entity.get_active_joints()
    initial = {f"parts[{p}]": a.get_pose().to_transformation_matrix().tolist() for p, a in env.parts.items()}
    qpos0 = env.robot.left_entity.get_qpos().tolist()
    (out / "settings.json").write_text(json.dumps(env.expert_settings, indent=2, default=str) + "\n")
    targets, velocities, efforts, properties, events, active = [], [], [], [], [], {}
    state = {"tick": 0, "props": None}
    original_step = env.scene.step
    started = time.monotonic()

    def step():
        targets.append([float(j.get_drive_target()[0]) for j in joints])
        velocities.append([float(j.get_drive_velocity_target()[0]) for j in joints])
        efforts.append(env.robot.left_entity.get_qf().copy())
        current = [(j.name, float(j.stiffness), float(j.damping), float(j.force_limit), j.drive_mode) for j in joints]
        if current != state["props"]:
            properties.append({"tick": state["tick"], "joints": current})
            state["props"] = current
        original_step()
        state["tick"] += 1

    def stage_callback(kind, event):
        arm = event["arm"]
        if kind == "start":
            if arm in active:
                active.pop(arm)["end_tick"] = state["tick"]
            row = {**event, "start_tick": state["tick"]}
            events.append(row)
            active[arm] = row
        elif kind == "end" and arm in active:
            active.pop(arm)["end_tick"] = state["tick"]

    env.leftright_stage_callback = stage_callback
    env._take_picture = lambda: None
    env.scene.step = step
    try:
        _play_once(env, out)
    finally:
        env.scene.step = original_step
    success = bool(env.plan_success and env.check_success())
    np.savez_compressed(out / "controls.npz", targets=np.asarray(targets), velocities=np.asarray(velocities),
                        efforts=np.asarray(efforts))
    (out / "controls.json").write_text(json.dumps({"joint_names": [j.name for j in joints], "hz": 250,
                                                   "drive_changes": properties, "diagnostic_only": not success}, indent=2) + "\n")
    result = {"task": task, "seed": seed, "success": success, "role_variant": "main", "physics_hz": 250,
              "physical_seconds": state["tick"] / 250, "wall_seconds": time.monotonic() - started,
              "expert_events": events, "completion": env.completion.last,
              "initial_object_poses": initial, "initial_qpos": qpos0}
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    env.close_env()
    return result
