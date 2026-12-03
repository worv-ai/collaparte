"""Scene factory: ``make_env(task, seed, setup)`` builds and resets one RoboTwin environment for any of the 11 tasks.

``setup`` is ONE JSON-serializable dict for all families (every key optional, Main roles only)::

    {"embodiment": "yam", "embodiment_dir": "<dir or just its name under assets>", "task_config": "demo_clean",
     "head_cam": None,
     "mug":      {...frozen hanging_mug task setup: layout{reflect_x,rack_override,settle_ticks}, controller_profile,
                  pose_transform, controller_profile_order, signature...},
     "assembly": {...Fabrica ``assembly_*`` settings (incl. assembly_variant_options, assembly_asset_profile,
                  assembly_physics_only: True = CPU physics without renderer, default False)},
     "controller_profile": {...gripper stiffness profile, collection only},
     "goal": "full" | "beam-column-cap-v1" | ...   # intermediate Fabrica goal installed on the monitor}

``setup_from_tape(meta)`` derives it from an exported partner tape (embodiment <- ``environment``, ``mug`` <-
``task_setup``, ``assembly`` <- ``collection_scene_setup.settings_overrides``). The task spec decides which keys apply.

Paths are never baked in: RoboTwin and the asset root come from the ``robotwin`` / ``assets`` arguments (defaults: env
``FERMATA_ROBOTWIN`` / ``FERMATA_ASSETS``). Planners are not built (``planner='none'``): evaluation drives joints
directly; collection supplies its own planner installation through the ``install_planner`` hook.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

from fermata.tasks import spec as task_spec

MUG_LAYOUT_MIXTURE = "leftright-p1-mug-layout-v1"
MUG_RACK_SLOTS = ({"x": -0.28, "y": -0.15, "yaw_deg": 0}, {"x": -0.20, "y": -0.05, "yaw_deg": 0})
MUG_SETTLE_TICKS, MUG_SUPPORT_TICKS = 500, 250
MUG_TERMINAL_PROTOCOL = "mug-passive500-final250-v1"
QUATERNION_TRANSFORM, MATRIX_TRANSFORM = "quaternion-srs-t3d-v1", "matrix-srs-scipy-v1"


def setup_from_tape(meta: dict, goal: str = "full") -> dict:
    """The scene setup a partner tape was recorded in (see module docstring)."""
    env = meta.get("environment") or {}
    setup = {k: env[k] for k in ("embodiment", "embodiment_dir", "task_config") if env.get(k)}
    if meta.get("task_setup"):
        setup["mug"] = meta["task_setup"]
    css = meta.get("collection_scene_setup")
    if css:
        if css.get("role_variant", "main") != "main" or any(not k.startswith("assembly_") for k in css["settings_overrides"]):
            raise ValueError("only Main-role assembly settings with assembly_* keys are supported")
        setup["assembly"] = dict(css["settings_overrides"])
    if goal != "full":
        setup["goal"] = goal
    return setup


def _build_args(rt_root, task, task_config, head_cam, embodiment, embodiment_dir):
    """The args dict RoboTwin's collect_data.main() assembles (single bimanual embodiment only)."""
    import yaml
    from envs._GLOBAL_CONFIGS import CONFIGS_PATH

    args = yaml.safe_load(Path(rt_root, "task_config", f"{task_config}.yml").read_text())
    args.update(task_name=task, task_config=task_config)
    types_ = yaml.safe_load(Path(CONFIGS_PATH, "_embodiment_config.yml").read_text())
    if embodiment is not None:
        args["embodiment"] = [embodiment]
    if len(args["embodiment"]) != 1:
        raise ValueError("only single dual-arm embodiments are supported")
    name = args["embodiment"][0]
    robot_dir = embodiment_dir if embodiment_dir is not None else types_[name]["file_path"]
    args.update(left_robot_file=robot_dir, right_robot_file=robot_dir, dual_arm_embodied=True, embodiment_name=str(name))
    cfg = yaml.safe_load(Path(robot_dir, "config.yml").read_text())
    args.update(left_embodiment_config=cfg, right_embodiment_config=cfg)
    args["save_path"] = os.path.join(args["save_path"], task, task_config)
    if head_cam:
        args["camera"]["head_camera_type"] = head_cam
    return args


def install_planner(backend: str = "none"):
    """``none``: planners are inert placeholders (evaluation never plans). Collection installs curobo/mplib here."""
    if backend != "none":
        raise NotImplementedError("planner backends belong to the collection branch (fermata.experts)")
    import envs.robot.robot as rr

    class _NoPlanner:
        allow_screw_fallback = False

        def update_point_cloud(self, *a, **k):
            pass

        def plan_grippers(self, now_val, target_val):  # the only planner call scene setup makes (gripper opening)
            num_step = 200
            return {"num_step": num_step, "per_step": (target_val - now_val) / num_step,
                    "result": np.linspace(now_val, target_val, num_step)}

    def set_planner(self, scene=None):
        self.communication_flag = False
        self.left_planner, self.right_planner = _NoPlanner(), _NoPlanner()
        self.left_mplib_planner, self.right_mplib_planner = _NoPlanner(), _NoPlanner()

    rr.Robot.set_planner = set_planner


def _register_assembly_task(task):
    """Expose ``envs.<task>`` for a Fabrica task without touching the RoboTwin checkout."""
    name = f"envs.{task}"
    if name not in sys.modules:
        from fermata.sim.assembly import task_class

        module = types.ModuleType(name)
        setattr(module, task, task_class(task))
        sys.modules[name] = module


def resolve_rack(spec, seed):
    """Rack placement for a seed: fixed {x,y,yaw_deg}, or the seed-drawn slot of the frozen two-slot mixture."""
    if set(spec) == {"protocol", "slots"}:
        if spec["protocol"] != MUG_LAYOUT_MIXTURE or spec["slots"] != list(MUG_RACK_SLOTS):
            raise ValueError("Mug mixture requires the frozen ordered two slots")
        draw = hashlib.sha256(f"{MUG_LAYOUT_MIXTURE}:{seed}".encode()).digest()
        slot = draw[0] % 2
        return dict(spec["slots"][slot]), {"protocol": MUG_LAYOUT_MIXTURE, "scene_seed": seed, "draw_sha256": draw.hex(),
                                           "slot": slot, "base_rack_override": spec["slots"][slot],
                                           "rack_override": dict(spec["slots"][slot]), "role_variant": "main"}
    fixed = {"x": spec["x"], "y": spec["y"], "yaw_deg": spec.get("yaw_deg", 0)}
    return fixed, {"protocol": "fixed-rack-v1", "rack_override": fixed, "role_variant": "main"}


def apply_mug_layout(env, *, reflect_x=False, rack_override=None, settle_ticks=250, pose_transform=MATRIX_TRANSFORM):
    """Transform the actual mug/rack poses (mesh chirality preserved), then settle on the native clock."""
    import sapien
    from scipy.spatial.transform import Rotation

    before, transformed = {}, {}
    reflection = np.diag([-1.0, 1.0, 1.0]) if reflect_x else np.eye(3)
    for name in ("mug", "rack"):
        actor = getattr(env, name)
        pose = actor.get_pose()
        matrix = pose.to_transformation_matrix()
        before[name] = matrix.tolist()
        if pose_transform == QUATERNION_TRANSFORM:
            import transforms3d as t3d

            rotation = reflection @ t3d.quaternions.quat2mat(pose.q) @ reflection
        else:
            rotation = reflection @ matrix[:3, :3] @ reflection
        position = reflection @ pose.p
        if name == "rack" and rack_override is not None:
            position[:2] = [rack_override["x"], rack_override["y"]]
            yaw = rack_override.get("yaw_deg", 0)
            if pose_transform == QUATERNION_TRANSFORM:
                if yaw:
                    rotation = t3d.axangles.axangle2mat([0, 0, 1], np.deg2rad(yaw)) @ rotation
            else:
                rotation = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ rotation
        quaternion = (t3d.quaternions.mat2quat(rotation) if pose_transform == QUATERNION_TRANSFORM
                      else Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]])
        actor.actor.set_pose(sapien.Pose(position, quaternion))
        transformed[name] = actor.get_pose().to_transformation_matrix().tolist()
    for _ in range(settle_ticks):
        env.scene.step()
    return {"reflect_x": reflect_x, "rack_override": rack_override, "settle_ticks": settle_ticks,
            "pose_transform": pose_transform, "before": before, "transformed": transformed,
            "settled": {n: getattr(env, n).get_pose().to_transformation_matrix().tolist() for n in ("mug", "rack")}}


def apply_controller_profile(env, task, profile, *, receiver="left"):
    """Set the explicit gripper drive stiffness profile (same function for collection and evaluation)."""
    before, after = [], []
    for joint in env.robot.left_entity.get_active_joints():
        if joint.name not in ("left_joint7", "left_joint8", "right_joint7", "right_joint8"):
            continue
        props = {"joint": joint.name, "stiffness": float(joint.stiffness), "damping": float(joint.damping),
                 "force_limit": float(joint.force_limit), "mode": joint.drive_mode}
        before.append(props)
        side = "left" if joint.name.startswith("left_") else "right"
        value = profile.get(f"{side}_gripper_stiffness")
        if value is None and task == "hanging_mug":
            value = profile.get("receiver_gripper_stiffness" if side == receiver else "giver_gripper_stiffness")
        if value is not None:
            if not np.isfinite(float(value)) or float(value) <= 0:
                raise ValueError("gripper stiffness must be finite and positive")
            joint.set_drive_property(stiffness=float(value), damping=joint.damping, force_limit=joint.force_limit,
                                     mode=joint.drive_mode)
        after.append({**props, "stiffness": float(joint.stiffness)})
    return {"before": before, "after": after, "requested": dict(profile), "role_variant": "main",
            "receiver_arm": receiver if task == "hanging_mug" else None}


def _articulation_state(env):
    out = {}
    for side in ("left", "right"):
        entity = getattr(env.robot, f"{side}_entity")
        joints = entity.get_active_joints()
        out[side] = {"joint_names": [j.name for j in joints], "qpos": np.asarray(entity.get_qpos()).tolist(),
                     "qvel": np.asarray(entity.get_qvel()).tolist(),
                     "drive_targets": [np.asarray(j.get_drive_target()).tolist() for j in joints],
                     "drive_velocity_targets": [np.asarray(j.get_drive_velocity_target()).tolist() for j in joints],
                     "drive_properties": [{"stiffness": float(j.stiffness), "damping": float(j.damping),
                                           "force_limit": float(j.force_limit), "mode": j.drive_mode} for j in joints]}
    return {"protocol": "articulation-drive-state-v1", "entities": out}


def apply_mug_setup(env, task, setup, seed):
    """Frozen Mug task setup: layout settle and gripper controller profile, in the recorded order."""
    layout_spec = setup["layout"]
    if layout_spec["settle_ticks"] != 250 or setup["role_variant"] != "main":
        raise ValueError("only the Main airborne Mug layout with 250 settle ticks is supported")
    env.role_variant = "main"
    before = _articulation_state(env)
    order = setup.get("controller_profile_order", "after_layout_settle")
    profile = lambda: apply_controller_profile(env, task, setup["controller_profile"], receiver="left")  # noqa: E731
    controller = profile() if order == "before_layout_settle" else None
    rack, selection = resolve_rack(layout_spec["rack_override"], seed)
    layout = apply_mug_layout(env, reflect_x=layout_spec["reflect_x"], rack_override=rack,
                              settle_ticks=layout_spec["settle_ticks"],
                              pose_transform=setup.get("pose_transform", MATRIX_TRANSFORM))
    layout["rack_selection"] = selection
    controller = controller or profile()
    measured = {i["joint"]: i for i in controller["after"]}
    wanted = {"left": setup["controller_profile"]["receiver_gripper_stiffness"],
              "right": setup["controller_profile"].get("giver_gripper_stiffness")}
    for side, k in wanted.items():
        if k is not None and any(measured.get(f"{side}_joint{i}", {}).get("stiffness") != k for i in (7, 8)):
            raise ValueError("actual YAM drive properties do not match the frozen task profile")
    env.task_setup = setup
    return {"signature": setup.get("signature"), "mug_model": None if getattr(env, "mug_id", None) is None else int(env.mug_id),
            "layout": layout, "controller_profile": controller, "controller_profile_order": order,
            "pre_setup_articulation": before, "post_setup_articulation": _articulation_state(env)}


def recorded_mug_reset(meta, table=None):
    """Frozen evaluation scenes carry corrected Mug reset records (``configs/eval/mug_reset_metadata.json``, keyed by scene
    seed). They are merged over the tape meta after checking that they belong to this tape (source controls hash and setup
    signature); scenes outside the table are returned unchanged."""
    import json

    path = table or os.environ.get("FERMATA_MUG_RESETS") or Path(__file__).parents[2] / "configs/eval/mug_reset_metadata.json"
    entry = json.loads(Path(path).read_text())["entries"].get(str(meta.get("scene_seed")))
    if entry is None:
        return meta
    if (entry["source_controls_sha256"] != meta.get("source_controls_sha256")
            or entry["task_setup_signature"] != (meta.get("task_setup") or {}).get("signature")):
        raise ValueError("Mug reset record does not match this tape's source controls/setup")
    return {**meta, **entry["fields"]}


def verify_mug_reset(meta, receipt):
    """The actual reset must equal the recorded native partner layout (poses; initial q/qdot/drives when recorded)."""
    for name in ("mug", "rack"):
        actual = np.asarray(receipt["layout"]["settled"][name])
        recorded = np.asarray(meta["mug_layout_effective"]["settled"][name])
        if not np.allclose(actual, recorded, atol=1e-4, rtol=0):
            raise ValueError(f"actual reset {name} differs from the recorded native partner initial layout")
    src, act = meta.get("initial_articulation_state"), receipt["post_setup_articulation"]
    if src is not None:
        for side in ("left", "right"):
            a, b = src["entities"][side], act["entities"][side]
            if a["joint_names"] != b["joint_names"] or a["drive_properties"] != b["drive_properties"]:
                raise ValueError("actual joint layout or drive properties differ from the native source")
            for key in ("qpos", "qvel", "drive_targets", "drive_velocity_targets"):
                if np.max(np.abs(np.asarray(a[key]) - np.asarray(b[key]))) > 1e-6:
                    raise ValueError(f"actual initial {side} {key} differs from the native partner source")


def make_env(task: str, seed: int, setup: dict | None = None, *, robotwin: str | None = None,
             assets: str | None = None, planner: str = "none", assembly_output: str | None = None):
    """Construct + reset ``task`` at scene ``seed``. Returns the RoboTwin env; ``env.setup_receipts`` records what was applied.

    Setup order (it matters for RNG and physics): planner install -> args -> ``setup_demo`` -> frozen layout/controller
    profile. ``assembly_output`` is the scratch directory Fabrica needs (default: a fresh temp dir).
    """
    ts, setup = task_spec(task), dict(setup or {})
    rt_root = robotwin or os.environ["FERMATA_ROBOTWIN"]
    assets = assets or os.environ.get("FERMATA_ASSETS")
    if rt_root not in sys.path:
        sys.path.insert(0, rt_root)
    os.chdir(rt_root)  # RoboTwin resolves asset paths relative to its root
    install_planner(planner)
    embodiment = setup.get("embodiment", "yam")
    emb_dir = setup.get("embodiment_dir")
    if emb_dir and assets and not Path(emb_dir).is_dir():
        emb_dir = str(Path(assets) / Path(emb_dir).name)
    args = _build_args(rt_root, task, setup.get("task_config", "demo_clean"), setup.get("head_cam"), embodiment, emb_dir)
    receipts = {}
    if ts.family == "fabrica":
        overrides = dict(setup.get("assembly") or {})
        if assets and overrides.get("assembly_assets"):
            overrides["assembly_assets"] = str(Path(assets) / Path(overrides["assembly_assets"]).name)
        overrides.setdefault("assembly_physics_only", False)  # eval renders; collection may run physics-only
        overrides.update(assembly_output=assembly_output or tempfile.mkdtemp(prefix="fermata-assembly-"), fermata_assets=assets)
        args.update(overrides)
        _register_assembly_task(task)
    if ts.family == "mug" and setup.get("mug") and embodiment != "yam":
        raise ValueError("the frozen airborne Mug task setup requires YAM")
    env = getattr(importlib.import_module(f"envs.{task}"), task)()
    env.setup_demo(now_ep_num=0, seed=seed, is_test=False, **args)
    env.role_variant = "main"
    if ts.family == "mug" and setup.get("mug"):
        receipts["mug"] = env.task_setup_effective = apply_mug_setup(env, task, setup["mug"], seed)
    elif setup.get("controller_profile"):
        receipts["controller_profile"] = env.controller_profile_effective = apply_controller_profile(
            env, task, setup["controller_profile"])
    if setup.get("goal", "full") != "full":
        from fermata.sim.assembly import install_goal

        install_goal(env, task, setup["goal"])
    env.setup_receipts = receipts
    return env
