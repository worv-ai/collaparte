"""Fabrica assembly scene for evaluation/collection: the RoboTwin task class, the mate/settle CompletionMonitor and the
intermediate-goal monitor. Planner/expert code lives with the collectors; this module only builds and scores scenes.

Three tasks share one env class: ``fabrica_beam`` (5 parts), ``fabrica_plumbers_block`` and ``fabrica_stool`` (variants with
their own part/mate tables). Settings come from the profile in ``assembly_profiles.json`` overridden by the tape's
``assembly_*`` settings (``scene.setup_from_tape``); ``assembly_asset_profile='prefix-assets-main-v1'`` keeps only the
prefix parts and installs the task's intermediate goal. ``env.variant_options`` carries the (partial) variant option dict
for the planner. Main roles only; the global mplib planner seed is the collectors' concern.
"""
import json
from pathlib import Path

PARTS = ("0", "1", "2", "3", "6")
MATES = (("6", "2"), ("6", "3"), ("2", "0"), ("3", "1"))
PROFILES = Path(__file__).with_name("assembly_profiles.json")
VARIANTS = {
    "stool_circular": {"parts": tuple(str(i) for i in range(9)), "base": "2",
                       "mates": (("2", "1"), ("2", "5"), ("2", "7"), ("2", "3"), ("1", "0"), ("5", "8"), ("7", "4"), ("3", "6"))},
    "plumbers_block": {"parts": ("0", "1", "2", "3", "4"), "base": "2",
                       "mates": (("2", "0"), ("2", "3"), ("3", "1"), ("3", "4"))},
}
PREFIX_PROFILE = "prefix-assets-main-v1"
PREFIXES = {
    "fabrica_beam": {"parts": ("6", "3", "1"), "mates": (("6", "3"), ("3", "1")), "goal": "beam-column-cap-v1"},
    "fabrica_stool": {"parts": ("2", "1"), "mates": (("2", "1"),), "goal": "stool-first-leg-v1"},
    "fabrica_plumbers_block": {"parts": ("2", "0"), "mates": (("2", "0"),), "goal": "plumber-first-tube-v1"},
}
# attribute -> (settings key, default); every key is popped so it never reaches RoboTwin's setup.
OPTIONS = {
    "part_ids": ("assembly_parts", PARTS), "mates": ("assembly_mates", MATES),
    "initial_transforms": ("assembly_initial_transforms", None), "camera_appearance": ("assembly_camera_appearance", "hidden"),
    "assembled_initial": ("assembled_initial", False), "layout": ("assembly_layout", "compact"),
    "upright_posts": ("upright_posts", False), "post_axis": ("post_axis", "x"), "assembly_output": ("assembly_output", None),
    "assembly_order": ("assembly_order", "left_first"), "efficient_plan": ("assembly_efficient_plan", False),
    "distance_timed_gripper": ("assembly_distance_timed_gripper", False), "free_acceleration": ("assembly_free_acceleration", None),
    "contact_release_direction": ("assembly_contact_release_direction", "normal"),
    "correction_settle_seconds": ("assembly_correction_settle_seconds", 0.3), "column_support": ("assembly_column_support", False),
    "column_support_pitch": ("assembly_column_support_pitch", 0.0), "column_support_search": ("assembly_column_support_search", False),
    "search_all_support": ("assembly_search_all_support", False), "cap_offset_y": ("assembly_cap_offset_y", 0.0),
    "stage_cap": ("assembly_stage_cap", False), "cap_roll": ("assembly_cap_roll", -1), "support_twist": ("assembly_support_twist", 0.0),
    "cap_clearance": ("assembly_cap_clearance", 0.06), "column_support_offset_z": ("assembly_column_support_offset_z", -0.012),
    "anchor_base": ("assembly_anchor_base", False), "anchor_seated": ("assembly_anchor_seated", False),
    "physics_profile": ("assembly_physics", "native"), "disable_pcm": ("assembly_disable_pcm", False),
    "depenetration_velocity": ("assembly_depenetration_velocity", 0.05), "position_iterations": ("assembly_position_iterations", 32),
    "velocity_iterations": ("assembly_velocity_iterations", 8), "robot_position_iterations": ("assembly_robot_position_iterations", None),
    "arm_friction": ("assembly_arm_friction", None), "grasp_force": ("assembly_grasp_force", None),
    "cap_grasp_force": ("assembly_cap_grasp_force", None), "urdf_mass": ("assembly_urdf_mass", False),
    "insertion_speed": ("assembly_insertion_speed", 0.005), "recover_seating": ("assembly_recover_seating", False),
    "validate_both_grasps": ("assembly_validate_both_grasps", False),
    "support_retreat_fallback": ("assembly_support_retreat_fallback", False),
    "support_retreat_upward_fallback": ("assembly_support_retreat_upward_fallback", False),
    "support_retreat_mate_contacts": ("assembly_support_retreat_mate_contacts", ()),
    "cap_hold_preload": ("assembly_cap_hold_preload", 0.001), "cap_pickup_height": ("assembly_cap_pickup_height", 0.004),
    "continuous_seat": ("assembly_continuous_seat", False), "adaptive_settling": ("assembly_adaptive_settling", False),
    "stop_on_completion": ("assembly_stop_on_completion", False), "post_insertion_speed": ("assembly_post_insertion_speed", None),
    "post_insertion_angular_speed": ("assembly_post_insertion_angular_speed", None),
    "insertion_angular_speed": ("assembly_insertion_angular_speed", 0.02), "contact_timeout": ("assembly_contact_timeout", 10.0),
    "seat_position_tolerance": ("assembly_seat_position_tolerance", 0.0014), "insertion_control": ("assembly_insertion_control", "pose"),
    "impedance_scale": ("assembly_impedance_scale", 1.0), "integral_contact_reference": ("assembly_integral_contact_reference", False),
    "slow_approach": ("assembly_slow_approach", False), "asset_metadata": ("assembly_metadata", "source-coacd.json"),
    "success_position_tolerance": ("assembly_success_position_tolerance", 0.0015),
    "success_axial_mates": ("assembly_success_axial_mates", ()), "axial_slide_mates": ("assembly_axial_slide_mates", {}),
    "physics_only": ("assembly_physics_only", False),
    "release_check_timeout_seconds": ("assembly_release_check_timeout", 0.0),
}


def initial_transform(metadata, part, assembled=False, upright_sign=1, layout="spread", upright_axis="x"):
    """Shared initial geometry for the simulator and CPU reachability audit."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    transform = np.eye(4)
    if assembled:
        transform[:3, 3] = (
            np.array([0.0, -0.10 if layout == "compact" else 0.08, 0.7405]) + metadata["parts"][part]["center_m"]
        )
        return transform
    xy = {"0": [-0.20, -0.06], "1": [0.20, -0.06], "2": [-0.20, 0.10], "3": [0.20, 0.10], "6": [0.0, 0.08]}
    if layout == "compact":
        xy = {"0": [-0.13, -0.34], "1": [0.13, -0.34], "2": [-0.12, -0.22], "3": [0.12, -0.22], "6": [0.0, -0.10]}
    if part in ("2", "3") and upright_axis != "none":
        transform[:3, :3] = Rotation.from_euler(upright_axis, upright_sign * np.pi / 2).as_matrix()
    bounds = np.asarray(metadata["parts"][part]["bounds_source_units"]) * 0.01
    extent = np.abs(transform[:3, :3]) @ (bounds[1] - bounds[0])
    transform[:3, 3] = [*xy[part], 0.741 + extent[2] / 2]
    return transform



PLUMBER_TUBE_SLIDE_MATES = {"2|0": {"axis": [0, 1, 0], "min_m": -0.0187342, "max_m": 0.0212658}}


def mating_state(parts, centers, mates=MATES, *, axial_slide_mates=None):
    """Pose errors at the four actual joints, rather than accumulated base-frame error."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    if axial_slide_mates and axial_slide_mates != PLUMBER_TUBE_SLIDE_MATES:
        raise ValueError("Only the explicitly audited Plumber tube-slide profile is supported")
    result = {}
    for parent, part in mates:
        base = parts[parent].get_pose().to_transformation_matrix()
        relative = np.linalg.inv(base) @ parts[part].get_pose().to_transformation_matrix()
        key = f"{parent}|{part}"
        delta = relative[:3, 3] - (centers[part] - centers[parent])
        raw_position = float(np.linalg.norm(delta))
        result[key] = {
            "position_error_m": raw_position,
            "raw_position_error_m": raw_position,
            "effective_position_error_m": raw_position,
            "rotation_error_rad": float(Rotation.from_matrix(relative[:3, :3]).magnitude()),
            "axis_error_rad": float(np.arccos(np.clip(relative[2, 2], -1.0, 1.0))),
        }
        if key in (axial_slide_mates or {}):
            spec = axial_slide_mates[key]
            axis = np.asarray(spec["axis"], dtype=float)
            if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1):
                raise ValueError("Axial-slide axis must be a finite unit vector in the parent source frame")
            slide = float(np.dot(delta, axis))
            result[key].update(
                effective_position_error_m=float(np.linalg.norm(delta - slide * axis)),
                axial_slide_m=slide,
                axial_slide_bounds_m=[spec["min_m"], spec["max_m"]],
                axial_slide_within_limits=bool(spec["min_m"] <= slide <= spec["max_m"]),
                criteria_version="plumber-tube-slide-v2",
            )
    return result


def mating_passes(state, *, position_tolerance=0.0015, axial_rotation=False):
    """The same configured pose criterion for intermediate and final checks."""
    return bool(
        state.get("effective_position_error_m", state["position_error_m"]) < position_tolerance
        and state.get("axial_slide_within_limits", True)
        and state["axis_error_rad" if axial_rotation else "rotation_error_rad"] < 0.0873
    )




class CompletionMonitor:
    """Require every joint, no robot contact, and one second of settled physics.

    This consumes physics steps. Repeated calls to check_success do not advance
    the timer, and an already-assembled diagnostic remains a diagnostic.
    """
    contact_impulse_floor = 1e-6

    def __init__(
        self, scene, parts, centers, mates=MATES, *, position_tolerance=0.0015, axial_mates=(), axial_slide_mates=None
    ):
        self.scene, self.parts, self.centers = scene, parts, centers
        self.mates = mates
        self.position_tolerance = position_tolerance
        self.axial_mates = {f"{a}|{b}" for a, b in axial_mates}
        self.axial_slide_mates = axial_slide_mates or {}
        if self.axial_slide_mates:
            if self.axial_slide_mates != PLUMBER_TUBE_SLIDE_MATES or self.axial_mates:
                raise ValueError("Only the explicitly audited Plumber tube-slide profile is supported")
            if "2|0" not in {f"{a}|{b}" for a, b in mates}:
                raise ValueError("Tube-slide profile requires the actual2|0 mating pair")
        round_stool_mates = {"2|1", "2|3", "2|5", "2|7", "1|0", "5|8", "7|4", "3|6"}
        self.criteria_version = (
            "plumber-tube-slide-v2"
            if self.axial_slide_mates
            else "stool-round-mates-v3"
            if self.axial_mates == round_stool_mates
            else "stool-round-shafts-v2"
            if self.axial_mates
            else "fabrica-strict-v1"
        )
        self.tick = 0
        self.since = None
        self.previous = None
        self.completed = False
        self.last = {}
        self.part_names = {p.get_name() for p in parts.values()}
        self.names_by_part = {p: actor.get_name() for p, actor in parts.items()}
        self.dt = float(scene.get_timestep())
        self.contact_impulse_floor = 1e-6
        self.sample_ticks = max(1, round(0.1 / self.dt))
        self._slide_names = {pair: {self.names_by_part[p] for p in pair.split("|")} for pair in self.axial_slide_mates}
        self._bodies = {}  # id(contact body) -> (body, entity name, robot link); keeping the body pins its id

    def mating_contact(self, pair):
        import numpy as np

        names = {self.names_by_part[p] for p in pair.split("|")}
        return any(
            {body.entity.name for body in contact.bodies} == names
            and any(point.separation <= 0 or np.linalg.norm(point.impulse) > self.contact_impulse_floor for point in contact.points)
            for contact in self.scene.get_contacts()
        )

    def mate_passes(self, pair, state):
        return mating_passes(
            state, position_tolerance=self.position_tolerance, axial_rotation=pair in self.axial_mates
        ) and (pair not in self.axial_slide_mates or self.mating_contact(pair))

    def _body(self, body):
        known = self._bodies.get(id(body))
        if known is None:
            name = body.entity.name
            known = self._bodies[id(body)] = (body, name, name.startswith(("left_", "right_")))
        return known[1:]

    def _step_single_pass(self):
        """step() with both contact checks in one pass and entity names read once per body."""
        import numpy as np

        self.tick += 1
        found = set()
        for contact in self.scene.get_contacts():
            (a, robot_a), (b, robot_b) = (self._body(body) for body in contact.bodies)
            touching = None
            if (robot_a or robot_b) and (a in self.part_names or b in self.part_names):
                # Contact can begin between pose samples: invalidate the hold immediately.
                touching = any(p.separation <= 0 or np.linalg.norm(p.impulse) > self.contact_impulse_floor for p in contact.points)
                if touching:
                    self.since = None
                    self.completed = False
                    self.last = {"reason": "robot_contact", "tick": self.tick, "criteria_version": self.criteria_version}
                    self.previous = None
                    return
            for pair, names in self._slide_names.items():
                if pair not in found and {a, b} == names:
                    if touching is None:
                        touching = any(
                            p.separation <= 0 or np.linalg.norm(p.impulse) > self.contact_impulse_floor for p in contact.points
                        )
                    if touching:
                        found.add(pair)
        if len(found) < len(self._slide_names):
            self.since = None
            self.completed = False
            self.previous = None
            self.last = {
                "reason": "missing_mating_contact",
                "tick": self.tick,
                "criteria_version": self.criteria_version,
            }
            return
        self._sample()

    step = _step_single_pass  # single-pass contact scan

    def _sample(self):
        import numpy as np
        from scipy.spatial.transform import Rotation

        if self.tick % self.sample_ticks:
            return
        poses = {p: actor.get_pose().to_transformation_matrix() for p, actor in self.parts.items()}
        state = mating_state(self.parts, self.centers, self.mates, axial_slide_mates=self.axial_slide_mates)
        mated = all(self.mate_passes(key, value) for key, value in state.items())
        quiet = self.previous is not None and all(
            np.linalg.norm(poses[p][:3, 3] - self.previous[p][:3, 3]) < 0.0005
            and Rotation.from_matrix(poses[p][:3, :3] @ self.previous[p][:3, :3].T).magnitude() < 0.0087
            for p in self.parts
        )
        self.previous = poses
        if mated and quiet:
            if self.since is None:
                self.since = self.tick
        else:
            self.since = None
        self.completed = self.since is not None and (self.tick - self.since) * self.dt >= 1.0
        self.last = {
            "mated": mated,
            "quiet": quiet,
            "completed": self.completed,
            "tick": self.tick,
            "stable_seconds": 0.0 if self.since is None else (self.tick - self.since) * self.dt,
            "position_tolerance_m": self.position_tolerance,
            "axial_mates": sorted(self.axial_mates),
            "axial_slide_mates": self.axial_slide_mates,
            "criteria_version": self.criteria_version,
            "mates": state,
        }




INTERMEDIATE_GOALS = {
    "beam-column-cap-v1": ("fabrica_beam", (("6", "3"), ("3", "1"))),
    "plumber-first-tube-v1": ("fabrica_plumbers_block", (("2", "0"),)),
    "stool-first-leg-v1": ("fabrica_stool", (("2", "1"),)),
}


def intermediate_mates(goal, role_variant="main"):
    if role_variant != "main":
        raise ValueError("only Main-role intermediate goals are supported")
    return INTERMEDIATE_GOALS[goal][1]


def install_goal(env, task, goal="full"):
    if goal == "full":
        return
    if goal not in INTERMEDIATE_GOALS or INTERMEDIATE_GOALS[goal][0] != task:
        raise ValueError(f"Assembly goal {goal!r} does not apply to {task!r}")
    if getattr(env.completion, "goal", "full") == goal:  # idempotent: the asset profile already installed it
        return
    env.completion = IntermediateCompletion(env.completion, goal, "main")


class IntermediateCompletion:
    """Opt-in 0.1s sampled prefix goal; the original full monitor keeps running.

    Matches fabrica_prefix_replay's geometry/contact/released-child/quiet hold.
    Base support is permitted; neither physics nor the controller is changed.
    """

    def __init__(self, native, goal, role_variant="main"):
        from collections import deque

        self.native, self.goal = native, goal
        self.criteria_version = goal
        self.role_variant = role_variant
        self.selected_mates = intermediate_mates(goal, role_variant)
        self.keys = [f"{a}|{b}" for a, b in self.selected_mates]
        if not set(self.selected_mates).issubset(set(map(tuple, native.mates))):
            raise ValueError("Intermediate goal pairs are absent from the configured native task")
        self.base = self.selected_mates[0][0]
        self.selected_parts = {p for pair in self.selected_mates for p in pair}
        self.previous = None
        self.since = {}
        self.first_stable = {}
        self.support_window = deque(maxlen=11)
        self.completed = False
        self.last = {}

    def __getattr__(self, name):
        return getattr(self.native, name)

    def step(self):
        from copy import deepcopy

        import numpy as np
        from scipy.spatial.transform import Rotation

        self.native.step()
        if self.tick % self.sample_ticks:
            return
        state = mating_state(
            self.parts, self.centers, self.selected_mates, axial_slide_mates=self.axial_slide_mates
        )
        poses = {p: self.parts[p].get_pose().to_transformation_matrix() for p in self.selected_parts}
        touching, contacts, base_links = set(), set(), set()
        for contact in self.scene.get_contacts():
            if not any(p.separation <= 0 or np.linalg.norm(p.impulse) > self.contact_impulse_floor for p in contact.points):
                continue
            names = {body.entity.name for body in contact.bodies}
            robot = {n for n in names if n.startswith(("left_", "right_"))}
            for p in self.selected_parts:
                if robot and self.names_by_part[p] in names:
                    touching.add(p)
                    if p == self.base:
                        base_links.update(robot)
            contacts.update(k for k in self.keys if names == {self.names_by_part[p] for p in k.split("|")})
        self.support_window.append(
            {s: all(f"{s}_tip_{f}" in base_links for f in ("left", "right")) for s in ("left", "right")}
        )
        support = {
            "base_part": self.base,
            "base_robot_links": sorted(base_links),
            "window_samples": len(self.support_window),
            "last_1s_bilateral_finger_contact_samples": {
                s: sum(x[s] for x in self.support_window) for s in ("left", "right")
            },
        }
        passing = {k: self.native.mate_passes(k, v) for k, v in state.items()}
        for n in range(1, len(self.keys) + 1):
            keys = self.keys[:n]
            children = {k.split("|")[1] for k in keys}
            parts = {p for k in keys for p in k.split("|")}
            mated = all(passing[k] and k in contacts for k in keys)
            released = not (children & touching)
            quiet = self.previous is not None and all(
                np.linalg.norm(poses[p][:3, 3] - self.previous[p][:3, 3]) < 0.0005
                and Rotation.from_matrix(poses[p][:3, :3] @ self.previous[p][:3, :3].T).magnitude() < 0.0087
                for p in parts
            )
            if mated and released and quiet:
                self.since.setdefault(n, self.tick)
            else:
                self.since.pop(n, None)
            stable = 0.0 if n not in self.since else (self.tick - self.since[n]) * self.dt
            completed = n in self.since and stable >= 1.0
            if completed and str(n) not in self.first_stable:
                self.first_stable[str(n)] = {"physics_tick": self.tick, "seconds": self.tick * self.dt, **support}
            if n == len(self.keys):
                self.completed = completed
                self.last = {
                    "assembly_goal": self.goal,
                    "role_variant": self.role_variant,
                    "criteria_version": self.criteria_version,
                    "native_geometry_criteria_version": self.native.criteria_version,
                    "required_mates": self.keys,
                    "mated": mated,
                    "children_released": released,
                    "quiet": quiet,
                    "completed": completed,
                    "tick": self.tick,
                    "stable_seconds": stable,
                    "sample_seconds": self.sample_ticks * self.dt,
                    "base_support_allowed": True,
                    "robot_contact_children": sorted(children & touching),
                    "missing_mating_contacts": sorted(set(keys) - contacts),
                    "position_tolerance_m": self.position_tolerance,
                    "mates": state,
                    "support": support,
                    "first_stable_prefix": deepcopy(self.first_stable),
                    "time_origin": "CompletionMonitor clock including scene setup",
                }
        self.previous = poses

    def evidence(self):
        from copy import deepcopy

        return {
            "assembly_goal": self.goal,
            "role_variant": self.role_variant,
            "goal_completed": bool(self.completed),
            "selected_goal_evidence": deepcopy(self.last),
            "full_native_completed": bool(self.native.completed),
            "full_native_evidence": deepcopy(self.native.last),
        }



def variant_poses(metadata, variant):
    """Initial part transforms of a variant: base assembled at the origin, loose parts standing on their stable faces."""
    import numpy as np

    spec = VARIANTS[variant]
    centers = {p: np.array(metadata["parts"][p]["center_m"]) for p in spec["parts"]}
    origin = np.array([0.0, -0.10, 0.7405])
    locations = {
        "stool_circular": {"1": (-0.20, -0.10), "5": (-0.20, -0.23), "0": (-0.30, -0.10), "8": (-0.30, -0.23),
                           "7": (0.20, -0.10), "3": (0.20, -0.23), "4": (0.30, -0.10), "6": (0.30, -0.23)},
        "plumbers_block": {"0": (-0.20, -0.12), "3": (-0.20, -0.29), "1": (-0.34, 0.02), "4": (-0.10, 0.03)},
    }[variant]
    result = {}
    for p in spec["parts"]:
        matrix = np.eye(4)
        matrix[:3, 3] = origin + centers[p]
        if p != spec["base"]:
            bounds = np.array(metadata["parts"][p]["bounds_source_units"]) * 0.01 - centers[p]
            corners = np.array([[x, y, z] for x in bounds[:, 0] for y in bounds[:, 1] for z in bounds[:, 2]])
            matrix[:3, 3] = [*locations[p], 0.7405 - (corners @ matrix[:3, :3].T)[:, 2].min()]
        result[p] = matrix.tolist()
    return result


def _prefix(task, settings):
    spec = PREFIXES[task]
    original = tuple(settings.get("assembly_parts", PARTS))
    if not set(spec["parts"]).issubset(original):
        raise ValueError("prefix parts are missing from the original task")
    out = dict(settings, assembly_parts=spec["parts"], assembly_mates=spec["mates"])
    if "assembly_initial_transforms" in out:
        out["assembly_initial_transforms"] = {p: out["assembly_initial_transforms"][p] for p in spec["parts"]}
    if "assembly_success_axial_mates" in out:
        out["assembly_success_axial_mates"] = tuple(tuple(p) for p in out["assembly_success_axial_mates"]
                                                    if tuple(p) in spec["mates"])
    return out


def task_class(task_name):
    """RoboTwin ``Base_Task`` subclass for one Fabrica task (see module docstring)."""
    import numpy as np
    import sapien
    from envs._base_task import Base_Task
    from envs.utils import Actor
    from scipy.spatial.transform import Rotation

    variant = {"fabrica_stool": "stool_circular", "fabrica_plumbers_block": "plumbers_block"}.get(task_name)
    if task_name not in PREFIXES:
        raise ValueError(task_name)

    class AssemblyTask(Base_Task):
        def setup_demo(self, is_test=False, **kwargs):
            profile = json.loads(PROFILES.read_text())[task_name]
            settings = {**profile["settings"], **kwargs}
            assets_root = settings.pop("fermata_assets", None)
            asset_profile = settings.pop("assembly_asset_profile", None)
            if asset_profile not in (None, PREFIX_PROFILE):
                raise ValueError(f"unknown assembly asset profile: {asset_profile}")
            if not settings.get("need_plan", True):
                raise ValueError("assembly experts require live contact feedback")
            if task_name == "fabrica_stool":  # the seat accepts the four circular lower leg shafts
                settings.setdefault("assembly_success_axial_mates", (("2", "1"), ("2", "5"), ("2", "7"), ("2", "3")))
            if variant:
                settings.setdefault("assembly_release_check_timeout", 16.0)
            self.assembly_role_variant = settings.get("assembly_role_variant")
            if self.assembly_role_variant not in (None, "main"):
                raise ValueError("only Main roles are supported")
            self.assembly_role = settings.get("assembly_role", "native")
            if self.assembly_role_variant is not None:
                self.assembly_role = "swapped" if task_name == "fabrica_beam" else "native"
                settings["assembly_role"] = self.assembly_role
            spread = float(settings.get("assembly_random_xy", 0))
            if self.assembly_role not in ("native", "swapped") or not 0 <= spread <= 0.01:
                raise ValueError("role must be native/swapped; XY randomization must be within 0..10 mm")
            self.expert_profile = profile
            output = Path(settings.get("assembly_output", Path(settings.get("save_path", "data")) / "expert"))
            output.mkdir(parents=True, exist_ok=True)
            settings["assembly_output"] = str(output)
            self.expert_report = {}
            assets_root = Path(assets_root) if assets_root else None
            if variant is None:
                if "assembly_assets" not in settings:
                    settings["assembly_assets"] = str(assets_root / "fabrica-215a30fe")
            else:
                options = {"part_contact_offset": 5e-05, "finger_contact_offset": None, "metadata": None, "split_pins": False,
                           "holder_candidate_start": 0, **profile["variant_options"],
                           **settings.pop("assembly_variant_options", {})}
                if self.assembly_role == "swapped" and not options["split_pins"]:
                    options["holder_candidate_start"] = 0
                self.variant_options = options
                assets = assets_root / f"fabrica-{variant}-215a30fe"
                transforms = variant_poses(json.loads((assets / options["metadata"]).read_text()), variant)
                if options["split_pins"]:  # pins belong on R's tray; never mirror keyed mate geometry
                    for part in ("1", "4"):
                        transforms[part][0][3] = abs(transforms[part][0][3])
                settings.update(assembly_assets=str(assets), assembly_metadata=options["metadata"],
                                assembly_parts=VARIANTS[variant]["parts"], assembly_mates=VARIANTS[variant]["mates"],
                                assembly_initial_transforms=transforms)
            if self.assembly_role == "swapped" or spread:
                if variant is None:
                    metadata = json.loads((Path(settings["assembly_assets"]) / "source-coacd.json").read_text())
                    transforms = {p: initial_transform(metadata, p, upright_sign=-1, layout="compact") for p in PARTS}
                else:
                    transforms = settings["assembly_initial_transforms"]
                rng = np.random.default_rng(settings.get("seed", 0))
                offsets = {}
                for part, value in transforms.items():
                    matrix = np.asarray(value, dtype=float).copy()
                    if self.assembly_role == "swapped" and task_name == "fabrica_plumbers_block" and part != "2":
                        matrix[0, 3] *= -1  # move loose parts to the right tray; never reflect part geometry
                    delta = rng.uniform(-spread, spread, size=2) if spread else np.zeros(2)
                    matrix[:2, 3] += delta
                    offsets[part] = delta.tolist()
                    transforms[part] = matrix.tolist()
                settings["assembly_initial_transforms"] = transforms
                settings["assembly_random_offsets"] = offsets
            if task_name == "fabrica_beam" and self.assembly_role == "swapped":
                settings["assembly_order"] = "right_first"  # exchange the first inserter and holder on their homologous side
            self.assembly_asset_profile = None
            if asset_profile:
                settings = _prefix(task_name, settings)
                self.assembly_asset_profile = {"profile": asset_profile, "goal": PREFIXES[task_name]["goal"]}
            self.expert_settings = settings.copy()
            for attr, (key, default) in OPTIONS.items():
                setattr(self, attr, settings.pop(key, default))
            self.layout_offset = np.asarray(settings.pop("assembly_layout_offset", (0.0, 0.0)), dtype=float)
            self.assembly_target_frames, self.physics_audit = {}, {}
            self.dataset_physics_profile = "existing-250hz"
            self.metadata = json.loads((Path(settings["assembly_assets"]) / self.asset_metadata).read_text())
            settings.pop("assembly_assets")
            if self.metadata.get("source_unit_m") != 0.01:
                raise ValueError("prepare the centred collision meshes before constructing this task")
            self.assets = Path(self.expert_settings["assembly_assets"])
            self.centers = {p: np.asarray(self.metadata["parts"][p]["center_m"]) for p in self.part_ids}
            self.assembly_origin = np.array([0.0, -0.10 if self.layout == "compact" else 0.08, 0.7405])
            self.success_axial_mates = tuple(self.success_axial_mates)
            self.release_check_timeout_seconds = float(self.release_check_timeout_seconds)
            self.success_position_tolerance = float(self.success_position_tolerance)
            self._init_task_env_(**settings)
            if variant:  # physical part of the variant configuration: collision contact offsets
                offset = self.variant_options["part_contact_offset"]
                if not 0 < offset <= 0.0005:
                    raise ValueError("part contact offset must be positive and at most 0.5 mm")
                for actor in self.parts.values():
                    for shape in actor.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent).collision_shapes:
                        shape.contact_offset = offset
                finger = self.variant_options["finger_contact_offset"]
                if finger is not None:
                    if not 0 < finger <= 0.01:
                        raise ValueError("finger contact offset must be positive and at most 10 mm")
                    for link in self.robot.left_entity.get_links():
                        if link.name in ("left_tip_left", "left_tip_right", "right_tip_left", "right_tip_right"):
                            for shape in link.collision_shapes:
                                shape.contact_offset = finger
            if self.assembly_asset_profile:
                install_goal(self, task_name, self.assembly_asset_profile["goal"])
            for _ in range(profile["settle_steps"]):
                self.scene.step()

        def setup_scene(self, **kwargs):
            if self.physics_only:  # CPU physics without renderer; collection-only fast path
                if self.disable_pcm:  # the global PCM switch comes BEFORE the scene is built (it is read at construction)
                    config = sapien.physx.get_scene_config()
                    config.enable_pcm = False
                    sapien.physx.set_scene_config(config)
                self.scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
                self.scene.set_timestep(1 / 250)
                self.scene.add_ground(0, render=False)
                self.scene.default_physical_material = self.scene.create_physical_material(0.5, 0.5, 0)
                return
            if not self.disable_pcm:
                return super().setup_scene(**kwargs)
            config = sapien.physx.get_scene_config()
            config.enable_pcm = False
            sapien.physx.set_scene_config(config)
            # RoboTwin builds an explicit SceneConfig that overrides the global one: intercept only that construction.
            from envs import _base_task

            native, original = _base_task.sapien, _base_task.sapien.SceneConfig

            def scene_config(*args, **config_kwargs):
                cfg = original(*args, **config_kwargs)
                cfg.enable_pcm = False
                return cfg

            try:
                native.SceneConfig = scene_config
                super().setup_scene(**kwargs)
            finally:
                native.SceneConfig = original
            if self.scene.physx_system.config.enable_pcm:
                raise RuntimeError("rendered scene did not honor disable_pcm")

        def create_table_and_wall(self, table_xy_bias=(0, 0), table_height=0.74):
            if not self.physics_only:
                return super().create_table_and_wall(table_xy_bias, table_height)
            from envs.utils.create_actor import create_table
            from sapien.wrapper.actor_builder import ActorBuilder

            self.table_xy_bias = table_xy_bias
            self.wall_texture = self.table_texture = None
            builder = self.scene.create_actor_builder()
            builder.add_box_collision(half_size=[3, 0.6, 1.5], material=self.scene.default_physical_material)
            builder.set_initial_pose(sapien.Pose([0, 1, 1.5]))
            self.wall = builder.build_static(name="wall")
            add_visual = ActorBuilder.add_box_visual  # reuse every native table collision, minus visuals
            ActorBuilder.add_box_visual = lambda builder, *args, **kwargs: builder
            try:
                self.table = create_table(self.scene, sapien.Pose([*table_xy_bias, table_height + self.table_z_bias]),
                                          length=1.2, width=0.7, height=table_height + self.table_z_bias, thickness=0.05,
                                          is_static=True)
            finally:
                ActorBuilder.add_box_visual = add_visual

        def load_camera(self, **kwargs):
            if not self.physics_only:
                return super().load_camera(**kwargs)
            self.scene.step()  # native load_camera advances physics once; keep that step

        def _update_render(self):
            if not self.physics_only:
                return super()._update_render()

        def load_robot(self, **kwargs):
            if not self.physics_only:
                return self._load_assembly_robot(**kwargs)
            from sapien.wrapper.urdf_loader import URDFLoader

            build_link = URDFLoader._build_link

            def without_visuals(loader, link, builder):  # omit visual records only; collision/inertia/joints unchanged
                visuals = list(link.visuals)
                link.visuals.clear()
                try:
                    return build_link(loader, link, builder)
                finally:
                    link.visuals.extend(visuals)

            URDFLoader._build_link = without_visuals
            try:
                return self._load_assembly_robot(**kwargs)
            finally:
                URDFLoader._build_link = build_link

        def _load_assembly_robot(self, **kwargs):
            if not self.urdf_mass:
                super().load_robot(**kwargs)
            else:
                from envs.robot.robot import Robot

                # Native setup minus Base_Task's blanket link.set_mass(1): keep loader-merged inertias and masses.
                if not hasattr(self, "robot"):
                    self.robot = Robot(self.scene, self.need_topp, **kwargs)
                    self.robot.set_planner(self.scene)
                    self.robot.init_joints()
                else:
                    self.robot.reset(self.scene, self.need_topp, **kwargs)
            if self.robot_position_iterations is not None:
                for entity in (self.robot.left_entity, self.robot.right_entity):
                    entity.solver_position_iterations = self.robot_position_iterations
            if self.arm_friction is not None:
                for joint in self.robot.left_arm_joints + self.robot.right_arm_joints:
                    joint.friction = self.arm_friction
            if self.grasp_force is not None:  # split the requested total across the two native finger joints
                for joint, _m, _o in self.robot.left_gripper + self.robot.right_gripper:
                    joint.set_drive_property(stiffness=5000, damping=200, force_limit=self.grasp_force / 2)
            if self.camera_appearance == "hidden" and not self.physics_only:
                for name in ("left_optical", "right_optical", "top_camera"):
                    link = self.robot.left_entity.find_link_by_name(name)
                    if link is None:
                        raise ValueError(f"missing YAM camera housing: {name}")
                    body = link.entity.find_component_by_type(sapien.render.RenderBodyComponent)
                    if body is None:
                        raise ValueError(f"missing camera render component: {name}")
                    body.visibility = 0

        def load_actors(self):
            self.parts = {}
            palette = np.array([[210, 87, 89], [237, 204, 73], [60, 167, 221], [190, 126, 208], [108, 192, 90]]) / 255
            for part in self.part_ids:
                builder = self.scene.create_actor_builder()
                builder.add_multiple_convex_collisions_from_file(
                    str(self.assets / self.metadata.get("collision_directory", "collision") / f"{part}.obj"),
                    scale=[self.metadata.get("collision_scale", 1.0)] * 3, density=1000)
                if not self.physics_only:
                    material = self.renderer.create_material()
                    material.set_base_color([*palette[int(part) % 5], 1])
                    builder.add_visual_from_file(str(self.assets / f"{part}.obj"), pose=sapien.Pose(-self.centers[part]),
                                                 scale=[0.01] * 3, material=material)
                actor = builder.build(name=f"beam_{part}")
                body = actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                for shape in body.collision_shapes:
                    shape.contact_offset = 0.0005
                if self.initial_transforms is not None:
                    transform = np.asarray(self.initial_transforms[part], dtype=float).copy()
                else:
                    transform = initial_transform(self.metadata, part, self.assembled_initial, upright_sign=-1,
                                                  layout=self.layout, upright_axis="none" if self.upright_posts else self.post_axis)
                transform[:2, 3] += self.layout_offset
                actor.set_pose(sapien.Pose(transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_quat()[[3, 0, 1, 2]]))
                data = {"scale": [1, 1, 1], "contact_points_pose": [], "functional_matrix": []}
                self.parts[part] = Actor(actor, data, mass=self.metadata["parts"][part]["volume"] * 0.001)
                if self.physics_profile in ("solver", "solver_inertia"):  # numerical contact stability only
                    body.solver_position_iterations = self.position_iterations
                    body.solver_velocity_iterations = self.velocity_iterations
                    body.max_depenetration_velocity = self.depenetration_velocity
                if self.physics_profile == "solver_inertia":
                    import trimesh

                    source = trimesh.load(self.assets / f"{part}.obj", force="mesh")
                    seam = self.metadata["parts"][part].get("collision_seam_repair")
                    if seam is not None:  # same CAD seam topology for inertia as for collision preparation
                        source.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=seam["digits_cm"])
                    source.apply_scale(0.01)
                    source.vertices -= self.centers[part]
                    moments, axes = np.linalg.eigh(source.moment_inertia * 1000)
                    if not source.is_watertight or np.any(moments <= 0):
                        raise ValueError(f"invalid source-solid inertia for part {part}")
                    if np.linalg.det(axes) < 0:
                        axes[:, 0] *= -1
                    body.cmass_local_pose = sapien.Pose(source.center_mass, Rotation.from_matrix(axes).as_quat()[[3, 0, 1, 2]])
                    body.inertia = moments
            self.prohibited_area.append([-0.3, -0.15, 0.3, 0.25])
            self.constructed_poses = {p: a.get_pose().to_transformation_matrix().tolist() for p, a in self.parts.items()}
            self.completion = CompletionMonitor(self.scene, self.parts, self.centers, self.mates,
                                                position_tolerance=self.success_position_tolerance,
                                                axial_mates=self.success_axial_mates, axial_slide_mates=self.axial_slide_mates)
            physics_step = self.scene.step

            def step():
                physics_step()
                self.completion.step()

            self.scene.step = step

        def set_gripper(self, set_tag="together", left_pos=None, right_pos=None):
            if not self.distance_timed_gripper or set_tag not in ("left", "right"):
                return super().set_gripper(set_tag=set_tag, left_pos=left_pos, right_pos=right_pos)
            import math

            current = getattr(self.robot, f"get_{set_tag}_gripper_val")()
            target = left_pos if set_tag == "left" else right_pos
            # Native full travel is 200 ticks + 100 holding ticks; keep its maximum rate, fewer ticks for short travel.
            count = max(25, math.ceil(abs(target - current) * 200) + 1)
            values = np.r_[np.linspace(current, target, count), np.full(25, target)]
            return {"num_step": len(values), "result": values, "per_step": (target - current) / count}

        def assembly_state(self):
            return mating_state(self.parts, self.centers, self.mates, axial_slide_mates=self.axial_slide_mates)

        def mate_passes(self, pair, state=None):
            return self.completion.mate_passes(pair, self.assembly_state()[pair] if state is None else state)

        def check_success(self):
            monitor = getattr(self, "completion", None)
            return monitor is not None and monitor.completed

    AssemblyTask.__name__ = task_name
    return AssemblyTask
