"""RIGHT-arm tape replay: the partner is a scene wrapper that writes the recorded drive state before every physics tick."""
from __future__ import annotations

import numpy as np

_JOINT_API = ("get_drive_target", "set_drive_target", "get_drive_velocity_target", "set_drive_velocity_target")


def _name(handle):
    return str(handle.get_name() if callable(getattr(handle, "get_name", None)) else getattr(handle, "name", handle))


def drive_handles(robot):
    """Per side {arm, grip [(joint, mult, offset)], scale, entity, arm_names, grip_names} of a RoboTwin robot."""
    out = {}
    for side in ("left", "right"):
        arm, grip = getattr(robot, f"{side}_arm_joints", None), getattr(robot, f"{side}_gripper", None)
        scale, entity = getattr(robot, f"{side}_gripper_scale", None), getattr(robot, f"{side}_entity", None)
        if not arm or not grip or scale is None or len(scale) != 2 or entity is None:
            raise ValueError(f"robot exposes no usable {side} drive layout")
        gj = [(g[0], float(g[1]), float(g[2])) for g in grip]
        for joint in list(arm) + [g[0] for g in gj]:
            if any(not callable(getattr(joint, m, None)) for m in _JOINT_API):
                raise ValueError(f"{side} joint {type(joint).__name__} lacks the drive API")
        out[side] = {"arm": list(arm), "grip": gj, "scale": (float(scale[0]), float(scale[1])), "entity": entity,
                     "arm_names": [_name(j) for j in arm], "grip_names": [_name(g[0]) for g in gj]}
    return out


def check_layout(meta, handles):
    """A tape replays exactly only on a robot whose right drive layout is the recorded one."""
    lay, h = meta.get("grip_layout") or {}, handles["right"]
    for what, live, rec in (("arm joints", h["arm_names"], lay.get("arm_joints") or []),
                            ("gripper joints", h["grip_names"], lay.get("grip_joints") or []),
                            ("gripper mult", [g[1] for g in h["grip"]], [float(v) for v in lay.get("grip_mult") or []]),
                            ("gripper offset", [g[2] for g in h["grip"]], [float(v) for v in lay.get("grip_offset") or []]),
                            ("gripper scale", list(h["scale"]), [float(v) for v in lay.get("grip_scale") or []])):
        if list(live) != list(rec):
            raise ValueError(f"right {what} {live} != recorded {rec}")


class Partner:
    """Hooks: ``before_step(steps_done)`` runs before each tick (a collection teacher writes LEFT commands there, so a
    collector is this replay with a teacher in place of the policy); ``on_physics_step(steps)`` runs after it.
    Stand-in for ``env.scene``: ``step()`` applies tape row ``int(steps * speed)`` (linearly interpolated) to the RIGHT
    arm, then advances physics. ``steps`` counts physics ticks since the episode start; after the last row the right arm
    stands still (velocity targets zero). Other attributes fall through to the real scene."""

    def __init__(self, env, tape, on_physics_step=None, before_step=None):
        self.scene, self.robot, self.tape, self.on_physics_step = env.scene, env.robot, tape, on_physics_step
        self.before_step = before_step  # teacher hook: called with the ticks already done, before the RIGHT drive write
        self.handles = drive_handles(env.robot)
        check_layout(tape.meta, self.handles)
        self.steps = 0
        self.changes = [dict(c) for c in tape.drive_changes]
        self.right_joints = {j.name: j for j in env.robot.right_entity.get_active_joints()} if self.changes else {}
        if self.changes and self.changes[0]["index"] <= 1:  # reset-state drive gains must be the live ones
            for name, k, d, f, mode in self.changes.pop(0)["joints"]:
                joint = self.right_joints[name]
                if not (np.allclose([joint.stiffness, joint.damping, joint.force_limit], [k, d, f], rtol=1e-5)
                        and joint.drive_mode == mode):
                    raise ValueError(f"right drive {name} differs from the recorded source controller profile")

    def __getattr__(self, name):
        return getattr(self.scene, name)

    def step(self):
        tape, speed, n = self.tape, self.tape.speed, self.tape.n_samples
        if self.before_step is not None:
            self.before_step(self.steps)
        self.steps += 1
        source_tick = self.steps * speed
        index = min(int(source_tick), n - 1)
        nxt = min(index + 1, n - 1)
        fraction = min(source_tick - index, 1.0)
        past = source_tick > n - 1
        while self.changes and self.changes[0]["index"] <= index:
            for name, k, d, f, mode in self.changes.pop(0)["joints"]:
                self.right_joints[name].set_drive_property(stiffness=k, damping=d, force_limit=f, mode=mode)

        def sample(values):
            if fraction == 0 or index == nxt:
                return values[index]
            return (1 - fraction) * values[index] + fraction * values[nxt]

        arm, arm_vel = sample(tape.arm), sample(tape.arm_vel) * speed
        grip_target, grip_vel = sample(tape.grip_target), sample(tape.grip_vel) * speed
        right = self.handles["right"]
        for j, joint in enumerate(right["arm"]):
            joint.set_drive_target(arm[j])
            joint.set_drive_velocity_target(0.0 if past else arm_vel[j])
        for j, (joint, _, _) in enumerate(right["grip"]):
            joint.set_drive_target(grip_target[j])
            joint.set_drive_velocity_target(0.0 if past else grip_vel[j])
        self.robot.right_gripper_val = float(sample(tape.grip))
        for side in ("left", "right"):  # passive-force (gravity compensation) convention of the mixed API/tape drive
            self.robot._entity_qf(self.handles[side]["entity"])
        if tape.efforts is not None:  # recorded passive efforts of the right arm, applied after qf initialization
            entity = right["entity"]
            names = [j.name for j in entity.get_active_joints()]
            joints = list(right["arm"]) + [j for j, _, _ in right["grip"]]
            qf = entity.get_qf().copy()
            qf[[names.index(j.name) for j in joints]] = sample(tape.efforts)
            entity.set_qf(qf)
        self.scene.step()
        if self.on_physics_step is not None:
            self.on_physics_step(self.steps)


class replay:  # noqa: N801  (context manager)
    """``with replay(env, tape, before_step=..., after_step=...) as clock:`` swaps ``env.scene`` for the Partner clock
    (``clock.steps`` = ticks done, ``clock.step()`` advances one tick) and restores it on exit."""

    def __init__(self, env, tape, *, before_step=None, after_step=None):
        self.env, self.partner = env, Partner(env, tape, on_physics_step=after_step, before_step=before_step)

    def __enter__(self):
        self.scene, self.env.scene = self.env.scene, self.partner
        return self.partner

    def __exit__(self, *exc):
        self.env.scene = self.scene
