"""The one per-step recorder of every collection family.

``Recorder.on_step`` is the ``after_step`` hook of the shared replay loop (``sim.partner.Partner``): every 15 physics ticks (one control
step) it stores the RoboTwin observation of the training corpus (head + left wrist RGB, joint state, endpose) plus the measured joint
state. For scenes that are simulated without a renderer (Fabrica physics-only) it stores the physical state instead and ``render``
replays those states in a rendering scene, so every family ends in the same frame arrays (``Recorder.leaves``).
"""
from __future__ import annotations

import numpy as np
from fermata.data import epishelf

HZ, SAMPLE = 250, 15


def ego_cameras(env):
    """Render and read only the head and left wrist cameras (RGB, joint state, endpose), preserving native image processing."""
    env.data_type = {"rgb": True, "qpos": True, "endpose": True}
    cams = env.cameras
    selected = {"left_camera": cams.left_camera, "head_camera": dict(zip(cams.static_camera_name, cams.static_camera_list))["head_camera"]}
    config = cams.get_config

    def rgba():
        return {n: {"rgba": (c.get_picture("Color") * 255).clip(0, 255).astype("uint8")} for n, c in selected.items()}

    cams.update_picture = lambda: [c.take_picture() for c in selected.values()]
    cams.get_rgba, cams.get_config = rgba, lambda: {n: v for n, v in config().items() if n in selected}


def measured(env):
    """(proprio14, qpos16): measured joint state, LEFT arm6 + gripper fraction then RIGHT, and the raw articulation qpos."""
    entity = env.robot.left_entity
    names, qpos = [j.name for j in entity.get_active_joints()], np.asarray(entity.get_qpos(), float)
    proprio = []
    for side in ("left", "right"):
        proprio.extend(float(qpos[names.index(f"{side}_joint{i}")]) for i in range(1, 7))
        lo, hi = getattr(env.robot, side + "_gripper_scale")
        proprio.append(float(np.clip((qpos[names.index(side + "_joint7")] - lo) / (hi - lo), 0, 1)))
    return proprio, qpos


def physical_state(env):
    """One frame of physical state for a later ``render`` (Fabrica parts included)."""
    robot, joints = env.robot, env.robot.left_entity.get_active_joints()
    return {"qpos": robot.left_entity.get_qpos().copy(), "qvel": robot.left_entity.get_qvel().copy(),
            "root_pose": robot.left_entity.get_root_pose().to_transformation_matrix(),
            "parts": [p.get_pose().to_transformation_matrix() for p in env.parts.values()],
            "drive_targets": [float(j.get_drive_target()[0]) for j in joints],
            "gripper_values": [robot.get_left_gripper_val(), robot.get_right_gripper_val()]}


class Recorder:
    """``Recorder(env)`` records live observations (``env`` renders); ``Recorder(env, render=False)`` records physical states.
    ``extra()`` is called at every capture and its result is kept in ``extras``."""

    def __init__(self, env, *, render=True, extra=None):
        self.env, self.render_live, self.extra, self.extras = env, render, extra, []
        self.ticks, self.frames, self.states, self.proprio, self.qpos = [], [], [], [], []
        if render:
            ego_cameras(env)

    def capture(self, tick, extra=None):
        """Record the current frame; ``tick`` = physics ticks since the episode start."""
        if self.ticks and self.ticks[-1] == tick:
            return
        proprio, qpos = measured(self.env)
        self.ticks.append(tick), self.proprio.append(proprio), self.qpos.append(qpos)
        if self.extra:   # family-private per-frame facts (e.g. the teacher's gate state), kept aligned with the frames
            self.extras.append(self.extra())
        if self.render_live:
            obs = self.env.get_obs()
            obs.update(timestamp=np.array(tick / HZ, np.float64), observed_proprio14=np.asarray(proprio, np.float64),
                       observed_qpos16=qpos.copy(), **(extra or {}))
            self.frames.append(obs)
        else:
            self.states.append(physical_state(self.env))

    def on_step(self, steps):
        if steps % SAMPLE == 0:
            self.capture(steps)

    def render(self, env, part_ids, joint_names):
        """Replay the recorded states in the rendering scene ``env`` (nothing is simulated or scored)."""
        import sapien

        ego_cameras(env)
        joints = env.robot.left_entity.get_active_joints()
        if [j.name for j in joints] != joint_names or list(env.parts) != part_ids:
            raise ValueError("render scene differs from the physics scene (joint/part order)")
        for i, s in enumerate(self.states):
            env.robot.left_entity.set_root_pose(sapien.Pose(s["root_pose"]))
            env.robot.left_entity.set_qpos(s["qpos"])
            env.robot.left_entity.set_qvel(s["qvel"])
            for part, matrix in zip(env.parts.values(), s["parts"], strict=True):
                part.actor.set_pose(sapien.Pose(matrix))
            for joint, target in zip(joints, s["drive_targets"], strict=True):
                joint.set_drive_target(float(target))
            env.robot.left_gripper_val, env.robot.right_gripper_val = s["gripper_values"]
            obs = env.get_obs()
            obs.update(timestamp=np.array(self.ticks[i] / HZ, np.float64), observed_proprio14=np.asarray(self.proprio[i], np.float64),
                       observed_qpos16=self.qpos[i].copy())
            self.frames.append(obs)

    def leaves(self):
        """{'observation/head_camera/rgb': [N,...], 'joint_action/vector': [N,14], ...} as stored in the Epishelf episode."""
        return epishelf.flatten(self.frames)
