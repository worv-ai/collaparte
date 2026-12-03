"""The "robotwin-source-clock-v1" control clock: one LEFT action = 15 physics ticks of 4 ms (60 ms, 16.7 Hz).

The policy's absolute joint target is linearly interpolated over the 15 ticks and written to the robot's drive API; the
physics scene advances through ``Partner.step`` (which also advances the RIGHT tape on the same tick) and success is
checked after every tick, so an episode can end in the middle of an action.
"""
from __future__ import annotations

import math

import numpy as np

PHYSICS_HZ = 250
ACTION_TICKS = 15
ACTION_SECONDS = ACTION_TICKS / PHYSICS_HZ


def deadline(seconds: float) -> dict:
    """Quantize a total task deadline upward to the 60 ms control grid (the tolerance keeps exact multiples exact)."""
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("deadline_seconds must be a positive finite number")
    actions = max(1, math.ceil(seconds * PHYSICS_HZ / ACTION_TICKS - 1e-10))
    return {"requested_seconds": seconds, "actions": actions, "physics_ticks": actions * ACTION_TICKS,
            "granted_seconds": actions * ACTION_TICKS / PHYSICS_HZ}


def source_action(env, target):
    """Execute a next-observation LEFT7 target in its trained 15-tick interval (no TOPP retiming).

    ``env.scene`` is the partner clock here, so each ``step`` advances both arms; ``env.check_success`` is the Scorer.
    """
    start = np.asarray(env.robot.get_left_arm_jointState(), dtype=float)
    velocity = (target[:6] - start[:6]) / ACTION_SECONDS
    env.take_action_cnt += 1
    for row in np.linspace(start, target, ACTION_TICKS + 1)[1:]:
        env.robot.set_arm_joints(row[:6], velocity, "left")
        env.robot.set_gripper(float(row[6]), "left")
        env.scene.step()
        if env.check_success():
            env.eval_success = True
            break
