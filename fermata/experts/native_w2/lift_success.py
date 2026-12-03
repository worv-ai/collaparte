"""Sustained bilateral finger grasp for lift_pot, evaluated on every physics tick."""
from collections import deque
import numpy as np
PROTOCOL = 'bilateral-grasp-stable-v1'
HOLD_SECONDS = 0.5
MIN_FINGER_FORCE_N = 0.1
MAX_TRANSLATION_M = 0.01
MAX_ROTATION_RAD = np.deg2rad(5.0)

class StableBilateralGrasp:

    def __init__(self, env, ctx, native_check, dt=1 / 250, not_before_tick=0):
        (self.env, self.ctx, self.native_check) = (env, ctx, native_check)
        self.fingers = {arm: len(ctx[f'{arm}_finger_links']) for arm in ('left', 'right')}
        if any((n != 2 for n in self.fingers.values())) or ctx.get('primary_idx') is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_success.py:18')
        self.dt = dt
        self.not_before_tick = int(not_before_tick)
        if self.not_before_tick < 0:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_success.py:22')
        self.window = deque(maxlen=int(np.ceil(HOLD_SECONDS / dt)) + 1)
        self.ticks = self.max_grasp_ticks = self.grasp_ticks = 0
        self.legacy_first_tick = self.strict_first_tick = None
        self.last = {}

    def update(self, native, contacts, position, quaternion):
        self.ticks += 1
        legacy = native and all((contacts[f'{arm}_touch_obj'] for arm in self.fingers))
        if legacy and self.legacy_first_tick is None:
            self.legacy_first_tick = self.ticks
        forces = {arm: float(contacts[f'{arm}_pinch_force'] or 0) / n for (arm, n) in self.fingers.items()}
        grasp = native and all((contacts[f'{arm}_pinch_obj'] is True and forces[arm] >= MIN_FINGER_FORCE_N for arm in self.fingers)) and (self.ctx['primary_idx'] not in contacts['supported_objs'])
        (p, q) = (np.asarray(position, float), np.asarray(quaternion, float))
        if not np.isfinite(p).all() or not np.isfinite(q).all() or np.linalg.norm(q) == 0:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_success.py:41')
        q = q / np.linalg.norm(q)
        self.grasp_ticks = self.grasp_ticks + 1 if grasp else 0
        self.max_grasp_ticks = max(self.max_grasp_ticks, self.grasp_ticks)
        if not grasp:
            self.window.clear()
        else:
            self.window.append((p.copy(), q.copy()))
        translation = rotation = None
        success = False
        if len(self.window) == self.window.maxlen:
            (positions, quaternions) = map(np.asarray, zip(*self.window))
            translation = float(np.linalg.norm(positions - positions[0], axis=1).max())
            rotation = float((2 * np.arccos(np.clip(np.abs(quaternions @ quaternions[0]), 0, 1))).max())
            success = translation <= MAX_TRANSLATION_M and rotation <= MAX_ROTATION_RAD
        self.last = {'native': bool(native), 'bilateral_grasp': bool(grasp), 'min_finger_force_N': forces, 'window_samples': len(self.window), 'translation_m': translation, 'rotation_rad': rotation}
        success = success and self.ticks >= self.not_before_tick
        if success and self.strict_first_tick is None:
            self.strict_first_tick = self.ticks
        return bool(success)

    def __call__(self):
        from .runner import scan_contacts
        pose = self.ctx['obj'].get_pose()
        return self.update(self.native_check(), scan_contacts(self.env, self.ctx), pose.p, pose.q)

    def summary(self):
        return {'protocol': PROTOCOL, 'not_before_tick': self.not_before_tick, 'hold_seconds': HOLD_SECONDS, 'min_finger_force_N': MIN_FINGER_FORCE_N, 'max_translation_m': MAX_TRANSLATION_M, 'max_rotation_deg': 5.0, 'legacy_first_tick': self.legacy_first_tick, 'strict_first_tick': self.strict_first_tick, 'max_grasp_seconds': max(0, self.max_grasp_ticks - 1) * self.dt, 'last': self.last}
