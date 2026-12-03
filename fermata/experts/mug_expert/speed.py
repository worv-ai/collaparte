





from contextlib import contextmanager


import numpy as np

_MISSING = object()

def _times(n, speed):
    t = np.arange(0.0, n - 1, speed)
    return np.r_[t, n - 1] if n > 1 else np.zeros(1)

def _resample(values, t):
    old = np.arange(len(values))
    if values.ndim == 1:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): partner_expert.py:809')
    return np.column_stack([np.interp(t, old, values[:, j]) for j in range(values.shape[1])])

@contextmanager
def collection_trajectory_speed(env, speed, report, profile='native-plans-speed-feedback-physical-v1', *, clock=None, enabled=None):
    """Resample native bimanual plans only; scene stepping and feedback waits remain physical time.

    This is not uniform source-tape acceleration. Reuse the online expert's
    interpolation, including exact final targets and velocity scaling.
    """
    if speed not in (1.0, 1.5):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): partner_expert.py:822')
    if speed == 1.0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): partner_expert.py:824')
    if profile not in ('native-plans-speed-feedback-physical-v1', 'arm-plans1.5-native-grip-settle-v2'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): partner_expert.py:827')
    settle_enabled = profile == 'arm-plans1.5-native-grip-settle-v2'
    previous = env.__dict__.get('take_dense_action', _MISSING)
    native = env.take_dense_action
    now = clock if clock is not None else lambda: env.completion.tick
    start = now()
    evidence = {'protocol': profile, 'requested_speed': speed, 'planned_ticks': 0, 'resampled_ticks': 0, 'executed_ticks': 0, 'feedback_waits_scaled': False, 'calls': []}
    if settle_enabled:
        evidence.update(gripper_speed=1.0, settling={'position_tolerance_rad': 0.01, 'velocity_tolerance_rad_s': 0.02, 'consecutive_samples': 10, 'maximum_ticks': 250, 'physics_hz': 250, 'source': 'entity.get_qpos/get_qvel'})
    report['expert_trajectory_speed'] = evidence

    def settle_arms(arms):
        measured = []
        for side in arms:
            entity = getattr(env.robot, side + '_entity')
            joints = getattr(env.robot, side + '_arm_joints')
            names = [j.name for j in entity.get_active_joints()]
            indices = [names.index(j.name) for j in joints]
            target = np.array([float(j.get_drive_target()[0]) for j in joints])
            for joint in joints:
                joint.set_drive_velocity_target(0.0)
            measured.append((entity, indices, target))
        quiet, elapsed, maximum_error, maximum_velocity = (0, 0, None, None)
        while True:
            maximum_error = max((float(np.max(np.abs(np.asarray(e.get_qpos())[i] - q))) for e, i, q in measured))
            maximum_velocity = max((float(np.max(np.abs(np.asarray(e.get_qvel())[i]))) for e, i, _ in measured))
            quiet = quiet + 1 if maximum_error <= 0.01 and maximum_velocity <= 0.02 else 0
            if quiet >= 10 or elapsed >= 250:
                return {'ticks': elapsed, 'converged': quiet >= 10, 'maximum_error_rad': maximum_error, 'maximum_velocity_rad_s': maximum_velocity, 'quiet_samples': quiet}
            env.scene.step()
            elapsed += 1

    def dense(control_seq, save_freq=-1):
        scaled = dict(control_seq)
        applied_speed = speed if enabled is None or enabled() else 1.0
        before, after = ([], [])
        components = []
        for side in ('left', 'right'):
            arm, grip = (control_seq.get(side + '_arm'), control_seq.get(side + '_gripper'))
            if arm is not None:
                q, v = (np.asarray(arm['position'], float), np.asarray(arm['velocity'], float))
                t = _times(len(q), applied_speed)
                scaled[side + '_arm'] = {**arm, 'position': _resample(q, t), 'velocity': _resample(v, t) * applied_speed}
                before.append(len(q))
                after.append(len(t))
                components.append({'component': side + '_arm', 'planned_ticks': len(q), 'resampled_ticks': len(t)})
            if grip is not None:
                if settle_enabled:
                    count = grip['num_step']
                    before.append(count)
                    after.append(count)
                    components.append({'component': side + '_gripper', 'planned_ticks': count, 'resampled_ticks': count})
                else:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): partner_expert.py:880')
        begin = now()
        motion_end, settling = (None, None)
        try:
            result = native(scaled, save_freq)
            motion_end = now()
            arms = [side for side in ('left', 'right') if control_seq.get(side + '_arm') is not None]
            if settle_enabled and arms and (applied_speed != 1.0):
                settling = settle_arms(arms)
                if not settling['converged']:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): partner_expert.py:900')
            return result
        finally:
            actual = (motion_end if motion_end is not None else now()) - begin
            planned, resampled = (max(before, default=0), max(after, default=0))
            evidence['planned_ticks'] += planned
            evidence['resampled_ticks'] += resampled
            evidence['executed_ticks'] += actual
            evidence['calls'].append({'start_tick': begin, 'applied_arm_speed': applied_speed, 'planned_ticks': planned, 'resampled_ticks': resampled, 'executed_ticks': actual, 'components': components, 'target_settle': settling})
    env.take_dense_action = dense
    try:
        yield
    finally:
        if previous is _MISSING:
            env.__dict__.pop('take_dense_action', None)
        else:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): partner_expert.py:916')
        evidence['total_physics_ticks'] = now() - start
        evidence['nontrajectory_physics_ticks'] = evidence['total_physics_ticks'] - evidence['executed_ticks']
        evidence['planned_over_executed_ratio'] = evidence['planned_ticks'] / evidence['executed_ticks'] if evidence['executed_ticks'] else None
