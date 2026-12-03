"""Additional W2 perturbations and labels; the official P1 data contract stays unchanged."""
import numpy as np
PROTOCOL = 'dependency-range-v2'

def dependency_intervals(task, record):
    """Source-clock sampling intervals end at an actually witnessed clean dependency event."""
    from .ego_expert import dependency_gates
    ticks = np.asarray(record['ref_row_phys'], dtype=np.int64)
    contact = record['ref_object_record']
    primary = contact.get('primary_idx', 0)
    right = record['drive_tape']['right']
    (arm, grip) = (np.asarray(right['arm_target']), np.asarray(right['grip_val']))
    moving = np.flatnonzero(np.any(np.abs(np.diff(arm, axis=0)) > 1e-07, axis=1) | (np.abs(np.diff(grip)) > 1e-07)) + 1
    if not len(moving):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): dependency_data.py:95')
    if task in ('lift_pot', 'grab_roller'):
        ready = [i for (i, touched) in enumerate(contact['touch_r']) if touched and primary in touched]
        if not len(ready):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): dependency_data.py:102')
        events = [(int(ticks[ready[0]]), 'coupled_partner_contact')]
    else:
        (gates, audit) = dependency_gates(np.asarray(record['ref_left_action']), ticks, [s['r'] for s in record['gripper_samples']], rec=contact, primary=primary)
        if audit['errors']:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): dependency_data.py:110')
        events = [(int(ticks[g.clean_ready_row]), g.kind) for g in gates if g.clean_ready_row is not None]
        if not events:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): dependency_data.py:113')
    (intervals, previous) = ([], 0)
    for (ready, kind) in sorted(events):
        active = moving[(moving > previous) & (moving <= ready)]
        if len(active):
            intervals.append({'start': int(active[0]), 'end': ready, 'kind': kind})
        previous = ready
    if not intervals:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): dependency_data.py:121')
    return intervals

def current_semantic_intervals(task, record):
    """Map the current evaluation's gripper skill to this source scene, never its seed/time."""
    grip = np.asarray(record['drive_tape']['right']['grip_val']).reshape(-1)

    def spans(sign):
        changes = np.flatnonzero(sign * np.diff(grip) > 1e-08)
        groups = np.split(changes, np.flatnonzero(np.diff(changes) > 1) + 1)
        return [(int(g[0]), int(g[-1] + 1)) for g in groups if len(g)]
    if task in ('handover_mic', 'handover_block'):
        choices = [(a, b) for (a, b) in spans(-1) if grip[a] > 0.4 and grip[b] < 0.1]
        if len(choices) != 1:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): dependency_data.py:139')
        (a, b) = choices[0]
        kind = 'current_right_acquisition_ramp'
    elif task in ('place_object_basket', 'stack_blocks_three'):
        after = 0
        if task == 'stack_blocks_three':
            from .pause_anchors import pause_anchor
            after = int(pause_anchor(task, record)['anchor_tick'])
        choices = [(a, b) for (a, b) in spans(1) if a > after and grip[a] < 0.1 and (grip[b] > 0.9)]
        if not choices:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): dependency_data.py:149')
        (a, b) = choices[0]
        kind = 'current_right_placement_release_ramp'
    else:
        return []
    return [{'start': a, 'end': b, 'kind': kind, 'wait_target_implied': False}]

def gate_labels(trace, physics_steps):
    """Actual W2 holds only."""
    ends = np.cumsum(trace['tick_phys'])
    indices = np.searchsorted(ends, np.asarray(physics_steps), side='right')
    result = []
    for index in indices:
        if index >= len(ends):
            result.append({'wait_label': False, 'gate_label_valid': True, 'gate_label_source': 'teacher_finished'})
            continue
        segment = trace['segment'][index]
        hold = trace['stream_kind'][index] == 'hold'
        opened = trace['gate_open'][index]
        wait = segment in ('gate', 'contact_wait') and hold and (not bool(opened))
        target = {'wait_label': wait, 'gate_label_valid': True, 'gate_label_source': 'executed_W2_dependency_hold', 'teacher_segment': segment, 'teacher_stream_kind': trace['stream_kind'][index], 'teacher_gate_open': bool(opened)}
        for key in ('tape_span', 'dense_span', 'left_row_from', 'left_row_cmd', 'tick_phys', 'ego_exec'):
            if key in trace:
                target['teacher_' + key] = trace[key][index]
        result.append(target)
    return result
