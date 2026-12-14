"""Fixed evaluation anchors and randomized collection pauses, read from a clean W2 record."""
import hashlib
import numpy as np
RULES_VERSION = 'pause-anchor-v1.1'
TASKS = ('lift_pot', 'grab_roller', 'handover_block', 'handover_mic', 'put_bottles_dustbin', 'stack_blocks_three', 'scan_object', 'place_object_basket')
GRIP_CLOSED = 0.5
GRIP_OPEN_MIN = 0.4
WAYPOINT_TOL = 1e-05
PRESENT_BEFORE_M = 0.08
PRESENT_CENTER_X_TOL_M = 0.05
STACK_TARGET_XY = (0.0, -0.13)
STACK_XY_TOL_M = 0.04
BASKET_XY_TOL_M = 0.12
LIFT_SUCCESS = 'bilateral-grasp-stable-v1'
NATIVE_SUCCESS = 'native-success-after-pause-v1'
ROLLER_CLOSING_MODE = 'right_acquisition_closing_start'
ROLLER_CLOSING_PROTOCOL = 'roller-right-closing-pause-v2'
ROLLER_APPROACH_MODE = 'right_final_contact_approach_start'
ROLLER_APPROACH_PROTOCOL = 'roller-right-contact-approach-pause-v3'

class IneligibleScene(ValueError):
    """The left arm does not wait for the right in this scene, or the rule cannot be placed."""

def sample_index(row_phys, row):
    """The last 25-step sample taken at or before tape row ``row``."""
    return max(int(np.searchsorted(np.asarray(row_phys, dtype=float), row, side='right')) - 1, 0)

def segment_ends(record):
    """Tape row at which the right arm's target reaches the end of each planned path (None if not executed)."""
    arm = np.asarray(record['drive_tape']['right']['arm_target'], dtype=float)
    (ends, start) = ([], 0)
    for segment in record['right_joint_path']:
        waypoints = np.asarray(segment.get('position', []), dtype=float)
        if segment.get('status', 'Success') != 'Success' or waypoints.ndim != 2 or (not len(waypoints)):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:99')
        hit = np.flatnonzero(np.max(np.abs(arm[start:] - waypoints[-1]), axis=1) < WAYPOINT_TOL)
        if not len(hit):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:103')
        start += int(hit[0])
        ends.append(start)
    return ends

def _objects(record):
    record_objects = record.get('ref_object_record') or {}
    (labels, poses) = (record_objects.get('labels') or [], record_objects.get('object_poses') or [])
    if not labels or not poses:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:114')
    return (labels, poses)

def objects_at_start(record):
    (labels, poses) = _objects(record)
    return {label: np.asarray(poses[0][j][:3], dtype=float) for (j, label) in enumerate(labels)}

def object_track(record, label):
    (labels, poses) = _objects(record)
    if label not in labels:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:126')
    j = labels.index(label)
    return np.asarray([pose[j][:3] for pose in poses], dtype=float)

def held_object(record, sample):
    """(label, position) of the object nearest the right TCP at a 25-step sample."""
    (labels, poses) = _objects(record)
    tcp = np.asarray(record['ref_right_tcp'], dtype=float)[sample]
    best = None
    for (j, label) in enumerate(labels):
        position = np.asarray(poses[sample][j][:3], dtype=float)
        if np.all(np.isfinite(position)):
            distance = float(np.linalg.norm(position - tcp))
            if best is None or distance < best[0]:
                best = (distance, label, position)
    if best is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:143')
    return (best[1], best[2])

def scene_role(task, record):
    """The left arm's role in a scene where it waits for the right; IneligibleScene otherwise."""
    if task in ('lift_pot', 'grab_roller'):
        return ('co-lift', {})
    if task == 'handover_block':
        x = float(objects_at_start(record)['box'][0])
        return ('giver' if x < 0 else 'receiver', {'box_start_x': round(x, 4)})
    if task not in TASKS:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:155')
    start = objects_at_start(record)
    if task == 'handover_mic':
        x = float(start['microphone'][0])
        return ('giver' if x < 0 else 'receiver', {'microphone_start_x': round(x, 4)})
    if task == 'put_bottles_dustbin':
        right = sorted((label for (label, position) in start.items() if position[0] > 0))
        if not right:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:163')
        return ('receiver', {'right_bottles': right})
    if task == 'scan_object':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:166')
    if task == 'place_object_basket':
        if start['object'][0] <= 0:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:171')
        return ('basket', {})
    sides = ''.join(('R' if start[f'block{k}'][0] > 0 else 'L' for k in (1, 2, 3)))
    for i in range(2):
        if sides[i] == 'R' and sides[i + 1] == 'L':
            return ('stacker', {'block_sides': sides, 'base_block': f'block{i + 1}'})

def pause_anchor(task, record):
    """The anchor row and how it was placed; IneligibleScene if the left arm never waits here."""
    (role, details) = scene_role(task, record)
    tape = record['drive_tape']['right']
    arm = np.asarray(tape['arm_target'], dtype=float)
    grip = np.asarray(tape['grip_val'], dtype=float)
    row_phys = np.asarray(record['ref_row_phys'], dtype=float)
    tcp = np.asarray(record['ref_right_tcp'], dtype=float)
    ends = segment_ends(record)
    extra = {}
    if task in ('lift_pot', 'grab_roller') or role == 'giver':
        (rule, holding) = ('segment_end', False)
        row = ends[0] if ends else None
        if row is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:195')
        how = "end of the right arm's first path (pre-grasp waypoint)"
    elif task in ('handover_block', 'handover_mic', 'put_bottles_dustbin', 'scan_object'):
        (rule, holding) = ('present_before', True)
        for (k, end) in enumerate(ends):
            if end is None or grip[end] >= GRIP_CLOSED:
                continue
            (label, presentation) = held_object(record, sample_index(row_phys, end))
            if abs(presentation[0] - 0.0) <= PRESENT_CENTER_X_TOL_M:
                break
        closed = np.flatnonzero(grip[:end + 1] < GRIP_CLOSED)
        (first, last) = (sample_index(row_phys, int(closed[0])), sample_index(row_phys, end))
        distance = np.linalg.norm(object_track(record, label)[first:last + 1] - presentation, axis=1)
        near = np.flatnonzero(distance <= PRESENT_BEFORE_M)
        row = int(row_phys[first + int(near[0])])
        how = f'{label} held by the right arm, first sample within {PRESENT_BEFORE_M * 100:.0f} cm of its presentation pose (end of right path {k})'
        extra = {'held_object': label, 'presentation': presentation.round(4).tolist(), 'held_distance_m': round(float(distance[near[0]]), 4)}
    else:
        (rule, holding) = ('carry_end', True)
        if task == 'stack_blocks_three':
            (label, target, tolerance) = (details['base_block'], np.asarray(STACK_TARGET_XY), STACK_XY_TOL_M)
        else:
            (label, target, tolerance) = ('object', objects_at_start(record)['basket'][:2], BASKET_XY_TOL_M)
        positions = object_track(record, label)
        for (k, end) in enumerate(ends):
            if end is None or grip[end] >= GRIP_CLOSED:
                continue
            sample = sample_index(row_phys, end)
            if held_object(record, sample)[0] == label and np.hypot(*positions[sample][:2] - target) <= tolerance:
                break
        row = end
        how = f'end of right path {k}, which brings {label} above its target before release'
        extra = {'held_object': label, 'target_xy': np.asarray(target, dtype=float).round(4).tolist()}
    hand = float(grip[row])
    if holding and hand >= GRIP_CLOSED:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:241')
    if not holding and hand <= GRIP_OPEN_MIN:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:243')
    return {'rules_version': RULES_VERSION, 'task': task, 'role': role, 'rule': rule, 'how': how, 'anchor_tick': int(row), 'tape_rows': len(arm), 'right_grip': round(hand, 3), 'right_holding': holding, 'right_tcp': tcp[sample_index(row_phys, row)].round(4).tolist(), **details, **extra}

def roller_contact_approach_anchor(record):
    """Locate native grasp_actor's final pregrasp-to-contact descent exactly."""
    left_paths = record.get('left_joint_path', record.get('left_path'))
    right_paths = record.get('right_joint_path', record.get('right_path'))
    (left, right) = (left_paths[1], right_paths[1])
    (nl, nr) = (len(left['position']), len(right['position']))
    if not nl or not nr or any((p.get('status', 'Success') != 'Success' for p in (left, right))):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:309')
    li = ri = 0
    (positions, velocities) = ([], [])
    while li < nl or ri < nr:
        if li < nl and li / nl <= ri / nr:
            li += 1
        if ri < nr and ri / nr <= li / nl:
            (position, velocity) = (right['position'][ri], right['velocity'][ri])
            ri += 1
        positions.append(position)
        velocities.append(velocity)
    (positions, velocities) = (np.asarray(positions, np.float32), np.asarray(velocities, np.float32))
    tape = record['drive_tape']['right']
    (targets, speed) = (np.asarray(tape['arm_target'], np.float32), np.asarray(tape['arm_vel'], np.float32))
    candidates = np.flatnonzero(np.all(targets == positions[0], axis=1))
    starts = [int(s) for s in candidates if s > 0 and s + len(positions) <= len(targets) and np.array_equal(targets[s:s + len(positions)], positions) and np.array_equal(speed[s:s + len(positions)], velocities)]
    if len(starts) != 1:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:333')
    start = starts[0]
    grip = float(tape['grip_val'][start - 1])
    if grip <= GRIP_OPEN_MIN:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:339')
    return {'rules_version': ROLLER_APPROACH_PROTOCOL, 'task': 'grab_roller', 'role': 'co-lift', 'rule': ROLLER_APPROACH_MODE, 'anchor_tick': start - 1, 'path_start_tick': start, 'path_end_tick': start + len(positions) - 1, 'right_grip': grip, 'right_holding': False, 'native_right_waypoints': nr, 'native_left_waypoints': nl, 'bitwise_float32_position_and_velocity_tape_match': True, 'how': 'last source row before native RIGHT path1 final pregrasp-to-contact descent'}

def sample_collection_pause(task, record, scene_seed, split, salt=20261022, *, allow_nondependency=False, pause_seconds=None, role_variant='main', anchor_mode=None):
    """Sample a short hold inside a native collaboration phase, separately from fixed evaluation."""
    if pause_seconds is not None and pause_seconds not in (1, 2):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:378')
    if anchor_mode not in (None, ROLLER_CLOSING_MODE, ROLLER_APPROACH_MODE) or (anchor_mode is not None and task != 'grab_roller'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:380')
    from .subtask_contract import normalize_role_variant
    role_variant = normalize_role_variant(role_variant)
    tape = record['drive_tape']['right']
    (arm, grip) = (np.asarray(tape['arm_target']), np.asarray(tape['grip_val']))
    n_steps = len(arm) - 1
    ends = segment_ends(record)
    left_dependency = task != 'hanging_mug'
    if role_variant == 'mirrored' and task == 'put_bottles_dustbin':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:392')
    if allow_nondependency and left_dependency:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:399')
    if anchor_mode == ROLLER_APPROACH_MODE:
        anchor = roller_contact_approach_anchor(record)
    else:
        anchor = pause_anchor(task, record)
    end = anchor['anchor_tick']
    if anchor['rule'] in (ROLLER_CLOSING_MODE, ROLLER_APPROACH_MODE):
        ticks = np.asarray([end], dtype=np.int64)
        phase = 'right_final_contact_approach_start' if anchor['rule'] == ROLLER_APPROACH_MODE else 'right_grasp_closing_start'
    elif anchor['rule'] == 'segment_end':
        moving = np.any(np.abs(np.diff(arm, axis=0)) > 1e-07, axis=1)
        ticks = np.flatnonzero(moving[:end]) + 1
        open_hand = grip[ticks] > GRIP_OPEN_MIN
        if 'pregrasp_preshape_grip' in anchor:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:439')
        ticks = ticks[open_hand]
        phase = 'right_pregrasp_approach'
    else:
        row_phys = np.asarray(record['ref_row_phys'], dtype=np.int64)
        label = anchor['held_object']
        positions = object_track(record, label)
        raised = positions[:, 2] > objects_at_start(record)[label][2] + 0.03
        closed = grip[np.clip(row_phys, 0, n_steps)] < GRIP_CLOSED
        if anchor['rule'] == 'present_before':
            distance = np.linalg.norm(positions - np.asarray(anchor['presentation']), axis=1)
            valid = (distance >= 0.04) & (distance <= 0.12)
            phase = 'right_presentation_approach'
        else:
            previous = max((x for x in ends if x is not None and x < end), default=0)
            distance = np.linalg.norm(positions[:, :2] - np.asarray(anchor['target_xy']), axis=1)
            tolerance = STACK_XY_TOL_M if task == 'stack_blocks_three' else BASKET_XY_TOL_M
            valid = (row_phys > previous) & (distance <= tolerance)
            phase = 'right_carry_before_placement'
        ticks = row_phys[valid & raised & closed & (row_phys <= end)]
    ticks = np.unique(ticks[(ticks > 0) & (ticks <= n_steps - 500)])
    if not len(ticks):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): pause_anchors.py:464')
    key = f'{salt}:{task}:{scene_seed}:{split}'.encode()
    random_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')
    rng = np.random.default_rng(random_seed)
    tick = int(rng.choice(ticks))
    seconds = int(rng.integers(1, 3))
    if pause_seconds is not None:
        seconds = int(pause_seconds)
    step = 1 if anchor['rule'] in ('segment_end', ROLLER_CLOSING_MODE, ROLLER_APPROACH_MODE) else 25
    groups = np.split(ticks, np.flatnonzero(np.diff(ticks) != step) + 1)
    return {'protocol': {ROLLER_CLOSING_MODE: ROLLER_CLOSING_PROTOCOL, ROLLER_APPROACH_MODE: ROLLER_APPROACH_PROTOCOL}.get(anchor_mode, 'collaboration-random-pause-v1'), 'random_seed': random_seed, 'sampling_salt': salt, 'sampled_phase': phase, 'scene_role': anchor['role'], 'left_dependency': left_dependency, 'anchor_tick': tick, 'pause_seconds': seconds, 'pause_steps': seconds * 250, 'tape_steps': n_steps, 'candidate_tick_count': len(ticks), 'eligible_tick_intervals': [[int(g[0]), int(g[-1]), step] for g in groups], 'fixed_evaluation_anchor': anchor, 'event_fraction': (tick + 0.5) / n_steps}
