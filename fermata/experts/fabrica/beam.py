"""Fabrica live both-arm planner (beam): coordinated pickup/insertion with contact feedback, mplib planning.

Restricted to the paths the released corpora exercise (a path outside them raises
``NotImplementedError('outside the released corpus seeds ...')``). Runs on the scene of ``fermata.sim.assembly`` (mate monitor, settings).
"""
from __future__ import annotations
import json
import math
import time
PARTS = ('0', '1', '2', '3', '6')
MATES = (('6', '2'), ('6', '3'), ('2', '0'), ('3', '1'))
ORDERS = {'left_first': ('6', '2', '0', '3', '1'), 'right_first': ('6', '3', '1', '2', '0')}
RETRACT_OPEN_RATIO = 0.1

def insertion_target(env, part):
    """Target in the mating frame, optionally fixed before cap manipulation."""
    import numpy as np
    parent = next((parent for (parent, child) in MATES if child == part))
    frozen = env.anchor_seated and parent != '6'
    anchor = parent if frozen else '6' if env.anchor_base else parent
    relative = np.eye(4)
    relative[:3, 3] = env.centers[part] - env.centers[anchor]
    target = env.parts[anchor].get_pose().to_transformation_matrix() @ relative
    if frozen:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:37')
    return target.copy()

def gripper_configuration(env, side, q, ratio):
    import numpy as np
    entity = getattr(env.robot, f'{side}_entity')
    indices = {j.get_name(): i for (i, j) in enumerate(entity.get_active_joints())}
    (low, high) = getattr(env.robot, f'{side}_gripper_scale')
    opened = np.asarray(q).copy()
    for (joint, multiplier, offset) in getattr(env.robot, f'{side}_gripper'):
        opened[indices[joint.get_name()]] = (low + ratio * (high - low)) * multiplier + offset
    return opened

def release_configuration(env, side, q, opening_increment=RETRACT_OPEN_RATIO):
    import numpy as np
    entity = getattr(env.robot, f'{side}_entity')
    indices = {j.get_name(): i for (i, j) in enumerate(entity.get_active_joints())}
    (low, high) = getattr(env.robot, f'{side}_gripper_scale')
    fingers = getattr(env.robot, f'{side}_gripper')
    actual = [(q[indices[j.get_name()]] - offset) / multiplier for (j, multiplier, offset) in fingers]
    ratio = float(np.clip((np.mean(actual) - low) / (high - low) + opening_increment, 0, 1))
    return (ratio, gripper_configuration(env, side, q, ratio))

def check_release_pair(env, planner, q, hands, opening_increment=RETRACT_OPEN_RATIO):
    """Fabrica's closed/open pair filter, plus intermediate opening states.

    Only the planning model is changed. Intended fingertip contacts must already
    be declared by the caller; no robot/robot contact is exempted.
    """
    from itertools import product
    import numpy as np
    from mplib.sapien_utils.conversion import convert_object_name
    hands = list(dict.fromkeys(hands))
    world = planner.planning_world
    entity = getattr(env.robot, f'{hands[0]}_entity')
    model = world.get_articulation(convert_object_name(entity))
    targets = [release_configuration(env, hand, q, opening_increment) for hand in hands]
    result = {'ratios': {hand: target[0] for (hand, target) in zip(hands, targets)}, 'success': True}
    try:
        for fractions in product((0, 0.25, 0.5, 0.75, 1), repeat=len(hands)):
            candidate = np.asarray(q).copy()
            for (fraction, (_, opened)) in zip(fractions, targets):
                candidate += fraction * (opened - q)
            model.set_qpos(candidate, full=True)
            collisions = world.check_collision()
            if collisions:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:90')
        return result
    finally:
        world.update_from_simulation(update_attached_object=False)

def search_insertion_grasp(env, part, side, transform, report, supports):
    """Filter pickup, insertion and release with the actual partner in place."""
    from itertools import product
    import numpy as np
    from mplib.sapien_utils.conversion import Pose, convert_object_name
    from scipy.spatial.transform import Rotation
    planner = getattr(env.robot, f'{side}_planner')._p.planner
    world = planner.planning_world
    entity = getattr(env.robot, f'{side}_entity')
    actor = env.parts[part]
    actual = actor.get_pose().to_transformation_matrix()
    q = entity.get_qpos()
    mask = [i not in planner.move_group_joint_indices for i in range(len(q))]
    name = convert_object_name(actor.actor)
    parent = next((parent for (parent, child) in MATES if child == part))
    parent_name = convert_object_name(env.parts[parent].actor)
    seated = insertion_target(env, part)
    variants = [transform.copy()]
    post = part in ('2', '3')
    if post:
        for (pitch, yaw, roll) in product((60, 75, 45, 30), (270, 90, 0, 180), (-1, 1)):
            grasp = transform.copy()
            grasp[:3, :3] = lateral_rotation(yaw, pitch, roll)
            variants.append(grasp)
    else:
        variants = []
        offsets = (0.0, -0.025, 0.025, -0.03, 0.03)
        angles = (0, 36, -36, 72, -72)
        if env.validate_both_grasps:
            offsets = (0.0, -0.015, 0.015, -0.02, 0.02, -0.025, 0.025, -0.03, 0.03)
            angles = (0, 15, -15, 36, -36, 72, -72)
        for (offset, angle, roll) in product(offsets, angles, (-1, 1)):
            grasp = top_grasp_transform(actual, part, roll, env.cap_pickup_height)
            grasp[:3, :3] = grasp[:3, :3] @ Rotation.from_euler('y', angle, degrees=True).as_matrix()
            grasp[:3, 3] += actual[:3, 1] * offset
            variants.append(grasp)
    family = 'post' if post else 'cap'
    default_width = getattr(env, 'assembly_grasp_ratios', {}).get(family, 0.114 if post else 0.128)
    widths = {}
    if not post:
        bounds = np.asarray(env.metadata['parts'][part]['bounds_source_units']) * 0.01
        (low, high) = getattr(env.robot, f'{side}_gripper_scale')
        long_width = float((bounds[1, 1] - bounds[0, 1]) / (2 * (high - low)))
        for (angle, sign) in product((0, 36, -36, 72, -72), (-1, 1)):
            grasp = top_grasp_transform(actual, part, 1, env.cap_pickup_height)
            (approach, closing) = (np.array([0, 0, -1]), np.array([0, sign, 0]))
            grasp[:3, :3] = np.column_stack([approach, closing, np.cross(approach, closing)])
            grasp[:3, :3] = grasp[:3, :3] @ Rotation.from_euler('y', angle, degrees=True).as_matrix()
            widths[len(variants)] = long_width
            variants.append(grasp)
    report['insertion_grasps'] = []
    feasible = []
    kinematics = entity.create_pinocchio_model() if not post else None
    tool_index = list(entity.get_links()).index(entity.find_link_by_name(f'{side}_tool'))
    for (index, grasp) in enumerate(variants):
        width = widths.get(index, default_width)
        world.update_from_simulation()
        for tip in (f'{side}_tip_left', f'{side}_tip_right'):
            world.get_allowed_collision_matrix().set_entry(name, tip, True)
        pre = grasp.copy()
        pre[:3, 3] -= 0.06 * grasp[:3, 0]
        row = {'candidate': index, 'tool': grasp.tolist(), 'estimated_grasp_ratio': width}
        if not post:
            row['min_scaled_jacobian_singular_value'] = None
            row['offset_y_m'] = float((np.linalg.inv(actual) @ grasp)[1, 3])
            row['requested_offset_y_m'] = env.cap_offset_y
        report['insertion_grasps'].append(row)
        seed = q.copy() if post else gripper_configuration(env, side, q, min(width + RETRACT_OPEN_RATIO, 1))
        if not post:
            world.get_articulation(convert_object_name(entity)).set_qpos(seed, full=True)
            row['pickup_open_collisions'] = [{'first': c.link_name1, 'second': c.link_name2} for c in world.check_collision()]
            world.update_from_simulation()
            if row['pickup_open_collisions']:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:288')
        for (label, target) in (('pregrasp', pre), ('grasp', grasp)):
            (status, solution) = planner.IK(world.world_to_base * Pose(target), seed, mask=mask, n_init_qpos=10, return_closest=True)
            row[label] = str(status)
            if status != 'Success':
                break
            seed = solution
        if row.get('grasp') != 'Success':
            continue
        seed = gripper_configuration(env, side, seed, width)
        world.attach_object(name, convert_object_name(entity), planner.link_name_2_idx[f'{side}_tool'], Pose(np.linalg.inv(grasp) @ actual), [f'{side}_tip_left', f'{side}_tip_right'])
        passed = True
        try:
            for clearance in (0, 0.002, 0.004, 0.008, 0.012, 0.02, 0.04, 0.06):
                world.get_allowed_collision_matrix().set_entry(name, parent_name, clearance <= 0.013)
                target = seated.copy()
                target[:3, 3] += target[:3, 2] * clearance
                target = target @ np.linalg.inv(actual) @ grasp
                (status, solution) = planner.IK(world.world_to_base * Pose(target), seed, mask=mask, n_init_qpos=10 if clearance == 0 else 1, threshold=2e-05, return_closest=True)
                if status != 'Success':
                    row.update(failed_clearance=clearance, status=str(status), collisions=[{'first': c.link_name1, 'second': c.link_name2} for c in world.check_collision()])
                    passed = False
                    break
                seed = solution
                if not post:
                    jacobian = kinematics.compute_single_link_local_jacobian(seed, tool_index)
                    jacobian = jacobian[:, planner.move_group_joint_indices].copy()
                    jacobian[:3] /= 0.1
                    sigma = float(np.linalg.svd(jacobian, compute_uv=False)[-1])
                    previous_sigma = row['min_scaled_jacobian_singular_value']
                    row['min_scaled_jacobian_singular_value'] = sigma if previous_sigma is None else min(previous_sigma, sigma)
                if clearance == 0:
                    row['release_pair'] = check_release_pair(env, planner, seed, [side, *(h for (_, h) in supports)])
                    if not row['release_pair']['success']:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:343')
        finally:
            world.detach_object(name)
            world.get_allowed_collision_matrix().set_entry(name, parent_name, False)
            world.update_from_simulation()
        if passed:
            if not post:
                feasible.append((row, grasp.copy()))
                continue
            for tip in (f'{side}_tip_left', f'{side}_tip_right'):
                world.get_allowed_collision_matrix().set_entry(name, tip, True)
            report['selected_insertion_grasp'] = row
            return grasp
    if feasible:
        (row, grasp) = max(feasible, key=lambda item: (-round(abs(item[0]['offset_y_m'] - env.cap_offset_y), 5), -round(float(np.linalg.norm(item[1][:2, 3] - actual[:2, 3])), 5), item[0]['min_scaled_jacobian_singular_value']))
        for tip in (f'{side}_tip_left', f'{side}_tip_right'):
            world.get_allowed_collision_matrix().set_entry(name, tip, True)
        report['selected_insertion_grasp'] = row
        print('ASSEMBLY_GRASP ' + json.dumps(row), flush=True)
        return grasp

def top_grasp_transform(object_transform, part, closing_sign=1, height=0.004):
    """Physical tool frame; native actions offset this by 12 cm along tool X."""
    import numpy as np
    long_axis_x = part in ('2', '3') and abs(object_transform[0, 2]) > abs(object_transform[1, 2])
    closing = np.array([0, 1, 0]) if part == '6' or long_axis_x else np.array([1, 0, 0])
    closing = closing_sign * closing
    approach = np.array([0, 0, -1])
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack([approach, closing, np.cross(approach, closing)])
    transform[:3, 3] = object_transform[:3, 3] + [0, 0, height]
    return transform

def lateral_rotation(yaw, pitch=0, roll=1, twist=0):
    import numpy as np
    (a, b) = np.deg2rad([yaw, pitch])
    approach = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), -np.sin(b)])
    closing = roll * np.array([-np.sin(a), np.cos(a), 0])
    angle = np.deg2rad(twist)
    closing = np.cos(angle) * closing + np.sin(angle) * np.cross(approach, closing)
    return np.column_stack([approach, closing, np.cross(approach, closing)])

def snapshot(env, path):
    if env.physics_only:
        return

def cartesian_path(planner, current_qpos, target, slow=False, linear_speed=0.005, angular_speed=0.02):
    """Seeded Cartesian IK in the planner base frame, with native collision checks."""
    import numpy as np
    from mplib import Pose
    from scipy.spatial.transform import Rotation, Slerp
    world = planner.planning_world
    q = np.asarray(current_qpos).copy()
    indices = planner.move_group_joint_indices
    mask = np.ones(len(q), dtype=bool)
    mask[indices] = False
    planner.pinocchio_model.compute_forward_kinematics(q)
    link = planner.link_name_2_idx[planner.move_group]
    start_pose = planner.pinocchio_model.get_link_pose(link).to_transformation_matrix()
    goal_pose = target.to_transformation_matrix()
    rotations = Rotation.from_matrix(np.stack([start_pose[:3, :3], goal_pose[:3, :3]]))
    distance = np.linalg.norm(goal_pose[:3, 3] - start_pose[:3, 3])
    angle = (rotations[1] * rotations[0].inv()).magnitude()
    count = max(2, int(np.ceil(max(distance / 0.001, angle / np.deg2rad(1)))))
    interpolation = Slerp([0, 1], rotations)
    path = [q[indices].copy()]
    for (waypoint, fraction) in enumerate(np.linspace(0, 1, count + 1)[1:]):
        pose = Pose((1 - fraction) * start_pose[:3, 3] + fraction * goal_pose[:3, 3], interpolation(fraction).as_quat()[[3, 0, 1, 2]])
        (status, candidate) = planner.IK(pose, q, mask, n_init_qpos=1, threshold=2e-05, return_closest=True)
        if status != 'Success':
            return {'status': status, 'waypoint': waypoint, 'collisions': [{'first': c.link_name1, 'second': c.link_name2} for c in world.check_collision()]}
        if np.max(np.abs(candidate[indices] - q[indices])) > 0.1:
            return {'status': 'Cartesian IK branch discontinuity', 'waypoint': waypoint}
        q = candidate
        path.append(q[indices].copy())
    parameterization = 'toppra'
    (times, positions, velocities, accelerations, duration) = planner.TOPP(np.asarray(path), 1 / 250)
    if slow and len(positions) > 1:
        poses = []
        full = np.asarray(current_qpos).copy()
        for row in positions:
            full[indices] = row
            planner.pinocchio_model.compute_forward_kinematics(full)
            poses.append(planner.pinocchio_model.get_link_pose(link).to_transformation_matrix())
        poses = np.asarray(poses)
        rotations = Rotation.from_matrix(poses[:, :3, :3])
        dt = np.diff(times)
        linear = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1) / dt
        angular = (rotations[1:] * rotations[:-1].inv()).magnitude() / dt
        scale = max(1.0, float(linear.max()) / linear_speed, float(angular.max()) / angular_speed)
        stretched = times * scale
        duration *= scale
        times = np.arange(int(np.ceil(duration * 250)) + 1) / 250
        resample = lambda values: np.column_stack([np.interp(times, stretched, values[:, j]) for j in range(values.shape[1])])
        (positions, velocities, accelerations) = (resample(positions), resample(velocities) / scale, resample(accelerations) / scale ** 2)
        duration = float(times[-1])
    for (index, row) in enumerate(positions):
        world.set_qpos_all(row)
        if world.is_state_colliding():
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:1506')
    return {'status': 'Success', 'time': times, 'position': positions, 'velocity': velocities, 'acceleration': accelerations, 'duration': duration, 'parameterization': parameterization}

def probe_grasp(env, part, side, output, height=0.004, insert=False, sideways=False, pitch=0, yaw=None, roll=1, support_only=False, grasp_offset_x=0.0, grasp_offset_y=0.0, grasp_offset_z=0.0, continue_column=False, return_home=True):
    """Physical pickup and retention check, with live scene collision planning."""
    from contextlib import contextmanager
    import numpy as np
    from envs.utils import Action, ArmTag
    from mplib.sapien_utils.conversion import Pose, convert_object_name
    from scipy.spatial.transform import Rotation
    from .grasp import paired_planners
    insertion_speed = env.insertion_speed
    insertion_angular_speed = env.insertion_angular_speed
    if part in ('2', '3'):
        insertion_speed = env.post_insertion_speed or insertion_speed
        insertion_angular_speed = env.post_insertion_angular_speed or insertion_angular_speed
    actor = env.parts[part]
    supports = list(getattr(env, 'assembly_supports', []))
    releasing = []

    @contextmanager
    def planning(held):
        with paired_planners(env, [*held, *supports]):
            mates = env.assembly_state()
            for current in ('left', 'right'):
                world = getattr(env.robot, f'{current}_planner')._p.planner.planning_world
                for (supported, _holder) in supports:
                    world.get_allowed_collision_matrix().set_entry(convert_object_name(supported.actor), convert_object_name(env.table), True)
                for (released, hand) in releasing:
                    for tip in (f'{hand}_tip_left', f'{hand}_tip_right'):
                        world.get_allowed_collision_matrix().set_entry(convert_object_name(released.actor), tip, True)
                for (parent, child) in env.mates:
                    error = mates[f'{parent}|{child}']
                    if error['position_error_m'] < 0.0015 and error['rotation_error_rad'] < 0.0873:
                        world.get_allowed_collision_matrix().set_entry(convert_object_name(env.parts[parent].actor), convert_object_name(env.parts[child].actor), True)
            yield
    arm = ArmTag(side)
    report = {'part': part, 'arm': side, 'physical_attachment': False, 'support_only': support_only, 'physics_profile': env.physics_profile, 'preserve_urdf_mass': env.urdf_mass, 'continue_column': continue_column, 'return_home': return_home, 'settle_seconds': 0.1 if env.efficient_plan else 0.5, 'alignment_settle_seconds': 0.3 if env.efficient_plan else 0.5, 'correction_settle_seconds': env.correction_settle_seconds, 'contact_release_direction': env.contact_release_direction, 'continuous_seat': env.continuous_seat, 'adaptive_settling': env.adaptive_settling, 'grasp_offset_x_m': grasp_offset_x, 'grasp_offset_y_m': grasp_offset_y, 'grasp_offset_z_m': grasp_offset_z, 'supports': [{'part': a.get_name(), 'arm': holder} for (a, holder) in supports], 'continuous_gravity_compensation': True, 'cartesian_waypoint_m': 0.001, 'cartesian_ik_threshold': 2e-05, 'insertion_planned_link_speed_m_s': insertion_speed, 'slow_approach': env.slow_approach, 'insertion_planned_angular_speed_rad_s': insertion_angular_speed, 'seat_position_tolerance_m': env.seat_position_tolerance, 'pickup_planner': 'native_screw_qstep_0.01_collision_checked', 'executed_path_collision_checked': True, 'transport_clearance_above_table_m': 0.04 if insert else None, 'grasp_height_above_center_m': height, 'sideways_grasp': sideways, 'pitch_degrees': pitch, 'yaw_degrees': yaw, 'roll_sign': roll, 'release_open_ratio_increment': RETRACT_OPEN_RATIO, 'release_order': 'holder_switch_or_retreat_then_inserter', 'insertion_orientation': 'object_pose_feedback', 'upright_initial': env.upright_posts, 'events': [], 'unintended_contact_steps': 0, 'transport_contact_steps': 0, 'self_contacts_audited': True, 'peak_arm_joint_limit_violation_rad': 0.0, 'peak_unintended_force_n': 0.0}
    start = actor.get_pose().p.copy()
    started = time.monotonic()
    tick = 0
    stage = 'approach'
    (annotation_arm, annotation_part) = (side, part)
    annotation_current = None
    impedance = None
    original_step = env.scene.step
    entity = getattr(env.robot, f'{side}_entity')
    home_tool = entity.find_link_by_name(f'{side}_tool').get_pose().to_transformation_matrix()
    if support_only:
        if not hasattr(env, 'assembly_support_homes'):
            env.assembly_support_homes = {}
        env.assembly_support_homes.setdefault(side, home_tool.copy())
    joint_limits = np.asarray(entity.get_qlimits())
    arm_indices = [i for (i, joint) in enumerate(entity.get_active_joints()) if any((joint.get_name().endswith(f'_joint{j}') for j in range(1, 7)))]
    video = None
    target_name = actor.get_name()
    tips = {f'{side}_tip_left', f'{side}_tip_right'}

    def contacts():
        fingers = set()
        unintended = {}
        for contact in env.scene.get_contacts():
            names = [b.entity.name for b in contact.bodies]
            force = float(np.linalg.norm(np.sum([p.impulse for p in contact.points], axis=0))) * 250
            if not np.isfinite(force) or force < 0.01:
                continue
            if target_name in names:
                fingers.update(tips.intersection(names))
            robot = [n for n in names if n.startswith(('left_', 'right_'))]
            is_object = any((n.startswith('beam_') for n in names))
            is_table = 'table' in names
            allowed = target_name in names and bool(tips.intersection(names))
            allowed = allowed or any((held.get_name() in names and bool({f'{holder}_tip_left', f'{holder}_tip_right'}.intersection(names)) for (held, holder) in [*supports, *releasing]))
            if len(robot) == 2 or (robot and (is_object or is_table) and (not allowed)):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:1810')
            if target_name in names and stage.startswith('insert') and (not allowed):
                parent = next((a for (a, b) in MATES if b == part), None)
                clearance = float(stage.split()[1][:-1])
                mating = clearance <= 0.013 and f'beam_{parent}' in names
                mating = mating or (clearance <= 0.001 and 'table' in names and (parent == '6'))
                if not mating:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:1819')
        return (fingers, unintended)

    def close_annotation():
        nonlocal annotation_current
        if annotation_current is None:
            return
        annotation_current['end_tick'] = env.completion.tick - env.leftright_phase_epoch
        annotation_current['completion_evidence'] = {'all_mates': env.assembly_state()}
        callback = getattr(env, 'leftright_stage_callback', None)
        if callback is not None:
            callback('end', dict(annotation_current))
        annotation_current = None

    def annotate_phase():
        nonlocal annotation_current
        if not hasattr(env, 'leftright_phase_epoch'):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:1836')
        operation = ('carry' if float(stage.split()[1][:-1]) >= 0.02 else 'insert') if stage.startswith('insert ') else {'approach': 'approach', 'cap preposition': 'approach', 'grasp': 'grasp', 'support': 'support', 'support transfer': 'release_support', 'lift': 'lift', 'hold': 'hold', 'release': 'release', 'retreat': 'withdraw', 'home': 'withdraw', 'support release': 'release_support', 'support retreat': 'withdraw', 'support home': 'withdraw'}.get(stage)
        if operation is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:1857')
        stage_id = 'hold' if operation == 'hold' else f'{operation}_part{annotation_part}'
        key = (annotation_arm, str(annotation_part), stage_id)
        if annotation_current is not None and key == (annotation_current['arm'], annotation_current['object_id'], annotation_current['stage_id']):
            return
        close_annotation()
        annotation_current = {'arm': annotation_arm, 'object_id': str(annotation_part), 'stage_id': stage_id, 'start_tick': env.completion.tick - env.leftright_phase_epoch, 'physics_hz': 250, 'contract_version': 'leftright-p1-subtasks-v2', 'source_phase': stage}
        report.setdefault('subtask_events', []).append(annotation_current)
        callback = getattr(env, 'leftright_stage_callback', None)
        if callback is not None:
            callback('start', dict(annotation_current))

    def step():
        nonlocal tick
        annotate_phase()
        env.robot._entity_qf(entity)
        if impedance is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:1886')
        prior_poses = None
        if part in ('0', '1') and 'first_deep_mating_contact' not in report:
            prior_poses = {key: env.parts[key].get_pose().to_transformation_matrix().tolist() for key in (part, '2' if part == '0' else '3')}
        original_step()
        tick += 1
        q = np.asarray(entity.get_qpos())
        violation = np.maximum(joint_limits[:, 0] - q, q - joint_limits[:, 1])
        report['peak_arm_joint_limit_violation_rad'] = max(report['peak_arm_joint_limit_violation_rad'], float(np.max(violation[arm_indices], initial=0)))
        (_, unintended) = contacts()
        if stage.startswith('insert'):
            parent = next((a for (a, b) in MATES if b == part), None)
            for contact in env.scene.get_contacts():
                if {b.entity.name for b in contact.bodies} != {target_name, f'beam_{parent}'}:
                    continue
                force = sum((float(np.linalg.norm(p.impulse)) * 250 for p in contact.points))
                if prior_poses is not None and 'first_deep_mating_contact' not in report and any((point.separation < -0.001 for point in contact.points)):
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:1923')
                if force > report.get('peak_mating_force_n', 0):
                    report['peak_mating_force_n'] = force
                if force > 0.1 and 'first_mating_contact' not in report:
                    report['first_mating_contact'] = {'tick': tick, 'stage': stage, 'force_n': force, 'part': actor.get_pose().to_transformation_matrix().tolist(), 'parent': env.parts[parent].get_pose().to_transformation_matrix().tolist()}
        if unintended:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:1972')
        if part in ('0', '1') and 'first_prior_joint_violation' not in report:
            prior_parent = '2' if part == '0' else '3'
            prior_error = env.assembly_state()[f'6|{prior_parent}']
            if prior_error['position_error_m'] >= 0.0015 or prior_error['rotation_error_rad'] >= 0.0873:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:1982')
        if tick % 25 == 0:
            tool = getattr(env.robot, f'{side}_entity').find_link_by_name(f'{side}_tool').get_pose()
            report['events'].append({'tick': tick, 'stage': stage, 'object_xyz': actor.get_pose().p.tolist(), 'tool_xyz': tool.p.tolist(), 'tool_quaternion': tool.q.tolist(), 'base_xyz': env.parts['6'].get_pose().p.tolist(), 'fingertips': sorted(contacts()[0]), 'object_quaternion': actor.get_pose().q.tolist(), 'base_quaternion': env.parts['6'].get_pose().q.tolist(), 'mating_state': env.assembly_state(), 'robot_qpos': q.tolist(), 'gripper_qpos': [float(q[i]) for (i, j) in enumerate(entity.get_active_joints()) if j.get_name() in (f'{side}_joint7', f'{side}_joint8')], 'contacts': [{'bodies': [b.entity.name for b in c.bodies], 'points': [{'position': p.position.tolist(), 'normal': p.normal.tolist(), 'impulse': p.impulse.tolist(), 'separation': float(p.separation)} for p in c.points if p.separation <= 0 or np.linalg.norm(p.impulse) > 1e-06]} for c in env.scene.get_contacts() if target_name in [b.entity.name for b in c.bodies] and any((p.separation <= 0 or np.linalg.norm(p.impulse) > 1e-06 for p in c.points))]})
            if video is not None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2046')

    def settle(max_ticks):
        previous = {name: value.get_pose().to_transformation_matrix() for (name, value) in env.parts.items()}
        previous_q = entity.get_qpos().copy()
        quiet_samples = 0
        for elapsed in range(1, max_ticks + 1):
            env.scene.step()
            if not env.adaptive_settling or elapsed % 25:
                continue
            current = {name: value.get_pose().to_transformation_matrix() for (name, value) in env.parts.items()}
            q = entity.get_qpos().copy()
            quiet = np.max(np.abs(q - previous_q)) < 0.001 and all((np.linalg.norm(current[name][:3, 3] - previous[name][:3, 3]) < 0.0001 and Rotation.from_matrix(current[name][:3, :3] @ previous[name][:3, :3].T).magnitude() < 0.00087 for name in current))
            quiet_samples = quiet_samples + 1 if quiet else 0
            (previous, previous_q) = (current, q)
            if quiet_samples >= 2:
                break
        report.setdefault('settling_intervals', []).append({'stage': stage, 'maximum_ticks': max_ticks, 'actual_ticks': elapsed, 'quiet_samples': quiet_samples})

    def motion(point, rotation, cartesian=False, moving_side=None, precise=False):
        moving_side = moving_side or side
        pose = (np.asarray(point) - rotation[:, 0] * 0.12).tolist()
        pose += Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]].tolist()
        adapter = getattr(env.robot, f'{moving_side}_planner')
        previous = adapter.plan_path
        active_planner = adapter._p.planner
        original_acceleration = np.asarray(active_planner.joint_acc_limits).copy()
        transport_clearance = 0.06 if part in ('2', '3') else env.cap_clearance
        free_motion = stage in ('approach', 'retreat', 'support retreat') or stage == f'insert {transport_clearance:.3f}m'
        if free_motion and env.free_acceleration is not None:
            active_planner.joint_acc_limits = np.full_like(original_acceleration, env.free_acceleration)
        if cartesian:

            def screw(now, target, **kwargs):
                planner = adapter._p.planner
                world = planner.planning_world
                world.update_from_simulation()
                try:
                    goal = world.world_to_base * Pose(target)
                    if stage not in ('grasp', 'lift'):
                        insertion = stage.startswith('insert')
                        contact_region = insertion and float(stage.split()[1][:-1]) <= 0.013
                        return cartesian_path(planner, adapter._full_qpos(now), goal, slow=insertion and (env.slow_approach or contact_region or precise), linear_speed=insertion_speed, angular_speed=insertion_angular_speed)
                    result = planner.plan_screw(goal, adapter._full_qpos(now), qpos_step=0.01, time_step=1 / 250)
                    if result.get('status') == 'Success':
                        for (index, row) in enumerate(result['position']):
                            world.set_qpos_all(row)
                            if world.is_state_colliding():
                                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2118')
                    if result.get('status') != 'Success' and env.validate_both_grasps:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2127')
                    return result
                finally:
                    world.update_from_simulation()
            adapter.plan_path = screw
        try:
            (motion_start, tick_start) = (time.monotonic(), tick)
            moving_arm = ArmTag(moving_side)
            ok = env.move((moving_arm, [Action(moving_arm, 'move', target_pose=pose)]))
            planned = getattr(env, f'{moving_side}_joint_path')[-1]
            report.setdefault('motion_plans', []).append({'stage': stage, 'joint_velocity_limits': np.asarray(active_planner.joint_vel_limits).tolist(), 'joint_acceleration_limits': np.asarray(active_planner.joint_acc_limits).tolist(), 'cartesian': cartesian, 'arm': moving_side, 'method': ('native_screw' if stage in ('grasp', 'lift') else 'cartesian_ik') if cartesian else 'rrt', 'status': planned.get('status'), 'parameterization': planned.get('parameterization'), 'final_planned_velocity': np.asarray(planned['velocity'][-1]).tolist() if planned.get('status') == 'Success' else None, 'collisions': planned.get('collisions', []), 'waypoint': planned.get('waypoint'), 'physical_seconds': (tick - tick_start) / 250, 'wall_seconds': time.monotonic() - motion_start})
            print('ASSEMBLY_MOTION ' + json.dumps(report['motion_plans'][-1]), flush=True)
            if not ok:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2162')
        finally:
            adapter.plan_path = previous
            active_planner.joint_acc_limits = original_acceleration
    finger_properties = []
    if part in ('0', '1') and env.cap_grasp_force is not None:
        for (joint, _multiplier, _offset) in getattr(env.robot, f'{side}_gripper'):
            finger_properties.append((joint, joint.stiffness, joint.damping, joint.force_limit, joint.drive_mode))
    env.scene.step = step
    try:
        if support_only and part in ('2', '3'):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2386')
        closing_sign = 1 if part == '6' and side == 'left' else -1
        if part in ('0', '1'):
            closing_sign = env.cap_roll * (1 if side == 'left' else -1)
        if support_only:
            closing_sign *= roll
        transform = top_grasp_transform(actor.get_pose().to_transformation_matrix(), part, closing_sign, height)
        transform[:3, 3] += actor.get_pose().to_transformation_matrix()[:3, 0] * grasp_offset_x
        transform[:3, 3] += actor.get_pose().to_transformation_matrix()[:3, 1] * grasp_offset_y
        transform[:3, 3] += actor.get_pose().to_transformation_matrix()[:3, 2] * grasp_offset_z
        if sideways:
            if part not in ('2', '3') and (not (part == '6' and support_only)):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2440')
            default_yaw = (0 if side == 'left' else 180) if env.upright_posts or support_only else 270
            transform[:3, :3] = lateral_rotation(default_yaw if yaw is None else yaw, pitch, roll)
        (rotation, grasp) = (transform[:3, :3], transform[:3, 3])
        with planning([]):
            for current in ('left', 'right'):
                planner = getattr(env.robot, f'{current}_planner')._p.planner
                acm = planner.planning_world.get_allowed_collision_matrix()
                for tip in tips:
                    acm.set_entry(convert_object_name(actor.actor), tip, True)
            if support_only and part in ('2', '3') and env.column_support_search:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2453')
            if support_only and part == '6' and ('base' in getattr(env, 'assembly_grasp_ratios', {})):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2456')
            if insert and (side == 'right' or env.validate_both_grasps):
                chosen = search_insertion_grasp(env, part, side, transform, report, supports)
                (rotation, grasp) = (chosen[:3, :3], chosen[:3, 3])
                if part in ('0', '1'):
                    ratio = min(report['selected_insertion_grasp']['estimated_grasp_ratio'] + RETRACT_OPEN_RATIO, 1)
                    env.move(env.open_gripper(arm, pos=ratio))
            for current in ('left', 'right'):
                acm = getattr(env.robot, f'{current}_planner')._p.planner.planning_world.get_allowed_collision_matrix()
                for tip in tips:
                    acm.set_entry(convert_object_name(actor.actor), tip, False)
            if support_only and part == '6' and ('selected_holder_grasp' in report):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2476')
            motion(grasp - rotation[:, 0] * 0.06, rotation)
            for current in ('left', 'right'):
                acm = getattr(env.robot, f'{current}_planner')._p.planner.planning_world.get_allowed_collision_matrix()
                for tip in tips:
                    acm.set_entry(convert_object_name(actor.actor), tip, True)
            stage = 'grasp'
            for attempt in range(6):
                motion(grasp, rotation, cartesian=sideways or env.validate_both_grasps)
                break
            env.move(env.close_gripper(arm))
        for _ in range(25 if env.efficient_plan else 125):
            env.scene.step()
        (fingers, _) = contacts()
        if fingers != tips:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2536')
        if finger_properties:
            if env.validate_both_grasps:
                q = entity.get_qpos()
                indices = {joint.name: i for (i, joint) in enumerate(entity.get_active_joints())}
                targets = {}
                for (joint, multiplier, _offset) in getattr(env.robot, f'{side}_gripper'):
                    target = float(q[indices[joint.name]] - multiplier * env.cap_hold_preload)
                    joint.set_drive_target(target)
                    joint.set_drive_velocity_target(0)
                    targets[joint.name] = target
                (low, high) = getattr(env.robot, f'{side}_gripper_scale')
                normalized = [(targets[j.name] - offset) / multiplier for (j, multiplier, offset) in getattr(env.robot, f'{side}_gripper')]
                setattr(env.robot, f'{side}_gripper_val', float(np.clip((np.mean(normalized) - low) / (high - low), 0, 1)))
            for fraction in (0.25, 0.5, 0.75, 1):
                for (joint, stiffness, damping, _force, mode) in finger_properties:
                    joint.set_drive_property(stiffness=stiffness + fraction * (5000 - stiffness), damping=damping, force_limit=env.cap_grasp_force * fraction / 2, mode=mode)
                for _ in range(25):
                    env.scene.step()
                if contacts()[0] != tips:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2573')
        if not hasattr(env, 'assembly_grasp_ratios'):
            env.assembly_grasp_ratios = {}
        family = 'base' if part == '6' else 'post' if part in ('2', '3') else 'cap'
        (ratio, _) = release_configuration(env, side, entity.get_qpos())
        env.assembly_grasp_ratios[family] = max(0.0, ratio - RETRACT_OPEN_RATIO)
        if support_only:
            stage = 'support'
            for _ in range(25 if env.efficient_plan else 250):
                env.scene.step()
            report['success'] = contacts()[0] == tips and (not report['unintended_contact_steps'])
            if part in ('2', '3'):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2585')
            return report
        stage = 'lift'
        before = actor.get_pose().p.copy()
        with planning([(actor, side)]):
            for current in ('left', 'right'):
                world = getattr(env.robot, f'{current}_planner')._p.planner.planning_world
                world.get_allowed_collision_matrix().set_entry(convert_object_name(actor.actor), convert_object_name(env.table), True)
            motion(grasp + [0, 0, 0.06], rotation, cartesian=True)
        stage = 'hold'
        for _ in range(25 if env.efficient_plan else 250):
            env.scene.step()
        (fingers, _) = contacts()
        report.update(lift_m=float(actor.get_pose().p[2] - before[2]), displacement_m=(actor.get_pose().p - start).tolist(), fingertips_after_hold=sorted(fingers))
        report['success'] = report['lift_m'] > 0.04 and fingers == tips and (not report['unintended_contact_steps']) and (report['peak_arm_joint_limit_violation_rad'] < 0.001)
        if insert:
            if not report['success']:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2620')
            parent = next((parent for (parent, child) in MATES if child == part), None)
            if parent is None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2633')
            report['parent'] = parent
            report['pickup_success'] = True
            report['insertion_success'] = False
            report['success'] = False
            with planning([(actor, side)]):
                from mplib.sapien_utils.conversion import Box, CollisionObject, FCLObject
                planner = getattr(env.robot, f'{side}_planner')._p.planner
                world = planner.planning_world
                acm = world.get_allowed_collision_matrix()
                (child_name, parent_name) = (convert_object_name(actor.actor), convert_object_name(env.parts[parent].actor))
                acm.set_entry(child_name, parent_name, True)
                seated = insertion_target(env, part)
                tool = entity.find_link_by_name(f'{side}_tool')
                target = seated @ np.linalg.inv(actor.get_pose().to_transformation_matrix())
                target = target @ tool.get_pose().to_transformation_matrix()
                try:
                    (status, solution) = planner.IK(world.world_to_base * Pose(target), entity.get_qpos(), mask=[i not in planner.move_group_joint_indices for i in range(len(entity.get_qpos()))], n_init_qpos=20, return_closest=True)
                    report['seated_grasp_filter'] = {'ik': str(status), 'success': False}
                    if status == 'Success':
                        report['seated_grasp_filter'].update(check_release_pair(env, planner, solution, [side, *(h for (_, h) in supports)]))
                    if not report['seated_grasp_filter']['success']:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2674')
                finally:
                    acm.set_entry(child_name, parent_name, False)
                    world.update_from_simulation()
                guard = 'assembly_transport_clearance'
                for current in ('left', 'right'):
                    world = getattr(env.robot, f'{current}_planner')._p.planner.planning_world
                    world.add_object(FCLObject(guard, world.world_to_base * Pose([0, 0, 0.76], [1, 0, 0, 0]), [CollisionObject(Box(side=[1.2, 0.7, 0.04]))], [Pose()]))
                    acm = world.get_allowed_collision_matrix()
                    for link in entity.get_links():
                        acm.set_entry(guard, link.get_name(), True)
                    for other in env.scene.get_all_actors():
                        if convert_object_name(other) != convert_object_name(actor.actor):
                            acm.set_entry(guard, convert_object_name(other), True)
                first_clearance = 0.06 if part in ('2', '3') else env.cap_clearance
                stages = (0.06, 0.02, 0.012, 0.0) if env.continuous_seat else (0.06, 0.02, 0.012, 0.01, 0.008, 0.006, 0.004, 0.002, 0.0)
                clearances = [v for v in stages if v <= first_clearance]
                for clearance in clearances:
                    stage = f'insert {clearance:.3f}m'
                    for current in ('left', 'right'):
                        world = getattr(env.robot, f'{current}_planner')._p.planner.planning_world
                        world.get_allowed_collision_matrix().set_entry(convert_object_name(actor.actor), convert_object_name(env.parts[parent].actor), clearance <= 0.013)
                        if part in ('2', '3'):
                            world.get_allowed_collision_matrix().set_entry(convert_object_name(actor.actor), convert_object_name(env.table), clearance <= 0.001)
                    desired = insertion_target(env, part)
                    desired[:3, 3] += desired[:3, 2] * clearance
                    tool = getattr(env.robot, f'{side}_entity').find_link_by_name(f'{side}_tool')
                    target = desired @ np.linalg.inv(actor.get_pose().to_transformation_matrix()) @ tool.get_pose().to_transformation_matrix()
                    report.setdefault('insertion_targets', []).append({'clearance_m': clearance, 'desired_object': desired.tolist(), 'actual_object': actor.get_pose().to_transformation_matrix().tolist(), 'target_tool': target.tolist()})
                    motion(target[:3, 3], target[:3, :3], cartesian=clearance != first_clearance)
                    if clearance == first_clearance:
                        for current in ('left', 'right'):
                            getattr(env.robot, f'{current}_planner')._p.planner.planning_world.remove_object(guard)
                    settling = (75 if clearance in (0.02, 0.012) else 25) if env.efficient_plan else 125
                    if clearance == 0.0 and env.correction_settle_seconds > 0.3:
                        settling = max(settling, math.ceil(250 * env.correction_settle_seconds))
                    settle(settling)
                    if contacts()[0] != tips:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2749')
                    if clearance == 0.02 or (clearance == 0.012 and part in ('2', '3')) or clearance == 0.0:
                        geometric_corrections = 0
                        reseats = 0
                        previous_error = None
                        for correction in range(15):
                            desired = insertion_target(env, part)
                            desired[:3, 3] += desired[:3, 2] * clearance
                            actual = actor.get_pose().to_transformation_matrix()
                            position_error = float(np.linalg.norm(desired[:3, 3] - actual[:3, 3]))
                            angle_error = float(Rotation.from_matrix(desired[:3, :3] @ actual[:3, :3].T).magnitude())
                            joints = getattr(env.robot, f'{side}_arm_joints')
                            report.setdefault('alignment', []).append({'attempt': correction, 'clearance_m': clearance, 'position_error_m': position_error, 'rotation_error_rad': angle_error, 'actual_part': actual.tolist(), 'desired_part': desired.tolist(), 'actual_tool': tool.get_pose().to_transformation_matrix().tolist(), 'joint_targets': [float(j.get_drive_target()[0]) for j in joints], 'actual_joints': [float(entity.get_qpos()[i]) for (i, j) in enumerate(entity.get_active_joints()) if j in joints], 'joint_velocities': [float(entity.get_qvel()[i]) for (i, j) in enumerate(entity.get_active_joints()) if j in joints]})
                            final_seat = clearance == 0.0
                            position_limit = env.seat_position_tolerance if final_seat else 0.0002
                            angle_limit = 0.0873 if final_seat else np.deg2rad(0.3)
                            mating_points = [(contact, point) for contact in env.scene.get_contacts() if {body.entity.name for body in contact.bodies} == {target_name, f'beam_{parent}'} for point in contact.points]
                            deepest = min(mating_points, key=lambda item: item[1].separation, default=None)
                            separation = float(deepest[1].separation) if deepest else 0.0
                            penetration_ok = not final_seat or separation > -0.0001
                            if position_error < position_limit and angle_error < angle_limit and penetration_ok:
                                break
                            if correction == 14:
                                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2802')
                            stalled = previous_error is not None and position_error >= previous_error * 0.98
                            previous_error = position_error
                            if env.recover_seating and final_seat and (part in ('0', '1')) and mating_points and stalled and (reseats < 2) and (position_error >= position_limit):
                                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2809')
                            if final_seat and position_error < position_limit and (angle_error < angle_limit) and (not penetration_ok):
                                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2851')
                            else:
                                if geometric_corrections >= 6:
                                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2879')
                                geometric_corrections += 1
                                target = desired @ np.linalg.inv(actual) @ target
                            motion(target[:3, 3], target[:3, :3], cartesian=True, precise=True)
                            settle(max(75 if env.efficient_plan else 125, math.ceil(250 * env.correction_settle_seconds)))
                    if clearance == 0.02 and (env.insertion_control == 'impedance' or (env.insertion_control == 'cap-impedance' and part in ('0', '1'))):
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2889')
            report['before_release_error'] = env.assembly_state()[f'{parent}|{part}']
            if part in ('2', '3'):
                table_separations = [float(point.separation) for contact in env.scene.get_contacts() if target_name in {body.entity.name for body in contact.bodies} and any((body.entity.name == env.table.get_name() for body in contact.bodies)) for point in contact.points]
                report['seated_table_separation_m'] = min(table_separations, default=0.0)
                if report['seated_table_separation_m'] < -0.0001:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2905')
            if parent != '6':
                prior = env.assembly_state()[f'6|{parent}']
                cap_error = report['before_release_error']
                if prior['rotation_error_rad'] >= 0.0873 and cap_error['position_error_m'] < 0.0015 and (cap_error['rotation_error_rad'] < 0.0873):
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2914')
                post_error = env.assembly_state()[f'6|{parent}']
                if post_error['position_error_m'] >= 0.0015 or post_error['rotation_error_rad'] >= 0.0873:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2944')
            cap_error = report['before_release_error']
            if cap_error['position_error_m'] >= 0.0015 or cap_error['rotation_error_rad'] >= 0.0873:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2947')
            if contacts()[0] != tips:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2949')
            with planning([(actor, side)]):
                planner = getattr(env.robot, f'{side}_planner')._p.planner
                report['release_pair'] = check_release_pair(env, planner, entity.get_qpos(), [side, *(hand for (_, hand) in supports)])
            if not report['release_pair']['success']:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2959')
            released_supports = [] if continue_column else list(supports)
            for (supported, holder) in released_supports:
                annotation_arm = holder
                annotation_part = next((p for (p, candidate) in env.parts.items() if candidate is supported))
                stage = 'support release'
                (ratio, _) = release_configuration(env, holder, entity.get_qpos())
                report.setdefault('release_commands', []).append({'arm': holder, 'ratio': ratio})
                env.move(env.open_gripper(ArmTag(holder), pos=ratio))
                releasing.append((supported, holder))
                supports.remove((supported, holder))
                env.assembly_supports = list(supports)
                stage = 'support retreat'
                pose = entity.find_link_by_name(f'{holder}_tool').get_pose().to_transformation_matrix()
                with planning([(actor, side)]):
                    if part in ('0', '1') and f'{parent}|{part}' in env.support_retreat_mate_contacts:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2978')
                    distances = (0.06, 0.05, 0.04, 0.03, 0.02, 0.01) if env.support_retreat_fallback else (0.06,)
                    retreat_targets = [(distance, -pose[:3, 0] * distance) for distance in distances]
                    if env.support_retreat_upward_fallback:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:2990')
                    for (target_index, (distance, delta)) in enumerate(retreat_targets):
                        motion(pose[:3, 3] + delta, pose[:3, :3], cartesian=True, moving_side=holder)
                        report.setdefault('support_retreat_distance_m', {})[holder] = distance
                        report.setdefault('support_retreat_delta_m', {})[holder] = delta.tolist()
                        break
                    if return_home:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:3011')
                releasing.remove((supported, holder))
            (annotation_arm, annotation_part) = (side, part)
            if released_supports:
                pass
            report['after_support_retreat_mating_state'] = env.assembly_state()
            if released_supports and part in ('0', '1') and (env.insertion_control in ('impedance', 'cap-impedance')):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:3020')
            stage = 'release'
            (ratio, _) = release_configuration(env, side, entity.get_qpos())
            report.setdefault('release_commands', []).append({'arm': side, 'ratio': ratio})
            for (joint, stiffness, damping, force, mode) in finger_properties:
                joint.set_drive_property(stiffness=stiffness, damping=damping, force_limit=force, mode=mode)
            env.move(env.open_gripper(arm, pos=ratio))
            for _ in range(25 if env.efficient_plan else 250):
                env.scene.step()
            error = env.assembly_state()[f'{parent}|{part}']
            report['insertion_success'] = error['position_error_m'] < 0.0015 and error['rotation_error_rad'] < 0.0873 and (not contacts()[0]) and (not report['unintended_contact_steps'])
            report['success'] = report['insertion_success']
            if report['success']:
                stage = 'retreat'
                tool_pose = entity.find_link_by_name(f'{side}_tool').get_pose().to_transformation_matrix()
                releasing.append((actor, side))
                with planning([]):
                    distances = (0.05, 0.04, 0.03, 0.02, 0.01) if part in ('0', '1') else (0.06,)
                    for distance in distances:
                        motion(tool_pose[:3, 3] - tool_pose[:3, 0] * distance, tool_pose[:3, :3], cartesian=True)
                        break
                    if return_home:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:3086')
                releasing.remove((actor, side))
                error = env.assembly_state()[f'{parent}|{part}']
                report['success'] = error['position_error_m'] < 0.0015 and error['rotation_error_rad'] < 0.0873 and (not contacts()[0]) and (not report['unintended_contact_steps'])
    finally:
        close_annotation()
        for (joint, stiffness, damping, force, mode) in finger_properties:
            joint.set_drive_property(stiffness=stiffness, damping=damping, force_limit=force, mode=mode)
        report['physical_seconds'] = tick / 250
        report['wall_seconds'] = time.monotonic() - started
        report['final_mating_state'] = env.assembly_state()
        env.scene.step = original_step
        if video is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:3109')
        (output / 'grasp.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

def execute_plan(env, order, output):
    """Run the plan; the caller records the drive controls (``fermata.experts.fabrica.source``)."""
    output.mkdir(parents=True, exist_ok=True)
    report = _execute_plan(env, order, output)
    (output / 'plan.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

def _execute_plan(env, order, output):
    """Execute all original mating relations with two physical YAM arms."""
    output.mkdir(parents=True, exist_ok=True)
    (start_tick, started) = (env.completion.tick, time.monotonic())
    env.leftright_phase_epoch = start_tick
    prefix = getattr(env, 'assembly_asset_profile', None)
    planned_parts = ('3', '1') if prefix else ORDERS[order][1:]
    report = {'order': ['6', *planned_parts], 'steps': [], 'sequence': [], 'success': False, 'physical_attachment': False, 'target_physical_seconds': 60.0, 'stop_on_completion': env.stop_on_completion, 'efficient_plan': env.efficient_plan, 'column_support': env.column_support, 'column_support_pitch_degrees': env.column_support_pitch, 'column_support_search': env.column_support_search, 'search_all_support': env.search_all_support, 'cap_offset_y_m': env.cap_offset_y, 'stage_cap': env.stage_cap, 'cap_roll': env.cap_roll, 'support_twist_degrees': env.support_twist, 'cap_approach_clearance_m': env.cap_clearance, 'column_support_offset_z_m': env.column_support_offset_z, 'anchor_base': env.anchor_base, 'anchor_seated': env.anchor_seated, 'fixed_arm_assignment': {'2': 'left', '0': 'left', '3': 'right', '1': 'right'}, 'first_inserter': 'right' if order == 'right_first' else 'left', 'first_holder': 'left' if order == 'right_first' else 'right'}
    if prefix:
        if prefix['task'] != 'fabrica_beam' or order != 'right_first':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:3387')
        report['asset_profile'] = prefix

    def record_probe(result, probe_part, probe_arm, role, begin):
        report['sequence'].append({'part': probe_part, 'object_id': probe_part, 'arm': probe_arm, 'role': role, 'stage_id': f'{role}_part{probe_part}', 'start_tick': begin, 'end_tick': env.completion.tick - start_tick, 'physics_hz': 250, 'contract_version': 'leftright-p1-subtasks-v2', 'subtask_events': result.get('subtask_events', []), 'completion_evidence': {'success': result['success'], 'all_mates': env.assembly_state()}})
    for (index, part) in enumerate(planned_parts):
        side = report['fixed_arm_assignment'][part]
        directory = output / f'{index}-{side}-{part}'
        directory.mkdir()
        post = part in ('2', '3')
        holder = 'right' if side == 'left' else 'left'
        if not getattr(env, 'assembly_supports', []):
            support_dir = directory / 'support'
            support_dir.mkdir()
            probe_start = env.completion.tick - start_tick
            support = probe_grasp(env, '6', holder, support_dir, height=0.002, support_only=True, grasp_offset_x=(0.06 if holder == 'right' else -0.06) * (1 if env.parts['6'].get_pose().to_transformation_matrix()[0, 0] >= 0 else -1), sideways=True, pitch=60)
            record_probe(support, '6', holder, 'support', probe_start)
            if not support['success']:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:3431')
            env.assembly_supports = [(env.parts['6'], holder)]
        if not post and env.column_support:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:3443')
        probe_start = env.completion.tick - start_tick
        result = probe_grasp(env, part, side, directory, height=0.002 if post else env.cap_pickup_height, insert=True, sideways=post, pitch=60, yaw=270, roll=-1 if side == 'left' else 1, grasp_offset_z=0.012 if post else 0.0, grasp_offset_y=0.0 if post else env.cap_offset_y, continue_column=post, return_home=not env.efficient_plan)
        record_probe(result, part, side, 'insert', probe_start)
        report['steps'].append({'part': part, 'arm': side, 'report': str(directory / 'grasp.json'), 'success': result['success']})
        if not result['success']:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly.py:3493')
    if len(report['steps']) == len(planned_parts) and all((row['success'] for row in report['steps'])):
        for _ in range(300):
            if env.stop_on_completion and env.check_success():
                break
            env.scene.step()
        report['success'] = bool(env.check_success())
    report['completion'] = dict(env.completion.last)
    report['physical_seconds'] = (env.completion.tick - start_tick) * env.completion.dt
    report['wall_seconds'] = time.monotonic() - started
    (output / 'plan.json').write_text(json.dumps(report, indent=2) + '\n')
    snapshot(env, output / 'terminal.png')
    return report
