"""Fabrica stool / plumbers' block: the variant assembler (live planning, contact feedback), restricted to the paths of the released corpora."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
SPECS = {'stool_circular': {'parts': tuple((str(i) for i in range(9))), 'base': '2', 'mates': (('2', '1'), ('2', '5'), ('2', '7'), ('2', '3'), ('1', '0'), ('5', '8'), ('7', '4'), ('3', '6')), 'order': ('1', '5', '0', '8', '7', '3', '4', '6')}, 'plumbers_block': {'parts': ('0', '1', '2', '3', '4'), 'base': '2', 'mates': (('2', '0'), ('2', '3'), ('3', '1'), ('3', '4')), 'order': ('0', '3', '1', '4')}, 'car': {'parts': ('0', '1', '2', '3', '4', '5'), 'base': '2', 'mates': (('2', '1'), ('1', '0'), ('1', '3'), ('1', '4'), ('1', '5')), 'order': ('1', '0', '5', '4', '3')}}

def poses(metadata, task, assembled):
    import numpy as np
    from scipy.spatial.transform import Rotation
    spec = SPECS[task]
    centers = {p: np.array(metadata['parts'][p]['center_m']) for p in spec['parts']}
    origin = np.array([0.0, 0.1 if task == 'car' else -0.1, 0.7405])
    rotation = Rotation.from_euler('z', 90, degrees=True).as_matrix() if task == 'car' else np.eye(3)
    result = {}
    locations = {'stool_circular': {'1': (-0.2, -0.1), '5': (-0.2, -0.23), '0': (-0.3, -0.1), '8': (-0.3, -0.23), '7': (0.2, -0.1), '3': (0.2, -0.23), '4': (0.3, -0.1), '6': (0.3, -0.23)}, 'plumbers_block': {'0': (-0.2, -0.12), '3': (-0.2, -0.29), '1': (-0.34, 0.02), '4': (-0.1, 0.03)}, 'car': {'1': (-0.22, -0.15), '0': (-0.34, -0.12), '3': (0.34, -0.18), '4': (0.34, -0.12), '5': (-0.34, -0.18)}}[task]
    for p in spec['parts']:
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = origin + rotation @ centers[p]
        if not assembled and p != spec['base']:
            if task == 'car' and p in ('0', '3', '4', '5'):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:73')
            bounds = np.array(metadata['parts'][p]['bounds_source_units']) * 0.01 - centers[p]
            corners = np.array([[x, y, z] for x in bounds[:, 0] for y in bounds[:, 1] for z in bounds[:, 2]])
            bottom = (corners @ matrix[:3, :3].T)[:, 2].min()
            matrix[:3, 3] = [*locations[p], 0.7405 - bottom]
        result[p] = matrix.tolist()
    return result

def insertion_spec(env, part):
    import numpy as np
    parent = next((a for (a, b) in env.mates if b == part))
    local = np.array([0.0, 0.0, 1.0])
    distances = (0.04, 0.04, 0.03, 0.02, 0.01, 0.005, 0.0, 0.0)
    if env.variant == 'stool_circular' and env.variant_coarse_assembly:
        distances = (0.04, 0.04, 0.02, 0.005, 0.0, 0.0)
        if part in ('0', '4', '6', '8') and env.variant_cap_clearance < 0.04:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:95')
        if part in ('3', '7') and env.variant_insertion_step is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:102')
    if env.variant == 'car' and part == '1':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:104')
    if env.variant == 'plumbers_block' and part == '0':
        local = np.array([0.0, -1.0, 0.0])
        distances = (0.08,) * 6 + (0.065,) * 2 + tuple(np.maximum(0, np.arange(0.064, -0.001, -0.002)))
    elif env.variant == 'plumbers_block' and part in ('1', '4'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:109')
    elif env.variant == 'car' and part in ('0', '3', '4', '5'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:111')
    if env.variant_coarse_assembly and env.variant == 'plumbers_block':
        if part == '0':
            distances = (0.08,) * 6 + (0.065,) * 2 + tuple(np.maximum(0, np.arange(0.06, -0.001, -0.006)))
        else:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:120')
    axis_parent = '2' if env.variant == 'plumbers_block' and part in ('1', '4') else parent
    return (parent, env.parts[axis_parent].get_pose().to_transformation_matrix()[:3, :3] @ local, distances)

def insertion_target(env, part, parent, relation):
    target = env.parts[parent].get_pose().to_transformation_matrix() @ relation
    if env.variant == 'plumbers_block' and part in ('1', '4'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:129')
    return target

def mating_neighbors(env, part):
    parent = next((a for (a, b) in env.mates if b == part))
    extra = []
    if env.variant == 'plumbers_block':
        extra = ['0'] if part == '3' else ['2'] if part in ('1', '4') else []
    return [parent, *extra]

def aligned_contacts(env):
    from fermata.sim.assembly import mating_state
    pairs = list(env.mates)
    if env.variant == 'plumbers_block':
        pairs += [(a, b) for (a, b) in (('0', '3'), ('2', '1'), ('2', '4')) if a in env.parts and b in env.parts]
    return mating_state(env.parts, env.centers, pairs, axial_slide_mates=env.axial_slide_mates)

def pickup(env, part, side, report, *, insert=False, hold=False, resume_insert=False):
    """Native physical pickup with collision-screened grasp and retained contact."""
    from contextlib import contextmanager
    import numpy as np
    from envs.utils import Action, ArmTag
    from mplib.sapien_utils.conversion import FCLObject, Pose, convert_object_name
    from scipy.spatial.transform import Rotation
    from .beam import cartesian_path, check_release_pair, gripper_configuration, lateral_rotation, release_configuration
    if resume_insert and (not (insert and (not hold) and (env.variant == 'plumbers_block') and (part == '0') and (side == 'left'))):
        raise ValueError('Native insertion resume is restricted to the held first Plumber tube')
    arm = ArmTag(side)
    actor = env.parts[part]
    entity = getattr(env.robot, f'{side}_entity')
    adapter = getattr(env.robot, f'{side}_planner')
    tips = {f'{side}_tip_left', f'{side}_tip_right'}
    initial = actor.get_pose().p.copy()
    home_tool = entity.find_link_by_name(f'{side}_tool').get_pose().to_transformation_matrix().copy()
    if env.variant == 'stool_circular' and env.variant_direct_next_pickup:
        home_tool = env.variant_homes[side].copy()
    before_step = env.scene.step
    events = {'unexpected_contacts': {}, 'peak_joint_limit_violation': 0.0}
    limits = entity.get_qlimits()
    supports = list(getattr(env, 'assembly_supports', []))
    peer_grasps = [(env.parts[p], holder) for (p, holder) in getattr(env, 'leftright_native_peer_grasps', ()) if holder != side and p != part]
    intended = []
    impedance = None
    clock = getattr(env, 'variant_clock', None)

    def phase(stage):
        if clock is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:196')
        object_name = {'0': 'tube0', '3': 'cap3', '1': 'pin1', '4': 'pin4', '2': 'base2'}[part] if env.variant == 'plumbers_block' else part
        stage_id = f'{stage}_{object_name}'
        spans = report.setdefault('subtask_events', [])
        if spans and spans[-1]['stage_id'] == stage_id:
            return
        if spans:
            spans[-1]['end_tick'] = clock()
        row = {'arm': side, 'stage_id': stage_id, 'object_id': part, 'start_tick': clock(), 'physics_hz': 250, 'contract_version': 'leftright-p1-subtasks-v2'}
        spans.append(row)
        callback = getattr(env, 'leftright_stage_callback', None)
        if callback is not None:
            callback('start', row)
    retaining = False
    lost_contact_ticks = 0

    @contextmanager
    def planning(held):
        worlds = []
        try:
            observed_supports = getattr(env, 'leftright_native_observed_supports', None)
            if observed_supports is not None:
                supports[:] = observed_supports(side, part)
            for hand in ('left', 'right'):
                planner = getattr(env.robot, f'{hand}_planner')._p.planner
                world = planner.planning_world
                world.update_from_simulation()
                worlds.append(world)
                for (held_actor, holder) in [*held, *supports]:
                    world.attach_object(convert_object_name(held_actor.actor), convert_object_name(entity), planner.link_name_2_idx[f'{holder}_tool'], [f'{holder}_tip_left', f'{holder}_tip_right'])
                acm = world.get_allowed_collision_matrix()
                for (peer_actor, holder) in peer_grasps:
                    for tip in (f'{holder}_tip_left', f'{holder}_tip_right'):
                        acm.set_entry(convert_object_name(peer_actor.actor), tip, True)
                for (supported, _) in supports:
                    acm.set_entry(convert_object_name(supported.actor), convert_object_name(env.table), True)
                for (pair, error) in aligned_contacts(env).items():
                    if pair in getattr(env, 'assembly_seated_pairs', set()) or env.mate_passes(pair, error):
                        (a, b) = pair.split('|')
                        acm.set_entry(convert_object_name(env.parts[a].actor), convert_object_name(env.parts[b].actor), True)
                for other in intended:
                    acm.set_entry(convert_object_name(actor.actor), convert_object_name(env.parts[other].actor), True)
            yield
        finally:
            for world in worlds:
                for (held_actor, _) in [*held, *supports]:
                    world.detach_object(convert_object_name(held_actor.actor))
                acm = world.get_allowed_collision_matrix()
                names = [convert_object_name(a.actor) for a in env.parts.values()]
                for name in names:
                    for other in [*names, convert_object_name(env.table), 'left_tip_left', 'left_tip_right', 'right_tip_left', 'right_tip_right']:
                        if name != other:
                            acm.set_entry(name, other, False)
                world.update_from_simulation()

    def step():
        nonlocal lost_contact_ticks
        env.robot._entity_qf(entity)
        if impedance is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:289')
        before_step()
        q = entity.get_qpos()
        events['peak_joint_limit_violation'] = max(events['peak_joint_limit_violation'], float(np.maximum(limits[:, 0] - q, q - limits[:, 1]).max()))
        gripping = set()
        for contact in env.scene.get_contacts():
            names = {b.entity.name for b in contact.bodies}
            if actor.get_name() in names and any((np.linalg.norm(p.impulse) * 250 > 0.1 for p in contact.points)):
                gripping.update(tips & names)
            robot = {n for n in names if n.startswith(('left_', 'right_'))}
            allowed = actor.get_name() in names and bool(tips & names)
            allowed = allowed or any((a.get_name() in names and bool({f'{h}_tip_left', f'{h}_tip_right'} & names) for (a, h) in supports))
            allowed = allowed or any((a.get_name() in names and bool({f'{h}_tip_left', f'{h}_tip_right'} & names) for (a, h) in peer_grasps))
            if robot and (not allowed) and (any((n.startswith('beam_') for n in names)) or 'table' in names or len(robot) == 2):
                force = float(np.linalg.norm(sum((p.impulse for p in contact.points), np.zeros(3)))) * 250
                if force > 0.1:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:326')
        if retaining:
            lost_contact_ticks = lost_contact_ticks + 1 if gripping != tips else 0
            if lost_contact_ticks > 50:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:338')

    def settle():
        previous = actor.get_pose().to_transformation_matrix()
        prior_q = entity.get_qpos().copy()
        quiet = 0
        for tick in range(1, env.variant_settle_ticks + 1):
            env.scene.step()
            interval = 10 if env.variant_compact_cycle else 25
            if tick % interval:
                continue
            current = actor.get_pose().to_transformation_matrix()
            q = entity.get_qpos().copy()
            stable = np.max(np.abs(q - prior_q)) < 0.001 * interval / 25 and np.linalg.norm(current[:3, 3] - previous[:3, 3]) < 0.0001 * interval / 25 and (Rotation.from_matrix(current[:3, :3] @ previous[:3, :3].T).magnitude() < 0.00087 * interval / 25)
            quiet = quiet + 1 if stable else 0
            (previous, prior_q) = (current, q)
            if quiet >= 2:
                break
        report.setdefault('settling', []).append({'ticks': tick, 'quiet_samples': quiet})

    def motion(matrix, cartesian=False, pickup_motion=False, precise=False):
        cartesian = cartesian or bool(resume_insert)
        target = matrix.copy()
        target[:3, 3] -= target[:3, 0] * 0.12
        quaternion = Rotation.from_matrix(target[:3, :3]).as_quat()[[3, 0, 1, 2]]
        previous = adapter.plan_path
        active_planner = adapter._p.planner
        previous_acceleration = np.asarray(active_planner.joint_acc_limits).copy()
        acceleration = env.variant_held_acceleration if retaining or pickup_motion else env.variant_motion_acceleration
        if env.variant_contact_acceleration is not None and (pickup_motion or precise):
            acceleration = env.variant_contact_acceleration
        if precise and env.variant == 'plumbers_block':
            acceleration = None
        if acceleration is not None:
            active_planner.joint_acc_limits = np.full_like(previous_acceleration, acceleration)
        if not cartesian:

            def route(now, target, **kwargs):
                result = previous(now, target, **kwargs)
                if result.get('status') == 'Success':
                    return result
            adapter.plan_path = route
        if cartesian:

            def plan(now, pose, **kwargs):
                planner = adapter._p.planner
                world = planner.planning_world
                world.update_from_simulation()
                try:
                    goal = world.world_to_base * Pose(pose)
                    if pickup_motion:
                        result = planner.plan_screw(goal, adapter._full_qpos(now), qpos_step=0.01, time_step=1 / 250)
                        if result.get('status') == 'Success':
                            for (index, row) in enumerate(result['position']):
                                world.set_qpos_all(row)
                                if world.is_state_colliding():
                                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:525')
                        if result.get('status') == 'Success':
                            return result
                    result = cartesian_path(planner, adapter._full_qpos(now), goal, slow=precise, linear_speed=env.variant_pin_speed if env.variant == 'plumbers_block' and part in ('1', '4') else env.variant_insertion_speed, angular_speed=min(env.variant_angular_speed, 0.3) if env.variant == 'plumbers_block' and part in ('1', '4') else env.variant_angular_speed)
                    if env.variant == 'car' and side == 'right' and retaining and (result.get('status') == 'Cartesian IK branch discontinuity'):
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:552')
                    return result
                finally:
                    world.update_from_simulation()
            adapter.plan_path = plan
        if retaining and env.variant == 'car' and (part in ('0', '3', '4', '5')):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:567')
        try:
            ok = env.move((arm, [Action(arm, 'move', target_pose=[*target[:3, 3], *quaternion])]))
            path = getattr(env, f'{side}_joint_path')[-1]
            report.setdefault('motions', []).append({'status': path.get('status'), 'failed_waypoint': path.get('waypoint'), 'collisions': path.get('collisions'), 'cartesian': cartesian, 'precise': precise, 'planned_seconds': len(path.get('position', [])) / 250, 'joint_velocity_limits': np.asarray(active_planner.joint_vel_limits).tolist(), 'joint_acceleration_limits': np.asarray(active_planner.joint_acc_limits).tolist()})
            print('MOTION', part, side, path.get('status'), 'precise', precise, *(() if path.get('status') == 'Success' else (path.get('waypoint'), path.get('collisions'))), flush=True)
            (env.variant_output / 'progress.json').write_text(json.dumps(report, indent=2) + '\n')
            if hasattr(env, 'review_camera'):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:600')
            if not ok or path.get('status') != 'Success':
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:604')
            for joint in getattr(env.robot, f'{side}_arm_joints'):
                joint.set_drive_velocity_target(0)
        finally:
            adapter.plan_path = previous
            active_planner.joint_acc_limits = previous_acceleration
    env.scene.step = step
    try:
        if not resume_insert:
            env.move(env.open_gripper(arm))
            with planning([]):
                planner = adapter._p.planner
                world = planner.planning_world
                name = convert_object_name(actor.actor)
                for hand in ('left', 'right'):
                    w = getattr(env.robot, f'{hand}_planner')._p.planner.planning_world
                    for tip in tips:
                        w.get_allowed_collision_matrix().set_entry(name, tip, True)
                selected = None
                seed = entity.get_qpos().copy()
                mask = [i not in planner.move_group_joint_indices for i in range(len(seed))]
                candidates = []
                if hold and env.variant == 'stool_circular':
                    for offset in (0.027, 0.032, 0.022, 0.0, 0.01):
                        for height in (0.003, 0.007, 0.0):
                            for pitch in (30, 60, 15, 90):
                                for roll in (1, -1):
                                    grasp = np.eye(4)
                                    grasp[:3, :3] = lateral_rotation(180 if side == 'right' else 0, pitch, roll)
                                    grasp[:3, 3] = actor.get_pose().p + [offset * (1 if side == 'right' else -1), 0, height]
                                    candidates.append(grasp)
                    for yaw in (90, 270):
                        for offset in (0.032, 0.027, 0.022):
                            for height in (0.003, 0.007, 0.0):
                                for pitch in (60, 30, 90, 15):
                                    for roll in (1, -1):
                                        grasp = np.eye(4)
                                        grasp[:3, :3] = lateral_rotation(yaw, pitch, roll)
                                        grasp[:3, 3] = actor.get_pose().p + [0, -offset if yaw == 90 else offset, height]
                                        candidates.append(grasp)
                    if getattr(env, 'assembly_role_variant', None) == 'mirrored':
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:654')
                elif hold and env.variant == 'car' and (part == '1'):
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:668')
                elif hold:
                    for offset in ([0.075, 0, -0.012], [0.065, 0, -0.02], [0.055, 0, -0.01], [0.055, 0, 0.02]):
                        for yaw in (180, 0, 90, 270):
                            for pitch in (30, 15, 60, 90):
                                for roll in (1, -1):
                                    grasp = np.eye(4)
                                    grasp[:3, :3] = lateral_rotation(yaw, pitch, roll)
                                    grasp[:3, 3] = actor.get_pose().p + [offset[0] * (1 if side == 'right' else -1), offset[1], offset[2]]
                                    candidates.append(grasp)
                else:
                    closings = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
                    if env.variant == 'car' and part in ('0', '3', '4', '5'):
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:690')
                    heights = (0.025, 0.03, 0.02, 0.015) if env.variant == 'stool_circular' and part in ('1', '3', '5', '7') else (-0.006, 0.004, 0.014, 0.024) if env.variant == 'plumbers_block' and part == '0' else (0.004, 0.014, 0.024, -0.006)
                    for height in heights:
                        for closing in closings:
                            approach = np.array([0, 0, -1])
                            closing = np.asarray(closing)
                            grasp = np.eye(4)
                            grasp[:3, :3] = np.column_stack([approach, closing, np.cross(approach, closing)])
                            grasp[:3, 3] = actor.get_pose().p + [0, 0, height]
                            candidates.append(grasp)
                if insert and env.variant == 'stool_circular' and (part in ('1', '3', '5', '7')):
                    candidates = []
                    for height in (0.025, 0.03, 0.02, 0.015):
                        for pitch in (45, 60, 30, 90):
                            for yaw in (0, 90, 270, 180) if side == 'left' else (180, 90, 270, 0):
                                for roll in (1, -1):
                                    grasp = np.eye(4)
                                    grasp[:3, :3] = lateral_rotation(yaw, pitch, roll)
                                    grasp[:3, 3] = actor.get_pose().p + [0, 0, height]
                                    candidates.append(grasp)
                if insert and env.variant == 'car' and (part == '1'):
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:719')
                if insert and env.variant == 'car' and (part in ('0', '3', '4', '5')):
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:736')
                if insert and env.variant == 'plumbers_block' and (part in ('1', '4')):
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:768')
                if insert:
                    axis = 1 if env.variant == 'plumbers_block' and part == '0' else 0
                    expanded = []
                    offsets = (0,)
                    if env.variant == 'plumbers_block' and part == '0':
                        offsets = (-0.045, 0.045, -0.05, 0.05, -0.04, 0.04)
                    elif env.variant == 'plumbers_block' and part == '3':
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:803')
                    for offset in offsets:
                        for candidate in candidates:
                            grasp = candidate.copy()
                            grasp[axis, 3] += offset
                            expanded.append(grasp)
                    candidates = expanded
                    if env.variant == 'plumbers_block' and part == '0':
                        candidates = []
                        for sign in (-1, 1):
                            for height in (-0.006, -0.01, 0.004):
                                for offset in (0.03, 0.035, 0.04):
                                    for pitch in (90, 60, 30, 0):
                                        for roll in (1, -1):
                                            grasp = np.eye(4)
                                            grasp[:3, :3] = lateral_rotation(90 if sign < 0 else -90, pitch, roll)
                                            grasp[:3, 3] = actor.get_pose().p + [0, sign * offset, height]
                                            candidates.append(grasp)
                candidate_order = list(enumerate(candidates))
                if hold and env.variant == 'stool_circular' and (side == 'right'):
                    preferred = getattr(env.variant_args, 'holder_right_candidate_preferred', None)
                    preferred = 120 if preferred is None else preferred
                    candidate_order.sort(key=lambda item: (item[0] != preferred, item[0]))
                if hold and env.variant == 'plumbers_block' and (side == 'left'):
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:832')
                feasible_to_skip = env.variant_args.pin4_skip_feasible if env.variant == 'plumbers_block' and part == '4' and insert else 0
                for (candidate, grasp) in candidate_order:
                    if hold and part == SPECS[env.variant]['base'] and (candidate < env.holder_candidate_start):
                        continue
                    for tip in tips:
                        world.get_allowed_collision_matrix().set_entry(name, tip, True)
                    if not hold or (env.variant == 'car' and part == '1'):
                        bounds = np.asarray(env.metadata['parts'][part]['bounds_source_units']) * 0.01 - env.centers[part]
                        corners = np.array([[x, y, z] for x in bounds[:, 0] for y in bounds[:, 1] for z in bounds[:, 2]])
                        projected = corners @ actor.get_pose().to_transformation_matrix()[:3, :3].T @ grasp[:3, 1]
                        width = float(np.ptp(projected))
                        if width > 0.09:
                            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:854')
                    pre = grasp.copy()
                    pre[:3, 3] -= grasp[:3, 0] * 0.07
                    q = seed.copy()
                    check = {'candidate': candidate, 'grasp': None, 'transform': grasp.tolist()}
                    for (label, pose) in (('pre', pre), ('grasp', grasp)):
                        (status, q) = planner.IK(world.world_to_base * Pose(pose), q, mask=mask, n_init_qpos=10, return_closest=True)
                        check[label] = str(status)
                        if status != 'Success':
                            break
                    report.setdefault('candidates', []).append(check)
                    if candidate % 12 == 0:
                        print('GRASP_CANDIDATE', part, side, candidate, check['pre'], check['grasp'], flush=True)
                    if check.get('grasp') == 'Success' and hold:
                        child = ('0' if side == 'right' else '4') if env.variant == 'car' and part == '1' else '4' if env.variant == 'plumbers_block' and part == '3' else SPECS[env.variant]['order'][0]
                        world.get_articulation(convert_object_name(entity)).set_qpos(np.asarray(q).reshape(-1), full=True)
                        blockers = []
                        try:
                            children = [child]
                            if env.variant == 'stool_circular':
                                children = ['1', '5', '0', '8'] if side == 'right' else ['7', '3', '4', '6']
                            elif env.variant == 'plumbers_block' and part == '2' and getattr(getattr(env, 'variant_args', None), 'split_pins', False) and any((holder != side for (_, holder) in getattr(env, 'assembly_supports', ()))):
                                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:884')
                            children = [child for child in children if child in env.parts]
                            check['screened_next_parts'] = children
                            for child in children:
                                child_name = convert_object_name(env.parts[child].actor)
                                obj = world.get_object(child_name)
                                relative = np.eye(4)
                                relative[:3, 3] = env.centers[child] - env.centers[part]
                                (_, direction, distances) = insertion_spec(env, child)
                                sweep = np.linspace(distances[0], 0, 41) if env.variant == 'stool_circular' else (distances[0], 0)
                                for distance in sweep:
                                    desired = actor.get_pose().to_transformation_matrix() @ relative
                                    desired[:3, 3] += direction * distance
                                    world.add_object(FCLObject(child_name, world.world_to_base * Pose(desired), obj.shapes, obj.shape_poses))
                                    for collision in world.check_collision():
                                        pass
                                    if blockers:
                                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:920')
                                world.add_object(obj)
                                if blockers:
                                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:923')
                            check['next_part_blockers'] = blockers
                        finally:
                            world.update_from_simulation()
                        if blockers:
                            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:928')
                    if check.get('grasp') == 'Success' and insert:
                        (parent, direction, distances) = insertion_spec(env, part)
                        relation = np.eye(4)
                        relation[:3, 3] = env.centers[part] - env.centers[parent]
                        relative = np.linalg.inv(actor.get_pose().to_transformation_matrix()) @ grasp
                        desired = insertion_target(env, part, parent, relation)
                        desired[:3, 3] += direction * distances[0]
                        check['transport_target'] = (desired @ relative).tolist()
                        (low, high) = getattr(env.robot, f'{side}_gripper_scale')
                        ratio = np.clip(((width + 0.001) / 2 - low) / (high - low), 0, 1)
                        q = gripper_configuration(env, side, np.asarray(q).reshape(-1), ratio)
                        check['transport_gripper_ratio'] = float(ratio)
                        world.attach_object(name, convert_object_name(entity), planner.link_name_2_idx[f'{side}_tool'], Pose(np.linalg.inv(relative)), list(tips))
                        try:
                            (status, transport_q) = planner.IK(world.world_to_base * Pose(desired @ relative), q, mask=mask, n_init_qpos=10, return_closest=True, verbose=env.variant == 'car' or candidate < 4 or (env.variant == 'plumbers_block' and part in ('1', '4')))
                            check['transport'] = str(status)
                            if status == 'Success':
                                final_pose = insertion_target(env, part, parent, relation) @ relative
                                parents = mating_neighbors(env, part)
                                acm = world.get_allowed_collision_matrix()
                                for mate in parents:
                                    acm.set_entry(name, convert_object_name(env.parts[mate].actor), True)
                                try:
                                    (status, _) = planner.IK(world.world_to_base * Pose(final_pose), np.asarray(transport_q).reshape(-1), mask=mask, n_init_qpos=10, return_closest=True)
                                    check['seated'] = str(status)
                                    if status == 'Success' and env.variant == 'car' and (part != '1'):
                                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:976')
                                finally:
                                    for mate in parents:
                                        acm.set_entry(name, convert_object_name(env.parts[mate].actor), False)
                        finally:
                            world.detach_object(name)
                            world.update_from_simulation()
                        if status != 'Success':
                            continue
                    if check.get('grasp') == 'Success':
                        if feasible_to_skip:
                            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1001')
                        selected = (pre, grasp)
                        break
                world.update_from_simulation()
                if selected is None:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1009')
                (pre, grasp) = selected
                for tip in tips:
                    world.get_allowed_collision_matrix().set_entry(name, tip, True)
                phase('approach')
                motion(pre)
                motion(grasp, True, pickup_motion=True)
            phase('grasp')
            env.move(env.close_gripper(arm))
            for _ in range(25 if env.variant_compact_cycle else 50):
                env.scene.step()
            q = entity.get_qpos()
            active = list(entity.get_active_joints())
            fingers = getattr(env.robot, f'{side}_gripper')
            (low, high) = getattr(env.robot, f'{side}_gripper_scale')
            width = float(np.mean([(q[active.index(j)] - offset) / multiplier for (j, multiplier, offset) in fingers]))
            preload = 0.008 if env.variant == 'car' and part in ('0', '3', '4', '5') and insert else 0.004
            hold_width = float(np.clip(width - preload, low, high))
            targets = {}
            for (joint, multiplier, offset) in fingers:
                target = hold_width * multiplier + offset
                joint.set_drive_target(target)
                joint.set_drive_velocity_target(0)
                targets[joint.get_name()] = target
            setattr(env.robot, f'{side}_gripper_val', float((hold_width - low) / (high - low)))
            for _ in range(50 if env.variant_compact_cycle else 75):
                env.scene.step()
            if not hold:
                phase('carry')
                with planning([(actor, side)]):
                    for hand in ('left', 'right'):
                        w = getattr(env.robot, f'{hand}_planner')._p.planner.planning_world
                        w.get_allowed_collision_matrix().set_entry(convert_object_name(actor.actor), convert_object_name(env.table), True)
                    raised = grasp.copy()
                    raised[2, 3] += 0.06
                    motion(raised, True, pickup_motion=True)
            for _ in range(50 if env.variant_compact_cycle else 100):
                env.scene.step()
            contacted = set()
            for contact in env.scene.get_contacts():
                names = {b.entity.name for b in contact.bodies}
                if actor.get_name() in names and any((np.linalg.norm(p.impulse) > 1e-05 for p in contact.points)):
                    contacted.update(tips & names)
            report.update(lift_m=float(actor.get_pose().p[2] - initial[2]), fingers=sorted(contacted), **events)
            report['success'] = (hold or report['lift_m'] > 0.04) and contacted == tips and (not events['unexpected_contacts']) and (events['peak_joint_limit_violation'] < 0.001)
            if not report['success']:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1068')
            if hold:
                env.assembly_supports = [*supports, (actor, side)]
                phase('support')
        if insert:
            entry = getattr(env, 'leftright_native_insert_entry', None)
            if entry is not None:
                entry(side, part)
                supports[:] = list(getattr(env, 'assembly_supports', []))
            retaining = True
            report['pickup_success'] = True
            report['success'] = False
            parent = next((a for (a, b) in env.mates if b == part))
            relation = np.eye(4)
            relation[:3, 3] = env.centers[part] - env.centers[parent]
            tool = entity.find_link_by_name(f'{side}_tool')
            (parent, direction, distances) = insertion_spec(env, part)
            command_tool = np.asarray(resume_insert['command_tool'], float).copy() if resume_insert else tool.get_pose().to_transformation_matrix()
            if resume_insert:
                prior_target = insertion_target(env, part, parent, relation)
                prior_target[:3, 3] += direction * distances[0]
                resume_index = 1
                report['insertion_states'] = [{'distance_m': distances[0], 'target': prior_target.tolist(), 'actual': actor.get_pose().to_transformation_matrix().tolist(), 'mate': env.assembly_state()[f'{parent}|{part}'], 'source_carry_handoff': True}]
            for (index, distance) in enumerate(distances):
                if resume_insert and index < resume_index:
                    continue
                if index and distance < distances[0]:
                    phase('insert')
                if env.variant == 'plumbers_block' and part == '0' and (distance < 0.065) and (env.contact_control == 'impedance'):
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1093')
                if env.variant == 'plumbers_block' and part in ('1', '4') or distance <= (0.065 if distances[0] == 0.08 else 0.03):
                    intended[:] = mating_neighbors(env, part)
                desired = insertion_target(env, part, parent, relation)
                desired[:3, 3] += direction * distance
                actual = actor.get_pose().to_transformation_matrix()
                if env.variant == 'plumbers_block' and part == '0' and index and (distance < 0.08) and (distances[index - 1] == 0.08):
                    previous_target = np.asarray(report['insertion_states'][-1]['target'])
                    delta = previous_target[:3, 3] - actual[:3, 3]
                    lateral = float(np.linalg.norm(delta - direction * np.dot(delta, direction)))
                    angle = float(Rotation.from_matrix(previous_target[:3, :3] @ actual[:3, :3].T).magnitude())
                    if lateral > 0.0003 or angle > 0.005:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1121')
                if index and distance == distances[index - 1]:
                    delta = desired[:3, 3] - actual[:3, 3]
                    angle = Rotation.from_matrix(desired[:3, :3] @ actual[:3, :3].T).magnitude()
                    if np.linalg.norm(delta) < 0.00015 and angle < 0.002:
                        continue
                command_tool = desired @ np.linalg.inv(actual) @ command_tool
                (env.variant_output / 'progress.json').write_text(json.dumps(report, indent=2) + '\n')
                with planning([(actor, side)]):
                    motion(command_tool, index > 0, precise=index > 0)
                settle()
                report.setdefault('insertion_states', []).append({'distance_m': distance, 'mate': env.assembly_state()[f'{parent}|{part}'], 'target': desired.tolist(), 'actual': actor.get_pose().to_transformation_matrix().tolist()})
                if env.variant == 'plumbers_block' and part == '0' and (distance < 0.065):
                    for correction in range(7):
                        parent_pose = env.parts[parent].get_pose().to_transformation_matrix()
                        direction = parent_pose[:3, :3] @ np.array([0.0, -1.0, 0.0])
                        desired = parent_pose @ relation
                        desired[:3, 3] += direction * distance
                        actual = actor.get_pose().to_transformation_matrix()
                        error = float(np.linalg.norm(desired[:3, 3] - actual[:3, 3]))
                        angle = float(Rotation.from_matrix(desired[:3, :3] @ actual[:3, :3].T).magnitude())
                        delta = desired[:3, 3] - actual[:3, 3]
                        axial = abs(float(np.dot(delta, direction)))
                        lateral = float(np.linalg.norm(delta - direction * np.dot(delta, direction)))
                        if lateral < 0.00015 and angle < 0.002 and (axial < (0.0005 if distance < 1e-06 else 0.001)):
                            break
                        if correction == 6 or error > 0.003 or angle > 0.1:
                            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1165')
                        command_tool = desired @ np.linalg.inv(actual) @ command_tool
                        with planning([(actor, side)]):
                            motion(command_tool, True, precise=True)
                        settle()
                        report.setdefault('corrections', []).append({'distance_m': float(distance), 'attempt': correction, 'previous_position_error_m': error, 'previous_rotation_error_rad': angle, 'command_tool': command_tool.tolist(), 'actual_part': actor.get_pose().to_transformation_matrix().tolist(), 'actual_parent': env.parts[parent].get_pose().to_transformation_matrix().tolist(), 'qpos': entity.get_qpos().tolist(), 'qvel': entity.get_qvel().tolist()})
                print('INSERT_STATE', part, report['insertion_states'][-1], flush=True)
                (env.variant_output / 'progress.json').write_text(json.dumps(report, indent=2) + '\n')
            opening_increment = 0.02 if env.variant == 'stool_circular' or (env.variant == 'plumbers_block' and part in ('1', '4')) else 0.1
            with planning([(actor, side)]):
                result = check_release_pair(env, adapter._p.planner, entity.get_qpos(), [side], opening_increment)
                result['opening_increment'] = opening_increment
                if not result['success']:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1195')
            (ratio, _) = release_configuration(env, side, entity.get_qpos(), opening_increment)
            phase('release')
            report['mate_before_open'] = env.assembly_state()[f'{parent}|{part}']
            retaining = False
            env.variant_releasing = env.variant_gentle_release and env.variant == 'plumbers_block' and (part in ('0', '3'))
            try:
                env.move(env.open_gripper(arm, pos=ratio))
            finally:
                env.variant_releasing = False
            report['mate_after_open'] = env.assembly_state()[f'{parent}|{part}']
            phase('withdraw')
            pose = tool.get_pose().to_transformation_matrix()
            if env.variant == 'car' and part in ('0', '3', '4', '5'):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1211')
            else:
                retreat = 0.02 if env.variant == 'stool_circular' and part in ('0', '4', '6', '8') else 0.07
                pose[:3, 3] -= pose[:3, 0] * retreat
            with planning([]):
                for hand in ('left', 'right'):
                    acm = getattr(env.robot, f'{hand}_planner')._p.planner.planning_world.get_allowed_collision_matrix()
                    for tip in tips:
                        acm.set_entry(convert_object_name(actor.actor), tip, True)
                motion(pose, True)
            report['mate_after_retreat'] = env.assembly_state()[f'{parent}|{part}']
            finish_here = bool(resume_insert) or (env.variant_finish_at_retreat and part == SPECS[env.variant]['order'][-1])
            next_pickup = env.variant_direct_next_pickup and env.variant == 'plumbers_block' and (part in ('0', '3', '1'))
            next_pickup = next_pickup or (env.variant_direct_next_pickup and env.variant == 'stool_circular' and (part in ('1', '0', '7', '4')))
            if not (finish_here or next_pickup):
                with planning([]):
                    motion(home_tool)
            post_release_ticks = 0 if finish_here else 50 if env.variant_compact_cycle else 100
            for _ in range(post_release_ticks):
                env.scene.step()
            state = env.assembly_state()[f'{parent}|{part}']
            report['success'] = env.mate_passes(f'{parent}|{part}', state) and (not events['unexpected_contacts'])
            extra_seconds = max(float(getattr(env, 'release_check_timeout_seconds', 0)), float(getattr(env, 'diagnostic_release_wait_seconds', 0)))
            extra_ticks = max(0, round(extra_seconds * 250))
            if not report['success'] and extra_ticks:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1258')
            if not report['success']:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1275')
            if env.variant in ('plumbers_block', 'stool_circular'):
                if not hasattr(env, 'assembly_seated_pairs'):
                    env.assembly_seated_pairs = set()
                env.assembly_seated_pairs.add(f'{parent}|{part}')
    finally:
        env.scene.step = before_step
        if clock is not None and report.get('subtask_events'):
            report['subtask_events'][-1]['end_tick'] = clock()
        report.update(events)

def configure_variant(env, args, report):
    """Shared physical/controller configuration for CLI and RoboTwin task entrypoints."""
    import numpy as np
    import sapien
    if not 0 < args.part_contact_offset <= 0.0005:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1379')
    for (part, actor) in env.parts.items():
        body = actor.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        for shape in body.collision_shapes:
            shape.contact_offset = args.part_contact_offset
    if args.finger_contact_offset is not None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1387')
    env.variant = args.task
    env.contact_control = args.contact_control
    env.variant_coarse_assembly = args.coarse_assembly
    env.variant_cap_clearance = args.cap_clearance
    env.variant_insertion_step = args.insertion_step
    env.variant_coarse_wheels = args.coarse_wheels
    env.variant_wheel_retreat = args.wheel_retreat
    env.variant_held_acceleration = args.held_acceleration
    env.variant_contact_acceleration = args.contact_acceleration
    env.variant_motion_acceleration = args.motion_acceleration
    env.variant_support_retreat_acceleration = args.support_retreat_acceleration
    env.variant_compact_cycle = args.compact_cycle
    env.variant_finish_at_retreat = args.finish_at_retreat
    env.variant_direct_next_pickup = args.direct_next_pickup
    env.variant_gentle_release = args.gentle_release
    env.variant_releasing = False
    env.variant_settle_ticks = round(args.settle_timeout * 250)
    env.variant_wheel_time_scale = args.wheel_time_scale
    env.variant_insertion_speed = args.insertion_speed
    env.variant_pin_speed = min(args.insertion_speed, 0.03) if args.pin_speed is None else args.pin_speed
    env.variant_angular_speed = args.angular_speed
    env.variant_output = args.output
    env.holder_candidate_start = args.holder_candidate_start
    env.variant_finishing = False
    env.variant_active_part = None
    if args.compact_cycle:
        original_gripper = env.set_gripper

        def compact_gripper(*positional, **keywords):
            result = original_gripper(*positional, **keywords)
            for path in result if isinstance(result, tuple) else (result,):
                if path is None:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1456')
                values = np.asarray(path['result'])
                if args.task == 'plumbers_block' and values[-1] < values[0]:
                    if args.trim_close_padding or (env.variant_finishing and env.variant_active_part == '3'):
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1461')
                    continue
                opening_scale = min(args.open_time_scale, 0.1) if env.variant_finishing else args.open_time_scale
                stool_support = args.task == 'stool_circular' and env.variant_active_part == '2'
                if stool_support:
                    opening_scale = 0.5
                if env.variant_releasing:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1475')
                scale = opening_scale if values[-1] >= values[0] else 0.5
                indices = np.linspace(0, len(values) - 1, max(2, round(len(values) * scale)))
                path['result'] = np.interp(indices, np.arange(len(values)), values)
                path['num_step'] = len(indices)
                path['per_step'] /= scale
                if args.task == 'stool_circular' and (not stool_support) and args.trim_close_padding and (values[-1] < values[0]):
                    changing = np.flatnonzero(np.abs(np.diff(path['result'])) > 1e-12)
                    end = int(changing[-1]) + 2
                    path['result'] = path['result'][:end]
                    path['num_step'] = end
            return result
        env.set_gripper = compact_gripper
    env.variant_homes = {side: getattr(env.robot, f'{side}_entity').find_link_by_name(f'{side}_tool').get_pose().to_transformation_matrix().copy() for side in ('left', 'right')}

def assemble_variant(env, args, report, clock):
    """Execute the shared expert with physical completion checks and stage reports."""
    env.variant_clock = clock
    if args.task == 'stool_circular' or args.planner_source_bvh:
        import numpy as np
        import trimesh
        from mplib.collision_detection import fcl
        from mplib.sapien_utils.conversion import FCLObject, Pose, convert_object_name
        for (part, actor) in env.parts.items():
            source = trimesh.load(env.assets / f'{part}.obj', force='mesh')
            geometry = fcl.BVHModel()
            geometry.begin_model(len(source.faces), len(source.vertices))
            geometry.add_sub_model(source.vertices * 0.01 - env.centers[part], source.faces.astype(np.int32))
            geometry.end_model()
            for side in ('left', 'right'):
                world = getattr(env.robot, f'{side}_planner')._p.planner.planning_world
                world.add_object(FCLObject(convert_object_name(actor.actor), world.world_to_base * Pose(actor.get_pose()), [fcl.CollisionObject(geometry)], [Pose()]))
    spec = SPECS[args.task]
    report['sequence'] = []
    steps = [(spec['base'], 'right', 'support'), *[(p, 'left', 'insert') for p in spec['order']]]
    if args.task == 'stool_circular':
        steps = [('2', 'right', 'support'), *[(p, 'left', 'insert') for p in ('1', '5', '0', '8')], ('2', 'right', 'release'), ('2', 'left', 'support'), *[(p, 'right', 'insert') for p in ('7', '3', '4', '6')]]
        if getattr(env, 'assembly_role_variant', None) == 'mirrored':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1549')
    if args.task == 'plumbers_block':
        steps = [('2', 'right', 'support'), ('0', 'left', 'insert'), ('3', 'left', 'insert'), ('1', 'left', 'insert'), ('2', 'right', 'release'), ('4', 'left', 'insert')]
        if args.split_pins:
            steps = [('2', 'right', 'support'), ('0', 'left', 'insert'), ('3', 'left', 'insert'), ('2', 'left', 'support'), ('2', 'right', 'release'), ('1', 'right', 'insert'), ('4', 'right', 'insert')]
    if args.task == 'car':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1580')
    if getattr(env, 'assembly_role', 'native') == 'swapped':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1588')
    prefix = getattr(env, 'assembly_asset_profile', None)
    if prefix:
        steps = [tuple(row) for row in prefix['expert_steps']]
        report['asset_profile'] = prefix
    for (part, side, role) in steps:
        env.variant_active_part = part
        if args.finish_gripper and args.task == 'plumbers_block' and (part == '3'):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1596')
        stage_id = f'{role}_{part}'
        if args.task == 'plumbers_block':
            object_name = {'0': 'tube0', '3': 'cap3', '1': 'pin1', '4': 'pin4', '2': 'base2'}[part]
            takeover = role == 'support' and any((holder != side for (_, holder) in getattr(env, 'assembly_supports', ())))
            prefix = 'takeover_support' if takeover else role
            prefix = 'release_support' if role == 'release' else prefix
            stage_id = f'{prefix}_{object_name}'
        row = {'part': part, 'arm': side, 'role': role, 'stage_id': stage_id, 'object_id': part, 'physics_hz': 250, 'contract_version': 'leftright-p1-subtasks-v2', 'start_tick': clock(), 'start_seconds': clock() / 250}
        report['sequence'].append(row)
        print('STAGE', role, part, flush=True)
        if role == 'release':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1618')
        else:
            pickup(env, part, side, row, hold=role == 'support', insert=role == 'insert')
        row['end_seconds'] = clock() / 250
        row['end_tick'] = clock()
        row['all_mates_after_stage'] = env.assembly_state()
        row['completion_evidence'] = {'all_mates': row['all_mates_after_stage']}
    if args.task != 'car' and (not prefix):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1626')
    for final_tick in range(500):
        env.scene.step()
        if args.compact_cycle and final_tick + 1 >= round(args.completion_wait * 250) and env.check_success():
            break
    report['completion'] = env.completion.last
    report['success'] = env.check_success()
    if not report['success']:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): assembly_variants.py:1652')

def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=SPECS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--assembled', action='store_true')
    parser.add_argument('--holder-candidate-start', type=int, default=0)
    parser.add_argument('--holder-right-candidate-preferred', type=int)
    parser.add_argument('--pin4-skip-feasible', type=int, default=0)
    parser.add_argument('--planner-source-bvh', action='store_true', help='Planner uses exact source-triangle BVH; dynamic collision shapes stay unchanged')
    parser.add_argument('--pickup')
    parser.add_argument('--metadata')
    parser.add_argument('--part-contact-offset', type=float, default=5e-05)
    parser.add_argument('--render-states', type=Path, help='Render recorded physical states; does not rerun or score physics')
    parser.add_argument('--contact-control', choices=('position', 'impedance'), default='position')
    parser.add_argument('--finger-contact-offset', type=float, default=None)
    parser.add_argument('--completion-wait', type=float, default=1.0)
    parser.add_argument('--finish-at-retreat', action='store_true', help='After final release, settle at the safe retreat')
    parser.add_argument('--direct-next-pickup', action='store_true', help='Plan compatible next pickups from checked retreat instead of home')
    parser.add_argument('--gentle-release', action='store_true', help='Plumber: slow tube/cap/support release to half native duration')
    parser.add_argument('--settle-timeout', type=float, default=1.0, help='Intermediate pose settling limit in seconds')
    parser.add_argument('--coarse-assembly', action='store_true')
    parser.add_argument('--split-pins', action='store_true', help='Plumber: L inserts tube/cap, R inserts both pins')
    parser.add_argument('--cap-clearance', type=float, default=0.04, help='Stool coarse cap entry clearance in metres')
    parser.add_argument('--insertion-step', type=float, default=None, help='Stool right-leg feedback spacing over final 20mm')
    parser.add_argument('--coarse-wheels', action='store_true')
    parser.add_argument('--open-time-scale', type=float, default=0.5)
    parser.add_argument('--finish-gripper', action='store_true', help='Faster opening after Plumber tube; trim cap closing tail only, preserving full pin closure')
    parser.add_argument('--trim-close-padding', action='store_true', help='Remove constant closing tail, not closing motion')
    parser.add_argument('--wheel-retreat', type=float, default=0.05)
    parser.add_argument('--held-acceleration', type=float, default=None)
    parser.add_argument('--contact-acceleration', type=float, default=None, help='Separate acceleration limit for pickup and precise insertion, in rad/s²')
    parser.add_argument('--motion-acceleration', type=float, default=None)
    parser.add_argument('--support-retreat-acceleration', type=float, default=None)
    parser.add_argument('--compact-cycle', action='store_true')
    parser.add_argument('--wheel-time-scale', type=float, default=3.0)
    parser.add_argument('--insertion-speed', type=float, default=0.01)
    parser.add_argument('--pin-speed', type=float, default=None, help='Override Plumber pin insertion speed in m/s')
    parser.add_argument('--angular-speed', type=float, default=0.1)
    parser.add_argument('--assemble', action='store_true')
    parser.add_argument('--arm', choices=('left', 'right'), default='left')
    parser.add_argument('--physics-only', action='store_true')
    return parser
