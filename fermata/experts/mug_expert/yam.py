"""YAM expert motions for native tasks; keep the scene and success predicate intact."""
import os
import numpy as np


def mug_hang_transforms(current, rack, reverse=False, roll=None, tool_pivot=None, preorient=True, thread_depth=0.05):
    """Thread the handle along the bar using a reachable handle orientation."""
    import transforms3d as t3d
    normal, bar = (current[:3, 2], rack[:3, 2])
    angle = np.arctan2(bar[1], bar[0]) - np.arctan2(normal[1], normal[0])
    if reverse:
        angle += np.pi
    rotation = t3d.axangles.axangle2mat([0, 0, 1], angle)
    orientation = rotation @ current[:3, :3]
    if roll is not None:
        orientation = t3d.axangles.axangle2mat(bar, roll) @ rack[:3, :3]
        if reverse:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:233')
    transforms = []
    if roll is not None and preorient:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:238')
    for distance in (0.03, 0.0, -thread_depth):
        target = np.eye(4)
        target[:3, :3] = orientation
        target[:3, 3] = rack[:3, 3] - distance * bar
        transforms.append(target @ np.linalg.inv(current))
    return transforms

def install_yam_expert(env, task, *, mug_swapped=False, mug_airborne=False, mug_airborne_height=0.04, mug_airborne_x=0.0, mug_distinct_receiver=False, mug_turn_body=False, mug_receiver_kind='body', mug_present_x=0.08, mug_rim_offset=0.0, mug_staged_receiver=False, mug_present_y=-0.24, mug_receiver_tilt=None, mug_receiver_z=0.0, basket_early_grasp=False, mug_handoff_only=False, mug_carry_x=None, mug_carry_y=-0.2, mug_hang_tool_pivot=False, mug_post_handoff_lift=0.06, mug_hang_live_world=False, mug_hang_direct_approach=False, mug_reorient_receiver=False, mug_giver_vertical_exit=0.0, mug_giver_skip_home=False, mug_giver_carry_lookahead=False, mug_receiver_lower_retry=False, mug_giver_own_side_contact=False, mug_receiver_tilt_fallback=False, mug_receiver_jaw_flip=False, mug_receiver_low_first=False, mug_receiver_native_pad=False, mug_post_handoff_lift_fallback=False, mug_giver_release_pos=0.35, mug_record_giver_release=False, mug_hang_roll_deg=None, mug_hang_reverse=None, mug_hang_allow_direct_final=False, mug_hang_thread_depth=0.05, mug_skip_satisfied_hang_correction=False, mug_measured_hang_goal=None, mug_present_handle_heading_deg=None):
    from envs.utils import ArmTag

    def emit_stage(kind, arm, stage_id, object_id):
        callback = getattr(env, 'leftright_stage_callback', None)
        if callback is not None:
            callback(kind, {'arm': str(arm), 'stage_id': stage_id, 'object_id': object_id, 'physics_hz': 250, 'contract_version': 'leftright-p1-subtasks-v2'})

    def staged_move(arm, stage_id, object_id, *motion):
        emit_stage('start', arm, stage_id, object_id)
        try:
            return env.move(*motion)
        finally:
            emit_stage('end', arm, stage_id, object_id)

    def mug_contact_evidence():
        import sapien
        contacts = []
        for contact in env.scene.get_contacts():
            names = [body.entity.name for body in contact.bodies]
            if env.mug.actor.name not in names:
                continue
            for point in contact.points:
                force = float(np.linalg.norm(point.impulse)) * 250
                if force >= 0.01:
                    contacts.append({'bodies': names, 'force_N': force, 'position': np.asarray(point.position).tolist(), 'normal': np.asarray(point.normal).tolist()})
        entity = env.robot.left_entity
        body = env.mug.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        return {'contacts': contacts, 'mass_kg': float(body.mass), 'joint_targets': {j.name: float(j.get_drive_target()[0]) for j in entity.get_active_joints()}, 'joint_velocity_targets': {j.name: float(j.get_drive_velocity_target()[0]) for j in entity.get_active_joints()}, 'joint_qpos': dict(zip([j.name for j in entity.get_active_joints()], entity.get_qpos().tolist()))}

    def label_place(motion, arm):
        for action in motion[1]:
            label = getattr(action, 'collection_label', None)
            if label is not None and str(arm) == 'left':
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:364')

    def translate_object(actor, arm, destination):
        import transforms3d as t3d
        delta = np.asarray(destination) - actor.get_pose().p
        motion = env.move_by_displacement(arm, x=float(delta[0]), y=float(delta[1]), z=float(delta[2]))
        if env.need_plan and env.plan_success:
            current = np.asarray(env.get_arm_pose(arm))
            offset = actor.get_pose().p - current[:3]
            rotation = t3d.quaternions.quat2mat(current[3:])
            planner = getattr(env.robot, f'{arm}_plan_path')
            orientations = [t3d.axangles.axangle2mat([0, 0, 1], angle) for angle in (0, np.pi / 4, -np.pi / 4, np.pi / 2, -np.pi / 2, np.pi)]
            if task == 'scan_object' and actor is env.object:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:388')
            for orientation in orientations:
                pose = (np.asarray(destination) - orientation @ offset).tolist()
                pose += t3d.quaternions.mat2quat(orientation @ rotation).tolist()
                if planner(pose)['status'] == 'Success':
                    motion[1][0].target_pose = pose
                    break
        label_place(motion, arm)
        env.move(motion)

    def stack():
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:407')

    def pot():
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:434')

    def basket():
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:497')

    def scan():
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:572')

    def mug():
        if not np.isfinite(mug_hang_thread_depth) or not 0 < mug_hang_thread_depth <= 0.05:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:745')
        if mug_hang_thread_depth != 0.05:
            env.mug_hang_threading_profile = {'protocol': 'native-bar-axis-final-insertion-v1', 'native_insertion_m': 0.05, 'final_insertion_m': mug_hang_thread_depth, 'backoff_m': 0.05 - mug_hang_thread_depth, 'unchanged': 'same bar axis/yaw, pre/centre waypoints, physics and success rule'}
        left, right = (ArmTag('right'), ArmTag('left')) if mug_swapped else (ArmTag('left'), ArmTag('right'))
        giver_arm, receiver_arm = (str(left), str(right))
        rest_height = float(env.mug.get_pose().p[2])
        if mug_giver_carry_lookahead:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:758')
        giver_contact_id = None
        own_half_fallback = mug_giver_own_side_contact == 'native-first-halfspace'
        if mug_giver_own_side_contact and (not own_half_fallback):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:764')
        giver_grasp = env.grasp_actor(env.mug, left, pre_grasp_dis=0.05, contact_point_id=giver_contact_id)
        if own_half_fallback:
            import transforms3d as t3d
            from .motion import _mug_section
            poses = [step.target_pose for step in giver_grasp[1] if step.target_pose is not None]
            if poses:
                pose = poses[-1]
                insertion = float(os.environ.get('W2_GRASP_PAD_INSERTION', '0'))
                contact = np.asarray(pose[:3]) + (0.12 - insertion) * t3d.quaternions.quat2mat(pose[3:])[:, 0]
                center = _mug_section(env.mug, env.mug_id, bottom=True)[:3, 3]
                sign = 1 if giver_arm == 'right' else -1
                if os.environ.get('MUG_GIVER_HALF') == 'opposite':
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:792')
                native_sites = list(env.mug.iter_contact_points())
                own_ids = [int(i) for i, point in native_sites if sign * (float(point[0]) - float(center[0])) >= -1e-06]
                nearest = min(native_sites, key=lambda item: np.linalg.norm(np.asarray(item[1][:3]) - contact))
                retained = sign * (float(contact[0]) - float(center[0])) >= -1e-06
                env.mug_giver_contact_selection = {'arm': giver_arm, 'selection': 'native-first-own-halfspace', 'native_contact_estimate': contact.tolist(), 'body_center': center.tolist(), 'nearest_native_annotation_id': int(nearest[0]), 'native_annotation_error_m': float(np.linalg.norm(np.asarray(nearest[1][:3]) - contact)), 'retained_original_native_grasp': bool(retained), 'own_half_contact_ids': own_ids, 'contact_point_ids': None if retained else own_ids}
                if not retained:
                    if not own_ids:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:812')
                    giver_grasp = env.grasp_actor(env.mug, left, pre_grasp_dis=0.05, contact_point_id=own_ids)
        staged_move(left, 'grasp_mug', 'mug', giver_grasp)
        lift = mug_airborne_height if mug_airborne else 0.04
        staged_move(left, 'lift_mug', 'mug', env.move_by_displacement(left, z=lift))
        emit_stage('start', left, 'present_mug', 'mug')
        translate_object(env.mug, left, [mug_airborne_x if mug_airborne else 0, -0.15, rest_height + lift])
        if not mug_airborne:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:828')
        if mug_distinct_receiver:
            if not mug_airborne:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:834')
            if not mug_swapped and mug_receiver_kind not in ('opposite-rim', 'handle-upper-arc'):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:836')
            from contextlib import ExitStack
            from types import SimpleNamespace
            from mplib.sapien_utils.conversion import convert_object_name
            from .context import DEFAULT_CFG, build_context
            from .motion import _mug_section, _raise_for_left
            from .grasp import paired_planners
            from .partners import Pair
            record = SimpleNamespace(ctx=build_context(env, 'hanging_mug', dict(DEFAULT_CFG)), task='hanging_mug', stage='', event=lambda *args, **kwargs: None)
            pair = Pair(env, record)
            _raise_for_left(pair, body_receiver=mug_turn_body, presentation_x=mug_present_x, presentation_y=mug_present_y, giver=giver_arm, handle_heading_deg=mug_present_handle_heading_deg)
            original_step = env.scene.step

            def guarded_step():
                original_step()
                for contact in env.scene.get_contacts():
                    names = [body.entity.name for body in contact.bodies]
                    left_side = any((n.startswith((receiver_arm + '_', 'fl_' if receiver_arm == 'left' else 'fr_')) or n == receiver_arm + '_camera' for n in names))
                    right_side = any((n.startswith((giver_arm + '_', 'fl_' if giver_arm == 'left' else 'fr_')) or n == giver_arm + '_camera' for n in names))
                    if left_side and right_side and any((np.linalg.norm(p.impulse) > 1e-05 for p in contact.points)):
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:905')
                    if env.mug.actor.name in names and any((n.startswith((receiver_arm + '_', 'fl_' if receiver_arm == 'left' else 'fr_')) and n not in (receiver_arm + '_tip_left', receiver_arm + '_tip_right', ('fl_' if receiver_arm == 'left' else 'fr_') + 'link7', ('fl_' if receiver_arm == 'left' else 'fr_') + 'link8') for n in names)) and any((np.linalg.norm(p.impulse) > 1e-05 for p in contact.points)):
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:908')
            env.scene.step = guarded_step
            stack = ExitStack()
            try:
                stack.enter_context(paired_planners(env, [(env.mug, giver_arm)]))
                adapter = getattr(env.robot, f'{receiver_arm}_planner')
                backend = getattr(adapter, '_m', None) or adapter._p
                allowed = backend.planner.planning_world.get_allowed_collision_matrix()
                for tip in (receiver_arm + '_tip_left', receiver_arm + '_tip_right'):
                    allowed.set_entry(convert_object_name(env.mug.actor), tip, True)
                if mug_receiver_kind in ('body', 'native', 'handle-upper-arc'):
                    emit_stage('end', left, 'present_mug', 'mug')
                    emit_stage('start', right, 'receive_mug', 'mug')
                if mug_receiver_kind == 'body':
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:938')
                elif mug_receiver_kind == 'native':
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:940')
                elif mug_receiver_kind == 'handle-upper-arc':
                    import transforms3d as t3d
                    rack_via = os.environ.get('MUG_HANDLE_RACK_VIA_ENTRY') == '1'
                    if rack_via:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:946')
                    section = _mug_section(env.mug, int(env.mug_id), handle=True)
                    cup = env.mug.get_pose().to_transformation_matrix()
                    point, jaw = (section[:3, 3], cup[:3, 1])
                    approach = cup[:3, 0].copy()
                    base = getattr(env.robot, f'{receiver_arm}_entity').find_link_by_name(receiver_arm + '_base').get_pose().p
                    if float(approach @ (point - base)) < 0:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:963')
                    outward = point - _mug_section(env.mug, int(env.mug_id), bottom=True)[:3, 3]
                    outward -= float(outward @ jaw) * jaw
                    camera_outward_flip = float(np.cross(approach, jaw) @ outward) < 0
                    if camera_outward_flip:
                        jaw = -jaw
                    if os.environ.get('MUG_HANDLE_GRASP_FLIP') == '1':
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:972')
                    rotation = np.column_stack((approach, jaw, np.cross(approach, jaw)))
                    insertion = float(os.environ.get('W2_GRASP_PAD_INSERTION', '0'))
                    if not 0 < insertion < 0.02:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:980')
                    insertion = float(os.environ.get('MUG_HANDLE_PAD_INSERTION', insertion))
                    if not 0 < insertion < 0.03:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:985')
                    target = point + insertion * approach
                    handle_pre = float(os.environ.get('MUG_HANDLE_PRE_DISTANCE', '.04'))
                    action = pair.grasp_at(receiver_arm, target, t3d.quaternions.mat2quat(rotation), distance=handle_pre)
                    env.mug_receiver_handle_arc_evidence = {'protocol': 'native-upper-handle-arc-vertical-pinch-v1', 'actual_Cup_world': cup.tolist(), 'arc_material_midpoint_world': point.tolist(), 'approach_world': approach.tolist(), 'closure_axis_world': jaw.tolist(), 'native_180_jaw_symmetry_camera_outward': camera_outward_flip, 'native_pad_insertion_m': insertion, 'empty_entry_opening': 0.22, 'closed_target': 0.0, 'material_gain_and_success_unchanged': True}
                    if rack_via:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1006')
                    else:
                        prefix = [*env.open_gripper(receiver_arm, pos=0.22)[1]]
                    pair.move(f'{receiver_arm}: reach native upper handle pre pose', (receiver_arm, [*prefix, action[1][0]]))
                    backend = getattr(env.robot, f'{receiver_arm}_planner')
                    backend = getattr(backend, '_p', None) or getattr(backend, '_m', None) or backend
                    previous_type = backend.planner_type
                    backend.planner_type = 'mplib_screw'
                    try:
                        pair.move(f'{receiver_arm}: straight entry over upper handle arc and close', (receiver_arm, list(action[1][1:])))
                    finally:
                        backend.planner_type = previous_type
                    env.mug_receiver_handle_arc_evidence['entry'] = 'native pre via RRT, final entry by mplib screw line'
                else:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1098')
            finally:
                env.scene.step = original_step
                stack.close()
                emit_stage('end', right, 'receive_mug', 'mug')
        else:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:833')
        if mug_airborne:
            forces = {f'{arm}_tip_{finger}': 0.0 for arm in (left, right) for finger in ('left', 'right')}
            arm_contact = False
            for contact in env.scene.get_contacts():
                names = [body.entity.name for body in contact.bodies]
                if any((name.startswith('left_') for name in names)) and any((name.startswith('right_') for name in names)) and any((float(np.linalg.norm(p.impulse)) > 1e-05 for p in contact.points)):
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1373')
                if env.mug.actor.name in names:
                    for finger in forces:
                        if finger in names:
                            forces[finger] += sum((float(np.linalg.norm(p.impulse)) for p in contact.points)) * 250
            print(f'MUG_AIRBORNE_RECEIVER_FORCES {forces} arm_contact={arm_contact}', flush=True)
            env.mug_transfer_evidence = {'before_giver_release': {'forces_N': forces, 'mug_xyz': env.mug.get_pose().p.tolist(), 'arm_contact': arm_contact, **mug_contact_evidence()}}
            if not env.plan_success or min(forces.values()) < 0.1 or arm_contact or (env.mug.get_pose().p[2] < rest_height + 0.02):
                env.plan_success = False
                return env.info
            if mug_distinct_receiver:
                from .motion import _clear_takeover
                env.scene.step = guarded_step
                try:
                    release_step = env.scene.step
                    release_trace = []

                    def trace_release():
                        try:
                            release_step()
                        finally:
                            release_trace.append({'relative_tick': len(release_trace) + 1, 'mug_world': env.mug.get_pose().to_transformation_matrix().tolist(), **mug_contact_evidence()})
                    if mug_record_giver_release:
                        env.mug_transfer_evidence['giver_release_trace'] = release_trace
                        env.scene.step = trace_release
                    try:
                        staged_move(left, 'release_mug', 'mug', env.open_gripper(left, pos=mug_giver_release_pos))
                    finally:
                        env.scene.step = release_step
                    receiver_forces = {f'{right}_tip_left': 0.0, f'{right}_tip_right': 0.0}
                    for contact in env.scene.get_contacts():
                        names = [body.entity.name for body in contact.bodies]
                        if env.mug.actor.name in names:
                            for finger in receiver_forces:
                                if finger in names:
                                    receiver_forces[finger] += sum((float(np.linalg.norm(p.impulse)) for p in contact.points)) * 250
                    print(f'MUG_RECEIVER_AFTER_RELEASE forces={receiver_forces} height={float(env.mug.get_pose().p[2])}', flush=True)
                    env.mug_transfer_evidence['after_giver_release'] = {'forces_N': receiver_forces, 'mug_xyz': env.mug.get_pose().p.tolist(), **mug_contact_evidence()}
                    if not env.plan_success or min(receiver_forces.values()) < 0.1 or env.mug.get_pose().p[2] < rest_height + 0.02:
                        env.plan_success = False
                        return env.info
                    emit_stage('start', left, 'withdraw', 'mug')
                    try:
                        if mug_giver_vertical_exit:
                            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1457')
                        else:
                            _clear_takeover(pair, giver=giver_arm)
                    finally:
                        emit_stage('end', left, 'withdraw', 'mug')
                finally:
                    env.scene.step = original_step
            else:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1400')
        if mug_post_handoff_lift:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1475')
        if mug_carry_x is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1503')
        if mug_airborne and mug_distinct_receiver:
            from .motion import _require_pinched_load
            _require_pinched_load(pair, rest_height + 0.02, arm=str(right))
            env.mug_handoff_success = True
            if mug_handoff_only:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1518')

        def finish_hanging():
            emit_stage('start', right, 'hang_mug', 'mug')
            if mug_measured_hang_goal is not None and env.plan_success:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1523')
            if os.environ.get('W2_YAM_MUG_UPRIGHT') == '1' and env.plan_success:
                import transforms3d as t3d
                current = env.mug.get_functional_point(0, 'pose').to_transformation_matrix()
                rack = env.rack.get_functional_point(0, 'pose').to_transformation_matrix()
                ee = np.asarray(env.get_arm_pose(right))
                matrix = np.eye(4)
                matrix[:3, :3] = t3d.quaternions.quat2mat(ee[3:])
                matrix[:3, 3] = ee[:3]
                targets = None
                inspected_native_FP_plans = None
                pivot = np.asarray(getattr(env.robot, f'get_{right}_tcp_pose')())[:3] if mug_hang_tool_pivot else None
                if mug_hang_tool_pivot:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1625')
                orientations = [{'reverse': False}, {'reverse': True}]
                orientations += [{'roll': angle} for angle in (0, np.pi / 4, -np.pi / 4, np.pi / 2, -np.pi / 2, np.pi)]
                if mug_swapped:
                    orientations += [{'roll': float(angle)} for angle in np.linspace(-np.pi, np.pi, 25)]
                    if os.environ.get('W2_MUG_CLOSEST_ROTATION') == '1':
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1641')
                if mug_hang_roll_deg is not None:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1665')
                if mug_hang_reverse is not None:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1667')
                if mug_receiver_kind == 'handle-upper-arc' and os.environ.get('MUG_HANDLE_NATIVE_FP_TWO_POLARITIES') == '1':
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1669')
                elif mug_receiver_kind == 'handle-upper-arc' and os.environ.get('MUG_HANDLE_NATIVE_FP_CANONICAL_ROLLS') == '1':
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1674')
                for orientation in orientations:
                    candidate, candidate_plans, last = ([], [], None)
                    transforms = mug_hang_transforms(current, rack, tool_pivot=pivot, preorient=not mug_hang_direct_approach, thread_depth=mug_hang_thread_depth, **orientation)
                    if mug_receiver_kind == 'handle-upper-arc' and os.environ.get('MUG_HANDLE_NATIVE_FP_TIP_FINAL') == '1':
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1704')
                    for waypoint, transform in enumerate(transforms):
                        placed = transform @ matrix
                        pose = placed[:3, 3].tolist() + t3d.quaternions.mat2quat(placed[:3, :3]).tolist()
                        plan = getattr(env.robot, f'{right}_plan_path')(pose, **{'last_qpos': last} if last is not None else {})
                        if mug_swapped and plan['status'] != 'Success':
                            print(f"MUG_SWAPPED_PLAN_FAIL orientation={orientation} waypoint={waypoint} target={pose[:3]} status={plan['status']}", flush=True)
                        if plan['status'] != 'Success':
                            break
                        candidate.append(transform @ current)
                        candidate_plans.append({key: value.copy() if isinstance(value, np.ndarray) else value for key, value in plan.items()})
                        last = plan['position'][-1]
                    else:
                        targets = candidate
                        inspected_native_FP_plans = candidate_plans
                        break
                    if mug_hang_allow_direct_final:
                        placed = transforms[-1] @ matrix
                        pose = placed[:3, 3].tolist() + t3d.quaternions.mat2quat(placed[:3, :3]).tolist()
                        for _ in range(max(1, int(os.environ.get('MUG_HANG_DIRECT_RETRIES', '1')))):
                            plan = getattr(env.robot, f'{right}_plan_path')(pose)
                            if plan['status'] == 'Success':
                                break
                        if plan['status'] == 'Success':
                            targets = [transforms[-1] @ current]
                            inspected_native_FP_plans = [plan]
                            break
                if targets is None:
                    env.plan_success = False
                    return env.info

                def move_handle(goal):
                    observed = env.mug.get_functional_point(0, 'pose').to_transformation_matrix()
                    tool = np.asarray(env.get_arm_pose(right))
                    tool_matrix = np.eye(4)
                    tool_matrix[:3, :3] = t3d.quaternions.quat2mat(tool[3:])
                    tool_matrix[:3, 3] = tool[:3]
                    placed = goal @ np.linalg.inv(observed) @ tool_matrix
                    motion = env.move_by_displacement(right)
                    motion[1][0].target_pose = placed[:3, 3].tolist() + t3d.quaternions.mat2quat(placed[:3, :3]).tolist()
                    label_place(motion, right)
                    env.move(motion)
                for index, goal in enumerate(targets):
                    if index == 0:
                        emit_stage('end', right, 'hang_mug', 'mug')
                        emit_stage('start', right, 'carry_mug', 'mug')
                    elif index == 1:
                        emit_stage('end', right, 'carry_mug', 'mug')
                        emit_stage('start', right, 'hang_mug', 'mug')
                    if len(targets) == 1 and mug_hang_allow_direct_final:
                        previous_step = env.scene.step
                        carrying = True

                        def step_to_thread(previous_step=previous_step, goal=goal):
                            nonlocal carrying
                            previous_step()
                            if carrying and np.linalg.norm(np.asarray(env.mug.get_functional_point(0))[:3] - goal[:3, 3]) <= 0.03:
                                emit_stage('end', right, 'carry_mug', 'mug')
                                emit_stage('start', right, 'hang_mug', 'mug')
                                carrying = False
                        env.scene.step = step_to_thread
                        try:
                            move_handle(goal)
                        finally:
                            env.scene.step = previous_step
                        if carrying and env.plan_success:
                            emit_stage('end', right, 'carry_mug', 'mug')
                            emit_stage('start', right, 'hang_mug', 'mug')
                    elif index == 0 and mug_receiver_kind == 'handle-upper-arc' and (os.environ.get('MUG_HANDLE_EXECUTE_INSPECTED_FP_PLAN') == '1') and inspected_native_FP_plans:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1823')
                    else:
                        move_handle(goal)
                    if not env.plan_success:
                        return env.info
                    if index == 0 and mug_giver_skip_home:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:1834')
                for correction in range(2):
                    observed = np.asarray(env.mug.get_functional_point(0))[:3]
                    error = float(np.linalg.norm(observed - targets[-1][:3, 3]))
                    if mug_skip_satisfied_hang_correction:
                        native_goal = bool(env.check_success())
                        evidence = {'correction_index': correction, 'position_error_m': error, 'native_goal': native_goal, 'skipped': native_goal, 'reason': 'native_goal_satisfied' if native_goal else 'native_goal_pending'}
                        if not hasattr(env, 'mug_hang_correction_checks'):
                            env.mug_hang_correction_checks = []
                        env.mug_hang_correction_checks.append(evidence)
                        print('MUG_HANG_CORRECTION ' + str(evidence), flush=True)
                        if native_goal:
                            break
                emit_stage('end', right, 'hang_mug', 'mug')
                staged_move(right, 'release_mug', 'mug', env.open_gripper(right))
                env.info['info'] = {'{A}': f'039_mug/base{env.mug_id}', '{B}': '040_rack/base0'}
                return env.info
        if mug_hang_live_world:
            from .grasp import paired_planners
            identity = list(env.get_arm_pose(right))
            before = getattr(env.robot, f'{right}_plan_path')(identity)
            with paired_planners(env, [(env.mug, str(right))]):
                after = getattr(env.robot, f'{right}_plan_path')(identity)
                env.mug_hang_frame_checks = {'same_current_virtual_pose': identity, 'original_planner_status': before['status'], 'live_world_planner_status': after['status']}
                print('MUG_HANG_FRAME_CHECK ' + str(env.mug_hang_frame_checks), flush=True)
                return finish_hanging()
    implementations = {'lift_pot': pot, 'stack_blocks_three': stack, 'place_object_basket': basket, 'scan_object': scan, 'hanging_mug': mug}
    if task in implementations:
        env.play_once = implementations[task]
        return 'yam-translation-v1'
