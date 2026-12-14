"""YAM expert motions for native tasks; keep the scene and success predicate intact."""
import os
import numpy as np

def install_yam_expert(env, task, *, mug_swapped=False, mug_airborne=False, mug_airborne_height=0.04, mug_airborne_x=0.0, mug_distinct_receiver=False, mug_turn_body=False, mug_receiver_kind='body', mug_present_x=0.08, mug_rim_offset=0.0, mug_staged_receiver=False, mug_present_y=-0.24, mug_receiver_tilt=None, mug_receiver_z=0.0, basket_early_grasp=False, mug_handoff_only=False, mug_carry_x=None, mug_carry_y=-0.2, mug_hang_tool_pivot=False, mug_post_handoff_lift=0.06, mug_hang_live_world=False, mug_hang_direct_approach=False, mug_reorient_receiver=False, mug_giver_vertical_exit=0.0, mug_giver_skip_home=False, mug_giver_carry_lookahead=False, mug_receiver_lower_retry=False, mug_giver_own_side_contact=False, mug_receiver_tilt_fallback=False, mug_receiver_jaw_flip=False, mug_receiver_low_first=False, mug_receiver_native_pad=False, mug_post_handoff_lift_fallback=False, mug_giver_release_pos=0.35, mug_record_giver_release=False, mug_hang_roll_deg=None, mug_hang_reverse=None, mug_hang_allow_direct_final=False, mug_hang_thread_depth=0.05, mug_skip_satisfied_hang_correction=False, mug_measured_hang_goal=None, mug_present_handle_heading_deg=None):
    from envs.utils import ArmTag

    def emit_stage(kind, arm, stage_id, object_id):
        callback = getattr(env, 'leftright_stage_callback', None)
        if callback is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:311')

    def staged_move(arm, stage_id, object_id, *motion):
        emit_stage('start', arm, stage_id, object_id)
        try:
            return env.move(*motion)
        finally:
            emit_stage('end', arm, stage_id, object_id)

    def label_place(motion, arm):
        for action in motion[1]:
            label = getattr(action, 'collection_label', None)
            if label is not None and str(arm) == 'left':
                from .labels import instruction, primitive_stage
                stage = primitive_stage(task, 'place_actor', 'move', label['object'], holding=True)
                label.update(helper='place_actor', subtask=stage, instruction=instruction(task, stage, label['object']))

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
        last = None
        assignments = []
        for (index, block) in enumerate((env.block1, env.block2, env.block3)):
            arm = ArmTag('left' if block.get_pose().p[0] < 0 else 'right')
            if last is not None and last != arm:
                env.move(env.back_to_origin(last))
            env.move(env.grasp_actor(block, arm, pre_grasp_dis=0.09))
            env.move(env.move_by_displacement(arm, z=0.12))
            target_z = 0.741 + env.table_z_bias + 0.025 + 0.05 * index
            translate_object(block, arm, [0, -0.13, max(float(block.get_pose().p[2]), target_z + 0.02)])
            translate_object(block, arm, [0, -0.13, target_z + 0.003])
            env.move(env.open_gripper(arm))
            if index < 2:
                env.move(env.move_by_displacement(arm, z=0.1))
            last = arm
            assignments.append(str(arm))
        env.info['info'] = {'{A}': 'red block', '{B}': 'green block', '{C}': 'blue block', '{a}': assignments[0], '{b}': assignments[1], '{c}': assignments[2]}
        return env.info

    def pot():
        from contextlib import nullcontext
        from .grasp_planning import vertical_planners
        (left, right) = (ArmTag('left'), ArmTag('right'))
        env.move(env.close_gripper(left, pos=0.5), env.close_gripper(right, pos=0.5))
        env.move(env.grasp_actor(env.pot, left, pre_grasp_dis=0.035, contact_point_id=0), env.grasp_actor(env.pot, right, pre_grasp_dis=0.035, contact_point_id=1))
        height = max(0.0, 0.88 - float(env.pot.get_pose().p[2]))
        steps = max(1, int(np.ceil(height / 0.02)))
        constrained = os.environ.get('W2_YAM_VERTICAL_LIFT') == '1' and env.plan_success
        with vertical_planners(env.robot, [left, right]) if constrained else nullcontext():
            if constrained:
                steps = 1
            for _ in range(steps):
                env.move(env.move_by_displacement(left, z=height / steps), env.move_by_displacement(right, z=height / steps))
                if not env.plan_success:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:462')
        env.info['info'] = {'{A}': f'{env.model_name}/base{env.model_id}'}
        return env.info

    def grasp_basket(arm):
        emit_stage('start', arm.opposite, 'grasp_basket', 'basket')
        grasp = env.grasp_actor(env.basket, arm.opposite, pre_grasp_dis=0.08)
        if os.environ.get('W2_YAM_BASKET_SIDE') == '1' and env.plan_success:
            from copy import deepcopy
            preshape = env.close_gripper(arm.opposite, pos=0.35)
            if (label := getattr(grasp[1][0], 'collection_label', None)):
                preshape[1][0].collection_label = deepcopy(label)
            env.move(preshape)
        if os.environ.get('W2_YAM_BASKET_FEEDBACK') == '1' and env.plan_success:
            import transforms3d as t3d
            before = env.basket.get_pose().to_transformation_matrix()
            env.move((grasp[0], grasp[1][:1]))
            if env.plan_success:
                contact = grasp[1][1]
                target = np.eye(4)
                target[:3, 3] = contact.target_pose[:3]
                target[:3, :3] = t3d.quaternions.quat2mat(contact.target_pose[3:])
                target = env.basket.get_pose().to_transformation_matrix() @ np.linalg.inv(before) @ target
                contact.target_pose = target[:3, 3].tolist() + t3d.quaternions.mat2quat(target[:3, :3]).tolist()
                env.move((grasp[0], [contact]))
                env.move((grasp[0], grasp[1][2:]))
        else:
            env.move(grasp)
        emit_stage('end', arm.opposite, 'grasp_basket', 'basket')

    def basket():
        from contextlib import ExitStack
        from .grasp_planning import vertical_planners
        arm = env.arm_tag
        if basket_early_grasp:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:503')
        staged_move(arm, 'grasp_object', 'object', env.grasp_actor(env.object, arm))
        staged_move(arm, 'carry_object', 'object', env.move_by_displacement(arm, z=0.15))
        openings = [np.asarray(env.basket.get_functional_point(i)).copy() for i in (0, 1)]
        target = min(openings, key=lambda p: p[1]).copy()
        target[2] = max(target[2] + 0.12, float(env.object.get_pose().p[2]))
        lower_after = os.environ.get('W2_YAM_BASKET_LOWER_AFTER_APPROACH') == '1'
        if os.environ.get('W2_YAM_BASKET_RELEASE_OFFSET') is not None and (not lower_after):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:515')
        emit_stage('start', arm, 'place_object', 'object')
        translate_object(env.object, arm, target[:3])
        if lower_after and env.plan_success:
            release_z = min(openings, key=lambda p: p[1])[2] + float(os.environ['W2_YAM_BASKET_RELEASE_OFFSET'])
            with vertical_planners(env.robot, [arm]):
                motion = env.move_by_displacement(arm, z=float(release_z - env.object.get_pose().p[2]))
                label_place(motion, arm)
                env.move(motion)
        emit_stage('end', arm, 'place_object', 'object')
        staged_move(arm, 'release_object', 'object', env.open_gripper(arm))
        if lower_after and env.plan_success:
            with vertical_planners(env.robot, [arm]):
                env.move(env.move_by_displacement(arm, z=0.08))
        staged_move(arm, 'withdraw', 'object', env.back_to_origin(arm))
        if not basket_early_grasp:
            grasp_basket(arm)
        if os.environ.get('W2_YAM_VERTICAL_LIFT') == '1' and env.plan_success:
            with ExitStack() as restore:
                restore.enter_context(vertical_planners(env.robot, [arm.opposite]))
                factor = float(os.environ.get('W2_YAM_BASKET_LIFT_RATE', '1'))
                if factor > 1:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:538')
                staged_move(arm.opposite, 'lift_basket', 'basket', env.move_by_displacement(arm.opposite, z=0.05))
        else:
            staged_move(arm.opposite, 'lift_basket', 'basket', env.move_by_displacement(arm.opposite, x=0.05 if arm.opposite == 'right' else -0.05, z=0.05))
        env.info['info'] = {'{A}': f'{env.object_name}/base{env.object_id}', '{B}': f'{env.basket_name}/base{env.basket_id}', '{a}': str(arm), '{b}': str(arm.opposite)}
        return env.info

    def scan():
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:572')

    def mug():
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): yam_expert.py:744')
    implementations = {'lift_pot': pot, 'stack_blocks_three': stack, 'place_object_basket': basket, 'scan_object': scan, 'hanging_mug': mug}
    if task in implementations:
        env.play_once = implementations[task]
        return 'yam-translation-v1'
