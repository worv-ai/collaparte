"""Validate native grasp candidates through the approach and final grasp point."""
import json
import os
from contextlib import ExitStack, contextmanager, nullcontext
import numpy as np

def live_planning_world(scene, entity):
    """Use the robot base frame consistently for links, attachments and obstacles."""
    from mplib.sapien_utils import SapienPlanningWorld, conversion
    from mplib.sapien_utils.conversion import convert_object_name

    class ScaledWorld(SapienPlanningWorld):

        def __init__(self):
            self.world_to_base = conversion.Pose(entity.root_pose).inv()
            super().__init__(scene, [entity])
            self.update_from_simulation()

        def update_from_simulation(self, *, update_attached_object=True):
            for articulation in scene.get_all_articulations():
                model = self.get_articulation(convert_object_name(articulation))
                model.set_base_pose(self.world_to_base * conversion.Pose(articulation.root_pose))
                model.set_qpos(articulation.qpos, full=True)
            for actor in scene.get_all_actors():
                name = convert_object_name(actor)
                pose = self.world_to_base * conversion.Pose(actor.pose)
                if self.get_attached_object(name):
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:34')
                elif (obj := self.get_object(name)):
                    self.add_object(conversion.FCLObject(name, pose, obj.shapes, obj.shape_poses))
                else:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:40')

        @staticmethod
        def convert_physx_component(component):
            shapes = component.collision_shapes
            if not any((not np.allclose(getattr(shape, 'scale', 1), 1) for shape in shapes)):
                return SapienPlanningWorld.convert_physx_component(component)
            if not all((isinstance(shape, conversion.PhysxCollisionShapeConvexMesh) for shape in shapes)):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:51')
            geometry = [conversion.CollisionObject(conversion.Convex(vertices=np.asarray(shape.vertices) * np.asarray(shape.scale), faces=shape.triangles)) for shape in shapes]
            name = component.name if isinstance(component, conversion.PhysxArticulationLinkComponent) else convert_object_name(component.entity)
            return conversion.FCLObject(name, component.entity.pose, geometry, [conversion.Pose(shape.local_pose) for shape in shapes])
    return ScaledWorld()

def grasp_body_penetration(env, actor, arm):
    """Measure endpoint body penetration in a separate planning world."""
    from mplib.collision_detection import fcl
    from mplib.sapien_utils import SapienPlanner
    from mplib.sapien_utils.conversion import convert_object_name
    adapter = getattr(env.robot, f'{arm}_planner')
    backend = getattr(adapter, '_m', None) or adapter._p
    planner = SapienPlanner(live_planning_world(env.scene, adapter._entity), backend.planner.move_group)
    object_name = convert_object_name(actor.actor)
    fingertips = {f'{arm}_tip_left', f'{arm}_tip_right'}
    request = fcl.CollisionRequest(num_max_contacts=100, enable_contact=True)

    def measure(qpos):
        collisions = planner.check_for_collision(lambda : planner.planning_world.check_robot_collision(request), adapter._full_qpos(qpos))
        return max((float(point.penetration_depth) for collision in collisions if object_name in (collision.object_name1, collision.object_name2) if any((name.startswith(f'{arm}_') and name not in fingertips for name in (collision.link_name1, collision.link_name2))) for point in collision.res.get_contacts()), default=0.0)
    return measure

@contextmanager
def vertical_planners(robot, arms):
    """Keep tool rotation and base-frame XY, with no unconstrained fallback."""
    with ExitStack() as restore:
        for arm in arms:
            adapter = getattr(robot, f'{arm}_planner')
            if not hasattr(adapter, '_c'):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:205')
            from curobo.rollout.cost.pose_cost import PoseCostMetric
            generator = adapter._c.motion_gen
            original = generator.plan_single

            def vertical(start, goal, config, *args, _plan=original, _gen=generator, **kwargs):
                config.pose_cost_metric = PoseCostMetric(hold_partial_pose=True, hold_vec_weight=_gen.tensor_args.to_device([1, 1, 1, 1, 1, 0]), project_to_goal_frame=False)
                result = _plan(start, goal, config, *args, **kwargs)
                if not result.success.item():
                    print(f'YAM_VERTICAL_PLAN {result.status}', flush=True)
                return result

            def strict(now, target, constraint_pose=None, arms_tag=None, _adapter=adapter, **kwargs):
                return _adapter._curobo(now, target, constraint_pose, arms_tag)
            restore.callback(setattr, generator, 'plan_single', original)
            restore.callback(setattr, adapter, 'plan_path', adapter.plan_path)
            (generator.plan_single, adapter.plan_path) = (vertical, strict)
        yield

def reachable_pregrasp(robot, candidates, arm, distance, audit, lift_distance=0.0, carry_delta=None, placement_transforms=(), lift_cartesian=False, approach_plans=None, body_penetration=None, skip_feasible=0):
    """Keep native candidates/collisions, but check each approach from its own endpoint."""
    if skip_feasible < 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:253')
    for (index, candidate) in enumerate(candidates):
        plans = getattr(robot, f'{arm}_plan_multi_path')([candidate])
        if plans['status'][0] != 'Success':
            continue
        pose = np.asarray(candidate, dtype=float).copy()
        (w, x, y, z) = pose[3:] / np.linalg.norm(pose[3:])
        pose[:3] += distance * np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
        result = getattr(robot, f'{arm}_plan_path')(pose.tolist(), last_qpos=plans['position'][0][-1], constraint_pose=[1, 1, 1, 0, 0, 0])
        audit.append({'arm': str(arm), 'candidate': index, 'approach_rows': len(plans['position'][0]), 'grasp_status': result['status']})
        if result['status'] == 'Success':
            if body_penetration is not None:
                depth = body_penetration(result['position'][-1])
                audit[-1]['body_penetration_m'] = depth
                if depth > 0.002:
                    continue
            if lift_distance:
                lifted = pose.copy()
                lifted[2] += lift_distance
                with vertical_planners(robot, [arm]) if lift_cartesian else nullcontext():
                    lift = getattr(robot, f'{arm}_plan_path')(lifted.tolist(), last_qpos=result['position'][-1])
                audit[-1]['lift_status'] = lift['status']
                if lift['status'] != 'Success':
                    continue
            if carry_delta is not None:
                carried = pose.copy()
                carried[:3] += np.asarray(carry_delta)
                carry = getattr(robot, f'{arm}_plan_path')(carried.tolist(), last_qpos=(lift if lift_distance else result)['position'][-1])
                audit[-1]['carry_status'] = carry['status']
                if carry['status'] != 'Success':
                    continue
            if placement_transforms:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:301')
            if skip_feasible:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:317')
            if approach_plans is not None:
                approach_plans[tuple(candidate)] = {key: value[0] for (key, value) in plans.items()}
            return candidate
    return None

def install_grasp_validation(env, task=None):
    """Reuse native contact-point ranking; opt-in per environment during verification."""
    (original_grasp, original_best) = (env.choose_grasp_pose, env.choose_best_pose)
    env.grasp_validation = []

    def grasp(actor, arm_tag, pre_dis=0.1, target_dis=0, contact_point_id=None):
        if not env.need_plan or not env.plan_success:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:332')
        insertion = os.environ.get('W2_GRASP_PAD_INSERTION', '0')
        if task == 'place_object_basket' and actor is env.basket:
            insertion = os.environ.get('W2_YAM_BASKET_INSERTION', insertion)
        target_dis -= float(insertion)
        lift_distance = {'lift_pot': 0.88, 'grab_roller': 0.85}.get(task)
        if lift_distance is not None:
            lift_distance = max(0.0, lift_distance - float(actor.get_pose().p[2]))
        else:
            lift_distance = {'stack_blocks_three': 0.12, 'scan_object': 0.1, 'place_object_basket': 0.15, 'hanging_mug': 0.1}.get(task, 0.1)
            if task == 'place_object_basket' and actor is env.basket:
                lift_distance = 0.05
            if task == 'hanging_mug':
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:354')
        lift_distance += 0.01
        carry_delta = None
        placement_transforms = []
        if task == 'hanging_mug' and arm_tag == 'right' and (getattr(env, 'mug_giver_carry_target', None) is not None):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:362')
        if task == 'scan_object' and actor is env.object and (os.environ.get('W2_GRASP_TASK_GOAL') == '1'):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:367')
        if task == 'hanging_mug' and arm_tag == 'right' and (carry_delta is None) and (os.environ.get('W2_GRASP_TASK_GOAL') == '1'):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:370')
        if task == 'place_object_basket' and actor is env.object:
            destination = min((np.asarray(env.basket.get_functional_point(i)[:3]).copy() for i in (0, 1)), key=lambda p: p[1])
            destination[2] = max(destination[2] + 0.12, float(actor.get_pose().p[2]) + 0.15)
            if os.environ.get('W2_YAM_BASKET_RELEASE_OFFSET') is not None and os.environ.get('W2_YAM_BASKET_LOWER_AFTER_APPROACH') != '1':
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:394')
            carry_delta = destination - actor.get_pose().p
        basket_side = task == 'place_object_basket' and actor is env.basket and (os.environ.get('W2_YAM_BASKET_SIDE') == '1')
        reuse_approach = task == 'place_object_basket' and actor is env.basket and (os.environ.get('W2_GRASP_ROLL_QUARTER') == '1' or basket_side)
        approach_plans = {} if reuse_approach else None
        body_penetration = grasp_body_penetration(env, actor, arm_tag) if basket_side else None

        def best(res_pose, center_pose, arm_tag=None):
            candidates = env.robot.create_target_pose_list(res_pose, center_pose, arm_tag)
            if task == 'scan_object' and actor is env.object and (os.environ.get('W2_YAM_OBJECT_WIDTH') == '1'):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:417')
            if basket_side:
                import transforms3d as t3d
                candidates = []
                side = 1.0 if arm_tag == 'left' else -1.0
                for pitch in (0, np.pi / 6, np.pi / 4, np.pi / 3):
                    for yaw in (np.pi / 2, np.pi / 4, 0, -np.pi / 4, -np.pi / 2):
                        horizontal = np.array([side * np.cos(yaw), np.sin(yaw), 0])
                        approach = horizontal * np.cos(pitch) - np.array([0, 0, np.sin(pitch)])
                        position = np.asarray(center_pose[:3]) - (0.12 + pre_dis) * approach
                        for sign in (-1, 1):
                            closing = sign * (horizontal * np.sin(pitch) + np.array([0, 0, np.cos(pitch)]))
                            rotation = np.column_stack([approach, closing, np.cross(approach, closing)])
                            candidates.append(position.tolist() + t3d.quaternions.mat2quat(rotation).tolist())
            quarter = os.environ.get('W2_GRASP_ROLL_QUARTER') == '1' and (task == 'lift_pot' or (task == 'place_object_basket' and actor is env.basket)) and (not basket_side)
            if quarter:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:464')
            if os.environ.get('W2_GRASP_ROLL_SYMMETRY') == '1' and (not quarter):
                rolled = []
                for candidate in candidates:
                    (w, x, y, z) = candidate[3:]
                    rolled.append(list(candidate[:3]) + [-x, w, z, -y])
                candidates = list(candidates) + rolled
            return reachable_pregrasp(env.robot, candidates, arm_tag, pre_dis - target_dis, env.grasp_validation, lift_distance=lift_distance, carry_delta=carry_delta, placement_transforms=placement_transforms, lift_cartesian=(task == 'lift_pot' or (task == 'place_object_basket' and actor is env.basket)) and os.environ.get('W2_YAM_VERTICAL_LIFT') == '1', approach_plans=approach_plans, body_penetration=body_penetration, skip_feasible=int(os.environ.get(f'W2_MUG_{str(arm_tag).upper()}_SKIP_FEASIBLE', '0')) if task == 'hanging_mug' else 0)
        env.choose_best_pose = best
        start = len(env.grasp_validation)
        try:
            poses = original_grasp(actor, arm_tag, pre_dis, target_dis, contact_point_id)
            if reuse_approach and poses[0] is not None:
                pre = tuple(poses[0])
                entity = getattr(env.robot, f'{arm_tag}_entity')
                initial = entity.get_qpos().copy()
                name = f'{arm_tag}_plan_path'
                original_plan = getattr(env.robot, name)

                def planned_approach(target, *args, **kwargs):
                    setattr(env.robot, name, original_plan)
                    if not args and kwargs.get('last_qpos') is None and np.allclose(target, pre, atol=1e-08, rtol=0) and np.array_equal(entity.get_qpos(), initial):
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:518')
                    return original_plan(target, *args, **kwargs)
                setattr(env.robot, name, planned_approach)
            return poses
        finally:
            env.choose_best_pose = original_best
            print('YAM_GRASP_VALIDATION ' + json.dumps(env.grasp_validation[start:]), flush=True)
    env.choose_grasp_pose = grasp
    if os.environ.get('W2_YAM_GRIP_SETTLE') == '1':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:535')
