"""Validate native grasp candidates through the approach and final grasp point."""
import json
import os
from contextlib import ExitStack, contextmanager, nullcontext
import numpy as np

def live_planning_world(scene, entity):
    """Use the robot base frame consistently for links, attachments and obstacles.

    This MPLib version reports attached-link poses in the articulation's base
    frame even when its root is translated/rotated. Keeping the planning root
    at identity avoids mixing that frame with SAPIEN world coordinates.
    """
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
                if (body := self.get_attached_object(name)):
                    if update_attached_object:
                        body.pose = body.get_attached_link_global_pose().inv() * pose
                    body.update_pose()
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
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:73')

@contextmanager
def paired_planners(env, held):
    """Plan transport against both live arms and their held objects.

    Attachments exist only in MPLib's collision model, never in SAPIEN physics.
    """
    from mplib.sapien_utils import SapienPlanner
    from mplib.sapien_utils.conversion import Pose, convert_object_name
    with ExitStack() as restore:
        for arm in ('left', 'right'):
            adapter = getattr(env.robot, f'{arm}_planner')
            backend = getattr(adapter, '_m', None) or adapter._p
            previous = backend.planner
            planner = SapienPlanner(live_planning_world(env.scene, adapter._entity), previous.move_group)
            if os.environ.get('W2_YAM_PLAN_DEBUG') == '1':
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:128')
            restore.callback(setattr, backend, 'planner', previous)
            backend.planner = planner
            world = planner.planning_world
            world.update_from_simulation()
            for actor, holder in held:
                name = convert_object_name(actor.actor)
                entity = getattr(env.robot, f'{holder}_entity')
                world.attach_object(name, convert_object_name(entity), planner.link_name_2_idx[f'{holder}_tool'], [f'{holder}_tip_left', f'{holder}_tip_right'])
                restore.callback(world.detach_object, name)
            collisions = planner.check_for_self_collision(adapter._entity.get_qpos()) + planner.check_for_env_collision(adapter._entity.get_qpos())
            print('YAM_WORLD_START ' + json.dumps({'arm': arm, 'collisions': [{key: getattr(collision, key, None) for key in ('object_name1', 'object_name2', 'link_name1', 'link_name2')} for collision in collisions]}), flush=True)

            def plan(now, target, constraint_pose=None, arms_tag=None, _adapter=adapter, _world=world, _backend=backend, _arm=arm, **kwargs):
                _world.update_from_simulation()
                _adapter.rrt_calls += 1
                local_target = _world.world_to_base * Pose(target)
                result = _backend.plan_pose(_adapter._full_qpos(now), local_target, arms_tag=arms_tag or _arm, try_times=2, log=False)
                result['planner'] = 'mplib_live_world'
                print(f"YAM_PARTNER_PLAN {result.get('status')} {result.get('error', '')}", flush=True)
                return result
            restore.callback(setattr, adapter, 'plan_path', adapter.plan_path)
            adapter.plan_path = plan
        yield

@contextmanager
def vertical_planners(robot, arms):
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:200')

def reachable_pregrasp(robot, candidates, arm, distance, audit, lift_distance=0.0, carry_delta=None, placement_transforms=(), lift_cartesian=False, approach_plans=None, body_penetration=None, skip_feasible=0):
    """Keep native candidates/collisions, but check each approach from its own endpoint."""
    if skip_feasible < 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:253')
    for index, candidate in enumerate(candidates):
        plans = getattr(robot, f'{arm}_plan_multi_path')([candidate])
        if plans['status'][0] != 'Success':
            continue
        pose = np.asarray(candidate, dtype=float).copy()
        w, x, y, z = pose[3:] / np.linalg.norm(pose[3:])
        pose[:3] += distance * np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
        result = getattr(robot, f'{arm}_plan_path')(pose.tolist(), last_qpos=plans['position'][0][-1], constraint_pose=[1, 1, 1, 0, 0, 0])
        audit.append({'arm': str(arm), 'candidate': index, 'approach_rows': len(plans['position'][0]), 'grasp_status': result['status']})
        if result['status'] == 'Success':
            if body_penetration is not None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:276')
            if lift_distance:
                lifted = pose.copy()
                lifted[2] += lift_distance
                with vertical_planners(robot, [arm]) if lift_cartesian else nullcontext():
                    lift = getattr(robot, f'{arm}_plan_path')(lifted.tolist(), last_qpos=result['position'][-1])
                audit[-1]['lift_status'] = lift['status']
                if lift['status'] != 'Success':
                    continue
            if carry_delta is not None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:292')
            if placement_transforms:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:301')
            if skip_feasible:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:317')
            if approach_plans is not None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:320')
            return candidate

def install_grasp_validation(env, task=None):
    """Reuse native contact-point ranking; opt-in per environment during verification."""
    original_grasp, original_best = (env.choose_grasp_pose, env.choose_best_pose)
    env.grasp_validation = []

    def grasp(actor, arm_tag, pre_dis=0.1, target_dis=0, contact_point_id=None):
        if not env.need_plan or not env.plan_success:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:332')
        insertion = os.environ.get('W2_GRASP_PAD_INSERTION', '0')
        if task == 'place_object_basket' and actor is env.basket:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:337')
        target_dis -= float(insertion)
        lift_setting = os.environ.get('W2_GRASP_LIFT_HEIGHT', '0')
        if lift_setting == 'task':
            lift_distance = {'lift_pot': 0.88, 'grab_roller': 0.85}.get(task)
            if lift_distance is not None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:343')
            else:
                lift_distance = {'stack_blocks_three': 0.12, 'scan_object': 0.1, 'place_object_basket': 0.15, 'hanging_mug': 0.1}.get(task, 0.1)
                if task == 'place_object_basket' and actor is env.basket:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:352')
                if task == 'hanging_mug':
                    lift_distance = 0.04 if arm_tag == 'left' else 0.06
            lift_distance += 0.01
        else:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:341')
        carry_delta = None
        placement_transforms = []
        if task == 'hanging_mug' and arm_tag == 'right' and (getattr(env, 'mug_giver_carry_target', None) is not None):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:362')
        if task == 'scan_object' and actor is env.object and (os.environ.get('W2_GRASP_TASK_GOAL') == '1'):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:367')
        if task == 'hanging_mug' and arm_tag == 'right' and (carry_delta is None) and (os.environ.get('W2_GRASP_TASK_GOAL') == '1'):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:370')
        if task == 'place_object_basket' and actor is env.object:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:387')
        basket_side = task == 'place_object_basket' and actor is env.basket and (os.environ.get('W2_YAM_BASKET_SIDE') == '1')
        reuse_approach = task == 'place_object_basket' and actor is env.basket and (os.environ.get('W2_GRASP_ROLL_QUARTER') == '1' or basket_side)
        approach_plans = {} if reuse_approach else None
        body_penetration = grasp_body_penetration(env, actor, arm_tag) if basket_side else None

        def best(res_pose, center_pose, arm_tag=None):
            candidates = env.robot.create_target_pose_list(res_pose, center_pose, arm_tag)
            if task == 'scan_object' and actor is env.object and (os.environ.get('W2_YAM_OBJECT_WIDTH') == '1'):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:417')
            if basket_side:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:442')
            quarter = os.environ.get('W2_GRASP_ROLL_QUARTER') == '1' and (task == 'lift_pot' or (task == 'place_object_basket' and actor is env.basket)) and (not basket_side)
            if quarter:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:464')
            if os.environ.get('W2_GRASP_ROLL_SYMMETRY') == '1' and (not quarter):
                rolled = []
                for candidate in candidates:
                    w, x, y, z = candidate[3:]
                    rolled.append(list(candidate[:3]) + [-x, w, z, -y])
                candidates = list(candidates) + rolled
            return reachable_pregrasp(env.robot, candidates, arm_tag, pre_dis - target_dis, env.grasp_validation, lift_distance=lift_distance, carry_delta=carry_delta, placement_transforms=placement_transforms, lift_cartesian=(task == 'lift_pot' or (task == 'place_object_basket' and actor is env.basket)) and os.environ.get('W2_YAM_VERTICAL_LIFT') == '1', approach_plans=approach_plans, body_penetration=body_penetration, skip_feasible=int(os.environ.get(f'W2_MUG_{str(arm_tag).upper()}_SKIP_FEASIBLE', '0')) if task == 'hanging_mug' else 0)
        env.choose_best_pose = best
        start = len(env.grasp_validation)
        try:
            poses = original_grasp(actor, arm_tag, pre_dis, target_dis, contact_point_id)
            if reuse_approach and poses[0] is not None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:505')
            return poses
        finally:
            env.choose_best_pose = original_best
            print('YAM_GRASP_VALIDATION ' + json.dumps(env.grasp_validation[start:]), flush=True)
    env.choose_grasp_pose = grasp
    if os.environ.get('W2_YAM_GRIP_SETTLE') == '1':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): grasp_planning.py:535')
