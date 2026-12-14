"""Planning worlds for the two arms (mplib), built from the live scene."""
from __future__ import annotations

import json
import os
from contextlib import ExitStack, contextmanager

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
