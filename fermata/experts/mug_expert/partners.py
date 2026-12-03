
import numpy as np

class ProtocolFailure(RuntimeError):
    """A required physical or planning condition did not hold."""

class Pair:

    def __init__(self, env, record):
        self.env, self.record = (env, record)
        self.rest = {id(x['handle']): x['handle'].get_pose() for x in record.ctx['objects']}
        self.rest_bottom = {id(x['handle']): float(x['handle'].get_functional_point(0)[2]) for x in record.ctx['objects']} if record.task in ('handover_block', 'stack_blocks_three') else {}

    def move(self, label, *actions):
        self.record.stage = label
        self.record.event(label, commands=[{'arm': str(arm), 'action': step.action, 'target_pose': None if step.target_pose is None else list(map(float, step.target_pose)), 'target_gripper_pos': None if step.target_gripper_pos is None else float(step.target_gripper_pos)} for arm, steps in actions for step in steps])
        self.env.move(*actions)
        if not self.env.plan_success:
            raise ProtocolFailure(f'motion planning failed: {label}')

    def grasp(self, arm, obj, contacts=None, distance=0.07, offset=0):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): partners.py:65')

    def shift(self, arm, **kwargs):
        return self.env.move_by_displacement(arm, **kwargs)

    def grasp_at(self, arm, point, quaternion, distance=0.05):
        import transforms3d as t3d
        from envs.utils import Action
        direction = t3d.quaternions.quat2mat(quaternion)[:, 0]
        poses = [(np.array(point) - distance * direction).tolist() + list(quaternion) for distance in (0.12 + distance, 0.12)]
        return (arm, [Action(arm, 'move', target_pose=pose) for pose in poses] + [Action(arm, 'close', target_gripper_pos=0.0)])

    def contact(self, arm, obj):
        from .context import scan_contacts
        ctx = self.record.ctx
        index = next((item['idx'] for item in ctx['objects'] if item['handle'] is obj))
        return index in scan_contacts(self.env, ctx)[f'{arm}_touch_objs']

    def require_contact(self, arm, obj):
        if not self.contact(arm, obj):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): partners.py:192')

    def release(self, arm, label=None):
        self.move(label or f'{arm}: release', self.env.open_gripper(arm))

    def home(self, arm):
        self.move(f'{arm}: clear partner workspace', self.env.back_to_origin(arm))

    def approach(self, arm, obj, contacts=None):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): partners.py:224')
