"""Opt-in instantaneous physical completion checks, in addition to native goals."""
from collections import defaultdict
import numpy as np
from .roller_success import MIN_FINGER_FORCE_N
PROTOCOL = 'physical-completion-v1'
LIFT_PROTOCOL = 'physical-completion-v2'
from .tasks_compat import ASSEMBLY_TASKS, TASK_OBJECTS
ASSEMBLY_TASKS = frozenset(ASSEMBLY_TASKS)

class PhysicalCompletion:
    """A native-goal guard with per-task contact requirements and audit evidence."""

    def __init__(self, env, ctx, *, protocol=PROTOCOL):
        if protocol not in (PROTOCOL, LIFT_PROTOCOL):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:55')
        self.protocol = protocol
        (self.env, self.ctx, self.task) = (env, ctx, ctx['task'])
        self.checks = self.native_checks = 0
        self.first_native = self.successful = self.last = None
        self.assembly_monitor = None
        if self.task in ASSEMBLY_TASKS:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:62')
        from .runner import _entity_ids
        if self.task not in TASK_OBJECTS:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:70')
        self.fingers = {side: set(ctx[f'{side}_finger_links']) for side in ('left', 'right')}
        if any((len(names) != 2 for names in self.fingers.values())):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:73')
        self.robot_links = set(ctx['left_links']) | set(ctx['right_links'])
        self.arm_links = {side: set(ctx[side + '_links']) for side in ('left', 'right')}
        self.dt = float(ctx['dt'])
        self.force_eps = float(ctx['cfg']['force_eps'])
        if not np.isfinite(self.dt) or self.dt <= 0 or (not np.isfinite(self.force_eps)) or (self.force_eps <= 0):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:79')
        handles = {name: getattr(env, name) for name in TASK_OBJECTS[self.task]}
        self.bottles = []
        if self.task == 'put_bottles_dustbin':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:83')
        self.ids = {label: _entity_ids(handle) for (label, handle) in handles.items()}
        if any((not ids for ids in self.ids.values())):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:89')
        self.labels = {}
        for (label, ids) in self.ids.items():
            for entity_id in ids:
                if entity_id in self.labels:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:94')
                self.labels[entity_id] = label
        self.receiver = str(env.handover_arm_tag) if self.task == 'handover_mic' else None
        if self.receiver is not None and self.receiver not in self.fingers:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:98')

    def observe(self):
        """Read the current contact manifold once; missing/nonfinite evidence fails loudly."""
        if self.assembly_monitor is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:103')
        finger_forces = {label: {side: defaultdict(float) for side in self.fingers} for label in self.ids}
        robot_contact = dict.fromkeys(self.ids, False)
        robot_contact_by_arm = {label: dict.fromkeys(self.arm_links, False) for label in self.ids}
        neighbors = {label: set() for label in self.ids}
        pairs = defaultdict(float)
        for contact in self.env.scene.get_contacts():
            entities = [body.entity for body in contact.bodies]
            if len(entities) != 2:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:124')
            labels = [self.labels.get(entity.per_scene_id) for entity in entities]
            if not any((label is not None for label in labels)):
                continue
            impulse = np.zeros(3)
            for point in contact.points:
                impulse += np.asarray(point.impulse, dtype=float)
            if not np.isfinite(impulse).all():
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:132')
            force = float(np.linalg.norm(impulse) / self.dt)
            if force < self.force_eps:
                continue
            if labels[0] == labels[1]:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:137')
            if all((label is not None for label in labels)):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:139')
            for (index, label) in enumerate(labels):
                if label is None:
                    continue
                other = entities[1 - index]
                if other.name in self.robot_links:
                    robot_contact[label] = True
                    for (side, names) in self.arm_links.items():
                        if other.name in names:
                            robot_contact_by_arm[label][side] = True
                    for (side, names) in self.fingers.items():
                        if other.name in names:
                            finger_forces[label][side][other.name] += force
                else:
                    neighbors[label].add(labels[1 - index] or f'entity:{other.per_scene_id}')
        return {'objects': {label: {'finger_force_N': {side: {name: float(finger_forces[label][side][name]) for name in sorted(names)} for (side, names) in self.fingers.items()}, 'robot_contact': robot_contact[label], 'robot_contact_by_arm': robot_contact_by_arm[label], 'nonrobot_neighbors': sorted(neighbors[label])} for label in self.ids}, 'object_contact_force_N': dict(sorted(pairs.items()))}

    def requirements(self, evidence):
        if self.assembly_monitor is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:172')
        (objects, _pairs) = (evidence['objects'], evidence['object_contact_force_N'])

        def grasp(label, side):
            return all((objects[label]['finger_force_N'][side][name] >= MIN_FINGER_FORCE_N for name in self.fingers[side]))

        def contact(a, b):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:189')
        if self.task in ('lift_pot', 'grab_roller'):
            obj = 'pot' if self.task == 'lift_pot' else 'roller'
            return {'left_object_grasp': grasp(obj, 'left'), 'right_object_grasp': grasp(obj, 'right'), 'no_nonrobot_support': not objects[obj]['nonrobot_neighbors']}

    def update(self, native, evidence=None, *, physics_tick=None):
        self.checks += 1
        if not native:
            return False
        self.native_checks += 1
        if evidence is None:
            evidence = self.observe()
        checks = self.requirements(evidence)
        success = bool(all(checks.values()))
        self.last = {'native': True, 'success': success, 'physics_tick': physics_tick, 'requirements': checks, **evidence}
        if self.first_native is None:
            self.first_native = self.last
        if success and self.successful is None:
            self.successful = self.last
        return success

    def __call__(self, native):
        if self.protocol == LIFT_PROTOCOL and self.task == 'lift_pot':
            self.checks += 1
            self.native_checks += bool(native)
            pose = self.env.pot.get_pose()
            q = np.asarray(pose.q, dtype=float)
            upright = 1 - 2 * (q[1] ** 2 + q[2] ** 2)
            geometry = {'height_m': float(pose.p[2]), 'upright_dot': float(upright)}
            goals = {'height_above_0_82m': geometry['height_m'] > 0.82, 'upright_above_0_8': geometry['upright_dot'] > 0.8}
            if not all(goals.values()):
                return False
            evidence = self.observe()
            checks = {**goals, **self.requirements(evidence)}
            success = bool(all(checks.values()))
            self.last = {'native': bool(native), 'success': success, 'physics_tick': getattr(self.env.scene, 'steps', None), 'geometry': geometry, 'requirements': checks, **evidence}
            if native and self.first_native is None:
                self.first_native = self.last
            if success and self.successful is None:
                self.successful = self.last
            return success
        return self.update(native, physics_tick=getattr(self.env.scene, 'steps', None))

    def summary(self):
        if self.protocol == LIFT_PROTOCOL and self.task == 'lift_pot':
            return {'protocol': self.protocol, 'task': self.task, 'native_goal_required': False, 'goal': 'height > 0.82m, upright dot > 0.8, bilateral finger grasp, no nonrobot support', 'tcp_distance_required': False, 'min_finger_force_N': MIN_FINGER_FORCE_N, 'contact_noise_threshold_N': self.force_eps, 'checks': self.checks, 'native_checks': self.native_checks, 'successful': self.successful, 'last_goal': self.last}
        if self.assembly_monitor is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physical_success.py:314')
        return {'protocol': self.protocol, 'task': self.task, 'native_goal_required': True, 'min_finger_force_N': MIN_FINGER_FORCE_N, 'contact_noise_threshold_N': self.force_eps, 'support_semantics': 'measured contact relation only; gravity support and long-term stability unverified', 'receiver': self.receiver, 'entity_ids': {label: sorted(ids) for (label, ids) in self.ids.items()}, 'checks': self.checks, 'native_checks': self.native_checks, 'first_native': self.first_native, 'successful': self.successful, 'last_native': self.last}
