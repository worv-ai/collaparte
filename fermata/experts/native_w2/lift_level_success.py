"""Opt-in measurements of levelness throughout an observed lift interval."""
import math
from dataclasses import asdict, dataclass
PROTOCOL = 'lift-interval-levelness-diagnostic-v1'
CONTRACTS = {'lift_pot': {'object': 'pot', 'axis': 'local +Z versus world +Z', 'source': 'physical_success.py: physical-completion-v2 upright_dot', 'calibration': 'Limit origin/status is supplied by the explicit profile; actual-pose interval measurement', 'official_profile_enabled': False}, 'grab_roller': {'object': 'roller', 'axis': 'unoriented long axis versus world horizontal plane', 'model_local_axes': {0: (0.0, 0.0, 1.0), 2: (1.0, 0.0, 0.0)}, 'source': 'RoboTwin assets/objects/102_roller/model_data0.json and model_data2.json; scaled extents/contact pairs', 'calibration': 'Limit origin/status is supplied by the explicit profile; actual-pose interval measurement', 'official_profile_enabled': False}}

def tilt_degrees(task, quaternion_wxyz, *, model_id=None):
    """Return actual upright tilt (pot) or long-axis elevation (roller)."""
    q = tuple((float(v) for v in quaternion_wxyz))
    if len(q) != 4 or not all((math.isfinite(v) for v in q)):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_level_success.py:37')
    norm = math.sqrt(sum((v * v for v in q)))
    if norm == 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_level_success.py:40')
    (w, x, y, z) = (v / norm for v in q)
    if task == 'lift_pot':
        vertical = 1 - 2 * (x * x + y * y)
        return math.degrees(math.acos(max(-1.0, min(1.0, vertical))))
    if task != 'grab_roller' or model_id not in CONTRACTS[task]['model_local_axes']:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_level_success.py:46')
    vertical = 1 - 2 * (x * x + y * y) if model_id == 0 else 2 * (x * z - w * y)
    return math.degrees(math.asin(min(1.0, abs(vertical))))

@dataclass(frozen=True)
class LiftLevelConfig:
    """Explicit limits only; the profile states whether pilot or user-defined."""
    onset_rise_m: float
    onset_confirm_s: float
    completion_hold_s: float
    tilt_threshold_deg: float
    max_continuous_violation_s: float
    max_total_violation_s: float
    max_sample_gap_s: float

    def __post_init__(self):
        if not all((math.isfinite(v) for v in asdict(self).values())):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_level_success.py:64')
        if self.onset_rise_m <= 0 or self.max_sample_gap_s <= 0:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_level_success.py:66')
        if not 0 <= self.tilt_threshold_deg < 90:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_level_success.py:68')
        if min(self.onset_confirm_s, self.completion_hold_s, self.max_continuous_violation_s, self.max_total_violation_s) < 0:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_level_success.py:70')

@dataclass
class _Statistics:
    start_s: float
    max_tilt_deg: float = 0.0
    max_tilt_time_s: float | None = None
    total_violation_s: float = 0.0
    longest_violation_s: float = 0.0
    violation_samples: int = 0
    samples: int = 0
    last_s: float | None = None
    last_above: bool = False
    current_violation_s: float = 0.0

    def observe(self, time_s, angle, threshold):
        if self.last_s is not None and self.last_above:
            delta = time_s - self.last_s
            self.total_violation_s += delta
            self.current_violation_s += delta
            self.longest_violation_s = max(self.longest_violation_s, self.current_violation_s)
        if angle > self.max_tilt_deg or self.max_tilt_time_s is None:
            (self.max_tilt_deg, self.max_tilt_time_s) = (angle, time_s)
        self.last_above = angle > threshold or math.isclose(angle, threshold, rel_tol=0.0, abs_tol=1e-09)
        if not self.last_above:
            self.current_violation_s = 0.0
        self.violation_samples += self.last_above
        self.samples += 1
        self.last_s = time_s

class LiftLevelMonitor:
    """Bounded-memory observer; never resets an already detected lift on recovery."""

    def __init__(self, task, config, *, model_id=None, defer_completion=False):
        if task not in CONTRACTS:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_level_success.py:120')
        if not isinstance(config, LiftLevelConfig):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_level_success.py:122')
        tilt_degrees(task, (1.0, 0.0, 0.0, 0.0), model_id=model_id)
        (self.task, self.config) = (task, config)
        self.model_id = int(model_id) if model_id is not None else None
        self.defer_completion = bool(defer_completion)
        self.rest_height_m = self.baseline_time_s = self.baseline_tilt_deg = None
        self.last_time_s = self.last_tilt_deg = self.end_time_s = self.goal_since_s = None
        self.pending = self.active = None
        self.rejected_onset_candidates = 0

    def update(self, time_s, position_xyz, quaternion_wxyz, *, nonrobot_support, robot_contact, physical_goal):
        self._observe(time_s, position_xyz, tilt_degrees(self.task, quaternion_wxyz, model_id=self.model_id), nonrobot_support=nonrobot_support, robot_contact=robot_contact, physical_goal=physical_goal)

    def _observe(self, time_s, position_xyz, angle, *, nonrobot_support, robot_contact, physical_goal):
        if self.end_time_s is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_level_success.py:154')
        time_s = float(time_s)
        position = tuple((float(v) for v in position_xyz))
        if len(position) != 3 or not all((math.isfinite(v) for v in position)) or (not math.isfinite(time_s)):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_level_success.py:158')
        if self.last_time_s is not None:
            gap = time_s - self.last_time_s
            if gap <= 0 or gap > self.config.max_sample_gap_s + 1e-12:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_level_success.py:162')
        (self.last_time_s, self.last_tilt_deg) = (time_s, angle)
        if self.rest_height_m is None:
            if nonrobot_support:
                (self.rest_height_m, self.baseline_time_s, self.baseline_tilt_deg) = (position[2], time_s, angle)
            return
        if self.active is None:
            rising = position[2] - self.rest_height_m >= self.config.onset_rise_m
            observed_support = robot_contact or not nonrobot_support
            if not rising or not observed_support:
                self.rejected_onset_candidates += self.pending is not None
                self.pending = None
                return
            if self.pending is None:
                self.pending = _Statistics(time_s)
            self.pending.observe(time_s, angle, self.config.tilt_threshold_deg)
            if time_s - self.pending.start_s + 1e-12 < self.config.onset_confirm_s:
                return
            (self.active, self.pending) = (self.pending, None)
        else:
            self.active.observe(time_s, angle, self.config.tilt_threshold_deg)
        self.goal_since_s = (time_s if self.goal_since_s is None else self.goal_since_s) if physical_goal else None
        if not self.defer_completion and self.goal_since_s is not None and (time_s - self.goal_since_s + 1e-12 >= self.config.completion_hold_s):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): lift_level_success.py:185')

    def finish(self):
        """End a collection interval at the actual end of the demonstration."""
        if self.active is not None and self.goal_since_s is not None and (self.last_time_s is not None) and (self.last_time_s - self.goal_since_s + 1e-12 >= self.config.completion_hold_s):
            self.end_time_s = self.last_time_s

    def summary(self):
        stats = self.active or self.pending
        tolerance = None
        if self.active is not None and self.end_time_s is not None:
            strict = self.config.max_continuous_violation_s == 0 or self.config.max_total_violation_s == 0
            tolerance = bool((not strict or self.active.violation_samples == 0) and self.active.longest_violation_s <= self.config.max_continuous_violation_s + 1e-12 and (self.active.total_violation_s <= self.config.max_total_violation_s + 1e-12))
        return {'protocol': PROTOCOL, 'task': self.task, 'model_id': self.model_id, 'axis_contract': CONTRACTS[self.task], 'config': asdict(self.config), 'status': 'completed' if self.end_time_s is not None else 'lifting' if self.active is not None else 'onset_candidate' if self.pending is not None else 'not_started', 'baseline_height_m': self.rest_height_m, 'baseline_time_s': self.baseline_time_s, 'baseline_tilt_deg': self.baseline_tilt_deg, 'start_time_s': self.active.start_s if self.active else None, 'end_time_s': self.end_time_s, 'last_tilt_deg': self.last_tilt_deg, 'measurements': asdict(stats) if stats else None, 'rejected_onset_candidates': self.rejected_onset_candidates, 'configured_level_tolerance_pass': tolerance, 'violation_comparison': 'angle >= threshold; numerical boundary tolerance1e-9deg', 'calibration_status': 'Explicit profile rule; consult its origin/status, not inferred from model SR', 'official_profile_enabled': False, 'task_success_replaced': False}


class CollectionLiftLevelObserver:
    """Observe the same profile on every native collection physics step."""

    def __init__(self, env, context, profile):
        from .physical_success import PhysicalCompletion
        (self.env, self.task, self.profile) = (env, context['task'], profile)
        task = profile['tasks'][self.task]
        self.physical = PhysicalCompletion(env, context, protocol=task['base_physical_completion'])
        self.monitor = LiftLevelMonitor(self.task, LiftLevelConfig(**task['limits']), model_id=getattr(env, 'model_id', None), defer_completion=True)

    def update(self, tick):
        name = CONTRACTS[self.task]['object']
        evidence = self.physical.observe()['objects'][name]
        pose = getattr(self.env, name).get_pose()
        goal = self.physical(bool(self.env.subtask_native_success()))
        self.monitor.update(tick * float(self.physical.dt), pose.p, pose.q, nonrobot_support=bool(evidence['nonrobot_neighbors']), robot_contact=evidence['robot_contact'], physical_goal=goal)

    def summary(self):
        self.monitor.finish()
        return {'profile_id': self.profile['id'], 'physical_goal': self.physical.summary(), 'level_interval': self.monitor.summary(), 'success': self.monitor.summary()['configured_level_tolerance_pass'] is True}
