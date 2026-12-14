"""RoboTwin env bootstrap for ailab2 — selectable planner back end."""
from __future__ import annotations
import os
import sys
from contextlib import nullcontext
import numpy as np
_ACTIVE_BACKEND = None

def _add_rt_to_path(rt_root: str):
    if rt_root not in sys.path:
        sys.path.insert(0, rt_root)
    os.chdir(rt_root)

def planner_backend() -> str:
    """'curobo' or 'mplib'."""
    want = (os.environ.get('W2_PLANNER') or '').strip().lower()
    if want in ('curobo', 'mplib'):
        return want

def annotate_trajectory_clock(result, *, interpolation_dt=None):
    """Carry the backend's existing time grid; never alter its positions or velocities."""
    if result.get('status') != 'Success':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:140')
    n = len(result['position'])
    if not n:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:143')
    times = result.get('time')
    source = 'backend.time'
    if times is None and interpolation_dt is not None:
        dt = float(interpolation_dt)
        (times, source) = (np.arange(n, dtype=float) * dt, 'backend.interpolation_dt')
    if times is not None:
        times = np.asarray(times, dtype=float).reshape(-1)
        if len(times) == n and np.isfinite(times).all() and (n < 2 or np.all(np.diff(times) > 0)):
            result['time'] = times - times[0]
            result['trajectory_clock'] = {'source': source, 'duration_seconds': float(times[-1] - times[0]), 'sample_period_seconds': None if n < 2 else float(np.median(np.diff(times)))}
    return result


class CuroboAdapter:
    """curobo for reach, mplib for the partner-aware world."""

    def __init__(self, curobo_planner, mplib_planner, entity, arms_tag):
        self._c = curobo_planner
        self._m = mplib_planner
        self._entity = entity
        self._arms_tag = arms_tag
        if self._m is not None:
            self._m.planner_type = 'mplib_RRT'
        self.allow_screw_fallback = False
        self.screw_fallback_uses = 0
        self.rrt_calls = 0
        self.curobo_calls = 0
        self.curobo_fail = 0
        self.mplib_fallback_uses = 0
        self.curobo_without_pcd = 0
        self.pcd_loaded = False

    def _joint_index(self):
        all_j = list(getattr(self._c, 'all_joints', []) or [])
        act = list(getattr(self._c, 'active_joints_name', []) or [])
        return (all_j, act, [all_j.index(n) for n in act if n in all_j])

    def _full_qpos(self, now_qpos, base=None):
        q = np.asarray(now_qpos, dtype=np.float32).reshape(-1)
        (all_j, _act, idx) = self._joint_index()
        if not all_j:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:329')
        if q.size >= len(all_j):
            return q[:len(all_j)]
        src = self._entity.get_qpos() if base is None else base
        out = np.asarray(src, dtype=np.float32).reshape(-1).copy()
        for (k, ji) in enumerate(idx):
            if k < q.size:
                out[ji] = q[k]
        return out

    def _curobo(self, now_qpos, target_pose, constraint_pose, arms_tag):
        self.curobo_calls += 1
        res = self._c.plan_path(self._full_qpos(now_qpos), target_pose, constraint_pose=constraint_pose, arms_tag=arms_tag or self._arms_tag)
        if res.get('status') == 'Success':
            res.setdefault('planner', 'curobo')
            annotate_trajectory_clock(res, interpolation_dt=getattr(self._c.motion_gen, 'interpolation_dt', None))
        else:
            self.curobo_fail += 1
        return res

    def _mplib(self, now_qpos, target_pose, arms_tag):
        if self._m is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:361')
        self.rrt_calls += 1
        res = self._m.plan_pose(self._full_qpos(now_qpos), target_pose, arms_tag=arms_tag or self._arms_tag, try_times=2, log=False)
        if res.get('status') == 'Success':
            res.setdefault('planner', 'mplib_RRT')
            annotate_trajectory_clock(res)
        return res

    def plan_path(self, now_qpos, target_pose, constraint_pose=None, arms_tag=None, **kw):
        if self.pcd_loaded:
            res = self._mplib(now_qpos, target_pose, arms_tag)
            if res.get('status') == 'Success':
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:383')
            alt = self._curobo(now_qpos, target_pose, constraint_pose, arms_tag)
            if alt.get('status') == 'Success':
                self.curobo_without_pcd += 1
                alt['planner'] = 'curobo_no_pcd'
                return alt
            return res
        res = self._curobo(now_qpos, target_pose, constraint_pose, arms_tag)
        if res.get('status') == 'Success':
            return res
        alt = self._mplib(now_qpos, target_pose, arms_tag)
        if alt.get('status') == 'Success':
            self.mplib_fallback_uses += 1
            alt['planner'] = 'mplib_RRT_fallback'
            return alt
        return res

    def plan_batch(self, now_qpos, target_pose_list, constraint_pose=None, arms_tag=None, **kw):
        out = {'status': [], 'position': [], 'velocity': [], 'acceleration': [], 'duration': []}
        qpos = self._full_qpos(now_qpos)
        for tp in target_pose_list:
            r = self.plan_path(qpos, tp, constraint_pose=constraint_pose, arms_tag=arms_tag)
            ok = r.get('status') == 'Success'
            out['status'].append(r.get('status', 'Fail'))
            out['position'].append(r['position'] if ok else None)
            out['velocity'].append(r.get('velocity') if ok else None)
            out['acceleration'].append(r.get('acceleration') if ok else None)
            out['duration'].append(r.get('duration') if ok else None)
        return out

    def plan_grippers(self, now_val, target_val):
        return self._c.plan_grippers(now_val, target_val)

    @property
    def planner(self):
        """The mplib world model."""
        return None if self._m is None else self._m.planner

    def update_point_cloud(self, pcd, resolution=0.02):
        if self._m is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:427')
        self._m.planner.update_point_cloud(np.asarray(pcd, dtype=np.float32), resolution=resolution)
        self.pcd_loaded = True

    def clear_point_cloud(self):
        self.pcd_loaded = False
        if self._m is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:434')
        self._m.planner.remove_point_cloud()

def install_curobo_planner_patch():
    """set_planner that builds curobo for reach + mplib for the partner-aware world."""
    import envs._GLOBAL_CONFIGS as CONFIGS
    import envs.robot.robot as rr
    from envs.robot.planner import CuroboPlanner, MplibPlanner

    def set_planner(self, scene=None):
        self.communication_flag = False
        left_yml = os.path.join(CONFIGS.ROOT_PATH, self.left_curobo_yml_path)
        right_yml = os.path.join(CONFIGS.ROOT_PATH, self.right_curobo_yml_path)
        if self.is_dual_arm:
            left_yml = left_yml.replace('curobo.yml', 'curobo_left.yml')
            right_yml = right_yml.replace('curobo.yml', 'curobo_right.yml')
        left_c = CuroboPlanner(self.left_entity_origion_pose, self.left_arm_joints_name, [j.get_name() for j in self.left_entity.get_active_joints()], yml_path=left_yml)
        right_c = CuroboPlanner(self.right_entity_origion_pose, self.right_arm_joints_name, [j.get_name() for j in self.right_entity.get_active_joints()], yml_path=right_yml)
        self.left_mplib_planner = MplibPlanner(self.left_urdf_path, self.left_srdf_path, self.left_move_group, self.left_entity_origion_pose, self.left_entity, 'mplib_RRT', scene)
        self.right_mplib_planner = MplibPlanner(self.right_urdf_path, self.right_srdf_path, self.right_move_group, self.right_entity_origion_pose, self.right_entity, 'mplib_RRT', scene)
        self.left_planner = CuroboAdapter(left_c, self.left_mplib_planner, self.left_entity, 'left')
        self.right_planner = CuroboAdapter(right_c, self.right_mplib_planner, self.right_entity, 'right')
    rr.Robot.set_planner = set_planner
    rr.CuroboPlanner = CuroboAdapter
    return CuroboAdapter

def install_planner_patch(backend: str | None=None) -> str:
    """Install the chosen back end's `set_planner`."""
    global _ACTIVE_BACKEND
    backend = backend or planner_backend()
    install_curobo_planner_patch()
    _ACTIVE_BACKEND = backend
    return backend

def build_args(rt_root: str, task_name: str, task_config: str='demo_clean', head_cam: str | None=None, *, embodiment: str | None=None, embodiment_dir: str | None=None):
    """Assemble the args dict exactly as collect_data.main() does."""
    import yaml
    with open(os.path.join(rt_root, 'task_config', f'{task_config}.yml'), encoding='utf-8') as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    args['task_name'] = task_name
    args['task_config'] = task_config

    def emb_file(t):
        if embodiment_dir is not None:
            return embodiment_dir

    def emb_cfg(robot_file):
        with open(os.path.join(robot_file, 'config.yml'), encoding='utf-8') as f:
            return yaml.load(f.read(), Loader=yaml.FullLoader)
    if embodiment_dir is not None and embodiment is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:599')
    if embodiment is not None:
        args['embodiment'] = [embodiment]
    et = args['embodiment']
    args['left_robot_file'] = emb_file(et[0])
    args['right_robot_file'] = emb_file(et[0])
    args['dual_arm_embodied'] = True
    args['embodiment_name'] = str(et[0])
    args['left_embodiment_config'] = emb_cfg(args['left_robot_file'])
    args['right_embodiment_config'] = emb_cfg(args['right_robot_file'])
    args['save_path'] = os.path.join(args['save_path'], task_name, task_config)
    if head_cam:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:621')
    return args

def make_env(rt_root: str, task_name: str, seed: int, task_config: str='demo_clean', need_plan: bool=True, head_cam: str | None=None, planner: str | None=None, embodiment: str | None=None, embodiment_dir: str | None=None, settings_overrides: dict | None=None):
    """Construct + reset a task env at a given scene seed."""
    import importlib
    timer = None
    if os.environ.get('LEFTRIGHT_WALL_PROFILE') == '1':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:646')
    with timer.scope('environment.import_and_planner_patch') if timer else nullcontext():
        _add_rt_to_path(rt_root)
        backend = install_planner_patch(planner)
    with timer.scope('environment.read_settings') if timer else nullcontext():
        args = build_args(rt_root, task_name, task_config, head_cam, embodiment=embodiment, embodiment_dir=embodiment_dir)
    if settings_overrides:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:654')
    actor_pool_key = None
    if os.environ.get('LEFTRIGHT_EXPERIMENT_ACTOR_POOL') in ('seed-isolated-v1', 'seed-isolated-reinsert-v2'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:657')
    task_setup = args.get('task_setup')
    if task_setup:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:673')
    args['w2_planner_backend'] = backend
    if task_name in ('fabrica_beam', 'fabrica_plumbers_block', 'fabrica_stool'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:680')
    with timer.scope('environment.import_task') if timer else nullcontext():
        task_cls = getattr(importlib.import_module(f'envs.{task_name}'), task_name)
        env = task_cls()
    env.setup_demo(now_ep_num=0, seed=seed, is_test=False, **args)
    if embodiment == 'yam' and task_name in os.environ.get('W2_VALIDATE_GRASP_TASKS', '').split():
        from .grasp_planning import install_grasp_validation
        install_grasp_validation(env, task_name)
        args['grasp_validation'] = {'revision': 'approach-grasp-lift-v2', 'lift_height': os.environ.get('W2_GRASP_LIFT_HEIGHT', '0'), 'roll_symmetry': os.environ.get('W2_GRASP_ROLL_SYMMETRY') == '1', 'pad_insertion_m': float(os.environ.get('W2_GRASP_PAD_INSERTION', '0')), 'quarter_roll': os.environ.get('W2_GRASP_ROLL_QUARTER') == '1', 'task_goal': os.environ.get('W2_GRASP_TASK_GOAL') == '1', 'vertical_lift': os.environ.get('W2_YAM_VERTICAL_LIFT') == '1', 'grip_settle': os.environ.get('W2_YAM_GRIP_SETTLE') == '1'}
    if embodiment == 'yam' and task_name in os.environ.get('W2_YAM_EXPERT_TASKS', '').split():
        from .yam_expert import install_yam_expert
        args['expert_revision'] = install_yam_expert(env, task_name)
    from .subtask_contract import normalize_role_variant
    variant = normalize_role_variant(task_setup['role_variant'] if task_setup else args.get('role_variant') or os.environ.get('W2_ROLE_VARIANT'))
    (env.role_variant, args['role_variant']) = (variant, variant)
    if variant == 'mirrored':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:744')
    if args.get('controller_profile') and (not task_setup):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:748')
    if actor_pool_key is not None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): env_boot.py:755')
    return (env, args)
