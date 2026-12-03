"""Collect task-specific subgoal demonstrations through the frozen W2 teacher."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .embodiments import ROBOT_CHOICES, bundle_signature, check_identity
from .scan_completion import COLLECTION_PROTOCOL as SCAN_COLLECTION_PROTOCOL
from .labels import TASKS, NativeLabels, label_replay, stage_segments, task_spec
from .roles import initial_roles, matches_role
from .subtask_contract import normalize_role_variant
from .workspace import PROJECT
ROLE_PREFLIGHT_TASKS = ('scan_object', 'place_object_basket', 'stack_blocks_three', 'put_bottles_dustbin')
ROLLER_STRICT_PROTOCOLS = ('roller-closing-v2', 'roller-contact-approach-v3')
DEPENDENCY_PROTOCOL = 'dependency-range-v2'
SAMPLED_PAUSE_PROTOCOLS = ('collaboration-random-v1', *ROLLER_STRICT_PROTOCOLS, SCAN_COLLECTION_PROTOCOL, DEPENDENCY_PROTOCOL)
_NATIVE_PLANNERS = {}

def native_planner(factory, pose, active_joints, all_joints, yml_path, *, reuse=False):
    """Reuse only cuRobo's static robot/table model; scene-bound MPLib adapters remain fresh."""
    if not reuse:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:38')
    key = (factory, tuple(pose.p), tuple(pose.q), tuple(active_joints), tuple(all_joints), yml_path)
    started = time.monotonic()
    cached = _NATIVE_PLANNERS.pop(key, None)
    reused = cached is not None
    cached = factory(pose, active_joints, all_joints, yml_path=yml_path)
    if len(_NATIVE_PLANNERS) >= 2:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:52')
    _NATIVE_PLANNERS[key] = cached
    print(json.dumps({'event': 'native_planner_cache', 'reused': reused, 'yml_path': str(yml_path), 'seconds': time.monotonic() - started}), flush=True)
    return cached

def engine_metadata():
    """Verified PhysX variant mapped in this simulator; legacy runs without a selection record nothing."""
    threshold = os.environ.get('LEFTRIGHT_GJK_TRIANGLE_THRESHOLD')
    if not threshold:
        return {}
    from fermata.sim.physics import verify_loaded
    return {'physics_engine': verify_loaded(float(threshold))}

def mirrored_episode_metadata(task, labels, env, roles):
    """Record measured mirror evidence without upgrading legacy annotations."""
    if roles.get('role_variant') != 'mirrored':
        return {}

def resume_scene(root, seed, summary):
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:129')

def select_cameras(env, mode, *, timer=None):
    """Render and read only the selected RGB views; preserve native image processing."""
    if mode == 'all':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:210')
    if mode not in ('ego', 'none'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:212')
    extra = ('depth', 'pointcloud', 'third_view', 'mesh_segmentation', 'actor_segmentation')
    if any((env.data_type.get(name, False) for name in extra)):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:215')
    camera = env.cameras
    static = dict(zip(camera.static_camera_name, camera.static_camera_list))
    selected = {'left_camera': camera.left_camera, 'head_camera': static['head_camera']}
    original_config = camera.get_config

    def capture():
        for item in selected.values():
            item.take_picture()

    def rgba():
        if timer is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:231')
        return {name: {'rgba': (item.get_picture('Color') * 255).clip(0, 255).astype('uint8')} for (name, item) in selected.items()}
    if mode == 'none':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:244')

    def config():
        values = original_config()
        return {name: values[name] for name in selected}
    (camera.update_picture, camera.get_rgba, camera.get_config) = (capture, rgba, config)

def collect(output, rt_root, args):
    """Collect one shard and restore temporary teacher hooks."""
    from . import env_boot, perturb, runner
    if args.reference_root:
        check_identity(json.loads((Path(args.reference_root) / 'summary.json').read_text()), args.embodiment, args.embodiment_signature)
    originals = [(env_boot, 'make_env'), (perturb, 'sample_time_events'), (perturb, 'perturb_tape'), (runner, '_DatasetSink'), (runner, 'ego_tape_block'), (runner, '_drive_tick'), (runner, 'run_reactive_pass')]
    originals = [(module, name, getattr(module, name)) for (module, name) in originals]
    if args.lazy_planner:
        env_boot._add_rt_to_path(rt_root)
        env_boot.install_planner_patch()
        import envs.robot.planner as planner_module
        planner_class = planner_module.CuroboPlanner
        originals.append((planner_module, 'CuroboPlanner', planner_class))

        def build_native(pose, active_joints, all_joints, yml_path=None):
            return native_planner(planner_class, pose, active_joints, all_joints, yml_path, reuse=args.embodiment == 'yam' and os.environ.get('W2_REUSE_CUROBO') == '1')

        class LazyPlanner:

            def __init__(self, pose, active_joints, all_joints, yml_path=None):
                self.robot_origion_pose = pose
                (self.active_joints_name, self.all_joints) = (active_joints, all_joints)
                self.yml_path = yml_path
                self.native = None

            def plan_grippers(self, now_val, target_val):
                return planner_class.plan_grippers(self, now_val, target_val)

            def __getattr__(self, name):
                if self.native is None:
                    self.native = build_native(self.robot_origion_pose, self.active_joints_name, self.all_joints, yml_path=self.yml_path)
                return getattr(self.native, name)

        def replay_planner(pose, active_joints, all_joints, yml_path=None):
            defer_reference = args.pause_protocol in SAMPLED_PAUSE_PROTOCOLS and (args.task in ROLE_PREFLIGHT_TASKS or args.role_filter != 'any')
            eager_reference = getattr(args, 'planning_reference', False) and (not defer_reference)
            cls = build_native if eager_reference else LazyPlanner
            return cls(pose, active_joints, all_joints, yml_path=yml_path)
        planner_module.CuroboPlanner = replay_planner
    timings = dict.fromkeys(('environment_seconds', 'observation_seconds', 'hdf5_seconds', 'reference_seconds', 'replay_seconds', 'video_seconds', 'render_update_seconds', 'camera_capture_seconds', 'camera_readback_seconds'), 0.0)
    (started, videos) = (time.monotonic(), [])
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            args.video_pool = pool
            try:
                _collect(output, rt_root, args, timings, videos)
            finally:
                for future in videos:
                    pass
    finally:
        for (module, name, value) in originals:
            setattr(module, name, value)
        timings['wall_seconds'] = time.monotonic() - started
        (output / 'timing.json').write_text(json.dumps(timings, indent=2) + '\n')
        del args.video_pool

def worker(args):
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:358')

def load_reference(directory, task, seed, runner, *, allow_partial=False, protocol=None, allow_formatted_labels=False):
    """Reuse a recorded, already-curated teacher; never silently accept an unverified tape."""
    from types import SimpleNamespace
    from .tree import load_tree
    directory = Path(directory)
    summary = json.loads((directory / 'summary.json').read_text())
    partial = allow_partial and summary['status'] == 'failed'
    if summary.get('task', 'lift_pot') != task or (summary['status'] != 'completed' and (not partial)):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:465')
    attempt = next((row for row in summary['reference_attempts'] if row['seed'] == seed))
    if not attempt['success']:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:468')
    if partial and (not attempt.get('plan_success') or not attempt.get('stock_success') or attempt.get('clock_errors') != [] or attempt.get('error')):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:470')
    root = directory / f'scene-{seed}'
    episode_id = runner.CellSpec(task=task, kind='clean', scene_seed=seed, episode_index=0).episode_id
    path = root / 'traj' / f'{episode_id}_clean.npz'  # the released record (pickle-free, see tree.py)
    record = load_tree(path)
    if record['task'] != task or record['scene_seed'] != seed:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:482')
    clean = runner.clean_result_from_record(record, traj=str(path), plan_ok=True, stock_ok=True)
    if clean['drive_tape'] is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:485')
    if protocol == DEPENDENCY_PROTOCOL:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:487')
    labels = None
    compatibility = None
    if task != 'lift_pot':
        spans = json.loads((root / 'expert-subgoals.json').read_text())
        compatibility = {'source_ast_equal': True, 'formatting_only_difference': True}
        labels = SimpleNamespace(spans=spans)
    return (clean, labels, {**attempt, 'reference_collection_status': summary['status'], **({'reference_label_compatibility': compatibility} if compatibility else {})})

def _collect(output, rt_root, args, timings, videos):
    import bisect
    from collections import Counter
    import numpy as np
    from . import env_boot, perturb, runner
    from .lift_success import MIN_FINGER_FORCE_N, StableBilateralGrasp
    from .pause_anchors import IneligibleScene, scene_role
    task = args.task
    text_version = getattr(args, 'task_instruction_version', None)
    if text_version is not None:
        from .variational_text_profile import VERSION as REVIEWED_TEXT_VERSION
        if text_version != REVIEWED_TEXT_VERSION:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:535')
    collector_camera_mode = args.camera_mode
    collection_pause_protocol = args.pause_protocol
    scan_workflow = task == 'scan_object' and collection_pause_protocol == SCAN_COLLECTION_PROTOCOL
    defer_reference = args.lazy_planner and collection_pause_protocol in SAMPLED_PAUSE_PROTOCOLS and (task in ROLE_PREFLIGHT_TASKS or args.role_filter != 'any')
    (embodiment, embodiment_dir) = (args.embodiment, args.embodiment_dir)
    instructions = task_spec(task)['stages']
    sinks = []
    original_make_env = env_boot.make_env
    original_perturb_tape = perturb.perturb_tape
    pause = {}
    latest_env = None
    (reference_mode, reference_labels) = (False, None)
    (source_steps, pending_tape) = ([None], None)
    (original_tape, original_drive) = (runner.ego_tape_block, runner._drive_tick)
    (_scan_expected_steps, _scan_expected_source) = (0, 0)

    def tape_block(*args, **kwargs):
        nonlocal pending_tape
        result = original_tape(*args, **kwargs)
        pending_tape = result.get('rows')
        return result

    def drive_tick(env, left, right, **kwargs):
        nonlocal pending_tape
        (mapped, pending_tape) = (pending_tape, None)
        result = original_drive(env, left, right, **kwargs)
        if task != 'lift_pot':
            source_steps.extend([float(x) for x in mapped[:result[0]]] if mapped is not None and left['mode'] == 'tape' else [None] * result[0])
        return result

    class SceneClock:

        def __init__(self, scene, clock):
            (self.scene, self.clock) = (scene, clock)
            self.observer = None

        def __getattr__(self, name):
            return getattr(self.scene, name)

        def step(self):
            result = self.scene.step()
            self.clock['n'] += 1
            if self.observer is not None:
                self.observer.update(self.clock['n'])
            return result

    def make_env(*environment_args, **kwargs):
        nonlocal latest_env, reference_labels
        started = time.monotonic()
        kwargs.update(embodiment=embodiment, embodiment_dir=embodiment_dir)
        (env, settings) = original_make_env(*environment_args, **kwargs)
        select_cameras(env, collector_camera_mode)
        if getattr(args, 'dependency_current_semantics', False):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:607')
        timings['environment_seconds'] += time.monotonic() - started
        device = getattr(getattr(env.scene, 'render_system', None), 'device', None)
        print(json.dumps({'event': 'environment_ready', 'task': task, 'render_device': {key: str(getattr(device, key)) for key in ('name', 'cuda_id', 'pci_string') if hasattr(device, key)}, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'renderer': 'native', 'camera_mode': collector_camera_mode, 'embodiment': embodiment}), flush=True)
        for (target, name, key) in ((env, '_update_render', 'render_update_seconds'), (env.cameras, 'update_picture', 'camera_capture_seconds'), (env.cameras, 'get_rgb', 'camera_readback_seconds')):
            original = getattr(target, name)

            def timed(*values, _fn=original, _key=key, **options):
                tick = time.monotonic()
                result = _fn(*values, **options)
                timings[_key] += time.monotonic() - tick
                return result
            setattr(target, name, timed)
        latest_env = env
        if reference_mode:
            registry = runner.build_object_registry(env)
            poses = []
            for actor in registry['objects']:
                pose = actor['handle'].get_pose()
                poses.append(pose.p.tolist() + pose.q.tolist())
            initial_record = {'ref_object_record': {'labels': registry['labels'], 'object_poses': [poses]}}
            evidence = initial_roles(task, initial_record)
            if not matches_role(evidence, args.role_filter, require_bilateral_layout=args.require_bilateral_layout, object_side_signature=args.object_side_signature):
                raise IneligibleScene(f'requested role {args.role_filter}, measured {evidence}')
            if collection_pause_protocol in SAMPLED_PAUSE_PROTOCOLS and task in ROLE_PREFLIGHT_TASKS and (not scan_workflow) and (not args.allow_nondependency_pause):
                scene_role(task, initial_record)
        if reference_mode and defer_reference:
            started = time.monotonic()
            for side in ('left', 'right'):
                planner = getattr(getattr(env.robot, f'{side}_planner'), '_c', None)
                if planner is not None:
                    _ = planner.motion_gen
            elapsed = time.monotonic() - started
            timings['environment_seconds'] += elapsed
            print(json.dumps({'event': 'native_planners_ready', 'seconds': elapsed}), flush=True)
        env.subtask_native_success = env.check_success
        env.subtask_clock = {'n': 0}
        env.scene = SceneClock(env.scene, env.subtask_clock)
        if getattr(args, 'lift_level_profile', None) is not None:
            from .lift_level_success import CollectionLiftLevelObserver
            profile = json.loads(Path(args.lift_level_profile).read_text())
            if task not in profile['tasks']:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:708')
            env.collection_lift_level = env.scene.observer = CollectionLiftLevelObserver(env, runner.build_context(env, task, runner.merge_cfg(None)), profile)
        if reference_mode and task != 'lift_pot':
            reference_labels = NativeLabels(env, task)
        return (env, settings)

    class LabelSink(runner._DatasetSink):

        def __init__(self, *args, **kwargs):
            cameras = ('head_camera', 'left_camera')
            if collector_camera_mode == 'all':
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:719')
            super().__init__(*args, cameras=cameras, **kwargs)
            (self.signals, self.ctx, self.env) = ([], None, None)
            self.strict_summary = None
            self.lift_level_summary = None
            self.tail_physics_steps = 0
            sinks.append(self)

        def add_from_env(self, env):
            started = time.monotonic()
            observation = super().add_from_env(env)
            timings['observation_seconds'] += time.monotonic() - started
            if observation is None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:732')
            if self.ctx is None:
                self.env = env
                self.ctx = runner.build_context(env, task, runner.merge_cfg(None))
            contact = runner.scan_contacts(env, self.ctx)
            row = {'frame_index': len(self.signals), 'physics_step': env.subtask_clock['n']}
            for arm in ('left', 'right'):
                fingers = len(self.ctx[f'{arm}_finger_links'])
                if fingers != 2:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:741')
                force = contact[f'{arm}_pinch_force']
                minimum = None if force is None else float(force) / fingers
                row[f'{arm}_min_finger_force_N'] = minimum
                row[f'{arm}_grasp'] = contact[f'{arm}_pinch_obj'] is True and minimum is not None and (minimum >= MIN_FINGER_FORCE_N)
            if task == 'lift_pot':
                tcp = np.asarray(env.robot.get_left_tcp_pose()[:3])
                row['own_handle_distance_m'] = min((float(np.linalg.norm(tcp - np.asarray(env.pot.get_contact_point(i)[:3]))) for i in range(self.ctx['n_contact'])))
                row['pot_z_m'] = float(env.pot.get_pose().p[2])
                row['pot_supported'] = self.ctx['primary_idx'] in contact['supported_objs']
            self.signals.append(row)
            if len(self.signals) % 100 == 0:
                print(json.dumps({'event': 'capture_progress', 'task': task, 'frames': len(self.signals), 'timing': timings}), flush=True)
            return observation

        def close(self, *, commit):
            if task == 'lift_pot' and (not self._closed) and commit and (self.env is not None):
                (handles, error) = runner.drive_handles(self.env.robot)
                if error:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:790')
                sides = []
                for arm in ('left', 'right'):
                    handle = handles[arm]
                    targets = np.asarray([j.get_drive_target() for j in handle['arm']])
                    grips = np.asarray([j[0].get_drive_target() for j in handle['grip']])
                    sides.append({'mode': 'tape', 'arm': np.repeat(targets[None], 150, axis=0), 'arm_vel': np.zeros((150, len(targets))), 'grip_target': np.repeat(grips[None], 150, axis=0), 'grip_vel': np.zeros((150, len(grips))), 'grip_val': np.full(150, getattr(self.env.robot, f'{arm}_gripper_val')), 'exact_qf0': np.zeros(150, dtype=bool)})
                scorer = StableBilateralGrasp(self.env, self.ctx, self.env.subtask_native_success)
                (self.tail_physics_steps, _) = runner._drive_tick(self.env, *sides, handles=handles, check_success=scorer, sink=self, phys_state={'n': self.env.subtask_clock['n']}, capture_every=self.sample_every)
                self.add_from_env(self.env)
                self.strict_summary = scorer.summary()
            elif task == 'grab_roller' and collection_pause_protocol in ROLLER_STRICT_PROTOCOLS and (not self._closed) and commit and (self.env is not None):
                from .physical_success import PhysicalCompletion
                scorer = PhysicalCompletion(self.env, self.ctx)
                success = scorer.update(bool(self.env.check_success()), physics_tick=self.env.subtask_clock['n'])
                self.strict_summary = {'protocol': 'physical-completion-v1', 'success': success, 'evidence': scorer.summary()}
                commit = success
            if not self._closed and self.env is not None and hasattr(self.env, 'collection_lift_level'):
                self.lift_level_summary = self.env.collection_lift_level.summary()
                commit = bool(commit and self.lift_level_summary['success'])
            started = time.monotonic()
            result = super().close(commit=commit)
            timings['hdf5_seconds'] += time.monotonic() - started
            return result

    def events(kind, rng, duration_sec):
        if args.pause_protocol == DEPENDENCY_PROTOCOL and kind == args.dependency_kind:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:846')
        if kind == 'T_pause':
            return [(pause['fraction'] * duration_sec, pause['seconds'], 0.0)]

    def perturb_tape(channels, kind, rng, **kwargs):
        if (getattr(args, 'dependency_current_semantics', False) or getattr(args, 'variational_pause_request', None)) and pause.get('sampling'):
            kwargs['cover_events'] = True
        (result, metadata) = original_perturb_tape(channels, kind, rng, **kwargs)
        if (kind == 'T_pause' or (args.pause_protocol == DEPENDENCY_PROTOCOL and kind == args.dependency_kind)) and pause.get('sampling'):
            sampled = pause['sampling']
            alpha = sampled.get('alpha', 0.0)
            hold = np.flatnonzero(np.isclose(result['rate'], alpha, rtol=0, atol=1e-09))
            if len(hold) != sampled['pause_steps'] or int(hold[0]) != sampled['anchor_tick'] or (not np.all(np.diff(hold) == 1)):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:861')
            sampled['actual_tape_hold'] = {'first_index': int(hold[0]), 'last_index': int(hold[-1]), 'source_tick': float(result['phi'][hold[0]]), 'steps': len(hold), 'alpha': alpha}
            if getattr(args, 'dependency_current_semantics', False):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:874')
        return (result, metadata)
    env_boot.make_env = make_env
    runner._DatasetSink = LabelSink
    perturb.sample_time_events = events
    perturb.perturb_tape = perturb_tape
    if task != 'lift_pot':
        (runner.ego_tape_block, runner._drive_tick) = (tape_block, drive_tick)
    if scan_workflow:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:884')
    cfg = runner.merge_cfg({'capture_dataset': True, 'stop_on_success': task != 'lift_pot' and (not scan_workflow)})
    summary = {'status': 'running', 'label_status': 'draft_requires_video_review', 'episodes': [], 'reference_attempts': [], 'pair_rejections': [], 'target_scenes': args.target_scenes, 'split': args.split, 'task': task, 'goal': task_spec(task)['goal'], 'embodiment': embodiment, 'embodiment_signature': args.embodiment_signature}
    if args.resume:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:902')
    runner.write_json_atomic(str(output / 'summary.json'), summary)
    accepted_scenes = len({r['scene_seed'] for r in summary['episodes'] if r['accepted_pair']})
    assert accepted_scenes == summary.get('accepted_scenes', 0)
    for seed in range(args.candidate_start, args.candidate_start + args.candidate_count):
        if accepted_scenes == args.target_scenes and (not args.fixed_candidates):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:914')
        offset = seed - args.candidate_start if args.fixed_candidates else accepted_scenes
        seconds = float(getattr(args, 'pause_seconds', None) or 1 + (offset + args.pause_offset) % 2)
        root = output / f'scene-{seed}'
        if args.resume and resume_scene(root, seed, summary):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:919')
        if args.resume:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:921')
        root.mkdir()
        cell = runner.CellSpec(task=task, kind='clean', scene_seed=seed, episode_index=0)
        latest_env = None
        loaded_reference_attempt = None
        try:
            reference_mode = True
            args.planning_reference = True
            started = time.monotonic()
            if args.reference_root:
                (clean, reference_labels, attempt) = load_reference(args.reference_root, task, seed, runner, allow_partial=args.allow_partial_reference, protocol=args.pause_protocol, allow_formatted_labels=bool(getattr(args, 'task_instruction_version', None)))
                loaded_reference_attempt = attempt
                if clean is None:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:942')
            else:
                (clean, _env) = runner.run_clean_pass(rt_root, cell, str(root), cfg, None)
            if scan_workflow:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:949')
            timings['reference_seconds'] += time.monotonic() - started
        except IneligibleScene as error:
            rejected = {'scene_seed': seed, 'reason': f'preflight_role_ineligible:{error}'}
            summary['pair_rejections'].append(rejected)
            runner.write_json_atomic(str(root / 'role-rejected.json'), rejected)
            runner.write_json_atomic(str(output / 'summary.json'), summary)
            print(json.dumps({'event': 'initial_role_rejected', **rejected}), flush=True)
            continue
        except (AssertionError, IndexError) as error:
            import traceback
            last = traceback.extract_tb(error.__traceback__)[-1]
            no_grasp_pose = isinstance(error, AssertionError) and str(error) == 'target_pose cannot be None for move action.'
            failed_bottle_plan = isinstance(error, IndexError) and task == 'put_bottles_dustbin' and (latest_env is not None) and (latest_env.plan_success is False) and last.filename.endswith('/envs/put_bottles_dustbin.py') and (last.name == 'play_once') and (last.line is not None) and ('action[1][' in last.line)
            if not (no_grasp_pose or failed_bottle_plan):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1019')
            attempt = {'seed': seed, 'success': False, 'plan_success': False, 'clock_errors': [], 'error': f'{type(error).__name__}: {error}', 'rejection_category': 'native_planning_failure'}
            summary['reference_attempts'].append(attempt)
            runner.write_json_atomic(str(root / 'reference-rejected.json'), attempt)
            runner.write_json_atomic(str(output / 'summary.json'), summary)
            print(json.dumps({'event': 'native_reference_rejected', **attempt}), flush=True)
            continue
        finally:
            reference_mode = False
            args.planning_reference = False
            if latest_env is not None:
                latest_env.close_env()
                latest_env = None
        if args.lazy_planner:
            import gc
            from types import SimpleNamespace
            _env = None
            if reference_labels is not None:
                reference_labels = SimpleNamespace(spans=reference_labels.spans)
            gc.collect()
        attempt = {'seed': seed, 'success': clean['success'], 'plan_success': clean['plan_success'], 'stock_success': clean['stock_success'], 'demo_arm_contact_reason': clean.get('demo_arm_contact_reason'), 'clock_errors': clean['row_clock_errors'], **({'reference_label_compatibility': loaded_reference_attempt['reference_label_compatibility']} if loaded_reference_attempt and loaded_reference_attempt.get('reference_label_compatibility') else {}), **({'curation_protocol': SCAN_COLLECTION_PROTOCOL, 'scan_workflow_curation': clean['scan_workflow_curation']} if scan_workflow else {})}
        summary['reference_attempts'].append(attempt)
        runner.write_json_atomic(str(output / 'summary.json'), summary)
        if getattr(args, 'native_reference_only', False):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1090')
        if clean['row_clock_errors']:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1094')
        if not clean['success']:
            runner.write_json_atomic(str(root / 'reference-rejected.json'), attempt)
            print(json.dumps({'event': 'native_reference_rejected', **attempt}), flush=True)
            continue
        role_evidence = initial_roles(task, clean)
        if not matches_role(role_evidence, args.role_filter, require_bilateral_layout=args.require_bilateral_layout, object_side_signature=args.object_side_signature):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1101')
        if clean['drive_tape'] is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1112')
        if task != 'lift_pot':
            runner.write_json_atomic(str(root / 'expert-subgoals.json'), reference_labels.spans)
        if task == 'lift_pot' and json.loads(os.environ.get('W2_EGO_OVERRIDES', '{}')).get('coupled_contact_barrier'):
            record = clean.get('ref_object_record') or {}
            primary = record.get('primary_idx')
            if not any((primary in row for row in record.get('touch_l', []) if row)):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1121')
        sampling = None
        from .pause_anchors import ROLLER_APPROACH_MODE, ROLLER_CLOSING_MODE, IneligibleScene, sample_collection_pause
        record = {**clean, 'right_joint_path': clean['right_path']}
        if getattr(args, 'variational_pause_request', None) is not None:
            from .variational_data import sample_pause
            request = args.variational_pause_request
            source_manifest = json.loads(Path(request['source_manifest']).read_text())
            if source_manifest['pause_protocol'] != args.pause_protocol:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1147')
            from . import sampling_inputs as module
            inputs = module.native_sampling_inputs(task, record, seed, args.split, source_manifest)
            sampling = sample_pause(task, seed, args.split, request['region'], salt=request.get('salt', 42), **inputs)
            sampling.update(common_version=request['common_version'], source_pause_protocol=source_manifest['pause_protocol'], sampled_phase='variational_' + request['region'] + '_region', sampling_draw=request.get('draw', 0), sampling_salt=request.get('salt', 42))
        else:
            sampling = sample_collection_pause(task, record, seed, args.split, args.pause_seed, allow_nondependency=args.allow_nondependency_pause, pause_seconds=getattr(args, 'pause_seconds', None), role_variant=normalize_role_variant(os.environ.get('W2_ROLE_VARIANT')), anchor_mode={'roller-closing-v2': ROLLER_CLOSING_MODE, 'roller-contact-approach-v3': ROLLER_APPROACH_MODE}.get(args.pause_protocol))
        (fraction, seconds) = (sampling['event_fraction'], sampling['pause_seconds'])
        runner.write_json_atomic(str(root / 'pause-sampling.json'), sampling)
        pause.update(fraction=fraction, seconds=seconds, sampling=sampling)
        pair_start = len(summary['episodes'])
        rejection = None
        delayed_kind = args.dependency_kind if args.pause_protocol == DEPENDENCY_PROTOCOL else 'T_pause'
        kinds = ('clean',) if args.clean_only else (delayed_kind,) if args.delayed_only else ('clean', delayed_kind)
        for kind in kinds:
            cell = runner.CellSpec(task=task, kind=kind, scene_seed=seed, episode_index=getattr(args, 'dependency_episode_index', 100) if args.pause_protocol == DEPENDENCY_PROTOCOL else 0)
            (source_steps, pending_tape) = ([None], None)
            if scan_workflow:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1213')
            started = time.monotonic()
            meta = runner.run_episode(rt_root, cell, str(root), cfg, clean_reference=clean)
            timings['replay_seconds'] += time.monotonic() - started
            sink = sinks[-1]
            if scan_workflow:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1220')
            if sink.strict_summary is not None:
                runner.write_json_atomic(str(root / f'{cell.episode_id}.terminal.json'), sink.strict_summary)
            data = meta['reactive'].get('dataset', {})
            if sink.lift_level_summary is not None:
                runner.write_json_atomic(str(root / f'{cell.episode_id}.lift-level.json'), sink.lift_level_summary)
                if not sink.lift_level_summary['success']:
                    rejection = f'{kind}:whole_lift_level_criterion_failed'
                    break
            if meta.get('error') or data.get('error'):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1236')
            if kind != 'clean' and sampling:
                runner.write_json_atomic(str(root / 'pause-sampling.json'), sampling)
            if scan_workflow and (not (sink.strict_summary or {}).get('accepted')):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1243')
            if not scan_workflow and meta['reactive']['outcome_class'] != 'task-success':
                rejection = f"{kind}:teacher_outcome:{meta['reactive']['outcome_class']}"
                break
            if kind != 'clean' and sampling:
                actual = sampling.get('actual_tape_hold')
                replay_trace = meta['reactive']['traces']
                ends = np.cumsum(replay_trace['tick_phys'])
                physics_steps = int(ends[-1])
                fully_observed = actual is not None and physics_steps > actual['last_index'] + 1
                outside_control = args.pause_protocol == DEPENDENCY_PROTOCOL and args.dependency_outside
                rates = getattr(args, 'dependency_rate_range', None)
                fast_control = args.pause_protocol == DEPENDENCY_PROTOCOL and rates is not None and (min(rates) > 1)
                valid_negative = False
                if (outside_control or fast_control) and actual is not None:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1259')
                if not fully_observed and (not ((outside_control or fast_control) and valid_negative)):
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1276')
            if task == 'grab_roller' and collection_pause_protocol in ROLLER_STRICT_PROTOCOLS and (not (sink.strict_summary or {}).get('success')):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1279')
            if not data.get('committed'):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1286')
            if task == 'lift_pot' and (not sink.strict_summary or sink.strict_summary['strict_first_tick'] is None):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1288')
            trace = meta['reactive']['traces']
            ends = np.cumsum(trace['tick_phys']).tolist()
            (counts, masked) = (Counter(), 0)
            labels = []
            clock_start = sink.signals[0]['physics_step']
            for signal in sink.signals if task == 'lift_pot' else ():
                physics_step = signal['physics_step'] - clock_start
                index = bisect.bisect_right(ends, physics_step)
                segment = 'lift' if index >= len(ends) else trace['segment'][index]
                if segment == 'lift':
                    stage = 'lift'
                    valid = signal['left_grasp'] and signal['right_grasp']
                elif segment == 'gate':
                    stage = 'wait' if signal['left_grasp'] else 'grasp'
                    valid = signal['left_grasp']
                elif segment == 'contact_wait':
                    stage = 'wait'
                    valid = trace['stream_kind'][index] == 'hold'
                else:
                    stage = 'grasp' if signal['own_handle_distance_m'] <= 0.045 else 'approach'
                    valid = True
                row = {**signal, 'physics_step': physics_step, 'subtask': stage, 'instruction': 'Keep the left gripper still near its handle and wait for the other hand to approach.' if segment == 'contact_wait' else instructions[stage], 'teacher_segment': segment, 'physical_label_valid': bool(valid), 'visibility_review': 'pending', 'seconds': physics_step / 250}
                labels.append(row)
                counts[stage] += 1
                masked += not valid
            if task != 'lift_pot':
                labels = label_replay(task, reference_labels.spans, source_steps, sink.signals, trace)
                if scan_workflow:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1331')
                counts = Counter((row['subtask'] for row in labels))
                masked = sum((not row['physical_label_valid'] for row in labels))
                if any((row['subtask'] == 'unlabelled' for row in labels)):
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1354')
            if task == 'place_object_basket' and role_evidence.get('role') == 'basket-carrier':
                from .subtask_contract import adopt_basket_carrier_labels
                try:
                    adopt_basket_carrier_labels(labels, role_evidence)
                except ValueError as error:
                    rejection = f'carrier_annotation_incomplete:{error}'
                    break
            if args.require_isolated_subtasks and kind == 'T_pause':
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1367')
            if len(labels) != data['frames']:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1378')
            if args.pause_protocol == DEPENDENCY_PROTOCOL or getattr(args, 'variational_pause_request', None):
                from .dependency_data import gate_labels
                bits = gate_labels(trace, [r['physics_step'] for r in labels])
                for (row, gate) in zip(labels, bits, strict=True):
                    row.update(gate)
            for (frame, row) in enumerate(labels):
                if task != 'lift_pot':
                    continue
                following = labels[frame + 1] if frame + 1 < len(labels) else None
                dt = None if following is None else (following['physics_step'] - row['physics_step']) / 250
                row['next_action_dt_seconds'] = dt
                row['next_action_valid'] = bool(dt is not None and dt > 0 and row['physical_label_valid'] and following['physical_label_valid'] and (following['subtask'] == row['subtask']))
                row.update(task=task, goal=task_spec(task)['goal'])
            if text_version is not None:
                from .variational_text_profile import apply_label, goal as reviewed_goal
                variant = normalize_role_variant(os.environ.get('W2_ROLE_VARIANT'))
                for row in labels:
                    row.update(task=task, arm=row.get('arm', 'left'), role_variant=variant, goal=reviewed_goal(task, variant))
                labels = [apply_label(row) for row in labels]
            label_file = root / f'{cell.episode_id}.labels.jsonl'
            label_file.write_text(''.join((json.dumps(row) + '\n' for row in labels)))
            hdf5 = root / data['hdf5']
            video = root / f'{cell.episode_id}.labels.mp4'
            video = None
            reference_path = Path(clean['traj']).resolve()
            if reference_path.is_relative_to(output.resolve()):
                reference_path = reference_path.relative_to(output.resolve())
            record = {'episode_id': cell.episode_id, 'embodiment': embodiment, 'task': task, 'goal': task_spec(task)['goal'], 'scene_seed': seed, 'split': args.split, 'accepted_pair': False, 'kind': kind, 'pause_seconds': seconds if kind != 'clean' else 0, 'pause_anchor_rule': sampling['sampled_phase'] if sampling else 'first recorded 3.5cm pre-grasp waypoint' if task == 'lift_pot' else 'right tape fraction', 'pause_sampling': sampling if kind != 'clean' else None, 'pause_protocol': args.pause_protocol, **({'reference_label_compatibility': attempt['reference_label_compatibility']} if attempt.get('reference_label_compatibility') else {}), 'pause_fraction': fraction, 'reference_trajectory': str(reference_path), 'frames': len(labels), 'subtask_counts': dict(counts), 'masked_frames': masked, 'labels': str(label_file.relative_to(output)), 'hdf5': str(hdf5.relative_to(output)), 'video': video and str(video.relative_to(output)), 'terminal_hold': sink.strict_summary, **({'lift_level_success': sink.lift_level_summary} if sink.lift_level_summary is not None else {}), 'tail_physics_steps': sink.tail_physics_steps, 'success_criterion': 'bilateral-grasp-stable-v1' if task == 'lift_pot' else SCAN_COLLECTION_PROTOCOL if scan_workflow else 'physical-completion-v1' if collection_pause_protocol in ROLLER_STRICT_PROTOCOLS else 'w2-v4-task-success', 'expert_subgoals': None if task == 'lift_pot' else str((root / 'expert-subgoals.json').relative_to(output)), 'left_roles': sorted({row['role'] for row in labels if row.get('role')}), **role_evidence, 'allow_nondependency_pause': args.allow_nondependency_pause, **mirrored_episode_metadata(task, labels, sink.env, role_evidence), **engine_metadata()}
            if text_version is not None:
                current_events = []
                for group in stage_segments(labels, minimum_frames=1):
                    (first, last) = (labels[group[0]], labels[group[-1]])
                    current_events.append({'arm': first['arm'], 'stage_id': first['subtask'], 'object': first.get('object'), 'instruction': first['instruction'], 'start_tick': first['physics_step'], 'end_tick': last['physics_step'] + 1, 'task_instruction_version': text_version})
                current_event_file = root / f'{cell.episode_id}.reviewed-events.json'
                runner.write_json_atomic(str(current_event_file), current_events)
                record.update(goal=reviewed_goal(task, variant), task_instruction_version=text_version, source_expert_subgoals=record['expert_subgoals'], expert_subgoals=str(current_event_file.relative_to(output)))
            if kind != 'clean' and (args.pause_protocol == DEPENDENCY_PROTOCOL or getattr(args, 'variational_pause_request', None)) and sampling:
                event = sampling['actual_tape_hold']
                during = [r for r in labels if event['first_index'] <= r['physics_step'] <= event['last_index']]
                record['event_gate_summary'] = {'frames': len(during), 'wait_frames': sum((r['wait_label'] for r in during)), 'all_episode_wait_frames': sum((r['wait_label'] for r in labels)), 'note': 'outside controls describe event placement; earlier natural waits retain actual teacher labels'}
            summary['episodes'].append(record)
            runner.write_json_atomic(str(output / 'summary.json'), summary)
            print(json.dumps(record), flush=True)
            (sink.env, sink.ctx) = (None, None)
            sinks.clear()
        if rejection is None and task == 'lift_pot' and (not args.clean_only) and (args.pause_protocol != DEPENDENCY_PROTOCOL):
            delay_record = summary['episodes'][-1]
            if not delay_record['subtask_counts'].get('wait', 0):
                rejection = 'T_pause:no_wait_frames'
        if rejection is not None:
            rejected = {'scene_seed': seed, 'reason': rejection}
            summary['pair_rejections'].append(rejected)
            runner.write_json_atomic(str(output / 'summary.json'), summary)
            print(json.dumps({'event': 'pair_rejected', **rejected}), flush=True)
            for previous in sinks:
                (previous.env, previous.ctx) = (None, None)
            sinks.clear()
            continue
        for record in summary['episodes'][pair_start:]:
            record['accepted_pair'] = True
        accepted_scenes += 1
        summary['accepted_scenes'] = accepted_scenes
        runner.write_json_atomic(str(output / 'summary.json'), summary)
        if accepted_scenes == args.target_scenes and (not args.fixed_candidates):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1533')
    if accepted_scenes != args.target_scenes and (not args.fixed_candidates):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1535')
    accepted = [r for r in summary['episodes'] if r['accepted_pair']]
    present = {stage for row in accepted for stage in row['subtask_counts']}
    required = set(instructions) - {'wait'} if args.clean_only or args.pause_protocol == DEPENDENCY_PROTOCOL else set(instructions)
    if accepted and task == 'lift_pot' and (not required.issubset(present)):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1542')
    if task == 'lift_pot' and args.pause_protocol != DEPENDENCY_PROTOCOL and (not all((r['subtask_counts'].get('wait', 0) for r in accepted if r['kind'] == 'T_pause'))):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1544')
    summary.update(status='completed', accepted_scenes=accepted_scenes, labels=sorted(present), rules_version=runner.RULES_VERSION)
    runner.write_json_atomic(str(output / 'summary.json'), summary)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=1, help='Collector processes per shard')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--worker-plan', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--candidate-seed-registry', type=Path, help='Explicit frozen ABC allocation; legacy seed ranges remain the default')
    parser.add_argument('--variational-pause-request', type=json.loads, help='Explicit C region/source manifest; never passed to policy observations')
    parser.add_argument('--native-reference-only', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--epishelf', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--encoding', default='mkv/ffv1:gop=1', help='Epishelf lossless video encoding')
    parser.add_argument('--encoding-threads', type=int, default=2)
    parser.add_argument('--threads', type=int, help='CPU threads per worker; default is min(8, allocated CPUs / workers)')
    parser.add_argument('--camera-mode', choices=('ego', 'all', 'none'), default='ego')
    parser.add_argument('--embodiment', choices=ROBOT_CHOICES, default='aloha-agilex')
    parser.add_argument('--embodiment-dir', type=Path, help='Prepared YAM RoboTwin assets (config.yml and planners)')
    parser.add_argument('--lazy-planner', action='store_true', help='Initialize replay cuRobo only if a replan needs it')
    parser.add_argument('--reference-root', type=Path, help='Completed serial collection with fixed expert trajectories')
    parser.add_argument('--allow-partial-reference', action='store_true', help='Reuse individually verified native successes from a failed paired collection')
    parser.add_argument('--fixed-candidates', action='store_true', help='Try every seed, including failures; for benchmarking')
    parser.add_argument('--async-video', action=argparse.BooleanOptionalAction, default=False, help='Overlap annotated video encoding with simulation')
    parser.add_argument('--task', choices=tuple(TASKS), default='lift_pot')
    parser.add_argument('--pause-fraction', type=float, default=0.35)
    parser.add_argument('--pause-protocol', choices=('fixed-pilot', *SAMPLED_PAUSE_PROTOCOLS), default='fixed-pilot')
    parser.add_argument('--pause-seed', type=int, default=20261022)
    parser.add_argument('--dependency-kind', choices=('T_pause', 'T_slowfast'), default='T_pause')
    parser.add_argument('--dependency-outside', action='store_true')
    parser.add_argument('--dependency-rate-range', nargs=2, type=float)
    parser.add_argument('--dependency-episode-index', type=int, default=100)
    parser.add_argument('--dependency-current-semantics', action='store_true', help='Include current evaluation skill windows and record measured YAM state separately')
    parser.add_argument('--task-instruction-version', choices=('variational-native11-text-v1',), help='Use the reviewed ABC goal/subgoal text; legacy default is unchanged')
    parser.add_argument('--lift-level-profile', help='Require the explicit whole-lift level profile during new collection')
    parser.add_argument('--no-label-video', action='store_true', help='Keep training RGB but omit redundant caption videos')
    parser.add_argument('--pause-seconds', type=int, choices=(1, 2), help='Fix the ID hold duration for exact clean/1s/2s collection quotas')
    parser.add_argument('--role-filter', choices=('any', 'x_negative', 'x_positive'), default='any')
    parser.add_argument('--object-side-signature', choices=('any', 'LRL', 'RLR'), default='any')
    parser.add_argument('--require-bilateral-layout', action='store_true')
    parser.add_argument('--allow-nondependency-pause', action='store_true', help='Include other roles using right pregrasp pauses labelled left_dependency=false')
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--in-container', action='store_true')
    parser.add_argument('--target-scenes', type=int, default=2)
    parser.add_argument('--candidate-start', type=int, default=70001)
    parser.add_argument('--candidate-count', type=int, default=20)
    parser.add_argument('--pause-offset', type=int, default=0)
    parser.add_argument('--split', choices=('train-pilot', 'train', 'validation'), default='train-pilot')
    parser.add_argument('--delayed-only', action='store_true')
    parser.add_argument('--clean-only', action='store_true', help='Capture only the unpaused expert scene')
    parser.add_argument('--require-isolated-subtasks', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--run', default='reproduce')
    parser.add_argument('--index', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    args = parser.parse_args()
    if args.config:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1694')
    if args.embodiment not in ROBOT_CHOICES:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1697')
    if args.clean_only and args.delayed_only:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1699')
    if args.pause_protocol in ROLLER_STRICT_PROTOCOLS and args.task != 'grab_roller':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1701')
    if args.pause_protocol == SCAN_COLLECTION_PROTOCOL:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1703')
    args.embodiment_signature = None
    if not args.embodiment_dir:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1709')
    args.embodiment_dir = Path(args.embodiment_dir).resolve()
    if not (args.embodiment_dir / 'config.yml').is_file():
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1712')
    args.embodiment_dir = str(args.embodiment_dir)
    args.embodiment_signature = bundle_signature(args.embodiment_dir)
    if args.worker:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1720')
    if args.workers < 1 or args.encoding_threads < 1:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1723')
    if args.threads is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1725')
    if args.output is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1728')
    if args.threads < 1:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1730')
    if not 0 < args.target_scenes <= args.candidate_count:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1732')
    if not 0 < args.pause_fraction < 1:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1734')
    registry = json.loads(args.candidate_seed_registry.read_text())
    if registry.get('status') != 'accepted' or not registry.get('common_version_frozen'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1739')
    allocated = set()
    for row in registry['rows']:
        if row['task'] == args.task and row['split'] == args.split:
            allocated.add(row['source_scene_seed'])
            allocated.update(row['new_A_scene_candidates'])
    if not set(range(args.candidate_start, args.candidate_start + args.candidate_count)) <= allocated:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1746')
    if args.in_container:
        if args.workers > 1:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): captions.py:1751')
        collect(args.output, os.environ['FERMATA_ROBOTWIN'], args)
        return
if __name__ == '__main__':
    main()
