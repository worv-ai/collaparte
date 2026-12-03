"""The new A/B/C corpus contract."""
import hashlib
import math
import numpy as np
SCHEMA = 'leftright-variational-abc-v1'
RESAMPLED_TASKS = {'hanging_mug', 'fabrica_beam', 'fabrica_stool', 'fabrica_plumbers_block'}
SAMPLER = 'variational-pause-loguniform-v1'

def sample_pause(task, scene_seed, split, region, *, old_intervals, checkpoint_start, checkpoint_exit, evaluation_anchor, tape_steps, old_pause_anchor=None, new_intervals=None, physics_hz=250, salt=42):
    """Sample C from the old region or its extension through a witnessed exit."""
    if region not in ('old', 'new') or not 0 < checkpoint_start <= checkpoint_exit < tape_steps:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): variational_data.py:128')
    old = np.zeros(tape_steps, dtype=bool)
    old_domain = np.zeros_like(old)
    for (start, end, step) in old_intervals:
        if not (0 < start <= end < tape_steps and step > 0):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): variational_data.py:133')
        old[int(start):int(end) + 1:int(step)] = True
        old_domain[int(start):int(end) + 1] = True
    expanded = np.zeros_like(old)
    expanded[int(checkpoint_start):int(checkpoint_exit) + 1] = True
    if not 0 <= evaluation_anchor < tape_steps or not expanded[int(evaluation_anchor)]:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): variational_data.py:139')
    anchor = max((end for (_, end, _) in old_intervals)) if old_pause_anchor is None else int(old_pause_anchor)
    additional = expanded & ~old_domain & (np.arange(tape_steps) >= anchor)
    if not (old | additional)[int(evaluation_anchor)]:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): variational_data.py:151')
    available = old if region == 'old' else additional
    candidates = np.flatnonzero(available)
    if not len(candidates):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): variational_data.py:155')
    key = f'{SAMPLER}:{salt}:{task}:{scene_seed}:{split}:{region}'.encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    requested = float(math.exp(rng.uniform(math.log(0.5), math.log(4))))
    steps = int(round(requested * physics_hz))
    tick = int(rng.choice(candidates))
    return {'protocol': SAMPLER, 'region': region, 'random_seed': seed, 'task': task, 'scene_seed': scene_seed, 'split': split, 'kind': 'T_pause', 'alpha': 0.0, 'outside_dependency': False, 'duration_distribution': 'log-uniform[0.5,4]', 'requested_seconds': requested, 'pause_steps': steps, 'pause_seconds': steps / physics_hz, 'duration_quantization_seconds': 1 / physics_hz, 'anchor_tick': tick, 'old_intervals': old_intervals, 'checkpoint_start': checkpoint_start, 'old_pause_anchor': anchor, 'new_intervals': new_intervals, 'checkpoint_exit': checkpoint_exit, 'evaluation_anchor': evaluation_anchor, 'tape_steps': tape_steps, 'event_fraction': (tick + 0.5) / tape_steps, 'wait_target': 'actual own-arrival and observed partner-dependency hold; not the sampled region'}
