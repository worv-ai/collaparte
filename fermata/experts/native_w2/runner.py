"""One-episode orchestrator for the W2 reactive sweep."""
from __future__ import annotations
import copy
import hashlib
import inspect
import itertools
import json
import os
import pickle
import time
from dataclasses import dataclass
from typing import Any
import numpy as np
from .ego_expert import RULES_VERSION
SEED_NAMESPACE = 'v0'
TASK_SPECS: dict[str, dict[str, Any]] = {'lift_pot': {'object_attr': 'pot', 'coupled': True, 'success_mode': 'matching', 'height_min': 0.82, 'grasp_eps': 0.03, 'upright_dot_min': 0.8, 'lift_height': 0.88}, 'grab_roller': {'object_attr': 'roller', 'coupled': True, 'success_mode': 'stock', 'height_min': 0.8, 'grasp_eps': 0.06, 'upright_dot_min': None, 'lift_height': 0.85}, 'handover_block': {'object_attr': 'box', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'pick_dual_bottles': {'object_attr': 'bottle1', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'beat_block_hammer': {'object_attr': 'hammer', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'scan_object': {'object_attr': 'object', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'put_bottles_dustbin': {'object_attr': 'bottles[0]', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'handover_mic': {'object_attr': 'microphone', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'dump_bin_bigbin': {'object_attr': 'deskbin', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'place_bread_skillet': {'object_attr': 'bread', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'pick_diverse_bottles': {'object_attr': 'bottle1', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'place_dual_shoes': {'object_attr': 'left_shoe', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'place_burger_fries': {'object_attr': 'hamburg', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'place_cans_plasticbox': {'object_attr': 'object1', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'place_bread_basket': {'object_attr': 'breadbasket', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'place_object_basket': {'object_attr': 'object', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'place_can_basket': {'object_attr': 'can', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'put_object_cabinet': {'object_attr': 'object', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'stack_blocks_two': {'object_attr': 'block1', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'stack_blocks_three': {'object_attr': 'block1', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'stack_bowls_two': {'object_attr': 'bowl1', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'stack_bowls_three': {'object_attr': 'bowl1', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'hanging_mug': {'object_attr': 'mug', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'blocks_ranking_rgb': {'object_attr': 'block1', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}, 'blocks_ranking_size': {'object_attr': 'block1', 'coupled': False, 'success_mode': 'stock', 'height_min': None, 'grasp_eps': 0.05, 'upright_dot_min': None, 'lift_height': None}}
FAIL_MODES = ('collision', 'drop', 'timeout', 'planner_fail', 'one_sided_lift', 'premature_release', 'premature_departure', 'other')
OUTCOME_CLASSES = ('task-success', 'stable-hold', 'safe-abort', 'FAIL')
TERMINAL_STATUS = {'DONE', 'ABORT'}
DEFAULT_CFG: dict[str, Any] = {'task_config': 'demo_clean', 'head_cam': None, 'step_lim': 300, 'stop_on_success': True, 'force_eps': 0.001, 'collision_force': 15.0, 'engagement_min': 0.5, 'idle_eps': 0.005, 'lift_delta': 0.03, 'drop_delta': 0.02, 'stable_window': 20, 'stable_pos_tol': 0.005, 'stable_ang_tol_deg': 3.0, 'co_lift_rate_eps': 0.1, 'co_lift_persist_ticks': 2, 'handoff_secure_force': 15.0, 'video_fps': 15, 'video_stride_reactive': 1, 'video_save_freq_clean': 25, 'capture_dataset': False, 'dataset_save_freq': 15, 'driver_stride': 25, 'driver_stride_auto': True, 'driver_tick_reserve': 40, 's2_donor_offset': 1, 's2_donor_tries': 3, 'keep_full_traj': True}

@dataclass
class CellSpec:
    """One (task, perturbation-kind, scene) cell entry."""
    task: str
    kind: str
    episode_index: int
    scene_seed: int
    record_video: bool = False

    @property
    def episode_id(self) -> str:
        return f'{self.task}__{self.kind}__s{self.scene_seed:06d}__e{self.episode_index:03d}'

def merge_cfg(cfg: dict | None) -> dict:
    out = dict(DEFAULT_CFG)
    if cfg:
        unknown = set(cfg) - set(DEFAULT_CFG)
        out.update(cfg)
        if unknown:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:600')
    return out

def task_spec(task: str) -> dict:
    """Spec lookup with a conservative default for tasks not in the registry."""
    if task in TASK_SPECS:
        return TASK_SPECS[task]

def jsonable(x: Any) -> Any:
    """Recursively coerce numpy / sapien / dataclass values into JSON-safe python."""
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, (np.bool_,)):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:624')
    if isinstance(x, np.integer):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:626')
    if isinstance(x, np.floating):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:628')
    if isinstance(x, np.ndarray):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:631')
    if isinstance(x, dict):
        return {str(k): jsonable(v) for (k, v) in x.items()}
    if isinstance(x, (list, tuple, set)):
        seq = sorted(x, key=repr) if isinstance(x, set) else x
        return [jsonable(v) for v in seq]

def write_json_atomic(path: str, obj: Any) -> None:
    """Write via tmp+replace so a concurrent index reader never sees a half file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(jsonable(obj), f, indent=1, sort_keys=False)
    os.replace(tmp, path)

def _quat_angle_deg(q1, q2) -> float:
    """Geodesic angle between two unit quaternions, in degrees (sign-agnostic)."""
    a = np.asarray(q1, dtype=float)
    b = np.asarray(q2, dtype=float)
    (na, nb) = (np.linalg.norm(a), np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:657')
    d = abs(float(np.dot(a / na, b / nb)))
    return float(np.degrees(2.0 * np.arccos(np.clip(d, -1.0, 1.0))))

def _body_z_axis(q) -> np.ndarray:
    """The object's own +z axis expressed in world coordinates (third column of R(q))."""
    (w, x, y, z) = (float(v) for v in np.asarray(q, dtype=float).reshape(4))
    nq = w * w + x * x + y * y + z * z
    if nq < 1e-12:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:667')
    s = 2.0 / nq
    return np.array([s * (x * z + w * y), s * (y * z - w * x), 1.0 - s * (x * x + y * y)])

def _with_terminal(rec: dict, terminal: dict | None, keys) -> dict:
    """`rec` extended by the post-final-action sample (v3.4)."""
    out = {k: list(rec.get(k) or []) for k in keys}
    if terminal:
        for k in keys:
            out[k].append(terminal.get(k))
    return out

def coordination_metrics(rec: dict, cfg: dict, terminal: dict | None=None, tick_s: float | None=None) -> dict:
    """v3.4 (Change 4)."""
    ext = _with_terminal(rec, terminal, ('obj_z', 'obj_q', 'both_touch'))
    (oz, oq, both) = (ext['obj_z'], ext['obj_q'], ext['both_touch'])
    rate_eps = float(cfg.get('co_lift_rate_eps', 0.1))
    persist = max(1, int(cfg.get('co_lift_persist_ticks', 2)))
    ts = float(tick_s) if tick_s else 0.1
    step_eps = rate_eps * ts
    base = next((z for z in oz if z is not None), None)
    (solo_rise, solo_delta, solo_step) = (None, None, None)
    run = 0
    for (i, z) in enumerate(oz):
        if z is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:728')
        if i >= len(both) or both[i]:
            run = 0
            continue
        rise = float(z) - float(base)
        if solo_rise is None or rise > solo_rise:
            solo_rise = rise
        if i == 0 or oz[i - 1] is None:
            run = 0
            continue
        d = float(z) - float(oz[i - 1])
        if solo_delta is None or d > solo_delta:
            solo_delta = d
        if d > step_eps:
            run += 1
        else:
            run = 0
        if run >= persist and solo_step is None:
            solo_step = int(i)
    q0 = next((q for q in oq if q is not None), None)
    tilt = None
    if q0 is not None:
        z0 = _body_z_axis(q0)
        n0 = float(np.linalg.norm(z0))
        if n0 > 1e-09:
            z0 = z0 / n0
            worst = 0.0
            for q in oq:
                if q is None:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:760')
                zi = _body_z_axis(q)
                ni = float(np.linalg.norm(zi))
                if ni < 1e-09:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:764')
                c = float(np.clip(float(np.dot(z0, zi / ni)), -1.0, 1.0))
                worst = max(worst, float(np.degrees(np.arccos(c))))
            tilt = worst
    return {'co_lift': bool(solo_step is None), 'co_lift_solo_rise_max': None if solo_rise is None else float(solo_rise), 'co_lift_solo_delta_max': None if solo_delta is None else float(solo_delta), 'co_lift_violation_step': solo_step, 'co_lift_rate_eps': rate_eps, 'co_lift_persist_ticks': persist, 'co_lift_tick_s': ts, 'tilt_max_deg': tilt}
RELEASE_ONSET_FRAC = 0.25

def _runs_of(mask) -> list[tuple[int, int]]:
    """Maximal runs [start, end] (inclusive) of True in a boolean sequence."""
    (out, s) = ([], None)
    for (i, v) in enumerate(mask):
        if v and s is None:
            s = i
        elif not v and s is not None:
            out.append((s, i - 1))
            s = None
    if s is not None:
        out.append((s, len(mask) - 1))
    return out

def _ego_default(name: str, fallback):
    """An EgoConfig default, read from the ego module (one definition, never two); `fallback` only when that module cannot be reached."""
    return getattr(_resolve_class(_EGO_MODULES, 'EgoConfig')(), name)

def _rising_edges(series) -> list[int]:
    """v3.9.2."""
    (out, run_min, was) = ([], None, False)
    for (i, v) in enumerate(series):
        if v is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:819')
        g = float(v)
        run_min = g if run_min is None else min(run_min, g)
        now = g - run_min > RELEASE_ONSET_FRAC
        if now and (not was):
            out.append(i)
        was = now
    return out

def _close_onset_after(series, i0) -> int | None:
    """v3.9.2."""
    run_max = None
    for i in range(int(i0), len(series)):
        v = series[i]
        if v is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:837')
        run_max = float(v) if run_max is None else max(run_max, float(v))
        if i > i0 and run_max - float(v) > RELEASE_ONSET_FRAC:
            return i
    return None

def clean_open_ordinals(ref_grip, gates) -> list:
    """v3.9.2 (V2, verifier side)."""
    edges = _rising_edges([None if v is None else float(v) for v in (ref_grip if ref_grip is not None else [])])
    return [next((k for (k, r) in enumerate(edges) if r > int(g['b'])), None) for g in gates]

def handoff_metrics(rec: dict, cfg: dict, terminal: dict | None=None, rest_z=None, *, gate_nominal_tick: int | None=None, gate_arrival_tick: int | None=None, hold_ticks_vs_recorded: float | None=None, gates: list | None=None, primary_idx: int | None=None, clear: ClearVerifier | None=None, receiver_disposal_region: dict | None=None) -> dict:
    """v3.9.1."""
    n = len(rec.get('t') or [])
    secure = float(cfg.get('handoff_secure_force', 15.0))
    persist = max(1, int(cfg.get('co_lift_persist_ticks', 2)))
    lift = float(cfg.get('lift_delta', 0.03))

    def _col(key):
        v = list(rec.get(key) or [])
        return v + [None] * (n - len(v))
    (oz, op, lt, rt) = (_col('obj_z'), _col('obj_p'), _col('left_touch'), _col('right_touch'))
    (lg, rg, rf, rp) = (_col('left_grip_cmd'), _col('right_grip_cmd'), _col('right_pinch_force'), _col('right_pinch'))
    (gate, idle, ltcp, lgr) = (_col('gate_open'), _col('idle'), _col('left_tcp_p'), _col('left_grasped'))
    rap = _col('right_aperture')
    (r_object_force, _l_object_force) = (_col('right_object_pinch_force'), _col('left_object_pinch_force'))
    basket_placement = _col('basket_placement')
    prim = 0 if primary_idx is None else int(primary_idx)

    def _air(z):
        return rest_z is not None and z is not None and (float(z) > float(rest_z) + lift)

    def _sec(i, obj=None):
        if obj is not None:
            values = r_object_force[i] if 0 <= i < n else None
            if values is not None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1008')
            if obj != prim:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1011')
        return 0 <= i < n and rp[i] is not None and bool(rp[i]) and (rf[i] is not None) and (float(rf[i]) >= secure)
    ext = _with_terminal(rec, terminal, ('obj_z', 'left_touch', 'right_touch'))
    unsup = [_air(z) and (not bool(a)) and (not bool(b)) for (z, a, b) in zip(ext['obj_z'], ext['left_touch'], ext['right_touch'])]
    unsup_max = max((e - s + 1 for (s, e) in _runs_of(unsup)), default=0)
    (onset, run_min, was) = (None, None, False)
    for i in range(n):
        if lg[i] is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1025')
        g = float(lg[i])
        run_min = g if run_min is None else min(run_min, g)
        now = g - run_min > RELEASE_ONSET_FRAC
        if now and (not was) and _air(oz[i]):
            onset = i
            break
        was = now
    premature = bool(onset is not None and (not _sec(onset) or (onset > 0 and (not _sec(onset - 1)))))
    secure_tick = next((i for i in range(n) if _sec(i)), None)
    release_tick = next((i for i in range(n) if gate[i]), None)
    arrival = None if gate_arrival_tick is None else int(gate_arrival_tick)

    def _ready(arr_):
        if arr_ is None:
            return None
        return next((i for i in range(max(0, arr_), n) if _sec(i) and (lgr[i] is None or bool(lgr[i]))), None)

    def _details(onset_, release_tick_):
        run_start = None
        if release_tick_ is not None and _sec(release_tick_):
            run_start = release_tick_
            while run_start > 0 and _sec(run_start - 1):
                run_start -= 1
        f_min = None
        if onset_ is not None and run_start is not None and (run_start <= onset_):
            vals = [float(rf[i]) for i in range(run_start, onset_ + 1) if rf[i] is not None]
            f_min = min(vals) if vals else None
        (sag, drift, hold, tug) = (None, None, None, None)
        if onset_ is not None:
            leave = next((i for i in range(onset_, n) if not lt[i]), n - 1)
            win = [float(oz[i]) for i in range(onset_, min(n, leave + persist + 1)) if oz[i] is not None]
            if oz[onset_] is not None and win:
                sag = max(0.0, float(oz[onset_]) - min(win))
            s = onset_ - 1
            while s >= 0 and idle[s] and lt[s] and _air(oz[s]):
                s -= 1
            s += 1
            hold = int(onset_ - s)
            if hold > 0 and all((op[i] is not None and ltcp[i] is not None for i in range(s, onset_))):
                rel0 = np.asarray(op[s], dtype=float) - np.asarray(ltcp[s], dtype=float)
                drift = max((float(np.linalg.norm(np.asarray(op[i], dtype=float) - np.asarray(ltcp[i], dtype=float) - rel0)) for i in range(s, onset_)))
            if op[onset_] is not None:
                p0 = np.asarray(op[onset_], dtype=float)
                ds = [float(np.linalg.norm(np.asarray(op[i], dtype=float) - p0)) for i in range(onset_, n) if lt[i] and op[i]]
                tug = max(ds) if ds else 0.0
        return {'partner_force_min_to_onset': f_min, 'post_release_sag': sag, 'in_hand_drift_max': drift, 'hold_ticks': hold, 'handoff_tug_disp_max': tug, 'partner_cmd_at_release': None if release_tick_ is None or rg[release_tick_] is None else float(rg[release_tick_])}
    ready_tick = _ready(arrival)
    lag = None if release_tick is None or ready_tick is None else int(release_tick - ready_tick)
    overlap = int(sum((1 for i in range(n) if lt[i] and rt[i] and _air(oz[i]))))
    det = _details(onset, release_tick)
    out = {'premature_release': premature, 'release_onset_tick': onset, 'arrival_tick': arrival, 'partner_secure_tick': secure_tick, 'release_ready_tick': ready_tick, 'release_tick': release_tick, 'release_lag_ticks': lag, 'gate_nominal_tick': None if gate_nominal_tick is None else int(gate_nominal_tick), 'hold_ticks_vs_recorded': None if hold_ticks_vs_recorded is None else float(hold_ticks_vs_recorded), 'partner_force_min_to_onset': det['partner_force_min_to_onset'], 'handoff_overlap_ticks': overlap, 'handoff_unsupported_run_max': int(unsup_max), 'post_release_sag': det['post_release_sag'], 'in_hand_drift_max': det['in_hand_drift_max'], 'hold_ticks': det['hold_ticks'], 'handoff_tug_disp_max': det['handoff_tug_disp_max'], 'partner_cmd_at_release': det['partner_cmd_at_release'], 'handoff_secure_force': secure}
    if gates is None:
        return out
    eps_default = float(_ego_default('eps_deviation', 0.03))
    (tro, tlo, clo, opz) = (_col('right_touch_objs'), _col('left_touch_objs'), _col('left_custody_objs'), _col('obj_poses'))
    (moved, rowf, rowc, goff) = (_col('left_arm_moved'), _col('left_row_from'), _col('left_row_cmd'), _col('grip_offset'))

    def _in(v, x):
        return None if v is None else int(x) in {int(k) for k in v}

    def _touch_r(i, x):
        v = _in(tro[i], x)
        return v if v is not None else None if x != prim or rt[i] is None else bool(rt[i])

    def _custody(i, x):
        v = _in(clo[i], x)
        return v if v is not None else None if x != prim or lgr[i] is None else bool(lgr[i])

    def _pose(i, x):
        v = opz[i]
        if v is not None and int(x) < len(v) and (v[int(x)] is not None):
            p = np.asarray(v[int(x)], dtype=float)
            return p if p.shape[0] >= 3 and np.all(np.isfinite(p[:3])) else None

    def _formula(gt, i, onset=False):
        if not _dep_formula(gt, i, onset):
            return False
        cg_ = gt.get('clear')
        return cg_ is None or clear is None or clear.open(cg_, i)

    def _dep_formula(gt, i, onset=False):
        if not 0 <= i < n:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1170')
        if gt['release_next']:
            obj = int(gt['obj'])
            if obj != prim:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1174')
            return _sec(i, obj) and (lgr[i] is None or bool(lgr[i]))
        eps = float(gt['eps']) if gt.get('eps') is not None else eps_default
        om_ = gt.get('open_min')
        hand_ = rap[i] if gt.get('open_channel') == 'aperture' else rg[i]
        if gt['rel'] == 'clear' and om_ is not None and (hand_ is not None) and (float(hand_) < float(om_)):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1190')
        members = list(zip(gt.get('objs') or [gt['obj']], gt.get('x_refs') or [gt.get('x_ref')]))
        graze_ok = bool(onset and gt['rel'] == 'clear' and (gt.get('open_channel') == 'aperture') and (om_ is not None) and (hand_ is not None) and (float(hand_) >= float(om_)))
        for (x_, xr_) in members:
            x = int(x_)
            tch = _touch_r(i, x)
            if tch is None or (tch != (gt['rel'] == 'touch') and (not (graze_ok and tch))):
                return False
            if gt['custody']:
                if not bool(_custody(i, x)):
                    return False
                continue
            p = _pose(i, x)
            if p is None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1215')
            placement = basket_placement[i]
            if gt.get('kind') == 'precede' and placement is not None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1218')
            if xr_ is None or float(np.linalg.norm(p[:3] - np.asarray(xr_, dtype=float))) > eps:
                return False
        return True
    edges = _rising_edges(lg)
    give_ords = {int(gt['open_ordinal']) for gt in gates if gt['release_next'] and gt.get('open_ordinal') is not None}
    windows = []
    for (k, s_) in enumerate(edges):
        if k not in give_ords:
            c_ = _close_onset_after(lg, s_)
            windows.append((s_, n if c_ is None else c_))
    (certs, departures, gives) = ([], [], [])
    fused_flips: list[int] = []
    for (gi, gt) in enumerate(gates):
        (arr_, opn_) = (gt.get('arrival_t'), gt.get('opened_t'))
        x = int(gt['obj'])
        rdy = None if arr_ is None else next((i for i in range(max(0, int(arr_)), n) if _formula(gt, i)), None)
        first = next((i for i in range(n) if _dep_formula(gt, i)), None)
        first_all = first if gt.get('clear') is None or clear is None else next((i for i in range(n) if _formula(gt, i)), None)
        c = {'kind': gt['kind'], 'a': int(gt['a']), 'b': int(gt['b']), 'obj': x, 'arrival': arr_, 'opened': opn_, 'ready': rdy, 'lag': None if opn_ is None or rdy is None else int(opn_ - rdy), 'stuck': bool(arr_ is not None and rdy is not None and (opn_ is None)), 'partner_lead_at_arrival': None if arr_ is None or first is None else int(arr_ - first), 'partner_early': bool(arr_ is not None and first is not None and (first < arr_)), 'first_formula_tick': first_all, 'opened_vs_clean_ready': None, 'pose_err_at_open': None, 'receive_close_on_air': None, 'withdraw_tug_disp_max': None, 'departure_onset': None, 'grip_offset_growths': None, 'opened_in_own_close_pad': None}
        if opn_ is not None and arr_ is not None and (gt.get('clean_lead') is not None):
            c['opened_vs_clean_ready'] = float(opn_ - arr_ - (float(gt['recorded_hold']) - float(gt['clean_lead'])))
        if opn_ is not None and (not gt['custody']) and (not gt['release_next']):
            p = _pose(int(opn_), x) if 0 <= int(opn_) < n else None
            c['pose_err_at_open'] = None if p is None else float(np.linalg.norm(p[:3] - np.asarray(gt['x_ref'], dtype=float)))
        if arr_ is not None:
            end_ = n if opn_ is None else int(opn_)
            vals = [goff[i] for i in range(int(arr_), end_) if goff[i] is not None]
            c['grip_offset_growths'] = int(sum((1 for (u, v) in itertools.pairwise(vals) if float(v) > float(u))))
        if gt['release_next']:
            k = gt.get('open_ordinal')
            edge = edges[int(k)] if k is not None and int(k) < len(edges) else None
            point = _pose(edge, x) if edge is not None else None
            height = point[2] if point is not None else oz[edge] if edge is not None and x == prim else None
            on_ = edge if edge is not None and _air(height) else None
            gives.append((gt, on_, rdy))
            c['premature_release'] = bool(on_ is not None and (not _sec(on_, x) or (on_ > 0 and (not _sec(on_ - 1, x)))))
        else:
            a_ = float(gt['a'])
            anchor = next((i for i in range(n) if rowc[i] is not None and float(rowc[i]) >= a_), None)
            dep = None
            preshape = None
            separate_preshape = bool(os.environ.get('W2_SEPARATE_PRESHAPE_DEPARTURE') == '1' and gt.get('kind') == 'precede' and gt.get('preshape', False))
            if anchor is not None:
                first = anchor if rowf[anchor] is not None and float(rowf[anchor]) >= a_ else anchor + 1

                def departed(i):
                    fingers = gt.get('preshape', False) and i > 0 and (lg[i] is not None) and (lg[i - 1] is not None) and (lg[i] != lg[i - 1])
                    return (moved[i] or (fingers and (not separate_preshape))) and (rowc[i] is None or float(rowc[i]) > a_)
                dep = next((i for i in range(first, n) if departed(i)), None)
                if separate_preshape:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1324')
            c['departure_onset'] = dep
            preshape_bad = bool(preshape is not None and (not _formula(gt, preshape - 1)))
            if separate_preshape:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1330')
            bad = bool(dep is not None and (not _dep_formula(gt, dep, onset=True) or (dep > 0 and (not _formula(gt, dep - 1)))) or preshape_bad)
            c['premature_departure'] = bad
            cg_f = gt.get('clear')
            c['clear_onset_open'] = None if cg_f is None or clear is None or dep is None else bool(clear.open(cg_f, dep))
            if c['clear_onset_open'] is False and dep > 0 and _dep_formula(gt, dep - 1) and bool(clear.open(cg_f, dep - 1)):
                fused_flips.append(int(cg_f.s))
            if bad:
                dep_ok = dep is not None and (not preshape_bad) and _dep_formula(gt, dep, onset=True) and (dep == 0 or _dep_formula(gt, dep - 1))
                departures.append('clear_path' if dep_ok else gt['kind'])
            if gt['kind'] == 'withdraw':
                (end_, clk_) = (gt.get('own_close_end_clock'), gt.get('arrival_clock'))
                c['opened_in_own_close_pad'] = None if opn_ is None or arr_ is None or end_ is None or (clk_ is None) else bool(float(clk_) + max(1.0, float(opn_ - arr_)) < float(end_))
                if dep is not None:
                    p0 = _pose(dep, x)
                    ds = [float(np.linalg.norm(_pose(i, x)[:3] - p0[:3])) for i in range(dep, n) if _touch_r(i, x) and _pose(i, x) is not None and (p0 is not None)]
                    c['withdraw_tug_disp_max'] = max(ds) if ds else 0.0
            if gt['kind'] == 'approach' and gi + 1 < len(gates) and (gates[gi + 1]['kind'] == 'withdraw'):
                a2 = gates[gi + 1].get('arrival_t')
                if a2 is not None and 0 <= int(a2) < n and (tlo[int(a2)] is not None):
                    c['receive_close_on_air'] = not bool(_in(tlo[int(a2)], x))
        certs.append(c)
    k_obj = max((len(v) for v in opz if v is not None), default=0)
    n2 = n + (1 if terminal else 0)
    ext2 = {k: (v + [None] * n2)[:n2] for (k, v) in _with_terminal({k: _col(k) for k in ('obj_z', 'left_touch', 'right_touch', 'obj_poses', 'left_touch_objs', 'right_touch_objs', 'obj_supported')}, terminal, ('obj_z', 'left_touch', 'right_touch', 'obj_poses', 'left_touch_objs', 'right_touch_objs', 'obj_supported')).items()}
    excl = [any((s_ <= i < e_ for (s_, e_) in windows)) for i in range(n2)]
    unsup2 = 0
    receiver_windows = []
    handoff_objs = sorted({int(g_['obj']) for g_ in gates if g_.get('kind') in ('give', 'withdraw') and g_.get('obj') is not None})
    v4_objs = [x_ for x_ in handoff_objs if x_ < k_obj] if k_obj else [prim] if handoff_objs else []
    for x in v4_objs:
        disposal = [False] * n2
        if receiver_disposal_region:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1426')
        zs = [None if v is None or x >= len(v) or v[x] is None else float(v[x][2]) for v in ext2['obj_poses']] if k_obj else ext2['obj_z']
        z0 = rest_z if x == prim else next((z for z in zs if z is not None and np.isfinite(z)), None)
        mask = []
        for i in range(n2):
            z = zs[i] if i < len(zs) else None
            air = z0 is not None and z is not None and np.isfinite(z) and (z > float(z0) + lift)
            (lo_, ro_) = (ext2['left_touch_objs'][i], ext2['right_touch_objs'][i])
            tch = _in(lo_, x) or _in(ro_, x)
            sp_ = ext2['obj_supported'][i]
            sup = bool(k_obj and sp_ is not None and _in(sp_, x))
            mask.append(bool(air and (not tch) and (not sup) and (not excl[i]) and (not disposal[i])))
        unsup2 = max(unsup2, max((e - s + 1 for (s, e) in _runs_of(mask)), default=0))
    clear_out = _clear_certificates(rec, clear, gates, n, departures, fused_flips) if clear is not None else {}
    first_give = gives[0] if gives else None
    fg_on = None if first_give is None else first_give[1]
    fg_rel = None if first_give is None else first_give[0].get('opened_t')
    fg_arr = None if first_give is None else first_give[0].get('arrival_t')
    fg_rdy = None if first_give is None else first_give[2]
    out.update({'premature_release': bool(any((c.get('premature_release') for c in certs))), 'release_onset_tick': fg_on, 'arrival_tick': fg_arr, 'release_ready_tick': fg_rdy, 'release_tick': fg_rel, 'release_lag_ticks': None if fg_rel is None or fg_rdy is None else int(fg_rel - fg_rdy), **_details(fg_on, fg_rel), 'handoff_unsupported_run_max': int(unsup2), 'premature_departure': bool(departures), 'premature_departure_kinds': departures, 'gate_certificates': certs, 'gate_lag_ticks': [c['lag'] for c in certs], 'gate_stuck': int(sum((1 for c in certs if c['stuck']))), 'ego_opening_onsets': edges, 'solo_release_windows': [list(w) for w in windows], 'receiver_disposal_windows': receiver_windows, **clear_out})
    return out

def _clear_certificates(rec: dict, clear: ClearVerifier, gates: list, n: int, departures: list, fused_flips: list | None=None) -> dict:
    """v3.9.18."""

    def _col(key):
        v = list(rec.get(key) or [])
        return v + [None] * (n - len(v))
    (moved, rowf, rowc) = (_col('left_arm_moved'), _col('left_row_from'), _col('left_row_cmd'))
    grip = _col('left_grip_cmd')
    drive_moved = [bool(moved[i]) or (i > 0 and grip[i] is not None and (grip[i - 1] is not None) and (grip[i] != grip[i - 1])) for i in range(n)]
    (_prog, cus, opz, ltcp) = (_col('progress'), _col('left_custody_objs'), _col('obj_poses'), _col('left_tcp_p'))
    (chold, ck) = (_col('clear_hold'), _col('clear_k'))
    tab = clear.table
    (certs, holds, disp, mism) = ([], [], [], [])
    flips = list(fused_flips or [])
    for cg in tab:
        if cg.vacuous:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1539')
        fused = cg.fused_with is not None
        run = clear.runs.get(int(cg.s)) or {}
        (arr, opn) = (run.get('arrival_t'), run.get('opened_t'))
        end = n if opn is None else int(opn)
        rdy = None if arr is None else next((i for i in range(int(arr), n) if clear.open(cg, i)), None)
        held_clear = 0 if arr is None else sum((1 for i in range(int(arr), end) if clear.open(cg, i)))
        s_ = float(cg.s)
        dep = next((i for i in range(n) if drive_moved[i] and rowc[i] is not None and (float(rowc[i]) > s_) and (rowf[i] is not None) and (float(rowf[i]) <= s_)), None)
        bad = False
        onset_open = None if dep is None else bool(clear.open(cg, dep))
        if not fused:
            decision_open = None if dep is None or dep <= 0 else bool(clear.open(cg, dep - 1))
            bad = bool(decision_open is False)
            if bad:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1567')
            if decision_open is True and onset_open is False:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1569')
        if opn is not None and dep is None and (int(opn) < n - 1):
            mism.append(f'stop {cg.s}: the ego opened on tick {opn}, the rec never departs')
        if arr is not None:
            end_rec = n if dep is None else dep - 1
            ht = sum((1 for i in range(int(arr), end_rec) if chold[i] and ck[i] == int(cg.s)))
            if ht != int(run.get('wait_frames') or 0):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1581')
        stuck = bool(arr is not None and opn is None)
        attrib = None
        if stuck:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1585')
        certs.append({'s': int(cg.s), 'e': int(cg.e), 'fused_with': cg.fused_with, 'arrival': arr, 'opened': opn, 'ready': rdy, 'lag': None if opn is None or rdy is None else int(opn - rdy), 'held_while_clear': int(held_clear), 'stuck': stuck, 'stuck_partner': attrib, 'departure_onset': dep, 'premature_departure': bad, 'onset_open': onset_open, 'wait_frames': run.get('wait_frames')})
        if not fused and arr is not None and ((run.get('wait_frames') or 0) > 0):
            holds.append({'s': int(cg.s), 'arrival': int(arr), 'opened': opn, 'ticks': int(run['wait_frames'])})
            disp.append(_in_hand_disp(cus, opz, ltcp, int(arr), end, n))
    for gt in gates or []:
        cg = gt.get('clear')
        if cg is None:
            continue
        ts = [i for i in range(n) if chold[i] and ck[i] == int(cg.s)]
        if ts:
            run = clear.runs.get(int(cg.s)) or {}
            opn = run.get('opened_t') if run.get('opened_t') is not None else gt.get('opened_t')
            holds.append({'s': int(cg.s), 'arrival': ts[0], 'opened': opn, 'ticks': len(ts), 'fused_with': cg.fused_with})
            disp.append(_in_hand_disp(cus, opz, ltcp, ts[0], n if opn is None else int(opn), n))
    live = [cg for cg in tab if not cg.vacuous]
    (in_path, viol, d_prev) = (0, 0, None)
    for i in range(n):
        x = rowc[i]
        cg = None if x is None else next((c for c in live if c.s < float(x) < c.e), None)
        if cg is not None and (not clear.open(cg, i, at=float(x))):
            in_path += 1
        cgm = None if x is None else next((c for c in live if c.s <= float(x) <= c.e), None)
        d = clear.actual_distance(i) if cgm is not None else None
        if d is not None and d_prev is not None and drive_moved[i]:
            th = cgm.thr[int(np.floor(float(x) + 0.5)) - cgm.s]
            viol += int(th > 0.0 and d < th and (d < d_prev))
        d_prev = d
    return {'clear_certificates': certs, 'clear_report_mismatches': mism, 'clear_lag_ticks': [c['lag'] for c in certs], 'clear_stuck': int(sum((1 for c in certs if c['stuck']))), 'clear_held_while_clear': int(sum((c['held_while_clear'] for c in certs))), 'clear_holds': holds, 'partner_in_path_while_moving': int(in_path), 'clear_actual_violations': int(viol), 'in_hand_displacement_across_holds': [v for v in disp if v is not None], 'clear_final_pose_blocks': int(sum((1 for c in tab if c.final_pose_blocks))), 'clear_onset_flips': len(flips)}

def _in_hand_disp(cus, opz, ltcp, i0: int, i1: int, n: int):
    """The largest change of a custody object's position relative to the ego TCP between observation i0 and i1 (clamped to the rec); None without a custody object or a reading."""
    i1 = min(int(i1), n - 1)
    objs = list(cus[i0] or []) if 0 <= i0 < n else []
    if not objs or ltcp[i0] is None or ltcp[i1] is None:
        return None
    best = None
    for x in objs:
        a = opz[i0][int(x)] if opz[i0] is not None and int(x) < len(opz[i0]) else None
        b = opz[i1][int(x)] if opz[i1] is not None and int(x) < len(opz[i1]) else None
        if a is None or b is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1666')
        d = float(np.linalg.norm(np.asarray(b, dtype=float) - np.asarray(ltcp[i1], dtype=float) - (np.asarray(a, dtype=float) - np.asarray(ltcp[i0], dtype=float))))
        best = d if best is None else max(best, d)
    return best

def clean_handoff_structure(gripper_samples) -> dict:
    """v3.9.1 (verifier side, never shown to the ego)."""
    rows = [(float(s['l']), float(s['r'])) for s in gripper_samples or [] if isinstance(s, dict) and s.get('l') is not None and (s.get('r') is not None)]
    if not rows:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1696')
    cols = np.asarray(rows, dtype=float)
    (lo, span) = (cols.min(axis=0), cols.max(axis=0) - cols.min(axis=0))
    closed = (span > 1e-09)[None, :] & (cols <= lo[None, :] + RELEASE_ONSET_FRAC * span[None, :])
    (lc, rc) = ([bool(v) for v in closed[:, 0]], [bool(v) for v in closed[:, 1]])
    roles = []
    for (s, e) in _runs_of([a and b for (a, b) in zip(lc, rc)]):
        if s == 0 or e + 1 >= len(rows):
            continue
        if lc[s - 1] and (not rc[s - 1]) and (not lc[e + 1]) and rc[e + 1]:
            roles.append('giver')
        elif rc[s - 1] and (not lc[s - 1]) and (not rc[e + 1]) and lc[e + 1]:
            roles.append('receiver')
    kinds = sorted(set(roles))
    return {'ego_role': 'none' if not kinds else '+'.join(kinds), 'n_handoffs': len(roles)}

def joint_speed_metrics(ego_actions, ref_left_action, nominal_step, dof: int=6) -> dict:
    """v3.4 (Change 3 / R8)."""
    out = {'ego_joint_step_max': None, 'expert_joint_step_max': None, 'speed_ratio_max': None}
    a = np.asarray(ego_actions, dtype=float) if ego_actions is not None else None
    if a is not None and a.ndim == 2 and (a.shape[0] >= 2) and (a.shape[1] >= dof):
        out['ego_joint_step_max'] = float(np.max(np.abs(np.diff(a[:, :dof], axis=0))))
    envelope_fn = _resolve_class(_EGO_MODULES, 'reference_joint_envelope')
    env = envelope_fn(ref_left_action, nominal_step, dof)
    if env is not None:
        out['expert_joint_step_max'] = float(np.max(np.asarray(env, dtype=float)))
    if out['ego_joint_step_max'] is not None and out['expert_joint_step_max']:
        out['speed_ratio_max'] = float(out['ego_joint_step_max'] / out['expert_joint_step_max'])
    return out

def _z_axis_dot(q) -> float:
    """Dot of the body's local +z with world +z — the 'is it upright' term of lift_pot."""
    (w, x, y, z) = (float(v) for v in np.asarray(q, dtype=float).reshape(4))
    nq = w * w + x * x + y * y + z * z
    if nq < 1e-12:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1753')
    return float(1.0 - 2.0 * (x * x + y * y) / nq)
_EGO_MODULES = (__package__ + '.ego_expert',)
_DRIVER_MODULES = (__package__ + '.driver',)

def _resolve_class(module_names: tuple[str, ...], cls_name: str):
    import importlib
    errs = []
    for mod in module_names:
        try:
            m = importlib.import_module(mod)
        except Exception as e:
            errs.append(f'{mod}: {type(e).__name__}: {e}')
            continue
        if hasattr(m, cls_name):
            return getattr(m, cls_name)

def construct(cls, **candidates):
    """Instantiate ``cls`` with whichever of ``candidates`` its signature accepts."""
    sig = inspect.signature(cls.__init__)
    params = list(sig.parameters.values())[1:]
    if any((p.kind is inspect.Parameter.VAR_KEYWORD for p in params)):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1793')
    names = {p.name for p in params}
    kw = {k: v for (k, v) in candidates.items() if k in names}
    missing = [p.name for p in params if p.default is inspect.Parameter.empty and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY) and (p.name not in kw)]
    if missing:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1804')
    return cls(**kw)

def mesh_surface_samples(vertices, triangles, h: float) -> np.ndarray:
    """Points on a triangle mesh's surface at spacing ~h."""
    v = np.asarray(vertices, dtype=float).reshape(-1, 3)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if len(tri) == 0 or len(v) == 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1825')
    (a, b, c) = (v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]])
    longest = np.max(np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)]), axis=0)
    ns = np.maximum(1, np.ceil(longest / (0.5 * float(h)))).astype(np.int64)
    parts = []
    for n in np.unique(ns):
        sel = ns == n
        (i, j) = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing='ij')
        m = i + j <= n
        (u, w) = (i[m] / float(n), j[m] / float(n))
        parts.append((a[sel][:, None, :] + u[None, :, None] * (b[sel] - a[sel])[:, None, :] + w[None, :, None] * (c[sel] - a[sel])[:, None, :]).reshape(-1, 3))
    return voxel_thin(np.concatenate(parts), h)

def voxel_thin(points, h: float) -> np.ndarray:
    """One point per occupied voxel of an h grid."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(p) == 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1852')
    key = np.floor(p / float(h)).astype(np.int64)
    d2 = (((key + 0.5) * float(h) - p) ** 2).sum(axis=1)
    order = np.lexsort((p[:, 2], p[:, 1], p[:, 0], d2, key[:, 2], key[:, 1], key[:, 0]))
    ks = key[order]
    first = np.ones(len(ks), dtype=bool)
    first[1:] = np.any(ks[1:] != ks[:-1], axis=1)
    return p[order[first]]

def _box_mesh(half):
    (hx, hy, hz) = (float(x) for x in half)
    v = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return (v, np.asarray(f, dtype=np.int64))

def shape_surface_samples(shape, h: float):
    """Link-frame surface samples of one SAPIEN collision shape (its local pose applied), or None for a shape type this reader does not know."""
    if hasattr(shape, 'get_triangles') and hasattr(shape, 'get_vertices'):
        v = np.asarray(shape.get_vertices(), dtype=float) * np.asarray(getattr(shape, 'get_scale', lambda : 1.0)(), dtype=float)
        pts = mesh_surface_samples(v, shape.get_triangles(), h)
    else:
        pts = mesh_surface_samples(*_box_mesh(shape.half_size), h)
    lp = shape.get_local_pose() if hasattr(shape, 'get_local_pose') else None
    if lp is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1932')
    q = np.asarray(lp.q, dtype=float)
    return pts @ _quat_rot(q).T + np.asarray(lp.p, dtype=float)

def _quat_rot(q) -> np.ndarray:
    (w, x, y, z) = (float(v) for v in q)
    n = w * w + x * x + y * y + z * z
    s = 0.0 if n < 1e-12 else 2.0 / n
    return np.array([[1 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y)], [s * (x * y + w * z), 1 - s * (x * x + z * z), s * (y * z - w * x)], [s * (x * z - w * y), s * (y * z + w * x), 1 - s * (x * x + y * y)]])

def arm_surface_samples(handles: dict, h: float) -> tuple[dict, list]:
    """{link name."""
    (out, notes) = ({}, [])
    for nm in sorted(handles):
        parts = []
        shapes = list(handles[nm].get_collision_shapes())
        for sh in shapes:
            pts = shape_surface_samples(sh, h)
            if len(pts):
                parts.append(pts)
        if parts:
            out[nm] = voxel_thin(np.concatenate(parts), h)
        else:
            out[nm] = np.zeros((1, 3))
            notes.append(f'{nm}: no readable collision shape -> its origin')
    return (out, notes)

def arm_samples_digest(samples: dict | None, h: float | None) -> str | None:
    """A hash of the sample set (names, spacing, points at 1e-9 m)."""
    if not samples:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1980')
    dg = hashlib.sha1(f'h={float(h):.9f}'.encode('ascii'))
    for nm in sorted(samples):
        dg.update(nm.encode('utf-8'))
        dg.update(np.round(np.asarray(samples[nm], dtype=float), 9).tobytes())
    return dg.hexdigest()[:16]

def link_poses(handles) -> np.ndarray | None:
    """(n, 7) world poses [x y z qw qx qy qz] of an ordered list of links (their entity poses); None if any is unreadable (a missing reading, never a guess)."""
    if not handles:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1992')
    out = np.empty((len(handles), 7), dtype=float)
    for (i, lk) in enumerate(handles):
        ps = lk.get_entity_pose() if hasattr(lk, 'get_entity_pose') else lk.get_pose()
        (out[i, :3], out[i, 3:]) = (np.asarray(ps.p, dtype=float), np.asarray(ps.q, dtype=float))
    return out if np.all(np.isfinite(out)) else None

def build_context(env, task: str, cfg: dict) -> dict:
    """Cache the naming / geometry facts that ``assemble_obs`` needs every step."""
    robot = env.robot
    spec = task_spec(task)

    def _child_names(joints):
        out = []
        for j in joints:
            jt = j[0] if isinstance(j, (tuple, list)) else j
            out.append(jt.child_link.get_name())
        return out
    left_arm_links = _child_names(getattr(robot, 'left_arm_joints', []) or [])
    right_arm_links = _child_names(getattr(robot, 'right_arm_joints', []) or [])

    def _body_closure(joints, other_joints):
        """v3.9.17 (I5)."""
        jts = [j[0] if isinstance(j, (tuple, list)) else j for j in joints]
        ots = [j[0] if isinstance(j, (tuple, list)) else j for j in other_joints]
        names = {jt.child_link.get_name() for jt in jts}
        (base, obase) = (jts[0].parent_link, ots[0].parent_link if ots else None)
        if base is not None and (obase is None or base.get_name() != obase.get_name()):
            names.add(base.get_name())
        links = list(jts[0].child_link.articulation.get_links())
        changed = True
        while changed:
            changed = False
            for lk in links:
                par = lk.get_parent()
                if par is not None and par.get_name() in names and (lk.get_name() not in names):
                    names.add(lk.get_name())
                    changed = True
        return names
    left_body_links = _body_closure(getattr(robot, 'left_arm_joints', []) or [], getattr(robot, 'right_arm_joints', []) or [])
    right_body_links = _body_closure(getattr(robot, 'right_arm_joints', []) or [], getattr(robot, 'left_arm_joints', []) or [])
    left_finger_links = set(_child_names(getattr(robot, 'left_gripper', []) or []))
    right_finger_links = set(_child_names(getattr(robot, 'right_gripper', []) or []))

    def _child_links(joints):
        out = []
        for j in joints:
            jt = j[0] if isinstance(j, (tuple, list)) else j
            out.append(jt.child_link)
        return out
    left_grip_links = left_finger_links | set(getattr(robot, 'left_fix_gripper_name', []) or [])
    right_grip_links = right_finger_links | set(getattr(robot, 'right_fix_gripper_name', []) or [])
    obj = find_shared_object(env, task)
    obj_names: set[str] = set()
    if obj is not None:
        obj_names.add(obj.get_name())
        inner = getattr(obj, 'actor', None)
        if inner is not None:
            obj_names.add(inner.get_name())
            try:
                for lk in inner.get_links():
                    obj_names.add(lk.get_name())
            except Exception:
                pass
    obj_names -= set(left_arm_links) | set(right_arm_links) | left_grip_links | right_grip_links
    n_contact = 0
    if obj is not None:
        n_contact = sum((1 for _ in obj.iter_contact_points()))
    dt = float(env.scene.get_timestep())
    arm_dof = max(1, len(robot.get_left_arm_jointState()) - 1)
    registry_error = None
    registry = build_object_registry(env, primary=obj)
    left_links = set(left_arm_links) | left_grip_links | left_body_links - right_body_links
    right_links = set(right_arm_links) | right_grip_links | right_body_links - left_body_links
    (arm_err, handles_l, handles_r, samples, sample_notes, h_s) = (None, [], [], None, [], None)
    by_name = {}
    for jts in (getattr(robot, 'left_arm_joints', []) or [], getattr(robot, 'right_arm_joints', []) or []):
        jt = jts[0][0] if isinstance(jts[0], (tuple, list)) else jts[0]
        by_name.update({lk.get_name(): lk for lk in jt.child_link.articulation.get_links()})
    handles_l = [by_name[n] for n in sorted(left_links)]
    handles_r = [by_name[n] for n in sorted(right_links)]
    h_s = float(_ego_default('eps_deviation', 0.03)) / 4.0
    (samples, sample_notes) = arm_surface_samples({lk.get_name(): lk for lk in handles_l + handles_r}, h_s)
    return {'task': task, 'per_object_giver': task == 'put_bottles_dustbin' and (getattr(env, 'role_variant', None) == 'mirrored' or os.environ.get('W2_BOTTLE_RECEIVE_FEEDBACK') == '1'), 'receiver_disposal_region': getattr(env, 'mirror_receiver_disposal_region', None), 'spec': spec, 'obj': obj, 'objects': registry['objects'], 'object_labels': registry['labels'], 'entity_to_obj': registry['entity_to_obj'], 'primary_idx': registry['primary_idx'], 'object_registry_error': registry_error, 'obj_names': obj_names, 'n_contact': int(n_contact), 'left_arm_links': set(left_arm_links), 'right_arm_links': set(right_arm_links), 'left_grip_links': left_grip_links, 'right_grip_links': right_grip_links, 'left_finger_links': left_finger_links, 'right_finger_links': right_finger_links, 'left_finger_comps': _child_links(getattr(robot, 'left_gripper', []) or []), 'right_finger_comps': _child_links(getattr(robot, 'right_gripper', []) or []), 'left_links': left_links, 'right_links': right_links, 'left_link_handles': handles_l, 'right_link_handles': handles_r, 'left_link_names': [lk.get_name() for lk in handles_l], 'right_link_names': [lk.get_name() for lk in handles_r], 'arm_surface_samples': samples, 'arm_sample_spacing': h_s, 'arm_samples_digest': arm_samples_digest(samples, h_s), 'arm_sample_notes': sample_notes, 'arm_bodies_error': arm_err, 'dt': dt, 'arm_dof': int(arm_dof), 'cfg': cfg, 'obj_rest_z': float(obj.get_pose().p[2]) if obj is not None else None, 'table_z': 0.74 + float(getattr(env, 'table_z_bias', 0.0))}

def _pose7(handle) -> np.ndarray | None:
    """[x, y, z, qw, qx, qy, qz] of a task object (Actor / ArticulationActor wrapper or raw entity), read-only; None when unreadable."""
    for getter in ('get_pose', 'get_root_pose'):
        fn = getattr(handle, getter, None)
        if callable(fn):
            ps = fn()
            return np.concatenate([np.asarray(ps.p, dtype=float).reshape(3), np.asarray(ps.q, dtype=float).reshape(4)])
    return None

def _entity_ids(handle) -> set[int]:
    """`per_scene_id` of every physics entity a task object owns (an articulation."""
    inner = getattr(handle, 'actor', handle)
    ids: set[int] = set()
    links = None
    fn = getattr(inner, 'get_links', None)
    if callable(fn):
        links = list(fn())
    for ent in [getattr(lk, 'entity', lk) for lk in links] if links else [inner]:
        pid = getattr(ent, 'per_scene_id', None)
        if isinstance(pid, (int, np.integer)):
            ids.add(int(pid))
    return ids

def _is_dynamic(handle) -> bool:
    """A task object that can move under physics."""
    inner = getattr(handle, 'actor', handle)
    if callable(getattr(inner, 'get_links', None)):
        return True
    comps = None
    for getter in ('get_components', 'components'):
        v = getattr(inner, getter, None)
        comps = v() if callable(v) else v
        if comps is not None:
            break
    for c in comps or ():
        if 'RigidDynamic' in type(c).__name__:
            return not bool(getattr(c, 'kinematic', False))
    return False

def build_object_registry(env, primary=None) -> dict:
    """v3.9.2 (H1)."""
    (objects, entity_to_obj) = ([], {})
    names = sorted(vars(env))
    for name in names:
        if name == 'robot':
            continue
        v = getattr(env, name, None)
        items = [(f'{name}[{i}]', x) for (i, x) in enumerate(v)] if isinstance(v, (list, tuple)) else [(name, v)]
        for (label, h) in items:
            if h is None or _pose7(h) is None or (not _is_dynamic(h)):
                continue
            ids = _entity_ids(h)
            if not ids or any((i in entity_to_obj for i in ids)):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2269')
            idx = len(objects)
            objects.append({'idx': idx, 'label': label, 'handle': h, 'ids': ids})
            for i in ids:
                entity_to_obj[i] = idx
    primary_idx = None
    if primary is not None:
        pids = _entity_ids(primary)
        primary_idx = next((o['idx'] for o in objects if o['ids'] & pids), None)
    return {'objects': objects, 'labels': [o['label'] for o in objects], 'entity_to_obj': entity_to_obj, 'primary_idx': primary_idx}

def object_registry_problems(clean_record, reactive_labels, reactive_primary, *, needs_record: bool=True, clean_error: str | None=None, reactive_error: str | None=None) -> list[str]:
    """v3.9.2 (H6)."""
    if reactive_error:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2306')
    out = []
    if reactive_primary is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2309')
    if not isinstance(clean_record, dict):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2311')
    if list(clean_record.get('labels') or []) != list(reactive_labels or []):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2318')
    if reactive_primary is not None and int(clean_record['primary_idx']) != int(reactive_primary):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2324')
    return out

def find_shared_object(env, task: str):
    """Registry lookup for the shared object, with a deterministic discovery fallback."""
    spec = task_spec(task)
    obj = _resolve_object_attr(env, spec['object_attr']) if spec['object_attr'] else None
    if obj is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2337')
    return obj

def _resolve_object_attr(env, attr: str):
    """Resolve an ``object_attr`` registry value to an env attribute."""
    if attr.endswith(']') and '[' in attr:
        (base, _, idx) = attr[:-1].partition('[')
        seq = getattr(env, base, None)
        return seq[int(idx)] if seq is not None else None
    return getattr(env, attr, None)

def scan_contacts(env, ctx: dict) -> dict:
    """One pass over the physics contacts -> per-arm forces, object touch flags, collisions."""
    cfg = ctx['cfg']
    dt = max(ctx['dt'], 1e-09)
    fmin = float(cfg['force_eps'])
    fcol = float(cfg['collision_force'])
    e2o = ctx.get('entity_to_obj') or {}
    touch_objs: dict[str, set] = {'left': set(), 'right': set()}
    r = {'left_total_force': 0.0, 'right_total_force': 0.0, 'left_obj_force': 0.0, 'right_obj_force': 0.0, 'left_env_force': 0.0, 'right_env_force': 0.0, 'left_grip_obj_force': 0.0, 'right_grip_obj_force': 0.0, 'left_touch_obj': False, 'right_touch_obj': False, 'left_pinch_obj': None, 'right_pinch_obj': None, 'left_pinch_force': None, 'right_pinch_force': None, 'collision': False, 'collision_pairs': [], 'contact_pairs': {}}
    fingers = {arm: set(ctx.get(f'{arm}_finger_links') or ()) for arm in ('left', 'right')}
    supported: set = set()
    finger_on_obj: dict[str, set] = {'left': set(), 'right': set()}
    finger_force: dict[str, dict] = {'left': {}, 'right': {}}
    object_finger_force = {arm: {} for arm in ('left', 'right')} if ctx.get('per_object_giver') else None

    def _pinch():
        for arm in ('left', 'right'):
            r[f'{arm}_pinch_obj'] = fingers[arm] <= finger_on_obj[arm]
            f_min = min((float(finger_force[arm].get(k, 0.0)) for k in fingers[arm]))
            r[f'{arm}_pinch_force'] = float(len(fingers[arm])) * f_min
            r[f'{arm}_touch_objs'] = tuple(sorted(touch_objs[arm]))
            if object_finger_force is not None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2461')
        r['supported_objs'] = tuple(sorted(supported))
        return r

    def side_of(name):
        if name in ctx['left_links']:
            return 'left'
        if name in ctx['right_links']:
            return 'right'
        return None
    contacts = env.scene.get_contacts()
    for c in contacts:
        n0 = c.bodies[0].entity.name
        n1 = c.bodies[1].entity.name
        imp = np.zeros(3, dtype=float)
        for p in c.points:
            imp += np.asarray(p.impulse, dtype=float)
        f = float(np.linalg.norm(imp)) / dt
        if f < fmin:
            continue
        o0 = e2o.get(getattr(c.bodies[0].entity, 'per_scene_id', None))
        o1 = e2o.get(getattr(c.bodies[1].entity, 'per_scene_id', None))
        (s0, s1) = (side_of(n0), side_of(n1))
        if s0 is None and s1 is None:
            for o_ in (o0, o1):
                if o_ is not None:
                    supported.add(int(o_))
            continue
        if s0 is not None and s1 is not None:
            if s0 == s1:
                continue
            r[f'{s0}_total_force'] += f
            r[f'{s1}_total_force'] += f
            _k = '|'.join(sorted((n0, n1)))
            r['contact_pairs'][_k] = r['contact_pairs'].get(_k, 0.0) + f
            if f > fcol:
                r['collision'] = True
                r['collision_pairs'].append({'a': n0, 'b': n1, 'f': round(f, 3), 'why': 'arm-arm'})
            continue
        arm = s0 if s0 is not None else s1
        arm_link = n0 if s0 is not None else n1
        other = n1 if s0 is not None else n0
        is_grip = arm_link in ctx[f'{arm}_grip_links']
        is_obj = other in ctx['obj_names']
        r[f'{arm}_total_force'] += f
        if is_obj:
            r[f'{arm}_obj_force'] += f
            if is_grip:
                r[f'{arm}_grip_obj_force'] += f
                r[f'{arm}_touch_obj'] = True
                if arm_link in fingers[arm]:
                    finger_on_obj[arm].add(arm_link)
                    finger_force[arm][arm_link] = finger_force[arm].get(arm_link, 0.0) + f
        else:
            r[f'{arm}_env_force'] += f
        other_obj = o1 if s0 is not None else o0
        if is_grip and other_obj is not None:
            touch_objs[arm].add(int(other_obj))
            if object_finger_force is not None and arm_link in fingers[arm]:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2546')
        if not is_grip:
            _k = f'{arm_link}|{other}'
            r['contact_pairs'][_k] = r['contact_pairs'].get(_k, 0.0) + f
        if not is_grip and f > fcol:
            r['collision'] = True
            r['collision_pairs'].append({'a': arm_link, 'b': other, 'f': round(f, 3), 'why': 'link-contact'})
    return _pinch()

def finger_aperture(ctx: dict, arm: str) -> float | None:
    """v3.9.15."""
    comps = ctx.get(f'{arm}_finger_comps') or []
    if len(comps) != 2:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2567')
    ps = [np.asarray(c.get_pose().p if hasattr(c, 'get_pose') else c.pose.p, dtype=float)[:3] for c in comps]
    d = float(np.linalg.norm(ps[0] - ps[1]))
    return d if np.isfinite(d) else None

def collision_ref_metrics(events: list, record: dict | None, fcol: float, persist: int=1) -> dict:
    """v3.9.3 (record-only)."""
    rows = (record or {}).get('contact_pairs')
    if rows is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2594')
    ref: dict[str, float] = {}
    for row in rows:
        for (k, v) in (row or {}).items():
            ref[k] = max(ref.get(k, 0.0), float(v))
    unexpl: dict[str, int] = {}
    expl: dict[str, int] = {}
    bad_ticks: set[int] = set()
    bad_by_pair: dict[str, set[int]] = {}
    for ev in events:
        if ev.get('src') != 'verifier' or ev.get('type') != 'collision':
            continue
        per: dict[str, float] = {}
        for p in ev.get('pairs') or []:
            k = '|'.join(sorted((p['a'], p['b']))) if p.get('why') == 'arm-arm' else f"{p['a']}|{p['b']}"
            per[k] = per.get(k, 0.0) + float(p['f'])
        for (k, f) in per.items():
            if f <= ref.get(k, 0.0) + float(fcol):
                expl[k] = expl.get(k, 0) + 1
            else:
                unexpl[k] = unexpl.get(k, 0) + 1
                bad_ticks.add(int(ev.get('t', -1)))
                bad_by_pair.setdefault(k, set()).add(int(ev.get('t', -1)))
    sustained: set[int] = set()
    for ts in bad_by_pair.values():
        seq = sorted(ts)
        start = 0
        for i in range(1, len(seq) + 1):
            if i == len(seq) or seq[i] != seq[i - 1] + 1:
                if i - start >= max(1, int(persist)):
                    sustained.update(seq[start:i])
                start = i
    return {'collision_steps_ref': len(sustained), 'collision_ref_ticks_any': len(bad_ticks), 'collision_ref_unexplained': unexpl, 'collision_ref_explained': expl, 'ref_contact_max': {k: round(v, 3) for (k, v) in sorted(ref.items())}}

def assemble_obs(env, ctx: dict, t: int, extra: dict | None=None) -> dict:
    """Build the ego's observation for control step ``t``."""
    robot = env.robot
    spec = ctx['spec']
    obj = ctx['obj']
    ljs = list(robot.get_left_arm_jointState())
    rjs = list(robot.get_right_arm_jointState())
    dof = ctx['arm_dof']
    left_tcp = np.asarray(robot.get_left_tcp_pose(), dtype=float)
    right_tcp = np.asarray(robot.get_right_tcp_pose(), dtype=float)
    cps = []
    if obj is not None:
        for i in range(ctx['n_contact']):
            cps.append(np.asarray(obj.get_contact_point(i), dtype=float))
    cp_xyz = [None if c is None else c[:3] for c in cps]

    def _nearest(tcp_xyz):
        (best_i, best_d) = (None, float('inf'))
        for (i, p) in enumerate(cp_xyz):
            if p is None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2673')
            d = float(np.linalg.norm(tcp_xyz - p))
            if d < best_d - 1e-12:
                (best_i, best_d) = (i, d)
        return (best_i, best_d)
    (l_near, l_dist) = _nearest(left_tcp[:3])
    (r_near, r_dist) = _nearest(right_tcp[:3])
    eps = float(spec['grasp_eps'])
    con = scan_contacts(env, ctx)
    obj_pose = obj.get_pose() if obj is not None else None
    obj_p = np.asarray(obj_pose.p, dtype=float) if obj_pose is not None else None
    obj_q = np.asarray(obj_pose.q, dtype=float) if obj_pose is not None else None
    obj_pose7 = None if obj_p is None else np.concatenate([obj_p, obj_q])
    l_open = bool(env.is_left_gripper_open())
    r_open = bool(env.is_right_gripper_open())
    left_grasped = bool(con['left_touch_obj'] and (not l_open))
    right_grasped = bool(con['right_touch_obj'] and (not r_open))
    obs = {'t': int(t), 'dt': ctx['dt'], 'rules_version': RULES_VERSION, 'arm_dof': dof, 'left': {'qpos': np.asarray(ljs[:dof], dtype=float), 'gripper': float(ljs[-1]), 'tcp': left_tcp, 'nearest_contact_idx': l_near, 'nearest_contact_dist': l_dist, 'held_idx': l_near if l_near is not None and l_dist < eps else None, 'closed': bool(env.is_left_gripper_close())}, 'right': {'qpos': np.asarray(rjs[:dof], dtype=float), 'gripper': float(rjs[-1]), 'tcp': right_tcp, 'nearest_contact_idx': r_near, 'nearest_contact_dist': r_dist, 'held_idx': r_near if r_near is not None and r_dist < eps else None, 'closed': bool(env.is_right_gripper_close())}, 'object': {'p': obj_p, 'q': obj_q, 'height': None if obj_p is None else float(obj_p[2]), 'rest_height': ctx['obj_rest_z'], 'contact_points': cps, 'n_contact': ctx['n_contact'], 'upright_dot': None if obj_q is None else _z_axis_dot(obj_q)}, 'contact': con, 'grasp_eps': eps, 'table_z': ctx['table_z'], 'plan_success': bool(getattr(env, 'plan_success', True))}
    obs.update({'left_qpos': np.concatenate([np.asarray(ljs[:dof], dtype=float), [float(ljs[-1])]]), 'right_qpos': np.concatenate([np.asarray(rjs[:dof], dtype=float), [float(rjs[-1])]]), 'left_tcp': left_tcp, 'right_tcp': right_tcp, 'object_pose': obj_pose7, 'object_height': None if obj_p is None else float(obj_p[2]), 'contact_points': [np.full(7, np.nan) if c is None else c for c in cps], 'partner_contact_dists': [float('inf') if p is None else float(np.linalg.norm(right_tcp[:3] - p)) for p in cp_xyz], 'partner_grasped_idx': r_near if right_grasped and r_near is not None and (r_dist < eps) else None, 'partner_object_contact': bool(con['right_touch_obj']), 'grasped': left_grasped, 'wrench_left': float(con['left_total_force']), 'wrench_right': float(con['right_total_force']), 'left_obj_force': float(con['left_obj_force']), 'partner_grip_obj_force': float(con['right_grip_obj_force']), 'partner_pinch_obj': con['right_pinch_obj'], 'partner_pinch_force': con['right_pinch_force']})
    objs = ctx.get('objects') or []
    poses = [_pose7(o['handle']) for o in objs]
    object_poses = np.asarray([np.full(7, np.nan) if p is None else p for p in poses], dtype=float).reshape(-1, 7)
    ego_touch = tuple(con.get('left_touch_objs', ()))
    per_obj = {'object_poses': object_poses, 'object_labels': list(ctx.get('object_labels') or []), 'primary_idx': ctx.get('primary_idx'), 'partner_touch_objs': tuple(con.get('right_touch_objs', ())), 'ego_touch_objs': ego_touch, 'ego_custody_objs': ego_touch if not l_open else (), 'supported_objs': tuple(con.get('supported_objs', ())), 'partner_aperture': finger_aperture(ctx, 'right'), 'partner_link_poses': link_poses(ctx.get('right_link_handles')), 'ego_link_poses': link_poses(ctx.get('left_link_handles'))}
    obs['objects'] = {'labels': per_obj['object_labels'], 'poses': object_poses, 'primary_idx': per_obj['primary_idx']}
    obs.update(per_obj)
    if ctx.get('per_object_giver'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2818')
    if ctx['task'] == 'place_object_basket' and os.environ.get('W2_BASKET_NATIVE_PLACEMENT_EXIT') == '1':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2821')
    if extra:
        obs.update(extra)
    return obs

def assignment_invariant_success(env, task: str, ctx: dict | None=None, stock_fn=None) -> bool:
    """Success predicate that does not care WHICH arm holds WHICH contact point."""
    spec = task_spec(task)
    if spec['success_mode'] != 'matching':
        fn = stock_fn if stock_fn is not None else getattr(env, 'check_success', None)
        if fn is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2854')
        return bool(fn())
    (obj, n_cp, eps) = (ctx['obj'], ctx['n_contact'], float(spec['grasp_eps']))
    if obj is None or n_cp < 2:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2869')
    pose = obj.get_pose()
    if spec['height_min'] is not None and float(pose.p[2]) <= float(spec['height_min']):
        return False
    if spec['upright_dot_min'] is not None and _z_axis_dot(pose.q) <= float(spec['upright_dot_min']):
        return False
    tcps = [np.asarray(env.robot.get_left_tcp_pose(), dtype=float)[:3], np.asarray(env.robot.get_right_tcp_pose(), dtype=float)[:3]]
    pts = []
    for i in range(n_cp):
        pts.append(np.asarray(obj.get_contact_point(i), dtype=float)[:3])
    if n_cp != len(tcps):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2890')
    best = float('inf')
    for perm in itertools.permutations(range(len(pts))):
        worst = max((float(np.linalg.norm(tcps[a] - pts[perm[a]])) for a in range(len(tcps))))
        best = min(best, worst)
    return bool(best < eps)

class _VideoSink:
    """Streams head-camera frames to disk."""

    def __init__(self, path: str, fps: int):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2907')

    def add_from_env(self, env) -> None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2914')

    def close(self) -> str | None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2939')

class _DatasetSink:
    """Collect synchronized RoboTwin observations and write one native HDF5 episode."""

    def __init__(self, path: str, sample_every: int, *, cameras=('head_camera', 'left_camera', 'right_camera')):
        self.path = path
        self.sample_every = int(sample_every)
        self.cameras = tuple(cameras)
        self.frames: list[dict] = []
        self.captured_frames = 0
        self.error: str | None = None
        self.schema: dict[str, list[int]] | None = None
        self._closed = False
        self.saved_path: str | None = None

    @property
    def n(self) -> int:
        return self.captured_frames

    def add_from_env(self, env):
        obs = env.get_obs()
        self.frames.append(obs)
        self.captured_frames += 1
        return obs

    def close(self, *, commit: bool) -> str | None:
        if self._closed:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2986')
        self._closed = True
        if not commit or len(self.frames) < 2:
            if commit and len(self.frames) < 2 and (self.error is None):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2990')
            self.frames.clear()
            return None
        tmp = f'{self.path}.tmp-{os.getpid()}'
        try:
            import h5py
            from envs.utils.pkl2hdf5 import append_data_to_structure, create_hdf5_from_dict, parse_dict_structure
            data = parse_dict_structure(self.frames[0])
            for frame in self.frames:
                append_data_to_structure(data, frame)
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with h5py.File(tmp, 'w') as f:
                create_hdf5_from_dict(f, data)
                required = ('joint_action/vector', *(f'observation/{camera}/rgb' for camera in self.cameras))
                self.schema = {key: list(f[key].shape) for key in required}
                if self.schema['joint_action/vector'] != [self.captured_frames, 14]:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3011')
                camera_lengths_match = all((shape[0] == self.captured_frames for (key, shape) in self.schema.items() if key != required[0]))
                if not camera_lengths_match:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3019')
            os.replace(tmp, self.path)
            self.saved_path = self.path
        finally:
            self.frames.clear()
        return self.saved_path

class _ReactiveSink:
    """Capture reactive video and training observations from one rendered frame stream."""

    def __init__(self, *, video_path: str | None, video_fps: int, dataset_path: str | None, dataset_save_freq: int, video_save_freq: int):
        self.video = _VideoSink(video_path, video_fps) if video_path else None
        self.dataset = _DatasetSink(dataset_path, dataset_save_freq) if dataset_path else None
        self.capture_initial = self.dataset is not None
        self.capture_every = int(dataset_save_freq if self.dataset is not None else video_save_freq)
        self.video_path: str | None = None
        self.dataset_path: str | None = None
        self._closed = False

    def add_from_env(self, env) -> None:
        if self.dataset is not None:
            self.dataset.add_from_env(env)
        if self.video is None:
            return

    def close(self, *, commit_dataset: bool) -> None:
        if self._closed:
            return
        self._closed = True
        if self.video is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3072')
        if self.dataset is not None:
            self.dataset_path = self.dataset.close(commit=commit_dataset)
TAPE_VERSION = 1
TAPE_CONVENTION = 'N+1 rows: row 0 is the drive state when the clean-pass hook was installed (before play_once), row k (k = 1..N) the drive state written before the k-th physics step (in effect during it); reference row r reads tape row ref_row_phys[r]'
_TAPE_SIDES = ('left', 'right')
_TAPE_DRIVE = ('arm_target', 'arm_vel', 'grip_target', 'grip_vel')
_TAPE_CMD = ('arm_called', 'grip_called', 'grip_cmd', 'grip_eps', 'grip_calls')
_TAPE_JOINT_API = ('get_drive_target', 'get_drive_velocity_target', 'set_drive_target', 'set_drive_velocity_target')

def _handle_name(h) -> str:
    fn = getattr(h, 'get_name', None)
    return str(fn()) if callable(fn) else str(h.name)

def drive_handles(robot) -> tuple[dict | None, str | None]:
    """v3.9.19."""
    if robot is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3106')
    out: dict = {}
    for side in _TAPE_SIDES:
        arm = getattr(robot, f'{side}_arm_joints', None)
        grip = getattr(robot, f'{side}_gripper', None)
        scale = getattr(robot, f'{side}_gripper_scale', None)
        ent = getattr(robot, f'{side}_entity', None)
        if not arm:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3115')
        if not grip:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3117')
        if scale is None or len(scale) != 2:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3119')
        if ent is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3121')
        if not hasattr(robot, f'{side}_gripper_val'):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3123')
        gj = []
        for g in grip:
            if g is None or len(g) != 3 or g[0] is None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3127')
            gj.append((g[0], float(g[1]), float(g[2])))
        for j in list(arm) + [g[0] for g in gj]:
            miss = [m for m in _TAPE_JOINT_API if not callable(getattr(j, m, None))]
            if miss:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3132')
        out[side] = {'arm': list(arm), 'grip': gj, 'scale': (float(scale[0]), float(scale[1])), 'entity': ent, 'entity_name': _handle_name(ent), 'arm_names': [_handle_name(j) for j in arm], 'grip_names': [_handle_name(g[0]) for g in gj]}
    ents: list = []
    for side in _TAPE_SIDES:
        if not any((out[side]['entity'] is e for e in ents)):
            ents.append(out[side]['entity'])
    names_: list[str] = []
    for (i_, e) in enumerate(ents):
        nm_ = _handle_name(e)
        names_.append(nm_ if nm_ not in names_ else f'{nm_}#{i_}')
    out['entities'] = list(zip(names_, ents))
    (other, names) = ([], [])
    for (ename, e) in out['entities']:
        mine = set()
        for side in _TAPE_SIDES:
            if out[side]['entity'] is e:
                mine.update(out[side]['arm_names'])
                mine.update(out[side]['grip_names'])
        for j in e.get_active_joints():
            nm = _handle_name(j)
            if nm in mine:
                continue
    (out['other'], out['other_names'], out['other_error']) = (other, names, None)
    return (out, None)

def _drive_scalar(v):
    """One drive getter's value in its native dtype (SAPIEN 3 returns a float32 array of shape (1,))."""
    return np.asarray(v).reshape(-1)[0]

def snapshot_drive(handles: dict, robot) -> dict:
    """v3.9.19."""
    snap = {}
    for side in _TAPE_SIDES:
        h = handles[side]
        gj = [g[0] for g in h['grip']]
        snap[side] = ([_drive_scalar(j.get_drive_target()) for j in h['arm']], [_drive_scalar(j.get_drive_velocity_target()) for j in h['arm']], [_drive_scalar(j.get_drive_target()) for j in gj], [_drive_scalar(j.get_drive_velocity_target()) for j in gj], float(getattr(robot, f'{side}_gripper_val')))
    return snap

def gripper_joint_slope(side_layout: dict) -> np.ndarray:
    """d(target_j)/d(val) of `gripper_joint_map`."""
    (lo, hi) = (float(v) for v in side_layout['grip_scale'])
    return (hi - lo) * np.asarray(side_layout['grip_mult'], dtype=float)

def _install_clean_logging(env, cfg: dict, sink: _VideoSink | None, obj, rec_ctx: dict | None=None):
    """Instrument ``play_once`` without touching RoboTwin on disk."""
    log = {'phases': [], 'gripper_samples': [], 'ref_left_action': [], 'ref_right_tcp': [], 'ref_left_tcp': [], 'ref_object_pos': [], 'ref_row_phys': [], 'phys_steps_true': None, 'sample_errors': [], 'ref_object_record_error': None if rec_ctx is not None else 'no object registry context before play_once', 'ref_object_record': None if rec_ctx is None else {'labels': list(rec_ctx.get('object_labels') or []), 'primary_idx': rec_ctx.get('primary_idx'), 'object_poses': [], 'touch_r': [], 'touch_l': [], 'custody_l': [], 'pinch_r_primary': [], 'pinch_force_r_primary': [], **({'pinch_force_r_objects': [], 'pinch_force_l_objects': [], 'supported_objs': [], 'receiver_disposal_region': rec_ctx['receiver_disposal_region']} if rec_ctx.get('per_object_giver') else {}), 'contact_pairs': [], 'aperture_r': []}}
    _lh = (rec_ctx or {}).get('left_link_handles') or []
    _rh = (rec_ctx or {}).get('right_link_handles') or []
    _ok_links = bool(_lh and _rh)
    log['ref_link_poses_l'] = [] if _ok_links else None
    log['ref_link_poses_r'] = [] if _ok_links else None
    log['ref_link_names_l'] = list((rec_ctx or {}).get('left_link_names') or []) if _ok_links else None
    log['ref_link_names_r'] = list((rec_ctx or {}).get('right_link_names') or []) if _ok_links else None
    log['arm_samples_digest'] = (rec_ctx or {}).get('arm_samples_digest')
    log['ref_link_record_error'] = None if _ok_links else (rec_ctx or {}).get('arm_bodies_error') or 'no arm link handles in the pre-play context'
    orig_dense = env.take_dense_action
    orig_pic = env._take_picture
    orig_save_freq = env.save_freq
    counter = {'n': 0}
    phys = {'n': 0, 'hooked': False}
    scene = getattr(env, 'scene', None)
    orig_scene_step = getattr(scene, 'step', None)
    tape_st: dict = {'alive': False}
    qf_n = {'n': 0}

    def _cmd_blank():
        return {s_: {'arm_called': False, 'grip_called': False, 'grip_cmd': np.nan, 'grip_eps': np.nan, 'grip_calls': 0} for s_ in _TAPE_SIDES}
    cmd_cur = _cmd_blank()

    def _tape_row():
        snap = snapshot_drive(tape_st['handles'], env.robot)
        for s_ in _TAPE_SIDES:
            for (i_, c_) in enumerate(_TAPE_DRIVE):
                tape_st['rows'][s_][c_].append(snap[s_][i_])
            tape_st['rows'][s_]['grip_val'].append(snap[s_][4])
        if tape_st['qf'] is not None:
            tape_st['qf'].append(min(int(qf_n['n']), 255))
        qf_n['n'] = 0
        if tape_st['cmd'] is not None:
            for s_ in _TAPE_SIDES:
                for c_ in _TAPE_CMD:
                    tape_st['cmd'][s_][c_].append(min(cmd_cur[s_][c_], 255) if c_ == 'grip_calls' else cmd_cur[s_][c_])
        cmd_cur.update(_cmd_blank())
        if tape_st['other0'] is not None and tape_st['other_first'] is None:
            for ((nm_, j_), (t0_, v0_)) in zip(tape_st['other'], tape_st['other0']):
                pass

    def counting_step(*args, **kwargs):
        if tape_st['alive']:
            _tape_row()
        phys['n'] += 1
        return orig_scene_step(*args, **kwargs)
    if callable(orig_scene_step):
        scene.step = counting_step
        phys['hooked'] = True
    log['grip_initial'] = {'l': float(env.robot.get_left_gripper_val()), 'r': float(env.robot.get_right_gripper_val())}
    (log['drive_tape'], log['drive_tape_error']) = (None, None)
    robot_ = getattr(env, 'robot', None)
    shadows: dict = {}
    (handles_, h_cause) = drive_handles(robot_)
    snap0 = snapshot_drive(handles_, robot_)
    rows0: dict = {s_: {c_: [snap0[s_][i_]] for (i_, c_) in enumerate(_TAPE_DRIVE)} for s_ in _TAPE_SIDES}
    for s_ in _TAPE_SIDES:
        rows0[s_]['grip_val'] = [snap0[s_][4]]
    init0 = {name_: {'qpos': np.array(e_.get_qpos(), copy=True), 'qvel': np.array(e_.get_qvel(), copy=True)} for (name_, e_) in handles_['entities']}
    oth = handles_.get('other')
    tape_st.update(alive=True, handles=handles_, rows=rows0, init=init0, qf=[0], qf_error=None, cmd={s_: {c_: [v_] for (c_, v_) in _cmd_blank()[s_].items()} for s_ in _TAPE_SIDES}, cmd_error=None, other=None if oth is None else list(zip(handles_['other_names'], oth)), other0=None if oth is None else [(_drive_scalar(j_.get_drive_target()), _drive_scalar(j_.get_drive_velocity_target())) for j_ in oth], other_first=None)
    if tape_st['alive']:

        def _shadow(name, make):
            had = name in getattr(robot_, '__dict__', {})
            orig = getattr(robot_, name)
            setattr(robot_, name, make(orig))
            shadows[name] = (had, orig)
            return None

        def _make_qf(orig):

            def qf_shadow(*args, **kwargs):
                qf_n['n'] += 1
                return orig(*args, **kwargs)
            return qf_shadow
        err = _shadow('_entity_qf', _make_qf)
        if err:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3470')
        _p_arm = list(inspect.signature(robot_.set_arm_joints).parameters)
        _sig_g = inspect.signature(robot_.set_gripper)
        _p_grip = list(_sig_g.parameters)
        _eps_default = _sig_g.parameters[_p_grip[2]].default
        if _eps_default is inspect.Parameter.empty or len(_p_arm) < 3:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3482')

        def _make_arm(orig):

            def arm_shadow(*args, **kwargs):
                if tape_st.get('cmd') is not None:
                    tag = args[2] if len(args) > 2 else kwargs[_p_arm[2]]
                    cmd_cur['left' if tag == 'left' else 'right']['arm_called'] = True
                return orig(*args, **kwargs)
            return arm_shadow

        def _make_grip(orig):

            def grip_shadow(*args, **kwargs):
                if tape_st.get('cmd') is not None:
                    val = args[0] if len(args) > 0 else kwargs[_p_grip[0]]
                    tag = args[1] if len(args) > 1 else kwargs[_p_grip[1]]
                    eps = args[2] if len(args) > 2 else kwargs.get(_p_grip[2], _eps_default)
                    c_ = cmd_cur['left' if tag == 'left' else 'right']
                    c_.update(grip_called=True, grip_cmd=float(val), grip_eps=float(eps))
                    c_['grip_calls'] += 1
                return orig(*args, **kwargs)
            return grip_shadow
        for (_nm, _mk) in (('set_arm_joints', _make_arm), ('set_gripper', _make_grip)):
            err = _shadow(_nm, _mk)
            if err:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3518')

    def _tape_finalize():
        """The recorded lists -> the stored tape (None + the cause when dropped or incomplete)."""
        if not tape_st['alive']:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3523')
        tape_st['alive'] = False
        n_rows = len(tape_st['rows']['left']['grip_val'])
        if n_rows != phys['n'] + 1:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3527')
        sides_ = {}
        for s_ in _TAPE_SIDES:
            r_ = tape_st['rows'][s_]
            sides_[s_] = {c_: np.asarray(r_[c_]) for c_ in _TAPE_DRIVE}
            sides_[s_]['grip_val'] = np.asarray(r_['grip_val'], dtype=np.float64)
        cmd = None
        if tape_st['cmd'] is not None:
            cmd = {s_: {'arm_called': np.asarray(tape_st['cmd'][s_]['arm_called'], dtype=bool), 'grip_called': np.asarray(tape_st['cmd'][s_]['grip_called'], dtype=bool), 'grip_cmd': np.asarray(tape_st['cmd'][s_]['grip_cmd'], dtype=np.float64), 'grip_eps': np.asarray(tape_st['cmd'][s_]['grip_eps'], dtype=np.float64), 'grip_calls': np.asarray(tape_st['cmd'][s_]['grip_calls'], dtype=np.uint8)} for s_ in _TAPE_SIDES}
        h_ = tape_st['handles']
        oth_known = tape_st['other'] is not None
        log['drive_tape'] = {'version': TAPE_VERSION, 'n_steps': int(phys['n']), 'convention': TAPE_CONVENTION, 'left': sides_['left'], 'right': sides_['right'], 'qf_calls': None if tape_st['qf'] is None else np.asarray(tape_st['qf'], dtype=np.uint8), 'qf_error': tape_st['qf_error'], 'cmd': cmd, 'cmd_error': tape_st['cmd_error'], 'layout': {**{s_: {'arm_joints': list(h_[s_]['arm_names']), 'grip_joints': list(h_[s_]['grip_names']), 'grip_mult': [float(g_[1]) for g_ in h_[s_]['grip']], 'grip_offset': [float(g_[2]) for g_ in h_[s_]['grip']], 'grip_scale': [float(h_[s_]['scale'][0]), float(h_[s_]['scale'][1])], 'entity': h_[s_]['entity_name']} for s_ in _TAPE_SIDES}, 'other_joints': list(h_['other_names']) if oth_known else 'unknown', 'other_joints_constant': None if not oth_known else tape_st['other_first'] is None, 'other_joints_first_change': tape_st['other_first'], 'other_joints_error': h_.get('other_error'), 'dtype': str(sides_['left']['arm_target'].dtype)}, 'init': tape_st['init']}
        tape_st['rows'] = None

    def _grip_ends(g):
        if g is None:
            return (None, None)
        res = np.asarray(g['result'], dtype=float)
        return (float(res[0]), float(res[-1]))

    def _grip_steps(g):
        try:
            return int(g['num_step'])
        except Exception:
            return 0

    def dense(control_seq, save_freq=-1):
        (la, ra) = (control_seq.get('left_arm'), control_seq.get('right_arm'))
        (lg0, lg1) = _grip_ends(control_seq.get('left_gripper'))
        (rg0, rg1) = _grip_ends(control_seq.get('right_gripper'))
        n_phys = max(int(la['position'].shape[0]) if la is not None else 0, int(ra['position'].shape[0]) if ra is not None else 0, _grip_steps(control_seq.get('left_gripper')), _grip_steps(control_seq.get('right_gripper')))
        log['phases'].append({'num_step': int(n_phys), 'phase': len(log['phases']), 'left_path_len': len(getattr(env, 'left_joint_path', [])), 'right_path_len': len(getattr(env, 'right_joint_path', [])), 'left_seg_idx': len(getattr(env, 'left_joint_path', [])) - 1 if la is not None else None, 'right_seg_idx': len(getattr(env, 'right_joint_path', [])) - 1 if ra is not None else None, 'left_arm_steps': int(la['position'].shape[0]) if la is not None else 0, 'right_arm_steps': int(ra['position'].shape[0]) if ra is not None else 0, 'left_grip_from': lg0, 'left_grip_to': lg1, 'right_grip_from': rg0, 'right_grip_to': rg1})
        return orig_dense(control_seq, save_freq)

    def pic():
        counter['n'] += 1
        ljs = [float(v) for v in env.robot.get_left_arm_jointState()]
        rtcp = [float(v) for v in np.asarray(env.robot.get_right_tcp_pose(), dtype=float)[:3]]
        ltcp = [float(v) for v in np.asarray(env.robot.get_left_tcp_pose(), dtype=float)[:3]]
        opos = None if obj is None else [float(v) for v in np.asarray(obj.get_pose().p, dtype=float)]
        rgrip = float(env.robot.get_right_gripper_val())
        lprow = None
        if log['ref_link_poses_l'] is not None:
            lprow = (link_poses(_lh), link_poses(_rh))
            if lprow[0] is None or lprow[1] is None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3647')
        orow = None
        if log['ref_object_record'] is not None:
            con = scan_contacts(env, rec_ctx)
            l_open = bool(env.is_left_gripper_open())
            orow = {'object_poses': [[float('nan')] * 7 if p is None else [float(v) for v in p] for p in (_pose7(o['handle']) for o in rec_ctx.get('objects') or [])], 'touch_r': list(con['right_touch_objs']), 'touch_l': list(con['left_touch_objs']), 'custody_l': [] if l_open else list(con['left_touch_objs']), 'pinch_r_primary': con['right_pinch_obj'], 'pinch_force_r_primary': con['right_pinch_force'], **({'pinch_force_r_objects': con['right_object_pinch_force'], 'pinch_force_l_objects': con['left_object_pinch_force'], 'supported_objs': list(con['supported_objs'])} if rec_ctx.get('per_object_giver') else {}), 'contact_pairs': {k: round(float(v), 3) for (k, v) in con['contact_pairs'].items()}, 'aperture_r': finger_aperture(rec_ctx, 'right')}
        log['ref_left_action'].append(ljs)
        log['ref_right_tcp'].append(rtcp)
        log['ref_left_tcp'].append(ltcp)
        log['ref_object_pos'].append(opos)
        log['gripper_samples'].append({'k': counter['n'], 'l': ljs[-1], 'r': rgrip})
        log['ref_row_phys'].append(int(phys['n']))
        if orow is not None and log['ref_object_record'] is not None:
            for (k_, v_) in orow.items():
                log['ref_object_record'][k_].append(v_)
        if lprow is not None and log['ref_link_poses_l'] is not None:
            log['ref_link_poses_l'].append(lprow[0])
            log['ref_link_poses_r'].append(lprow[1])
        if sink is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3708')
    env.take_dense_action = dense
    env._take_picture = pic
    env.save_freq = int(cfg['video_save_freq_clean'])

    def restore():
        env.take_dense_action = orig_dense
        env._take_picture = orig_pic
        env.save_freq = orig_save_freq
        _tape_finalize()
        for (name_, (had_, orig_)) in shadows.items():
            delattr(robot_, name_)
        shadows.clear()
        if phys['hooked']:
            log['phys_steps_true'] = int(phys['n'])
            del scene.step
            phys['hooked'] = False
    return (log, restore)

def row_clock_problems(ref_row_phys, n_rows: int, phys_steps_true) -> list[str]:
    """v3.9.1."""
    out = []
    if phys_steps_true is None or int(phys_steps_true) <= 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3755')
    r = list(ref_row_phys or [])
    if len(r) != int(n_rows):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3759')
    if any((b < a for (a, b) in itertools.pairwise(r))):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3761')
    if r and int(r[-1]) != int(phys_steps_true):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3763')
    if not r:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3765')
    return out

def _bits64(a) -> np.ndarray:
    """A float64 array's bit patterns (the tape checks compare bitwise, not by ==)."""
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.uint64)

def tape_problems(tape, ref_left_action, ref_row_phys, phys_steps_true, row_clock_errors, gripper_samples):
    """v3.9.19."""
    audit = {'right_attr_identity': None, 'qf_zero_steps': None, 'row_runs_not_tape_runs': None, 'cmd_log': None, 'other_joints': None, 'bytes': None}
    if tape is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3797')
    problems: list[str] = []
    n = int(tape['n_steps'])
    lay = tape['layout']
    sides = {s_: tape[s_] for s_ in _TAPE_SIDES}
    if phys_steps_true is None or n != int(phys_steps_true):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3806')
    shapes_ok = True
    for s_ in _TAPE_SIDES:
        L_ = lay.get(s_) or {}
        (dof_, g_) = (len(L_.get('arm_joints') or []), len(L_.get('grip_joints') or []))
        names_ = list(L_.get('arm_joints') or []) + list(L_.get('grip_joints') or [])
        if g_ < 1 or dof_ < 1 or len(set(names_)) != len(names_):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3813')
        if len(L_.get('grip_mult') or []) != g_ or len(L_.get('grip_offset') or []) != g_:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3816')
        if len(L_.get('grip_scale') or []) != 2:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3818')
        want = {'arm_target': (n + 1, dof_), 'arm_vel': (n + 1, dof_), 'grip_target': (n + 1, g_), 'grip_vel': (n + 1, g_), 'grip_val': (n + 1,)}
        for (c_, shp) in want.items():
            a_ = np.asarray(sides[s_].get(c_))
            if not np.all(np.isfinite(a_.astype(np.float64))):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3832')
    qf = tape.get('qf_calls')
    if qf is not None and np.shape(qf) != (n + 1,):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3835')
    rp = [int(v) for v in (ref_row_phys if ref_row_phys is not None else [])]
    if not rp or rp[0] != 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3839')
    if row_clock_errors:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3843')
    ref = None if ref_left_action is None else np.asarray(ref_left_action, dtype=np.float64)
    t2_ok = False
    lt = sides['left']
    a7 = np.concatenate([np.asarray(lt['arm_target'], dtype=np.float64), np.asarray(lt['grip_val'], dtype=np.float64)[:, None]], axis=1)
    P_ = np.asarray(rp, dtype=np.int64)
    inside = (P_ >= 0) & (P_ <= n)
    ok = np.zeros(len(rp), dtype=bool)
    ok[inside] = np.all(_bits64(a7[P_[inside]]) == _bits64(ref[inside]), axis=1)
    t2_ok = True
    if lay.get('other_joints_constant') is False:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3879')
    gs = list(gripper_samples or [])
    if shapes_ok and gs and (len(gs) == len(rp)) and all((0 <= p_ <= n for p_ in rp)):
        rv = np.asarray(sides['right']['grip_val'], dtype=np.float64)[np.asarray(rp, dtype=np.int64)]
        audit['right_attr_identity'] = bool(np.all(_bits64(rv) == _bits64([float(g['r']) for g in gs])))
    if qf is not None:
        audit['qf_zero_steps'] = int(np.sum(np.asarray(qf)[1:] == 0))
    if t2_ok:
        t7 = np.concatenate([np.asarray(sides['left']['arm_target'], dtype=np.float64), np.asarray(sides['left']['grip_val'])[:, None]], axis=1)
        same = [bool(np.array_equal(ref[i], ref[i + 1])) for i in range(len(ref) - 1)]
        audit['row_runs_not_tape_runs'] = int(sum((1 for (a_, b_) in _runs_of(same) if not np.all(t7[rp[a_]:rp[b_ + 1] + 1] == t7[rp[a_]][None, :]))))
    audit['cmd_log'] = 'available' if tape.get('cmd') is not None else f"unavailable: {tape.get('cmd_error')}"
    oj = lay.get('other_joints')
    audit['other_joints'] = f'constant ({len(oj or [])} joints)'
    audit['bytes'] = int(_tape_nbytes(tape))
    audit['n_steps'] = n
    return (problems, audit)

def _tape_nbytes(obj) -> int:
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum((_tape_nbytes(v) for v in obj.values()))
    return 0

def tape_side(tape: dict, side: str) -> dict:
    """One side of the tape as float64 channels (every consumer casts; exact both ways, as SAPIEN casts written values back to float32)."""
    t = tape[side]
    out = {c: np.asarray(t[c], dtype=np.float64).copy() for c in (*_TAPE_DRIVE, 'grip_val')}
    out['qf_calls'] = None if tape.get('qf_calls') is None else np.asarray(tape['qf_calls']).copy()
    return out

def tape_derived(tape: dict, ref_left_action, ref_row_phys) -> dict:
    """v3.9.19."""
    lt = tape['left']
    tape7 = np.concatenate([np.asarray(lt['arm_target'], dtype=np.float64), np.asarray(lt['grip_val'], dtype=np.float64)[:, None]], axis=1)
    same_next = np.all(tape7[1:] == tape7[:-1], axis=1)
    runend = np.arange(len(tape7), dtype=np.int64)
    for k in range(len(tape7) - 2, -1, -1):
        if same_next[k]:
            runend[k] = runend[k + 1]
    ref = np.asarray(ref_left_action, dtype=np.float64)[:, :7]
    row_phys = np.asarray(ref_row_phys).astype(np.int64)
    P = row_phys.astype(np.float64)
    pic_same = np.array([bool(np.array_equal(ref[i], ref[i + 1])) for i in range(len(ref) - 1)], dtype=bool)
    run_last_row = np.arange(len(ref), dtype=np.int64)
    for r in range(len(ref) - 2, -1, -1):
        if pic_same[r]:
            run_last_row[r] = run_last_row[r + 1]
    H = np.maximum(P, np.minimum(P[run_last_row], runend[row_phys].astype(np.float64)))
    der = {'P': P, 'row_phys': row_phys, 'H': H, 'tape7': tape7, 'runend': runend, 'pic_same': pic_same, 'run_last_row': run_last_row}
    der['P_at'] = lambda x: tape_P_at(der, x)
    der['H_at'] = lambda x: tape_H_at(der, x)
    return der

def tape_P_at(der: dict, x) -> float:
    """P(x) = np.interp(x, arange(M), ref_row_phys)."""
    return float(np.interp(float(x), np.arange(len(der['row_phys']), dtype=float), der['row_phys']))

def tape_H_at(der: dict, x) -> float:
    """H(x)."""
    xm = min(max(float(x), 0.0), float(len(der['P']) - 1))
    xr = float(np.rint(xm))
    if abs(xm - xr) <= 1e-09:
        return float(der['H'][int(xr)])
    i = int(np.floor(xm))
    px = tape_P_at(der, xm)
    return max(px, float(der['H'][i])) if bool(der['pic_same'][i]) else px

def tape_layout_problems(handles: dict | None, layout: dict | None) -> list[str]:
    """v3.9.19."""
    if handles is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3992')
    if not layout:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:3994')
    out = []
    for s_ in _TAPE_SIDES:
        (h, L) = (handles[s_], layout.get(s_) or {})
        for (what, live, rec) in (('arm joints', list(h['arm_names']), list(L.get('arm_joints') or [])), ('gripper joints', list(h['grip_names']), list(L.get('grip_joints') or [])), ('gripper mult', [g[1] for g in h['grip']], [float(v) for v in L.get('grip_mult') or []]), ('gripper offset', [g[2] for g in h['grip']], [float(v) for v in L.get('grip_offset') or []]), ('gripper scale', list(h['scale']), [float(v) for v in L.get('grip_scale') or []])):
            if live != rec:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4006')
    return out
_TAPE_BLEND_TOL = 0.005

def _snap_step(v) -> float:
    """A physics-step position snapped to its integer within numerical tolerance only (1e-6)."""
    r = float(np.rint(float(v)))
    return r if abs(float(v) - r) <= 1e-06 else float(v)

def _uniform_rows(a: float, b: float, m: int) -> np.ndarray:
    """The m positions u_k = a + (b - a) k / m, k = 1..m, whose last one IS b (as `np.linspace` pins its endpoint)."""
    u = float(a) + (float(b) - float(a)) * np.arange(1, int(m) + 1, dtype=float) / int(m)
    u[-1] = float(b)
    return u

def _tape_k2(g_rec, k2: dict, clock: str):
    """K2 on the tape's per-step attribute (`g_rec`)."""
    off = k2.get('offset')
    closed = float(k2.get('closed', 0.0))
    g = np.asarray(g_rec, dtype=float)
    if clock == 'recorded':
        (v, resid, mask) = stream_grip_offset(g, off, closed, float(k2.get('resid', 0.0)), k2.get('g_prev'), k2.get('rate'))
        return (np.asarray(v, dtype=float), np.asarray(mask, dtype=bool), float(resid), float(g[-1]))
    v = np.asarray(_apply_grip_offset(g, off, closed), dtype=float)
    return (v, v != g, float(k2.get('resid', 0.0)), k2.get('g_prev'))

def _k2_joint_targets(grip_target, g_rec, v, mask, B):
    """The gripper-joint targets on K2-mask steps only."""
    if not np.any(mask):
        return grip_target
    if B is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4054')
    out = np.array(grip_target, dtype=float, copy=True)
    out[mask] = out[mask] - (np.asarray(g_rec)[mask] - np.asarray(v)[mask])[:, None] * np.asarray(B, dtype=float)
    return out

def ego_tape_block(tl: dict, der: dict, x0, x1, m: int, *, clock: str, q, last_arm, k2: dict | None=None) -> dict:
    """v3.9.19 (DECISIONS v3.9.19 "The ego's time map")."""
    m = int(m)
    k2 = dict(k2 or {})
    ks = np.arange(1, m + 1, dtype=float)
    (S, E) = (_snap_step(tape_P_at(der, x0)), _snap_step(tape_P_at(der, x1)))
    (hx0, hx1) = (_snap_step(tape_H_at(der, x0)), _snap_step(tape_H_at(der, x1)))
    last = np.asarray(last_arm, dtype=float).reshape(-1)
    info = {'S': S, 'E': E, 'Hx0': hx0, 'Hx1': hx1}
    if q is None and float(np.max(np.abs(last - _sample_rows(tl['arm_target'], S)))) > _TAPE_BLEND_TOL:
        e2 = max(E, S)
        arm = np.linspace(last, _sample_rows(tl['arm_target'], e2), m + 1)[1:]
        w = _uniform_rows(S, E, m)
        g_rec = _sample_rows(tl['grip_val'], w)
        (v, mask, resid, g_prev) = _tape_k2(g_rec, k2, clock)
        return {**info, 'kind': 'blend', 'base': S, 'E2': e2, 'Lt': e2, 'rows': None, 'rates': None, 'grip_rows': w, 'arm': arm, 'arm_vel': None, 'grip_target': None, 'grip_vel': None, 'grip_val': np.clip(v, 0.0, 1.0), 'g_rec': g_rec, 'k2_mask': mask, 'k2_state': {'resid': resid, 'g_prev': g_prev}, 'stream_kind': 'blend', 'tape_span': float(e2 - S), 'jump': None, 'frac_guard': False, 'landing': False, 'rest_steps': 0, 'stand_steps': 0, 'exact_qf0': np.zeros(m, dtype=bool), 'q_end': float(E) if float(E).is_integer() else None}
    jump = None
    if q is not None and S <= float(q) <= hx0:
        base = float(q)
    else:
        base = S
        if q is not None:
            t7 = der['tape7']
            jump = {'from': float(q), 'to': float(base), 'identical7': bool(np.array_equal(_sample_rows(t7, float(q)), _sample_rows(t7, base))), 'backward': bool(float(q) > hx0)}
    e2 = max(E, base)
    lt = max(e2, hx1)
    span = e2 - base
    frac = clock == 'recorded' and (not (float(S).is_integer() and float(E).is_integer()))
    landing = False
    if span > 0.0 and (clock != 'recorded' or frac):
        if frac and span > m:
            (rows, rates, landing) = (base + ks, np.ones(m, dtype=float), True)
        else:
            (rows, rates) = (_uniform_rows(base, e2, m), np.full(m, span / m, dtype=float))
        rest = np.zeros(m, dtype=bool)
    else:
        u = base + ks
        rows = np.minimum(u, lt)
        rates = np.where(u <= lt, 1.0, 0.0)
        landing = clock == 'recorded' and span > m
        rest = (u > e2) & (u <= lt)
    stand = rates == 0.0
    arm = _sample_rows(tl['arm_target'], rows)
    arm_vel = np.where(stand[:, None], 0.0, _sample_rows(tl['arm_vel'], rows) * rates[:, None])
    gt = _sample_rows(tl['grip_target'], rows)
    gv = np.where(stand[:, None], 0.0, _sample_rows(tl['grip_vel'], rows) * rates[:, None])
    g_rec = _sample_rows(tl['grip_val'], rows)
    (v, mask, resid, g_prev) = _tape_k2(g_rec, k2, clock)
    gt = _k2_joint_targets(gt, g_rec, v, mask, k2.get('B'))
    qfc = tl.get('qf_calls')
    exact = (rows == np.floor(rows)) & (rates == 1.0) & ~mask
    exact_qf0 = exact & (np.asarray(qfc)[np.floor(rows).astype(np.int64)] == 0)
    seq = np.concatenate([last[None, :], arm], axis=0)
    return {**info, 'kind': 'tape', 'base': float(base), 'E2': float(e2), 'Lt': float(lt), 'rows': rows, 'rates': rates, 'grip_rows': rows, 'arm': arm, 'arm_vel': arm_vel, 'grip_target': gt, 'grip_vel': gv, 'grip_val': np.clip(v, 0.0, 1.0), 'g_rec': g_rec, 'k2_mask': mask, 'k2_state': {'resid': resid, 'g_prev': g_prev}, 'stream_kind': 'path' if bool(np.any(seq[1:] != seq[:-1])) else 'hold', 'tape_span': float(span), 'jump': jump, 'frac_guard': bool(frac), 'landing': bool(landing), 'rest_steps': int(np.sum(rest)), 'stand_steps': int(np.sum(stand)), 'exact_qf0': exact_qf0, 'q_end': float(rows[-1])}

def _sample_rows(arr, w):
    """`perturb.sample_rows` (THE interpolation op of both arms), imported lazily (perturb imports nothing here)."""
    from .perturb import sample_rows
    return sample_rows(arr, w)

def rule_inputs_digest(kwargs: dict | None) -> str | None:
    """v3.9.19 (I9)."""
    if kwargs is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4237')
    from .perturb import tree_digest
    return tree_digest({k: kwargs[k] for k in sorted(kwargs)})

def _inv_max(acc, x) -> float:
    """The running maximum of a tape invariant (None = nothing measured yet)."""
    return float(np.maximum(0.0 if acc is None else acc, x))

def tape_value_error(ch: dict, rows, rates, executed: dict, gmask=None) -> float:
    """v3.9.19 (I5)."""
    r = np.asarray(rows, dtype=float)
    if len(r) == 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4257')
    rt = np.asarray(rates, dtype=float)
    g = np.zeros(len(r), dtype=bool) if gmask is None else np.asarray(gmask, dtype=bool)
    err = 0.0
    for (c_exec, c_tape, vel, grip) in (('arm', 'arm_target', False, False), ('arm_vel', 'arm_vel', True, False), ('grip_target', 'grip_target', False, True), ('grip_vel', 'grip_vel', True, True), ('grip_val', 'grip_val', False, True)):
        want = _sample_rows(ch[c_tape], r)
        if vel:
            want = np.where((rt == 0.0).reshape((-1,) + (1,) * (want.ndim - 1)), 0.0, want * rt.reshape((-1,) + (1,) * (want.ndim - 1)))
        d = np.abs(np.asarray(executed[c_exec], dtype=float) - want).reshape(len(r), -1)
        keep = ~g if grip else np.ones(len(r), dtype=bool)
        if np.any(keep):
            err = _inv_max(err, np.max(d[keep]))
    return err

def replay_exact_until(left_rows, left_rates, left_k2, right_phi, right_exact) -> tuple[int, str]:
    """v3.9.19."""
    (lr, lrt) = (np.asarray(left_rows, dtype=float), np.asarray(left_rates, dtype=float))
    (lk, rp, rx) = (np.asarray(left_k2, dtype=bool), np.asarray(right_phi, dtype=float), np.asarray(right_exact, dtype=bool))
    for i in range(len(lr)):
        s = float(i + 1)
        if np.isnan(lr[i]):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4295')
        if lr[i] != s:
            return (i, f"the ego's tape row {lr[i]:g} != step {int(s)}")
        if lrt[i] != 1.0:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4299')
        if lk[i]:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4301')
        if np.isnan(rp[i]):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4303')
        if rp[i] != s:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4305')
        if not rx[i]:
            return (i, "the partner's rate != 1 (or past its script end)")

def partner_prefix_parity(right_exec: dict, tape_right: dict, drive_channels: dict | None) -> float | None:
    """v3.9.19 (I7)."""
    if drive_channels is None or tape_right is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4318')
    (phi, rate) = (np.asarray(drive_channels['phi'], dtype=float), np.asarray(drive_channels['rate'], dtype=float))
    ident = (phi == np.arange(len(phi), dtype=float)) & (rate == 1.0)
    bad = np.flatnonzero(~ident[1:])
    end = int(bad[0]) + 1 if len(bad) else len(phi)
    n_exec = len(np.asarray(right_exec['arm']))
    s_max = min(end - 1, n_exec, len(tape_right['arm_target']) - 1)
    if s_max < 1:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4326')
    err = 0.0
    for (c_exec, c_tape) in (('arm', 'arm_target'), ('arm_vel', 'arm_vel'), ('grip_target', 'grip_target'), ('grip_vel', 'grip_vel'), ('grip_val', 'grip_val')):
        a = np.asarray(right_exec[c_exec], dtype=float)[:s_max]
        b = np.asarray(tape_right[c_tape], dtype=float)[1:s_max + 1]
        err = _inv_max(err, np.max(np.abs(a.reshape(s_max, -1) - b.reshape(s_max, -1))))
    return err

def tape_stop_include(step_include, left_rows, arm_called):
    """v3.9.19 (full stops on the tape)."""
    inc = np.asarray(step_include, dtype=bool).copy()
    if arm_called is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4347')
    r = np.asarray(left_rows, dtype=float)
    on = ~np.isnan(r)
    ac = np.asarray(arm_called, dtype=bool)
    idx = np.clip(np.floor(r[on]).astype(np.int64), 0, len(ac) - 1)
    inc[on] = inc[on] & ac[idx]
    return inc

def k2_tape_rates(tape_grip_val) -> dict:
    """v3.9.19 (record-only)."""
    g = np.asarray(tape_grip_val, dtype=float).reshape(-1)
    d = np.abs(np.diff(g))
    mv = d[d > 0.0]
    return {'k2_rate_tape_peak': recorded_grip_rate(g, np.arange(len(g), dtype=float)), 'k2_rate_tape_ramp_median': float(np.median(mv)) if len(mv) else None}

def tape_init_match(tape: dict | None, handles: dict | None, robot, ctx: dict | None, record: dict | None) -> dict:
    """v3.9.19 (I4, record-only, at reactive t = 0)."""
    out = {'drive': None, 'qpos': None, 'objects': None}
    if tape is None or handles is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4374')
    s0 = snapshot_drive(handles, robot)
    ok = True
    for s_ in _TAPE_SIDES:
        for (i_, c_) in enumerate(_TAPE_DRIVE):
            ok = ok and np.array_equal(_bits64(np.asarray(s0[s_][i_])), _bits64(np.asarray(tape[s_][c_][0])))
        ok = ok and np.array_equal(_bits64([s0[s_][4]]), _bits64([tape[s_]['grip_val'][0]]))
    out['drive'] = bool(ok)
    init = tape.get('init') or {}
    ok = bool(init) and len(init) == len(handles['entities'])
    for (name_, ent) in handles['entities']:
        rec_ = init.get(name_)
        ok = ok and rec_ is not None
        if rec_ is not None:
            for (k_, fn) in (('qpos', ent.get_qpos), ('qvel', ent.get_qvel)):
                ok = ok and np.array_equal(_bits64(np.asarray(fn())), _bits64(np.asarray(rec_[k_])))
    out['qpos'] = bool(ok)
    rows = (record or {}).get('object_poses') if isinstance(record, dict) else None
    objs = (ctx or {}).get('objects')
    if rows and objs is not None and (list(record.get('labels') or []) == list(ctx.get('object_labels') or [])):
        live = [[float('nan')] * 7 if p is None else [float(v) for v in p] for p in (_pose7(o['handle']) for o in objs)]
        out['objects'] = bool(np.array_equal(_bits64(np.asarray(live).reshape(-1)), _bits64(np.asarray(rows[0]).reshape(-1))))
    return out

def clean_result_from_record(rec: dict, *, traj: str | None=None, plan_ok=None, stock_ok=None, inv_ok=None, sample_errors: list | None=None, info: dict | None=None) -> dict:
    """The clean pass's in-memory result (`res`) from its record (the frozen pkl dict)."""
    left_path = rec['left_joint_path']
    right_path = rec['right_joint_path']
    phases = rec['phases']
    gsamples = rec['gripper_samples']
    ref_left_l = rec.get('ref_left_action') or []
    ref_row_l = rec.get('ref_row_phys')
    phys_true = rec.get('phys_steps_true')
    steps = sum((int(np.asarray(s['position']).shape[0]) for s in left_path if s.get('status', 'Success') == 'Success'))
    ref_obj_l = rec.get('ref_object_pos') or []
    row_clock_errors = row_clock_problems(ref_row_l, len(ref_left_l), phys_true)
    tape = rec.get('drive_tape')
    (t_probs, t_audit) = tape_problems(tape, ref_left_l, ref_row_l, phys_true, row_clock_errors, gsamples)
    return {'success': bool(plan_ok and stock_ok), 'steps': int(steps), 'phys_steps_est': clean_phys_estimate(left_path, right_path, phases), 'phys_steps_true': phys_true, 'ref_row_phys': None if row_clock_errors else np.asarray(ref_row_l, dtype=float), 'row_clock_errors': row_clock_errors, 'video': None, 'traj': traj, 'stock_success': None if stock_ok is None else bool(stock_ok), 'invariant_success': None if inv_ok is None else bool(inv_ok), 'plan_success': None if plan_ok is None else bool(plan_ok), 'left_path': left_path, 'right_path': right_path, 'phase_log': phases, 'gripper_samples': gsamples, 'grip_initial': rec.get('grip_initial'), 'ref_left_action': np.asarray(ref_left_l, dtype=float) if ref_left_l else None, 'ref_right_tcp': np.asarray(rec['ref_right_tcp'], dtype=float) if rec.get('ref_right_tcp') else None, 'ref_left_tcp': np.asarray(rec['ref_left_tcp'], dtype=float) if rec.get('ref_left_tcp') else None, 'ref_object_pos': np.asarray(ref_obj_l, dtype=float) if ref_obj_l and all((p is not None for p in ref_obj_l)) else None, 'ref_right_grip': np.asarray([float(s['r']) for s in gsamples], dtype=float) if gsamples else None, 'ref_object_record': rec.get('ref_object_record'), 'ref_object_record_error': rec.get('ref_object_record_error'), 'ref_link_poses_l': _link_rows(rec.get('ref_link_poses_l')), 'ref_link_poses_r': _link_rows(rec.get('ref_link_poses_r')), 'ref_link_names_l': rec.get('ref_link_names_l'), 'ref_link_names_r': rec.get('ref_link_names_r'), 'ref_link_record_error': rec.get('ref_link_record_error'), 'arm_samples_digest': rec.get('arm_samples_digest'), 'sample_errors': [] if sample_errors is None else sample_errors, 'info': {} if info is None else info, 'drive_tape': tape if tape is not None and (not t_probs) and (not row_clock_errors) else None, 'drive_tape_error': rec.get('drive_tape_error'), 'drive_tape_problems': t_probs, 'drive_tape_audit': t_audit}

def run_clean_pass(rt_root: str, cell: CellSpec, out_dir: str, cfg: dict, sink: _VideoSink | None):
    """Run the stock expert; return (result dict, env)."""
    from . import env_boot
    (env, _args) = env_boot.make_env(rt_root, cell.task, cell.scene_seed, task_config=cfg['task_config'], need_plan=True, head_cam=cfg['head_cam'])
    env.set_path_lst({'need_plan': True, 'left_joint_path': [], 'right_joint_path': []})
    env.left_cnt = env.right_cnt = 0
    (rec_ctx, rec_ctx_error) = (None, None)
    rec_ctx = build_context(env, cell.task, cfg)
    if rec_ctx is not None and rec_ctx.get('object_registry_error'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4511')
    (log, restore) = _install_clean_logging(env, cfg, sink, find_shared_object(env, cell.task), rec_ctx=rec_ctx)
    if rec_ctx_error:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4516')
    try:
        env.play_once()
    finally:
        restore()
    plan_ok = bool(getattr(env, 'plan_success', False))
    stock_ok = False
    stock_ok = bool(env.check_success())
    ctx = build_context(env, cell.task, cfg)
    inv_ok = assignment_invariant_success(env, cell.task, ctx)
    left_path = [dict(s) for s in getattr(env, 'left_joint_path', [])]
    right_path = [dict(s) for s in getattr(env, 'right_joint_path', [])]
    traj_path = os.path.join(out_dir, 'traj', f'{cell.episode_id}_clean.pkl')
    os.makedirs(os.path.dirname(traj_path), exist_ok=True)
    (_t_probs, _t_audit) = tape_problems(log['drive_tape'], log['ref_left_action'], log['ref_row_phys'], log['phys_steps_true'], row_clock_problems(log['ref_row_phys'], len(log['ref_left_action']), log['phys_steps_true']), log['gripper_samples'])
    record = {'left_joint_path': left_path, 'right_joint_path': right_path, 'phases': log['phases'], 'gripper_samples': log['gripper_samples'], 'grip_initial': log['grip_initial'], 'ref_left_action': log['ref_left_action'], 'ref_right_tcp': log['ref_right_tcp'], 'ref_left_tcp': log['ref_left_tcp'], 'ref_object_pos': log['ref_object_pos'], 'scene_seed': cell.scene_seed, 'task': cell.task, 'ref_row_phys': log['ref_row_phys'], 'phys_steps_true': log['phys_steps_true'], 'ref_object_record': log['ref_object_record'], 'ref_object_record_error': log['ref_object_record_error'], 'ref_link_poses_l': _link_rows(log['ref_link_poses_l']), 'ref_link_poses_r': _link_rows(log['ref_link_poses_r']), 'ref_link_names_l': log['ref_link_names_l'], 'ref_link_names_r': log['ref_link_names_r'], 'ref_link_record_error': log['ref_link_record_error'], 'arm_samples_digest': log['arm_samples_digest'], 'arm_surface_samples': (rec_ctx or {}).get('arm_surface_samples'), 'drive_tape': log['drive_tape'], 'drive_tape_error': log['drive_tape_error'], 'drive_tape_problems': _t_probs, 'drive_tape_audit': _t_audit}
    with open(traj_path, 'wb') as f:
        pickle.dump(record, f)
    res = clean_result_from_record(record, traj=traj_path, plan_ok=plan_ok, stock_ok=stock_ok, inv_ok=inv_ok, sample_errors=log['sample_errors'], info=dict(getattr(env, 'info', {}).get('info', {}) or {}))
    res.update(clean_pass_verdict(plan_ok, stock_ok, log['ref_object_record'], ctx, cfg))
    return (res, env)

def clean_pass_verdict(plan_ok, stock_ok, record: dict | None, ctx: dict, cfg: dict) -> dict:
    """The clean pass's success criterion (one definition."""
    demo = demo_arm_contact(record, ctx, float(cfg['collision_force']))
    return {'success': bool(plan_ok and stock_ok and demo['usable']), 'demo_arm_contact_max': demo['max'], 'demo_arm_contact_reason': demo['reason']}

def clean_tape_meta(clean: dict) -> dict:
    """v3.9.19."""
    audit = dict(clean.get('drive_tape_audit') or {})
    return {'available': audit.get('bytes') is not None, 'usable': clean.get('drive_tape') is not None, 'n_steps': audit.get('n_steps'), 'problems': list(clean.get('drive_tape_problems') or []), 'error': clean.get('drive_tape_error'), 'bytes': audit.get('bytes'), 'audit': audit}

def _link_rows(rows):
    """The per-row link poses as a (M, n, 7) float array (None stays None; no row -> (0, 0, 7))."""
    if rows is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4656')
    return np.asarray(rows, dtype=float).reshape(len(rows), -1, 7) if len(rows) else np.zeros((0, 0, 7))

def demo_arm_contact(record: dict | None, ctx: dict, fcol: float) -> dict:
    """v3.9.18 (curation)."""
    rows = (record or {}).get('contact_pairs') if isinstance(record, dict) else None
    if rows is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4671')
    (left, right) = (set(ctx.get('left_links') or ()), set(ctx.get('right_links') or ()))
    (fl, fr) = (set(ctx.get('left_finger_links') or ()), set(ctx.get('right_finger_links') or ()))
    best = None
    for (r, row) in enumerate(rows):
        for (k, f) in (row or {}).items():
            (a, _, b) = str(k).partition('|')
            if not (a in left and b in right or (a in right and b in left)):
                continue
            if (a in fl or a in fr) and (b in fl or b in fr):
                continue
            if best is None or float(f) > best['force']:
                best = {'pair': str(k), 'force': float(f), 'row': int(r)}
    if best is None:
        return {'usable': True, 'max': None, 'reason': 'no non-finger arm-arm contact in the demonstration'}
    ok = best['force'] <= float(fcol)
    why = f"strongest non-finger arm-arm contact {best['pair']} {best['force']:.1f} N at row {best['row']} {('<=' if ok else '>')} collision_force {float(fcol):.0f} N"
    return {'usable': bool(ok), 'max': best, 'reason': why}

def _event_tokens(ev: dict) -> str:
    """Identifying fields of an event, lower-cased, ``-``->``_``, joined between ``|`` guards."""
    parts = []
    for k in ('type', 'rule', 'name', 'event', 'layer', 'decision', 'driver'):
        v = ev.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v.strip().lower().replace('-', '_'))
    return '|' + '|'.join(parts) + '|'

def build_partner_timeline(segments, phase_log, side: str, initial: float):
    """The partner's per-sample command timeline INCLUDING its recorded dwells (v3.6)."""
    ok = [s for s in segments or [] if s.get('status', 'Success') == 'Success']
    info = {'dwell_samples': 0, 'motion_samples': 0, 'legacy': False}
    if not ok:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4870')
    _full = list(segments or [])
    _ok_upto = np.cumsum([0] + [1 if s.get('status', 'Success') == 'Success' else 0 for s in _full])

    def _ok_len(pl):
        return int(_ok_upto[min(max(int(pl), 0), len(_full))])
    seg_pos = [np.asarray(s['position'], dtype=float) for s in ok]
    seg_vel = [np.asarray(s['velocity'], dtype=float) if np.shape(s.get('velocity')) == np.shape(s['position']) else None for s in ok]
    info['motion_samples'] = int(sum((len(p) for p in seg_pos)))
    evs = []
    for p in phase_log or []:
        evs.append((_ok_len(p.get(f'{side}_path_len', 0)), int(p.get(f'{side}_arm_steps', 0)) > 0, p.get(f'{side}_grip_from'), p.get(f'{side}_grip_to'), int(p.get('num_step') or 0)))
    if not any((e[4] > 0 for e in evs)):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4905')
    pre: dict[int, list] = {}
    own: dict[int, list] = {}
    for (pl, has_arm, gf, gt, n_step) in evs:
        (own.setdefault(pl - 1, []) if has_arm else pre.setdefault(pl, [])).append((gf, gt, n_step))
    K = len(seg_pos)
    cur = float(initial)
    out_segs: list[dict] = []
    grips: list[np.ndarray] = []
    last_pose = seg_pos[0][0]
    for k in range(K + 1):
        for (gf, gt, n_step) in pre.get(k, []):
            n_d = int(n_step)
            hold = np.repeat(np.asarray(last_pose, dtype=float)[None, :], n_d, axis=0)
            out_segs.append({'position': hold, 'velocity': np.zeros_like(hold), 'status': 'Success', 'dwell': True})
            if gt is None:
                grips.append(np.full(n_d, cur))
            else:
                grips.append(np.linspace(cur if gf is None else float(gf), float(gt), n_d))
                cur = float(gt)
            info['dwell_samples'] += n_d
        if k >= K:
            break
        n = len(seg_pos[k])
        seg_grip = np.full(n, cur)
        for (gf, gt, n_step) in own.get(k, []):
            if gt is not None and n > 0:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4940')
        out_segs.append({'position': seg_pos[k].copy(), 'velocity': None if seg_vel[k] is None else seg_vel[k].copy(), 'status': 'Success'})
        grips.append(seg_grip)
        last_pose = seg_pos[k][-1]
    grip_col = np.clip(np.concatenate(grips), 0.0, 1.0) if grips else None
    return (out_segs, grip_col, info)

def clean_phys_estimate(left_path, right_path, phase_log) -> int | None:
    """Physical duration of the CLEAN pass, in physics steps (v3.6 acceptance denominator)."""
    if not any((int(p.get('num_step') or 0) > 0 for p in phase_log or [])):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4966')
    okL = [int(np.asarray(s['position']).shape[0]) for s in left_path or [] if s.get('status', 'Success') == 'Success']
    okR = [int(np.asarray(s['position']).shape[0]) for s in right_path or [] if s.get('status', 'Success') == 'Success']
    n = max(len(okL), len(okR))
    okL += [0] * (n - len(okL))
    okR += [0] * (n - len(okR))
    arm = sum((max(a, b) for (a, b) in zip(okL, okR)))
    dwell = 0
    for p in phase_log or []:
        n_step = int(p.get('num_step') or 0)
        arm_steps = max(int(p.get('left_arm_steps') or 0), int(p.get('right_arm_steps') or 0))
        dwell += max(0, n_step - arm_steps)
    return int(arm + dwell)

def map_ref_to_dense(ref_arm, dense, window: int=250) -> np.ndarray | None:
    """Monotone map."""
    if ref_arm is None or dense is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:4997')
    r = np.asarray(ref_arm, dtype=float)
    dn = np.asarray(dense, dtype=float)
    if r.ndim != 2 or dn.ndim != 2 or len(r) < 1 or (len(dn) < 1):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5001')
    d_cols = dn.shape[1]
    if r.shape[1] < d_cols:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5004')
    r = r[:, :d_cols]
    out = np.zeros(len(r), dtype=float)
    j = 0
    for k in range(len(r)):
        hi = min(len(dn), j + int(window))
        dist = np.max(np.abs(dn[j:hi] - r[k][None, :]), axis=1)
        j = j + int(np.argmin(dist))
        out[k] = float(j)
    return out

def _rows_at_times(row_time, tau) -> np.ndarray:
    """The fractional reference row at each recorded instant `tau` (same unit as `row_time`, (N,) non-decreasing)."""
    t = np.asarray(row_time, dtype=float)
    n = len(t)
    tau = np.asarray(tau, dtype=float)
    k = np.clip(np.searchsorted(t, tau, side='right') - 1, 0, n - 2)
    gap = t[k + 1] - t[k]
    with np.errstate(divide='ignore', invalid='ignore'):
        rows = np.where(gap > 0.0, k + (tau - t[k]) / np.where(gap > 0.0, gap, 1.0), k + 1.0)
    return np.clip(rows, 0.0, float(n - 1))

def _dense_rows(dense: np.ndarray, w) -> np.ndarray:
    """Rows of the dense path at fractional positions `w` (linear interpolation on the path)."""
    w = np.clip(np.asarray(w, dtype=float), 0.0, len(dense) - 1)
    idx = np.arange(len(dense), dtype=float)
    return np.stack([np.interp(w, idx, dense[:, j]) for j in range(dense.shape[1])], axis=1)

def stream_velocity(pos, prev, dt: float) -> np.ndarray:
    """Velocity targets of one streamed block."""
    p = np.asarray(pos, dtype=float)
    if len(p) == 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5110')
    head = p[:1] if prev is None else np.asarray(prev, dtype=float).reshape(1, -1)
    return np.diff(np.concatenate([head, p], axis=0), axis=0) / float(dt)

def _drive_tick(env, left, right, *, handles, check_success=None, sink=None, phys_state=None, capture_every=25):
    """v3.9.19."""
    robot = env.robot
    dt = 1.0 / 250.0
    prep = []
    for (side, sd) in (('left', left), ('right', right)):
        if sd['mode'] == 'api':
            pos = np.asarray(sd['pos'], dtype=float)
            vel = stream_velocity(pos, sd.get('prev'), dt) if sd.get('vel') is None else np.asarray(sd['vel'], dtype=float)
            prep.append((side, 'api', pos, vel, sd['grip']))
        else:
            h = handles[side]
            prep.append((side, 'tape', np.asarray(sd['arm'], dtype=float), np.asarray(sd['arm_vel'], dtype=float), np.asarray(sd['grip_target'], dtype=float), np.asarray(sd['grip_vel'], dtype=float), np.asarray(sd['grip_val'], dtype=float), np.asarray(sd['exact_qf0'], dtype=bool), h['arm'], [g[0] for g in h['grip']]))
    n = len(prep[0][2])
    any_api = any((p[1] == 'api' for p in prep))
    tapes = [p for p in prep if p[1] == 'tape']
    ents = (handles['left']['entity'], handles['right']['entity']) if tapes else None
    done = 0
    success = False
    for k in range(n):
        for p in prep:
            if p[1] == 'api':
                robot.set_arm_joints(p[2][k], p[3][k], p[0])
                robot.set_gripper(float(p[4][k]), p[0])
            else:
                (_side, _m, arm, arm_vel, gt, gv, gval, _eq, aj, gj) = p
                for (j, jt) in enumerate(aj):
                    jt.set_drive_target(arm[k, j])
                    jt.set_drive_velocity_target(arm_vel[k, j])
                for (j, jt) in enumerate(gj):
                    jt.set_drive_target(gt[k, j])
                    jt.set_drive_velocity_target(gv[k, j])
                setattr(robot, f'{_side}_gripper_val', float(gval[k]))
        if tapes and (any_api or not all((bool(p[7][k]) for p in tapes))):
            robot._entity_qf(ents[0])
            robot._entity_qf(ents[1])
        env.scene.step()
        done = k + 1
        if phys_state is not None:
            phys_state['n'] += 1
            if sink is not None and phys_state['n'] % int(capture_every) == 0:
                sink.add_from_env(env)
        if check_success is not None:
            if check_success():
                env.eval_success = True
                success = True
                break
    return (done, success)

def full_stop_metrics(stream, include_mask, eps: float=0.0001, min_still: int=2) -> dict:
    """Count FULL STOPS in a dense command stream (v3.6 acceptance instrument, R15)."""
    a = np.asarray(stream, dtype=float)
    out = {'full_stops': None, 'full_stops_raw': None, 'stop_steps': None}
    if a.ndim != 2 or len(a) < 2:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5287')
    still = np.max(np.abs(np.diff(a, axis=0)), axis=1) < float(eps)
    inc = np.asarray(include_mask, dtype=bool)
    inc_t = inc[1:] & inc[:-1] if len(inc) == len(a) else np.ones(len(a) - 1, dtype=bool)

    def _runs(mask):
        (n_runs, cur, steps) = (0, 0, 0)
        for v in mask:
            if v:
                cur += 1
            else:
                if cur >= int(min_still):
                    n_runs += 1
                    steps += cur
                cur = 0
        if cur >= int(min_still):
            n_runs += 1
            steps += cur
        return (n_runs, steps)
    (raw, _) = _runs(still)
    (stops, steps) = _runs(still & inc_t)
    out.update({'full_stops': int(stops), 'full_stops_raw': int(raw), 'stop_steps': int(steps)})
    return out

def phys_speed_ratio(stream, dense) -> float | None:
    """v3.9.1."""
    s = None if stream is None else np.asarray(stream, dtype=float)
    d = None if dense is None else np.asarray(dense, dtype=float)
    if s is None or d is None or s.ndim != 2 or (d.ndim != 2) or (len(s) < 2) or (len(d) < 2):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5322')
    k = min(s.shape[1], d.shape[1])
    peak_d = float(np.max(np.abs(np.diff(d[:, :k], axis=0))))
    if peak_d <= 0.0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5326')
    return float(np.max(np.abs(np.diff(s[:, :k], axis=0)))) / peak_d

def recorded_grip_rate(ref_grip, ref_row_phys) -> float | None:
    """v3.9.1."""
    if ref_grip is None or ref_row_phys is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5337')
    g = np.asarray(ref_grip, dtype=float).reshape(-1)
    p = np.asarray(ref_row_phys, dtype=float).reshape(-1)
    if len(g) < 2 or len(g) != len(p):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5341')
    dp = np.diff(p)
    ok = dp > 0.0
    if not np.any(ok):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5345')
    peak = float(np.max(np.abs(np.diff(g))[ok] / dp[ok]))
    return peak if peak > 0.0 else None

def phys_grip_speed_ratio(stream, ref_grip, ref_row_phys) -> float | None:
    """v3.9.1."""
    if stream is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5357')
    s = np.asarray(stream, dtype=float).reshape(-1)
    peak_rec = recorded_grip_rate(ref_grip, ref_row_phys)
    if len(s) < 2 or peak_rec is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5361')
    return float(np.max(np.abs(np.diff(s)))) / peak_rec

def stream_grip_offset(grip, offset, closed: float, resid: float, g_prev, rate):
    """v3.9.1."""
    target = _apply_grip_offset(grip, offset, closed)
    g = np.asarray(grip, dtype=float)
    if len(g) == 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5397')
    out = target
    applied = np.asarray(out, dtype=float) != g
    last = float(max(0.0, float(g[-1]) - float(np.asarray(out, dtype=float)[-1])))
    return (out, last, applied)

def motion_parity(arm_stream, grip_stream, grip_free, dense, r2d, ref_grip, ref_row_phys, arrival_row: int, shift_phys: int | None, tape: dict | None=None) -> dict:
    """v3.9.1 (Stage A5)."""
    out = {'motion_parity_arm_max': None, 'motion_parity_grip_max': None, 'motion_parity_grip_offset_steps': None, 'motion_parity_steps': None}
    if tape is not None:
        out['motion_parity_grip_joint_max'] = None
        out['motion_parity_definition'] = 'tape'
        dense = np.zeros((1, 1)) if dense is None else dense
        r2d = np.zeros(len(ref_row_phys)) if r2d is None and ref_row_phys is not None else r2d
    if arm_stream is None or dense is None or r2d is None or (ref_row_phys is None) or (ref_grip is None):
        return out
    arm = np.asarray(arm_stream, dtype=float)
    grip = np.asarray(grip_stream, dtype=float).reshape(-1)
    free = np.asarray(grip_free, dtype=bool).reshape(-1)
    t = np.asarray(ref_row_phys, dtype=float).reshape(-1)
    n = len(t)
    if arm.ndim != 2 or len(arm) == 0 or len(grip) != len(arm) or (len(free) != len(arm)) or (n < 2):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5476')
    rows_a = list(arrival_row) if isinstance(arrival_row, (list, tuple)) else [arrival_row]
    shifts = list(shift_phys) if isinstance(arrival_row, (list, tuple)) else [shift_phys]
    if len(r2d) != n or len(ref_grip) != n or len(shifts) != len(rows_a) or (not all((0 <= int(x) < n for x in rows_a))):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5480')
    p = t[0] + np.arange(1, len(arm) + 1, dtype=float)
    (tau, s_prev) = (p, 0.0)
    for (a_i, s_i) in zip(rows_a, shifts):
        p_a = float(t[int(a_i)])
        tail = np.full(len(p), p_a) if s_i is None else np.maximum(p_a, p - float(s_i))
        tau = np.where(p <= p_a + s_prev, tau, tail)
        if s_i is None:
            break
        s_prev = float(s_i)
    if tape is not None:
        t7 = np.asarray(tape['tape7'], dtype=float)
        ti = np.rint(tau)
        if len(tau) and float(np.max(np.abs(tau - ti))) > 1e-06:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5494')
        it = np.clip(ti.astype(np.int64), 0, len(t7) - 1)
        k = min(arm.shape[1], t7.shape[1] - 1)
        out['motion_parity_arm_max'] = float(np.max(np.abs(arm[:, :k] - t7[it, :k])))
        out['motion_parity_grip_max'] = float(np.max(np.abs(grip - t7[it, -1])[free])) if np.any(free) else None
        (gts, gjs) = (tape.get('grip_target'), tape.get('grip_joint_stream'))
        if gts is not None and gjs is not None and (len(gjs) == len(arm)):
            d = np.abs(np.asarray(gjs, dtype=float) - np.asarray(gts, dtype=float)[it]).reshape(len(arm), -1)
            ok = free & np.all(np.isfinite(d), axis=1)
            out['motion_parity_grip_joint_max'] = float(np.max(d[ok])) if np.any(ok) else None
        out['motion_parity_grip_offset_steps'] = int(np.sum(~free))
        out['motion_parity_steps'] = len(arm)
        return out
    rows = _rows_at_times(t, tau)
    ridx = np.arange(n, dtype=float)
    k = min(arm.shape[1], np.asarray(dense).shape[1])
    want_arm = _dense_rows(np.asarray(dense, dtype=float)[:, :k], np.interp(rows, ridx, np.asarray(r2d, dtype=float)))
    want_grip = np.interp(rows, ridx, np.asarray(ref_grip, dtype=float))
    out['motion_parity_arm_max'] = float(np.max(np.abs(arm[:, :k] - want_arm)))
    out['motion_parity_grip_max'] = float(np.max(np.abs(grip - want_grip)[free])) if np.any(free) else None
    out['motion_parity_grip_offset_steps'] = int(np.sum(~free))
    out['motion_parity_steps'] = len(arm)
    return out

def parity_segments(gates, gate_runs, clear_gates, clear_runs, m_tick: int):
    """v3.9.2 (V6) / v3.9.18."""
    held = [(int(c.s), r) for (c, r) in zip(clear_gates or (), clear_runs or []) if r.wait_frames > 0]
    if not gates and (not held):
        return None
    items = sorted([(int(g.a), r, 'gate') for (g, r) in zip(gates or (), gate_runs or [])] + [(s_, r, 'clear_path') for (s_, r) in held], key=lambda it: it[0])
    (out, cum) = ([], 0)
    for (row, r, src) in items:
        if r.hold_vs_recorded is None or (out and out[-1][1] is None):
            out.append((row, None, src))
            continue
        cum += round(float(r.hold_vs_recorded) * float(m_tick))
        out.append((row, int(cum), src))
    return out

def _apply_grip_offset(grip, offset, closed: float):
    """v3.8 (K2)."""
    if not offset:
        return grip
    return np.maximum(np.asarray(grip, dtype=float) - float(offset), float(closed))

def _coerce_action(vec, dof: int, fallback: np.ndarray) -> tuple[np.ndarray, str | None]:
    """Validate an ``action7`` and, when it is malformed, say so instead of crashing."""
    if vec is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5563')
    a = np.asarray(vec, dtype=float).reshape(-1)
    if a.shape[0] == dof + 1:
        if not np.all(np.isfinite(a)):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5567')
        return (a, None)

def _driver_stride(cfg: dict, n_right: int, step_lim: int) -> int:
    """Recorded samples the co-actor consumes per control tick."""
    stride = max(1, int(cfg['driver_stride']))
    if not cfg.get('driver_stride_auto', True) or n_right <= 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5589')
    usable = max(1, int(step_lim) - int(cfg['driver_tick_reserve']))
    return int(max(stride, -(-int(n_right) // usable)))

def _arm_ego(ego, ctx: dict, clean: dict, ego_cfg, notes: list, nominal_step: float | None=None, reference_row_time=None) -> None:
    """Call ``ego.reset(...)`` with the clean reference."""
    reset = getattr(ego, 'reset', None)
    if not callable(reset):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5621')
    ref_left = clean.get('ref_left_action')
    if ref_left is None or len(np.asarray(ref_left)) == 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5626')
    ref_right = clean.get('ref_right_tcp')
    ref_left_tcp = clean.get('ref_left_tcp')
    ref_obj = clean.get('ref_object_pos')
    split = None
    if ref_obj is not None and len(ref_obj) > 1:
        trig = float(getattr(ego_cfg, 'lift_trigger_m', 0.02)) if ego_cfg is not None else 0.02
        above = np.nonzero(np.asarray(ref_obj)[:, 2] > float(ref_obj[0][2]) + trig)[0]
        if above.size:
            split = int(above[0])
    kw = {'reference_left_path': ref_left, 'contact_points': [np.full(7, np.nan) if c is None else np.asarray(c, dtype=float) for c in _live_contact_points(ctx)], 'phase_split_index': split, 'reference_right_tcp': ref_right, 'reference_left_tcp': ref_left_tcp, 'reference_object_pos': None if ref_obj is None else np.asarray(ref_obj)[:, :3], 'ego_target_idx': None, 'nominal_step': nominal_step, 'reference_row_time': reference_row_time, 'reference_right_grip': clean.get('ref_right_grip'), 'reference_object_record': clean.get('ref_object_record'), 'reference_arm_bodies': reference_arm_bodies(clean, ctx, notes)}
    sig = inspect.signature(reset)
    kw = {k: v for (k, v) in kw.items() if k in sig.parameters}
    reset(**kw)
    if ref_right is None and ref_obj is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5679')
    return kw

def reference_arm_bodies(clean: dict, ctx: dict, notes: list | None=None) -> dict | None:
    """v3.9.18."""
    notes = notes if notes is not None else []
    (pl, pr) = (clean.get('ref_link_poses_l'), clean.get('ref_link_poses_r'))
    if pl is None or pr is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5692')
    (nl, nr) = (list(clean.get('ref_link_names_l') or []), list(clean.get('ref_link_names_r') or []))
    if nl != list(ctx.get('left_link_names') or []) or nr != list(ctx.get('right_link_names') or []):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5699')
    if not ctx.get('arm_surface_samples'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5702')
    return {'names_l': nl, 'names_r': nr, 'poses_l': np.asarray(pl, dtype=float), 'poses_r': np.asarray(pr, dtype=float), 'samples': ctx['arm_surface_samples'], 'digest': ctx.get('arm_samples_digest')}

def verifier_gates(ego_gates, ref_left_action, row_time, right_grip, record, *, grip_force_hi, eps):
    """v3.9.2 (V0)."""
    problems = []
    ref = np.asarray(ref_left_action, dtype=float)
    prim = (record or {}).get('primary_idx') if isinstance(record, dict) else None
    (tab, _) = _resolve_class(_EGO_MODULES, 'dependency_gates')(ref, row_time, right_grip, rec=record, primary=0 if prim is None else int(prim), grip_force_hi=grip_force_hi, eps=eps)
    key = ('a', 'b', 'obj', 'rel', 'custody', 'release_next', 'kind')
    mine = [tuple((getattr(g, k) for k in key)) for g in tab]
    theirs = [tuple((g.get(k) for k in key)) for g in ego_gates or []]
    if mine != theirs:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5740')
    mine_regions = [g.target_region for g in tab]
    their_regions = [tuple(g['target_region']) if g.get('target_region') is not None else None for g in ego_gates or []]
    if mine_regions != their_regions:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5746')
    ords = clean_open_ordinals(ref[:, 6], [{'b': g.b} for g in tab])
    T = np.asarray(row_time, dtype=float).reshape(-1)
    gates = []
    for (i, g) in enumerate(tab):
        run = ego_gates[i] if mine == theirs and i < len(ego_gates) else {}
        gates.append({**{k: getattr(g, k) for k in key}, 'x_ref': None if g.x_ref is None else list(g.x_ref), 'objs': [int(v) for v in getattr(g, 'objs', ()) or (g.obj,)], 'open_min': getattr(g, 'open_min', None), 'open_channel': getattr(g, 'open_channel', None), 'preshape': g.preshape, 'target_region': g.target_region, 'x_refs': [None if r is None else list(r) for r in getattr(g, 'x_refs', ()) or (g.x_ref,)], 'recorded_hold': g.recorded_hold, 'clean_lead': g.clean_lead, 'arrival_t': run.get('arrival_t'), 'arrival_clock': run.get('arrival_clock'), 'opened_t': run.get('opened_t'), 'nominal_t': run.get('nominal_t'), 'open_ordinal': ords[i], 'eps': float(eps), 'own_close_end_clock': _own_gripper_call_end(ref, T, g.a, g.b)})
    return (gates, problems)

def _own_gripper_call_end(ref, T, a, b):
    """v3.9.2 (V7, verifier side)."""
    (a, b) = (int(a), int(b))
    if a <= 0 or len(T) != len(ref) or (not np.array_equal(ref[a - 1, :-1], ref[a, :-1])) or (ref[a - 1, -1] == ref[a, -1]):
        return None
    r = next((r for r in range(a, b) if T[r + 1] == T[r]), None)
    return None if r is None else float(T[r])

def handover_structure(ego_gates, ref_left_action, row_time, clean: dict, ctx: dict, *, grip_force_hi, eps):
    """v3.9.2 (V0 + H6)."""
    rec = clean.get('ref_object_record')
    (gates, v0) = verifier_gates(ego_gates, ref_left_action, row_time, clean.get('ref_right_grip'), rec, grip_force_hi=grip_force_hi, eps=eps)
    needs_record = gates is None or any((not g['release_next'] for g in gates))
    problems = object_registry_problems(rec, ctx.get('object_labels'), ctx.get('primary_idx'), needs_record=needs_record, clean_error=clean.get('ref_object_record_error'), reactive_error=ctx.get('object_registry_error'))
    notes = []
    if not isinstance(rec, dict) and (not needs_record):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5822')
    return (gates, problems + v0, notes)

class ClearVerifier:
    """v3.9.18 (verifier side of the clearance term)."""

    def __init__(self, table, bodies, eps: float, rec: dict, runs: dict | None=None, ref_time=None, partner_progress_ref=None):
        (self.table, self.eps, self.runs) = (tuple(table or ()), float(eps), dict(runs or {}))
        self.ref_time = None if ref_time is None else np.asarray(ref_time, dtype=float).reshape(-1)
        self.partner_progress_ref = None if partner_progress_ref is None else np.asarray(partner_progress_ref, dtype=float).reshape(-1)
        self._pc = _resolve_class(_EGO_MODULES, 'path_clear')
        self._bp = _resolve_class(_EGO_MODULES, 'body_points')
        self._bd = _resolve_class(_EGO_MODULES, 'body_distance')
        (ml, mr, pl, _) = _resolve_class(_EGO_MODULES, 'arm_body_models')(bodies)
        (self._ml, self._mr, self._pl) = (ml, mr, pl)
        (self._rp, self._lp) = (list(rec.get('right_link_poses') or []), list(rec.get('left_link_poses') or []))
        (self._ego, self._pn, self._memo) = ({}, {}, {})

    def ego_body(self, k):
        if k not in self._ego:
            self._ego[k] = self._bp(self._ml, self._pl[int(k)])
        return self._ego[k]

    def partner(self, i):
        if i not in self._pn:
            q = self._rp[i] if 0 <= i < len(self._rp) else None
            self._pn[i] = None if q is None else self._bp(self._mr, q)
        return self._pn[i]

    def open(self, cg, i, at=None) -> bool:
        """The stop's formula on observation i (False off the rec."""
        key = (int(cg.s), int(i), at)
        if key not in self._memo:
            self._memo[key] = bool(0 <= i < len(self._rp) and self._pc(cg, self.ego_body, self.partner(i), self.eps, at=at)[0])
        return self._memo[key]

    def actual_distance(self, i):
        """D between the two arms' ACTUAL bodies at observation i (the rec's link poses), capped at eps."""
        q = self._lp[i] if 0 <= i < len(self._lp) else None
        if q is None or self.partner(i) is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5882')
        return self._bd(self._bp(self._ml, q), self.partner(i), self.eps)

def demo_partner_progress(segments, row_phys):
    """v3.9.18 (verifier side, stuck attribution)."""
    if not segments or row_phys is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5893')
    pos = [np.asarray(sg['position'], dtype=float) for sg in segments if sg.get('status', 'Success') == 'Success']
    path = np.concatenate([p.reshape(len(p), -1) for p in pos], axis=0)
    phys = np.asarray(row_phys, dtype=float).reshape(-1)
    if len(path) < 2 or not np.all(np.isfinite(phys)):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5901')
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    if arc[-1] <= 1e-12:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5904')
    k = np.clip(np.floor(phys).astype(np.int64), 0, len(arc) - 1)
    return arc[k] / arc[-1]

def clearance_structure(ego_summary: dict | None, ref_left_action, clean: dict, ctx: dict, gates, *, eps: float):
    """v3.9.18 (V0 of the clearance term)."""
    (problems, notes) = ([], [])
    theirs = (ego_summary or {}).get('clear_gates')
    if 'ref_link_poses_l' not in clean:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5920')
    if clean.get('ref_link_poses_l') is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5925')
    if clean.get('arm_samples_digest') != ctx.get('arm_samples_digest'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5928')
    bodies = reference_arm_bodies(clean, ctx, notes)
    if bodies is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5934')
    (table, _) = _resolve_class(_EGO_MODULES, 'clearance_gates')(ref_left_action, bodies, eps, gates or ())
    key = ('s', 'e', 'fused_with', 'vacuous', 'digest')
    mine = [tuple((getattr(c, k) for k in key)) for c in table]
    their = None if theirs is None else [tuple((c.get(k) for k in key)) for c in theirs]
    if mine != their:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5945')
    return (table, bodies, problems, notes)

def clearance_verdict(ego_summary: dict, rec: dict, ref_left_action, clean: dict, ctx: dict, gates_v: list | None, *, eps: float, row_time=None, partner_progress_ref=None):
    """v3.9.18."""
    (tab, bod, problems, notes) = clearance_structure(ego_summary, ref_left_action, clean, ctx, gates_v if gates_v is not None else [], eps=eps)
    problems = list(problems)
    cv = None
    if tab is None or problems:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5972')
    miss = [i for (i, q) in enumerate(rec.get('right_link_poses') or []) if q is None]
    if miss:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:5975')
    cv = ClearVerifier(tab, bod, eps, rec, runs={int(c['s']): c for c in ego_summary.get('clear_gates') or []}, ref_time=row_time, partner_progress_ref=partner_progress_ref)
    if gates_v is not None:
        for gt in gates_v:
            gt['clear'] = None
        for c in tab:
            if c.fused_with is not None and c.fused_with < len(gates_v) and (not c.vacuous):
                gates_v[c.fused_with]['clear'] = c
    return (problems, notes, cv)

def _summary_safe(obj):
    """`obj.summary()`, or None when absent / raising (the verifier then sees no report)."""
    fn = getattr(obj, 'summary', None)
    if not callable(fn):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6003')
    return fn()

def _object_npz(rec: dict, k_obj: int) -> dict:
    """v3.9.2 (H5)."""
    n = len(rec.get('t') or [])
    poses = np.full((n, k_obj, 3), np.nan, dtype=np.float32)
    masks = {k: np.zeros((n, k_obj), dtype=bool) for k in ('left_touch_objs', 'right_touch_objs', 'left_custody_objs')}
    for i in range(n):
        for (j, p) in enumerate((rec['obj_poses'][i] or [])[:k_obj]):
            if p is not None:
                poses[i, j] = p
        for (k, m) in masks.items():
            for j in rec[k][i] or ():
                if 0 <= int(j) < k_obj:
                    m[i, int(j)] = True
    return {'obj_poses': poses, **masks, 'left_arm_moved': np.asarray(rec['left_arm_moved'], dtype=bool), **{k: np.asarray([np.nan if v is None else v for v in rec[k]], dtype=np.float32) for k in ('left_row_from', 'left_row_cmd')}}

def _clear_npz(rec: dict, n_l: int, n_r: int) -> dict:
    """v3.9.18."""
    n = len(rec.get('t') or [])
    out = {}
    for (key, m) in (('right_link_poses', n_r), ('left_link_poses', n_l)):
        a = np.full((n, m, 7), np.nan, dtype=np.float32)
        for (i, q) in enumerate((rec.get(key) or [])[:n]):
            if q is not None and np.shape(q) == (m, 7):
                a[i] = q
        out[key] = a
    out['clear_hold'] = np.asarray([bool(v) for v in rec.get('clear_hold') or []], dtype=bool)
    out['clear_k'] = np.asarray([-1 if v is None else int(v) for v in rec.get('clear_k') or []], dtype=np.int32)
    out['clear_margin'] = np.asarray([np.nan if v is None else float(v) for v in rec.get('clear_margin') or []], dtype=np.float32)
    return out

def ego_time_shift(blocks, row_time, ref) -> tuple:
    """v3.9.18 (record-only)."""
    if row_time is None or ref is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6068')
    T = np.asarray(row_time, dtype=float).reshape(-1)
    drive = np.asarray(ref, dtype=float)[:, :7]
    n = len(T)
    if n < 2 or len(drive) != n:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6073')
    run_end = np.arange(n)
    for r in range(n - 2, -1, -1):
        if np.array_equal(drive[r], drive[r + 1]):
            run_end[r] = run_end[r + 1]
    vals = []
    for b in blocks or []:
        if b is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6081')
        (j, x0) = (int(b[0]), min(max(float(b[1]), 0.0), float(n - 1)))
        x = min(max(float(b[2]), 0.0), float(n - 1))
        if x == x0 and float(x).is_integer():
            t_rec = float(T[run_end[int(x)]])
        else:
            t_rec = float(np.interp(x, np.arange(n), T))
        vals.append(float(j + 1) - (t_rec - float(T[0])))
        if x >= n - 1:
            break
    if not vals:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6092')
    return (vals[-1], max(vals))

def reaction_metrics(sync_class: str, gates, clear_table, blocks, row_time, ref, clear_hold_ticks=None, eps=None) -> dict:
    """v3.9.18 (record-only, never an outcome)."""
    live = [c for c in clear_table or () if not c.vacuous]
    eps_ = float(_ego_default('eps_deviation', 0.03) if eps is None else eps)
    parts = None
    if sync_class != 'handover':
        dep = 'coupled'
    else:
        dep = 'gated' if len(gates or ()) > 0 or live else 'independent'
        parts = {'dependency_gates': len(gates or ()), 'clear_stops': len(live), 'clear_stops_demo_bound': sum((1 for c in live if min((float(t) for t in c.thr)) < eps_ - 1e-12)), 'clear_hold_ticks': clear_hold_ticks}
    (last, mx) = (None, None) if sync_class != 'handover' else ego_time_shift(blocks, row_time, ref)
    return {'ego_dependency': dep, 'ego_dependency_parts': parts, 'ego_time_shift_ticks': None if last is None else round(float(last), 4), 'ego_time_shift_ticks_max': None if mx is None else round(float(mx), 4), 'ego_reacted': None if mx is None else bool(mx >= 1.0)}

def _live_contact_points(ctx: dict) -> list:
    obj = ctx.get('obj')
    if obj is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6139')
    out = []
    for i in range(int(ctx['n_contact'])):
        out.append(np.asarray(obj.get_contact_point(i), dtype=float))
    return out

def build_partner_source(right_path, phase_log, grip_initial, kind, rng, *, drive_tape=None, layout_ok=True, donor=None, donor_seed=None, notes=None) -> dict:
    """v3.9.19."""
    from . import perturb
    notes = [] if notes is None else notes
    (base_segs, base_grip, tl_info) = build_partner_timeline(right_path, phase_log, 'right', grip_initial)
    if tl_info.get('legacy'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6193')
    n_right = sum((int(np.asarray(s['position']).shape[0]) for s in base_segs if s.get('status', 'Success') == 'Success'))
    duration_sec = max(n_right / 250.0, 0.001)

    def _n_samples(path):
        return sum((int(np.asarray(sg['position']).shape[0]) for sg in path if sg.get('status', 'Success') == 'Success'))
    cause = None
    ch = tape_side(drive_tape, 'right')
    big_n = len(ch['arm_target']) - 1
    rng_timeline = copy.deepcopy(rng)
    (wch, pm) = perturb.perturb_tape(ch, kind, rng, duration_sec=duration_sec, n_right=n_right)
    if cause is None:
        if wch is ch:
            phi = np.arange(big_n + 1, dtype=float)
            rate = np.ones(big_n + 1, dtype=float)
            (qf, exact) = perturb.tape_flags(ch['qf_calls'], phi, rate)
            phi_end = 1.0
        else:
            (phi, rate, qf, exact, phi_end) = (wch['phi'], wch['rate'], wch['qf'], wch['exact'], wch['phi_end'])
        pmeta = {'kind': pm['kind'], 'family': pm['family'], 'partner_source': 'tape', 'velocity': 'tape'}
        for k_ in ('events', 'events_placed'):
            if k_ in pm:
                pmeta[k_] = pm[k_]
        pmeta['event_clock_scale'] = round(big_n / float(n_right), 6)
        pmeta['phi_end'] = round(float(phi_end), 3)
        pmeta['absorbing'] = bool(pm.get('absorbing', False))
        pmeta['source_steps'] = int(big_n + 1)
        pmeta['rule_clock_steps'] = int(n_right)
        pmeta['gripper_replay'] = True
        if pm.get('events'):
            pmeta['gripper_warped'] = True
        pmeta['dwell_samples'] = int((tl_info or {}).get('dwell_samples', 0))
        pmeta['motion_samples'] = int((tl_info or {}).get('motion_samples', 0))
        pmeta['timeline_legacy'] = bool((tl_info or {}).get('legacy', False))
        (pp_timeline, _) = perturb.perturb_right(base_segs, kind, rng_timeline, duration_sec=duration_sec)
        return {'source': 'tape', 'cause': None, 'n_right': int(n_right), 'tl_info': tl_info, 'pmeta': pmeta, 'pert_path': [{'position': wch['arm_target'], 'velocity': wch['arm_vel'], 'status': 'Success'}], 'grip_path': wch['grip_val'], 'drive_channels': {'arm_vel': wch['arm_vel'], 'grip_target': wch['grip_target'], 'grip_vel': wch['grip_vel'], 'qf': qf, 'phi': phi, 'rate': rate, 'exact': exact, 'phi_end': float(phi_end), 'n_steps': int(big_n)}, 'partner_base': [{'position': ch['arm_target'], 'status': 'Success'}], 'n_pert_timeline': int(_n_samples(pp_timeline)), 'duration_sec': duration_sec}

def run_reactive_pass(rt_root: str, cell: CellSpec, out_dir: str, cfg: dict, clean: dict, sink: _ReactiveSink | None) -> dict:
    """Closed-loop pass."""
    from . import env_boot
    from .perturb import stable_seed
    if os.environ.get('W2_NATIVE_REFERENCE_CONTROL') == '1':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6339')
    notes: list[str] = []
    rng = np.random.default_rng(stable_seed('W2', SEED_NAMESPACE, cell.task, cell.kind, cell.scene_seed, cell.episode_index))
    right_path = clean['right_path']
    grip_initial = float((clean.get('grip_initial') or {}).get('r', 1.0))
    (donor, donor_seed) = (None, None)
    if cell.kind == 'S2_misbelief':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6355')
    _p_notes: list[str] = []
    src = build_partner_source(right_path, clean['phase_log'], grip_initial, cell.kind, rng, drive_tape=clean.get('drive_tape'), layout_ok=True, donor=donor, donor_seed=donor_seed, notes=_p_notes)
    (env, _args) = env_boot.make_env(rt_root, cell.task, cell.scene_seed, task_config=cfg['task_config'], need_plan=True, head_cam=cfg['head_cam'])
    env.set_path_lst({'need_plan': True, 'left_joint_path': [], 'right_joint_path': []})
    env.left_cnt = env.right_cnt = 0
    (handles, handles_cause) = drive_handles(getattr(env, 'robot', None))
    if src['source'] == 'tape':
        _lay = tape_layout_problems(handles, (clean.get('drive_tape') or {}).get('layout'))
        if _lay:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6382')
    notes.extend(_p_notes)
    (pert_path, pmeta, grip_path, n_right) = (src['pert_path'], src['pmeta'], src['grip_path'], src['n_right'])
    base_segs = src['partner_base']
    ctx = build_context(env, cell.task, cfg)
    base_step_lim = int(cfg['step_lim'])
    _stride_for_budget = _driver_stride(cfg, n_right, base_step_lim)
    _n_pert = sum((int(np.asarray(sg['position']).shape[0]) for sg in pert_path if sg.get('status', 'Success') == 'Success')) if pert_path else 0

    def _budget(n_script):
        lim = base_step_lim
        if n_script > 0:
            need = -(-n_script // max(1, _stride_for_budget)) + int(cfg['driver_tick_reserve'])
            lim = max(base_step_lim, int(need))
        return lim
    step_lim = _budget(_n_pert)
    step_lim_timeline = _budget(int(src['n_pert_timeline'])) if src['source'] == 'tape' else step_lim
    if step_lim != base_step_lim:
        notes.append(f'step_lim {base_step_lim} -> {step_lim} (perturbed script {_n_pert} samples @ stride {_stride_for_budget})')
    env.step_lim = step_lim
    env.take_action_cnt = 0
    env.eval_success = False
    stock_check = env.check_success
    env.check_success = lambda : bool(cfg.get('stop_on_success', True)) and assignment_invariant_success(env, cell.task, ctx, stock_check)
    try:
        return _reactive_body(env, ctx, cell, cfg, clean, pert_path, pmeta, sink, step_lim, stock_check, notes, out_dir, grip_path=grip_path, n_right=n_right, stride=_stride_for_budget, partner_base=base_segs, drive_channels=src['drive_channels'], handles=handles, partner_source={'source': src['source'], 'cause': src['cause']}, step_lim_timeline=step_lim_timeline)
    finally:
        del env.check_success
        env.close_env()

def _reactive_body(env, ctx, cell, cfg, clean, pert_path, pmeta, sink, step_lim, stock_check, notes, out_dir, *, grip_path=None, n_right=0, stride=None, partner_base=None, drive_channels=None, handles=None, partner_source=None, step_lim_timeline=None):
    """Controller construction + the closed loop + acceptance."""
    from .perturb import stable_seed
    EgoExpert = _resolve_class(_EGO_MODULES, 'EgoExpert')
    RightDriver = _resolve_class(_DRIVER_MODULES, 'RightDriver')
    ego_cfg = _resolve_class(_EGO_MODULES, 'EgoConfig')()
    _ov = os.environ.get('W2_EGO_OVERRIDES')
    if _ov and ego_cfg is not None:
        _ovd = json.loads(_ov)
        for (_k, _v) in _ovd.items():
            if not hasattr(ego_cfg, _k):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6538')
            setattr(ego_cfg, _k, _v)
        notes.append(f'ego_overrides applied: {json.dumps(_ovd, sort_keys=True)}')
    ego_task_spec = {'name': cell.task, 'lift_height': ctx['spec'].get('lift_height'), 'support_z': ctx['table_z'], 'n_contact_points': ctx['n_contact'], 'grasp_eps': float(ctx['spec']['grasp_eps']), 'solo_feasible_prior': None}
    ego_rng = np.random.default_rng(stable_seed('ego', SEED_NAMESPACE, cell.task, cell.scene_seed))
    drv_rng = np.random.default_rng(stable_seed('driver', SEED_NAMESPACE, cell.kind, cell.scene_seed, cell.episode_index))
    common = {'env': env, 'ctx': ctx, 'task': cell.task, 'rules_version': RULES_VERSION, 'arm_dof': ctx['arm_dof'], 'step_lim': step_lim, 'dt': ctx['dt'], 'n_contact': ctx['n_contact'], 'shared_object': ctx['obj']}
    ego = construct(EgoExpert, cfg=ego_cfg if ego_cfg is not None else cfg, ego_cfg=ego_cfg, runner_cfg=cfg, task_spec=ego_task_spec, spec=ego_task_spec, rng=ego_rng, seed=int(stable_seed('ego', SEED_NAMESPACE, cell.task, cell.scene_seed)), plan_fn=None, **common)
    driver = construct(RightDriver, cfg=cfg, recorded_right_path=pert_path, path=pert_path, right_path=pert_path, traj=pert_path, segments=pert_path, perturbed_path=pert_path, gripper_path=grip_path, stride=stride if stride is not None else _driver_stride(cfg, n_right, step_lim), kind=cell.kind, meta=pmeta, perturb_meta=pmeta, rng=drv_rng, seed=int(stable_seed('driver', SEED_NAMESPACE, cell.kind, cell.scene_seed, cell.episode_index)), drive_channels=drive_channels, **common)
    if drive_channels is not None:
        _ds = driver.summary()
        if not (_ds.get('partner_source') == 'tape' and _ds.get('velocity_source') == 'tape'):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6619')
    _stride_eff = stride if stride is not None else _driver_stride(cfg, n_right, step_lim)
    _ref_left_len = 0 if clean.get('ref_left_action') is None else len(np.asarray(clean['ref_left_action']))
    _clean_ticks = -(-int(n_right) // max(1, int(_stride_eff))) if n_right > 0 else 0
    _nominal = float(_ref_left_len) / float(_clean_ticks)
    _row_phys = clean.get('ref_row_phys')
    _row_time = None if _row_phys is None else np.asarray(_row_phys, dtype=float) / float(max(1, int(_stride_eff)))
    if clean.get('row_clock_errors'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6648')
    _rule_kw = _arm_ego(ego, ctx, clean, ego_cfg, notes, nominal_step=_nominal, reference_row_time=_row_time)
    (bottle_feedback, _bottle_feedback_trace, _bottle_feedback_max_delta) = (None, [], 0.0)
    if cell.task == 'put_bottles_dustbin' and os.environ.get('W2_BOTTLE_RECEIVE_FEEDBACK') == '1':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6652')
    _ego_clock = getattr(ego, '_row_clock_source', None)
    _stream_T = _row_time if _ego_clock == 'recorded' and _row_time is not None else None
    dense_left = None
    r2d = None
    ref_arr = None if clean.get('ref_left_action') is None else np.asarray(clean['ref_left_action'], dtype=float)
    _ls = [s for s in clean.get('left_path') or [] if s.get('status', 'Success') == 'Success']
    _dl = [np.asarray(s['position'], dtype=float) for s in _ls]
    dense_left = np.concatenate(_dl, axis=0) if _dl else None
    if dense_left is not None and ref_arr is not None and (ref_arr.ndim == 2) and (ref_arr.shape[1] > dense_left.shape[1]):
        r2d = map_ref_to_dense(ref_arr[:, :dense_left.shape[1]], dense_left, window=max(250, 10 * int(_stride_eff)))
    if r2d is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6681')
    _tape = clean.get('drive_tape')
    _why_t = clean.get('drive_tape_error') or '; '.join(clean.get('drive_tape_problems') or []) or 'none recorded'
    (_ego_tape, _ego_cause) = (False, None)
    if tape_layout_problems(handles, _tape.get('layout')):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6695')
    else:
        _ego_tape = True
    _tl = _der = _B_L = None
    if _ego_tape:
        _tl = tape_side(_tape, 'left')
        _der = tape_derived(_tape, ref_arr, clean['ref_row_phys'])
        _B_L = gripper_joint_slope(_tape['layout']['left'])
    if not _ego_tape:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6709')
    _psrc = dict(partner_source or {'source': 'plan_timeline', 'cause': 'not recorded'})
    if _psrc.get('source') != 'tape':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6714')
    _tr_right = tape_side(_tape, 'right') if drive_channels is not None and _tape is not None else None
    _ego_clock_kind = 'recorded' if _stream_T is not None else 'coupled'
    _G_L = len(handles['left']['grip']) if handles is not None else 0
    _G_R = len(handles['right']['grip']) if handles is not None else 0
    dof = ctx['arm_dof']
    last_ego = np.concatenate([np.asarray(env.robot.get_left_arm_jointState()[:dof], dtype=float), [float(env.robot.get_left_gripper_val())]])
    last_drv = np.concatenate([np.asarray(env.robot.get_right_arm_jointState()[:dof], dtype=float), [float(env.robot.get_right_gripper_val())]])
    events: list[dict] = []
    mode_sequence: list[dict] = []
    rec: dict[str, list] = {k: [] for k in ('t', 'mode', 'status', 'alive', 'progress', 'psi', 'obj_z', 'obj_p', 'obj_q', 'left_force', 'right_force', 'left_env_force', 'left_obj_force', 'left_touch', 'right_touch', 'both_touch', 'collision', 'left_held', 'right_held', 'idle', 'success', 'gate_open', 'segment', 'stream_kind', 'tick_phys', 'dense_span', 'grip_offset', 'right_grip_obj_force', 'right_pinch', 'right_pinch_force', 'left_object_pinch_force', 'right_object_pinch_force', 'left_grasped', 'left_grip_cmd', 'right_grip_cmd', 'left_tcp_p', 'obj_poses', 'left_touch_objs', 'right_touch_objs', 'left_custody_objs', 'left_arm_moved', 'left_row_from', 'left_row_cmd', 'obj_supported', 'basket_placement', 'right_aperture', 'right_link_poses', 'left_link_poses', 'clear_k', 'clear_hold', 'clear_margin', 'clear_cond_source', 'partner_exec', 'ego_exec', 'tape_span', 'tape_jump')}
    _shift_blocks: list = []
    ego_qpos: list[np.ndarray] = []
    drv_qpos: list[np.ndarray] = []
    _grip_closed = float(getattr(getattr(ego, 'cfg', None), 'gripper_closed', 0.0))
    cur_mode = None
    ego_status = 'RUN'
    success_step: int | None = None
    stop_reason = 'timeout'
    planner_fail = False
    steps_done = 0
    _phys = {'n': 0}
    _cap_every = max(1, int(getattr(sink, 'capture_every', cfg['video_save_freq_clean'])))
    _m_tick = max(1, int(_stride_eff))
    last_streamed_left = last_ego[:dof].copy()
    last_left_grip = float(last_ego[6])
    last_right_grip = float(last_drv[6])
    vel_prev_left = vel_prev_right = None
    left_stream_blocks: list[np.ndarray] = []
    left_stream64: list[np.ndarray] = []
    left_grip_stream64: list[np.ndarray] = []
    left_grip_off64: list[np.ndarray] = []
    tick_include: list[bool] = []
    _grip_rate = recorded_grip_rate(None if ref_arr is None else ref_arr[:, 6], clean.get('ref_row_phys')) if _stream_T is not None else None
    (_grip_resid, _grip_prev) = (0.0, None)
    (_arm_moved_prev, _row_from_prev, _row_cmd_prev) = (False, None, None)
    (_q_ego, _last_left_drive) = (None, None)
    _tc = dict.fromkeys(('tape_jumps', 'tape_jumps_nonidentical', 'tape_jumps_backward', 'tape_rest_steps', 'tape_stand_steps', 'tape_landing_ticks', 'tape_frac_ticks', 'tape_stand_ticks_nonsync', 'tape_blend_ticks'), 0)
    _tc['tape_pace_max'] = None
    _inv = {'tape_value_err_max_left': None, 'tape_value_err_max_right': None, 'tape_cmd_err_max': None}
    _sb = {k: [] for k in ('left_tape_row', 'left_tape_rate', 'left_stream_vel', 'left_grip_joint_stream', 'right_tape_phi', 'right_exact', 'right_stream', 'right_grip_stream', 'right_stream_vel', 'right_grip_joint_stream', 'right_grip_joint_vel', 'left_qpos_obs', 'right_qpos_obs')}
    if sink is not None:
        notes.append(f'capture: frames every {_cap_every} physics steps on the shared clock (v3.6 streaming, {_m_tick} physics steps per control tick)')
        if getattr(sink, 'capture_initial', False):
            sink.add_from_env(env)
    _init_match = tape_init_match(_tape, handles, env.robot, ctx, clean.get('ref_object_record'))
    if hasattr(env, 'native_reference_control'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6900')
    for t in range(step_lim):
        obs = assemble_obs(env, ctx, t, extra={'steps_remaining': int(step_lim) - int(t), **({'physics_dt_seconds': float(ctx['dt']), 'control_physics_steps': int(_m_tick)} if getattr(ego_cfg, 'native_plan_clock', False) else {})})
        ego_out = ego.step(obs) or {}
        drv_out = driver.step(t) or {}
        if os.environ.get('LEFTRIGHT_NATIVE_CLEAN_REFERENCE') == '1':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6941')
        (a_ego, warn_e) = _coerce_action(ego_out.get('action7'), dof, last_ego)
        (a_drv, warn_d) = _coerce_action(drv_out.get('action7'), dof, last_drv)
        for (src, w) in (('ego', warn_e), ('driver', warn_d)):
            if w:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:6957')
        mode = ego_out.get('mode')
        if isinstance(mode, str) and mode != cur_mode:
            cur_mode = mode
            mode_sequence.append({'t': t, 'mode': mode})
        raw_status = ego_out.get('status')
        if not (isinstance(raw_status, str) and raw_status.strip()):
            raw_status = mode if isinstance(mode, str) and mode.strip() else ego_status
        ego_status = str(raw_status).upper()
        for (src, out) in (('ego', ego_out), ('driver', drv_out)):
            for ev in out.get('events') or []:
                e2 = dict(ev)
                e2.setdefault('t', t)
                e2.setdefault('src', src)
                events.append(e2)
        idle = bool(np.max(np.abs(a_ego[:dof] - last_ego[:dof])) < float(cfg['idle_eps']))
        con = obs['contact']
        rec['t'].append(t)
        rec['mode'].append(cur_mode)
        rec['status'].append(ego_status)
        rec['alive'].append(bool(drv_out.get('alive', rec['alive'][-1] if rec['alive'] else True)))
        rec['progress'].append(drv_out.get('progress'))
        _tr = ego_out.get('traces') or ego_out.get('trace') or {}
        rec['psi'].append(ego_out.get('psi', _tr.get('psi') if isinstance(_tr, dict) else None))
        rec['obj_z'].append(obs['object']['height'])
        rec['obj_p'].append(None if obs['object']['p'] is None else obs['object']['p'].tolist())
        rec['obj_q'].append(None if obs['object']['q'] is None else obs['object']['q'].tolist())
        rec['left_force'].append(con['left_total_force'])
        rec['right_force'].append(con['right_total_force'])
        rec['left_env_force'].append(con['left_env_force'])
        rec['left_obj_force'].append(con['left_obj_force'])
        rec['left_touch'].append(con['left_touch_obj'])
        rec['right_touch'].append(con['right_touch_obj'])
        rec['both_touch'].append(bool(con['left_touch_obj'] and con['right_touch_obj']))
        rec['collision'].append(con['collision'])
        rec['left_held'].append(obs['left']['held_idx'])
        rec['right_held'].append(obs['right']['held_idx'])
        rec['idle'].append(idle)
        rec['right_grip_obj_force'].append(float(con['right_grip_obj_force']))
        rec['right_pinch'].append(None if con.get('right_pinch_obj') is None else bool(con['right_pinch_obj']))
        rec['right_pinch_force'].append(None if con.get('right_pinch_force') is None else float(con['right_pinch_force']))
        rec['left_object_pinch_force'].append(con.get('left_object_pinch_force'))
        rec['right_object_pinch_force'].append(con.get('right_object_pinch_force'))
        rec['left_grasped'].append(bool(obs['grasped']))
        rec['left_grip_cmd'].append(float(last_left_grip))
        rec['right_grip_cmd'].append(float(last_right_grip))
        rec['left_tcp_p'].append(np.asarray(obs['left']['tcp'], dtype=float)[:3].tolist())
        rec['obj_poses'].append([None if not np.all(np.isfinite(p7[:3])) else [float(v) for v in p7[:3]] for p7 in obs['object_poses']])
        rec['left_touch_objs'].append(list(obs['ego_touch_objs']))
        rec['right_touch_objs'].append(list(obs['partner_touch_objs']))
        rec['left_custody_objs'].append(list(obs['ego_custody_objs']))
        rec['obj_supported'].append(list(obs.get('supported_objs') or ()))
        rec['basket_placement'].append(obs.get('basket_placement'))
        rec['right_aperture'].append(obs.get('partner_aperture'))
        rec['right_link_poses'].append(obs.get('partner_link_poses'))
        rec['left_link_poses'].append(obs.get('ego_link_poses'))
        rec['left_arm_moved'].append(bool(_arm_moved_prev))
        rec['left_row_from'].append(_row_from_prev)
        rec['left_row_cmd'].append(_row_cmd_prev)
        _sb['left_qpos_obs'].append(np.asarray(obs['left_qpos'], dtype=float).reshape(1, -1)[:, :dof + 1].copy())
        _sb['right_qpos_obs'].append(np.asarray(obs['right_qpos'], dtype=float).reshape(1, -1)[:, :dof + 1].copy())
        ego_qpos.append(a_ego.copy())
        drv_qpos.append(a_drv.copy())
        if con['collision']:
            events.append({'t': t, 'src': 'verifier', 'type': 'collision', 'pairs': con['collision_pairs']})
        if ego_out.get('planner_fail') or not obs['plan_success']:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:7041')
        _tr36 = _tr if isinstance(_tr, dict) else {}
        (idx0, idx1) = (_tr36.get('idx_f_start'), _tr36.get('idx_f_end'))
        gate_open_now = bool(_tr36.get('gate_open', False))
        segment_now = _tr36.get('segment')
        stream_kind = 'ramp'
        d_span = None
        left_vel = None
        (_ego_exec, _tb, _lstand, _tspan, _tjump) = ('api', None, None, None, None)
        if _ego_tape and idx0 is not None and (idx1 is not None):
            _tb = ego_tape_block(_tl, _der, float(idx0), float(idx1), _m_tick, clock=_tr36.get('execution_clock', _ego_clock_kind), q=_q_ego, last_arm=last_streamed_left, k2={'offset': _tr36.get('grip_offset'), 'closed': _grip_closed, 'resid': _grip_resid, 'g_prev': _grip_prev, 'rate': _grip_rate, 'B': _B_L})
            (_grip_resid, _grip_prev) = (_tb['k2_state']['resid'], _tb['k2_state']['g_prev'])
            (left_pos, left_grip, _g_off) = (_tb['arm'], _tb['grip_val'], _tb['k2_mask'])
            (stream_kind, _tspan, _tjump, _ego_exec) = (_tb['stream_kind'], _tb['tape_span'], _tb['jump'], _tb['kind'])
        elif _ego_tape and _q_ego is not None and (_last_left_drive is not None) and np.array_equal(_bits64(a_ego[:dof]), _bits64(last_streamed_left)) and np.array_equal(_bits64(a_ego[6:7]), _bits64([last_left_grip])):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:7102')
        else:
            left_pos = np.linspace(last_streamed_left, a_ego[:dof], _m_tick + 1)[1:]
            left_grip = np.linspace(last_left_grip, float(a_ego[6]), _m_tick + 1)[1:]
            _g_off = np.zeros(len(left_grip), dtype=bool)
            (_grip_resid, _grip_prev) = (0.0, None)
            if cur_mode in ('HOLD', 'DONE') or idle:
                stream_kind = 'hold'
            (_q_ego, _last_left_drive) = (None, None)
        rblk = None
        if hasattr(driver, 'dense_block'):
            rblk = driver.dense_block(t)
        right_vel = None
        (right_pos, right_grip, right_vel) = (rblk['arm'], rblk['grip'], rblk.get('vel'))
        _right_tape = rblk is not None and rblk.get('grip_target') is not None
        rec['partner_exec'].append('tape' if _right_tape else 'api' if rblk is not None else 'degraded')
        _lsrc = _tb if _tb is not None and _tb['kind'] == 'tape' else _lstand
        if bottle_feedback is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:7193')
        _lv_exec = _lsrc['arm_vel'] if _lsrc is not None else stream_velocity(left_pos, vel_prev_left, 1.0 / 250.0) if left_vel is None else np.asarray(left_vel, dtype=float)
        _rv_exec = stream_velocity(right_pos, vel_prev_right, 1.0 / 250.0) if right_vel is None else np.asarray(right_vel, dtype=float)
        _lside = {'mode': 'tape', 'arm': _lsrc['arm'], 'arm_vel': _lsrc['arm_vel'], 'grip_target': _lsrc['grip_target'], 'grip_vel': _lsrc['grip_vel'], 'grip_val': _lsrc['grip_val'], 'exact_qf0': _lsrc['exact_qf0']} if _lsrc is not None else {'mode': 'api', 'pos': left_pos, 'vel': left_vel, 'grip': left_grip, 'prev': vel_prev_left}
        _rside = {'mode': 'tape', 'arm': right_pos, 'arm_vel': right_vel, 'grip_target': rblk['grip_target'], 'grip_vel': rblk['grip_vel'], 'grip_val': right_grip, 'exact_qf0': rblk['exact_qf0']} if _right_tape else {'mode': 'api', 'pos': right_pos, 'vel': right_vel, 'grip': right_grip, 'prev': vel_prev_right}
        (n_phys_tick, _succ_mid) = _drive_tick(env, _lside, _rside, handles=handles, check_success=env.check_success, sink=sink, phys_state=_phys, capture_every=_cap_every)
        env.take_action_cnt = int(getattr(env, 'take_action_cnt', 0)) + 1
        if n_phys_tick > 0:
            vel_prev_left = np.asarray(left_pos[n_phys_tick - 1], dtype=float).copy()
            vel_prev_right = np.asarray(right_pos[n_phys_tick - 1], dtype=float).copy()
        _n = int(n_phys_tick)
        if _lsrc is not None:
            (_rows_l, _rates_l) = (np.asarray(_tb['rows'][:_n], dtype=float), np.asarray(_tb['rates'][:_n], dtype=float))
            _sb['left_tape_row'].append(_rows_l)
            _sb['left_tape_rate'].append(_rates_l)
            _sb['left_grip_joint_stream'].append(np.asarray(_lsrc['grip_target'][:_n], dtype=float))
        else:
            _sb['left_tape_row'].append(np.full(_n, np.nan))
            _sb['left_tape_rate'].append(np.full(_n, np.nan))
            _sb['left_grip_joint_stream'].append(np.full((_n, _G_L), np.nan))
        _sb['left_stream_vel'].append(np.asarray(_lv_exec[:_n], dtype=float))
        _sb['right_tape_phi'].append(np.asarray(rblk['phi'][:_n], dtype=float))
        _sb['right_exact'].append(np.asarray(rblk['exact'][:_n], dtype=bool))
        _sb['right_grip_joint_stream'].append(np.asarray(rblk['grip_target'][:_n], dtype=float))
        _sb['right_grip_joint_vel'].append(np.asarray(rblk['grip_vel'][:_n], dtype=float))
        _sb['right_stream'].append(np.asarray(right_pos, dtype=float)[:_n])
        _sb['right_grip_stream'].append(np.asarray(right_grip, dtype=float).reshape(-1)[:_n])
        _sb['right_stream_vel'].append(np.asarray(_rv_exec, dtype=float)[:_n])
        if _tb is not None and _tb['kind'] == 'tape':
            _tc['tape_pace_max'] = max(float(np.max(_tb['rates'])), _tc['tape_pace_max'] or 0.0)
            if _tb['jump'] is not None:
                _tc['tape_jumps'] += 1
                _tc['tape_jumps_nonidentical'] += int(not _tb['jump']['identical7'])
                _tc['tape_jumps_backward'] += int(_tb['jump']['backward'])
            _tc['tape_rest_steps'] += _tb['rest_steps']
            _tc['tape_stand_steps'] += _tb['stand_steps']
            _tc['tape_landing_ticks'] += int(_tb['landing'])
            _tc['tape_frac_ticks'] += int(_tb['frac_guard'])
            _ev = tape_value_error(_tl, _rows_l, _rates_l, {'arm': _tb['arm'][:_n], 'arm_vel': _tb['arm_vel'][:_n], 'grip_target': _tb['grip_target'][:_n], 'grip_vel': _tb['grip_vel'][:_n], 'grip_val': _tb['grip_val'][:_n]}, gmask=_tb['k2_mask'][:_n])
            _inv['tape_value_err_max_left'] = _inv_max(_inv['tape_value_err_max_left'], _ev)
            if _n == _m_tick:
                _c7 = np.concatenate([_tb['arm'][-1], [_tb['grip_val'][-1]]])
                _w7 = _sample_rows(_der['tape7'], _tb['E'])
                _k7 = 6 if bool(_tb['k2_mask'][-1]) else 7
                _ce = float(np.max(np.abs(_c7[:_k7] - _w7[:_k7])))
                _inv['tape_cmd_err_max'] = _inv_max(_inv['tape_cmd_err_max'], _ce)
            _q_ego = float(_tb['rows'][_n - 1])
            _last_left_drive = {'arm': np.asarray(_tb['arm'][_n - 1], dtype=float).copy(), 'grip_target': np.asarray(_tb['grip_target'][_n - 1], dtype=float).copy(), 'grip_val': float(_tb['grip_val'][_n - 1]), 'k2_mask': bool(_tb['k2_mask'][_n - 1])}
        elif _tb is not None:
            _tc['tape_blend_ticks'] += 1
            _q_ego = _tb['q_end']
            _last_left_drive = {'arm': np.asarray(_tb['arm'][_n - 1], dtype=float).copy(), 'grip_target': np.asarray([float(_drive_scalar(g_[0].get_drive_target())) for g_ in handles['left']['grip']], dtype=float), 'grip_val': float(_tb['grip_val'][_n - 1]), 'k2_mask': bool(_tb['k2_mask'][_n - 1])}
        if _right_tape and _tr_right is not None and (_n > 0):
            _raw_r = np.arange(t * _m_tick + 1, (t + 1) * _m_tick + 1)[:_n]
            _rate_r = np.asarray(drive_channels['rate'], dtype=float)[np.asarray(rblk['sample_indices'][:_n])].copy()
            _rate_r[_raw_r > len(drive_channels['rate']) - 1] = 0.0
            _evr = tape_value_error(_tr_right, np.asarray(rblk['phi'][:_n], dtype=float), _rate_r, {'arm': np.asarray(right_pos, dtype=float)[:_n], 'arm_vel': np.asarray(right_vel, dtype=float)[:_n], 'grip_target': rblk['grip_target'][:_n], 'grip_vel': rblk['grip_vel'][:_n], 'grip_val': np.asarray(right_grip, dtype=float)[:_n]})
            _inv['tape_value_err_max_right'] = _inv_max(_inv['tape_value_err_max_right'], _evr)
        rec['ego_exec'].append(_ego_exec)
        rec['tape_span'].append(_tspan)
        rec['tape_jump'].append(_tjump)
        rec['gate_open'].append(gate_open_now)
        rec['segment'].append(segment_now)
        for _ck in ('clear_k', 'clear_hold', 'clear_cond_source'):
            rec[_ck].append(_tr36.get(_ck))
        _cm = _tr36.get('clear_margin')
        rec['clear_margin'].append(None if _cm is None or not np.isfinite(float(_cm)) else float(_cm))
        rec['stream_kind'].append(stream_kind)
        rec['tick_phys'].append(int(n_phys_tick))
        rec['dense_span'].append(d_span)
        rec['grip_offset'].append(_tr36.get('grip_offset'))
        _blk = np.asarray(left_pos[:n_phys_tick], dtype=float)
        _seq = np.concatenate([np.asarray(last_streamed_left, dtype=float)[None, :], _blk], axis=0)
        _arm_moved_prev = bool(len(_blk) > 0 and np.any(_seq[1:] != _seq[:-1]))
        _on_ref = idx0 is not None and idx1 is not None and (_ego_tape or (r2d is not None and dense_left is not None))
        _row_from_prev = float(idx0) if _on_ref else None
        _row_cmd_prev = float(idx1) if _on_ref else None
        _shift_blocks.append((int(t), float(idx0), float(idx1)) if _on_ref else None)
        left_stream_blocks.append(np.asarray(left_pos[:n_phys_tick], dtype=np.float32))
        left_stream64.append(np.asarray(left_pos[:n_phys_tick], dtype=float))
        left_grip_stream64.append(np.asarray(left_grip[:n_phys_tick], dtype=float))
        left_grip_off64.append(np.asarray(_g_off[:n_phys_tick], dtype=bool))
        tick_include.append(not (segment_now == 'gate' or stream_kind == 'hold' or cur_mode in ('HOLD', 'DONE')))
        steps_done = t + 1
        (last_ego, last_drv) = (a_ego, a_drv)
        _li = n_phys_tick - 1 if _ego_tape and n_phys_tick > 0 else -1
        last_streamed_left = np.asarray(left_pos[_li], dtype=float).copy()
        last_left_grip = float(left_grip[_li])
        last_right_grip = float(right_grip[max(n_phys_tick, 1) - 1] if _right_tape else right_grip[-1])
        ok_now = bool(getattr(env, 'eval_success', False)) or assignment_invariant_success(env, cell.task, ctx, stock_check)
        rec['success'].append(ok_now)
        if ok_now and success_step is None:
            success_step = t
        if ego_status in TERMINAL_STATUS:
            stop_reason = 'ego_' + ego_status.lower()
            break
        if ok_now and cfg.get('stop_on_success', True):
            stop_reason = 'success'
            break
    if sink is not None:
        sink.add_from_env(env)
    terminal = None
    _tobs = assemble_obs(env, ctx, int(steps_done))
    _tcon = _tobs['contact']
    terminal = {'obj_z': _tobs['object']['height'], 'obj_p': None if _tobs['object']['p'] is None else _tobs['object']['p'].tolist(), 'obj_q': None if _tobs['object']['q'] is None else _tobs['object']['q'].tolist(), 'left_touch': bool(_tcon['left_touch_obj']), 'right_touch': bool(_tcon['right_touch_obj']), 'both_touch': bool(_tcon['left_touch_obj'] and _tcon['right_touch_obj']), 'obj_poses': [None if not np.all(np.isfinite(p7[:3])) else [float(v) for v in p7[:3]] for p7 in _tobs['object_poses']], 'left_touch_objs': list(_tobs['ego_touch_objs']), 'right_touch_objs': list(_tobs['partner_touch_objs']), 'obj_supported': list(_tobs.get('supported_objs') or ()), 'basket_placement': _tobs.get('basket_placement')}
    final_success = bool(getattr(env, 'eval_success', False)) or assignment_invariant_success(env, cell.task, ctx, stock_check)
    stock_final = False
    stock_final = bool(stock_check())
    if bool(getattr(driver, 'plan_failed', False)):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:7477')
    _speed = joint_speed_metrics(np.asarray(ego_qpos, dtype=float) if ego_qpos else None, clean.get('ref_left_action'), _nominal, dof)
    _left_stream = np.concatenate(left_stream_blocks, axis=0) if left_stream_blocks else None
    _a = np.asarray(ego_qpos, dtype=float)[:, :dof]
    _appr_steps = [float(np.max(np.abs(_a[i + 1] - _a[i]))) for i in range(len(_a) - 1) if not rec['gate_open'][i] and (not rec['gate_open'][i + 1])]
    _speed['ego_joint_step_max_approach'] = max(_appr_steps) if _appr_steps else None
    _speed['speed_ratio_max_approach'] = None if not _appr_steps else float(max(_appr_steps) / _speed['expert_joint_step_max'])
    _phys_mask = np.concatenate([np.full(int(n), bool(inc)) for (n, inc) in zip(rec['tick_phys'], tick_include)]) if rec['tick_phys'] else np.zeros(0, dtype=bool)
    _stops = full_stop_metrics(_left_stream, _phys_mask) if _left_stream is not None else {'full_stops': None, 'full_stops_raw': None, 'stop_steps': None}
    _speed.update(_stops)
    _speed['full_stops_clean'] = None
    (_lsegs, _lg, _linfo) = build_partner_timeline(clean.get('left_path'), clean.get('phase_log'), 'left', float((clean.get('grip_initial') or {}).get('l', 1.0)))
    if _lsegs is not None and (not _linfo.get('legacy')):
        _cs = np.concatenate([np.asarray(s['position'], dtype=np.float32) for s in _lsegs], axis=0)
        _cmask = np.concatenate([np.full(len(s['position']), not s.get('dwell', False)) for s in _lsegs])
        _speed['full_stops_clean'] = full_stop_metrics(_cs, _cmask)['full_stops']
    _speed['phys_steps'] = int(_phys['n'])
    _speed['phys_per_tick'] = int(_m_tick)
    _speed['clean_phys_steps_est'] = clean.get('phys_steps_est')
    _speed['duration_ratio_vs_clean'] = float(_phys['n'] / float(clean['phys_steps_est']))
    _speed['clean_phys_steps_true'] = clean.get('phys_steps_true')
    _speed['duration_ratio_true'] = float(_phys['n'] / float(clean['phys_steps_true'])) if clean.get('phys_steps_true') else None
    _speed['phys_speed_ratio_max'] = phys_speed_ratio(np.concatenate(left_stream64, axis=0) if left_stream64 else None, dense_left)
    _speed['phys_grip_speed_ratio_max'] = phys_grip_speed_ratio(np.concatenate(left_grip_stream64) if left_grip_stream64 else None, None if ref_arr is None else np.asarray(ref_arr)[:, 6], clean.get('ref_row_phys'))
    _hold_rep = getattr(ego, '_hold_vs_recorded', None)
    _speed['hold_shift_phys'] = None if _hold_rep is None else round(float(_hold_rep) * float(_m_tick))
    (_ego_gates, _ego_runs) = (getattr(ego, '_gates', None), getattr(ego, '_gate_runs', None))
    (_par_rows, _par_shift) = (int(getattr(ego, '_gate_idx', 0) or 0), _speed['hold_shift_phys'])
    _segs = parity_segments(_ego_gates, _ego_runs, getattr(ego, '_clear_gates', ()), getattr(ego, '_clear_runs', []), _m_tick)
    if _segs is not None:
        (_par_rows, _par_shift) = ([row for (row, _, _) in _segs], [sh for (_, sh, _) in _segs])
        if _ego_gates:
            _speed['hold_shift_phys_gates'] = [sh for (_, sh, src) in _segs if src == 'gate']
            _speed['gate_arrival_ticks'] = [_r.arrival_t for _r in _ego_runs]
            _speed['gate_nominal_ticks'] = [_r.nominal_t for _r in _ego_runs]
        if any((src == 'clear_path' for (_, _, src) in _segs)):
            _speed['motion_parity_segments'] = [list(x) for x in _segs]
    _speed.update(motion_parity(np.concatenate(left_stream64, axis=0) if left_stream64 and _stream_T is not None else None, np.concatenate(left_grip_stream64) if left_grip_stream64 else None, np.concatenate(left_grip_off64) if left_grip_off64 else None, dense_left, r2d, None if ref_arr is None else np.asarray(ref_arr)[:, 6], clean.get('ref_row_phys'), _par_rows, _par_shift))
    _speed['partner_dwell_samples'] = pmeta.get('dwell_samples')
    _speed['left_path_dev_max'] = None
    if dense_left is not None and ego_qpos and (len(rec['segment']) == len(ego_qpos)):
        _rows = [np.asarray(a, dtype=float)[:dof] for (a, seg, md) in zip(ego_qpos, rec['segment'], rec['mode']) if seg != 'gate' and md not in ('HOLD', 'DONE')]
        if _rows:
            _A = np.stack(_rows)
            _dev = [float(np.min(np.max(np.abs(dense_left - r[None, :]), axis=1))) for r in _A]
            _speed['left_path_dev_max'] = float(max(_dev))

    def _cat(key, width=None):
        parts = _sb[key]
        if parts:
            return np.concatenate(parts, axis=0)
    (_l_rows, _l_rates) = (_cat('left_tape_row'), _cat('left_tape_rate'))
    (_r_phi, _r_exact) = (_cat('right_tape_phi'), _cat('right_exact').astype(bool))
    _k2_all = np.concatenate(left_grip_off64) if left_grip_off64 else np.zeros(0, dtype=bool)
    _defn = 'tape' if _ego_tape else 'legacy'
    for _dk in ('full_stops_definition', 'phys_speed_ratio_definition', 'phys_grip_speed_ratio_definition', 'left_path_dev_definition'):
        _speed[_dk] = _defn
    _speed.setdefault('motion_parity_definition', _defn)
    if _ego_tape:
        _ls64 = np.concatenate(left_stream64, axis=0) if left_stream64 else None
        _lg64 = np.concatenate(left_grip_stream64) if left_grip_stream64 else None
        _cmd_l = ((_tape.get('cmd') or {}).get('left') or {}).get('arm_called')
        _inc_t = tape_stop_include(_phys_mask, _l_rows, _cmd_l)
        if _ls64 is not None:
            _speed.update(full_stop_metrics(_ls64.astype(np.float32), _inc_t))
        _speed['full_stops_clean'] = full_stop_metrics(np.asarray(_tl['arm_target'][1:], dtype=np.float32), np.asarray(_cmd_l)[1:])['full_stops'] if _cmd_l is not None else None
        if _cmd_l is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:7655')
        _speed['phys_speed_ratio_max'] = phys_speed_ratio(_ls64, _tl['arm_target'])
        _rate_tape = recorded_grip_rate(_tl['grip_val'], np.arange(len(_tl['grip_val']), dtype=float))
        _speed['phys_grip_speed_ratio_max'] = None if _lg64 is None or len(_lg64) < 2 or _rate_tape is None else float(np.max(np.abs(np.diff(_lg64)))) / _rate_tape
        _speed['k2_rate_row'] = _grip_rate
        _speed.update(k2_tape_rates(_tl['grip_val']))
        _speed.update(motion_parity(_ls64 if _stream_T is not None else None, _lg64, ~_k2_all, None, None, None if ref_arr is None else np.asarray(ref_arr)[:, 6], clean.get('ref_row_phys'), _par_rows, _par_shift, tape={'tape7': _der['tape7'], 'grip_target': _tl['grip_target'], 'grip_joint_stream': _cat('left_grip_joint_stream', _G_L)}))
        _speed['left_path_dev_max'] = None
        if ego_qpos and len(rec['segment']) == len(ego_qpos):
            _rows_d = [np.asarray(a, dtype=float)[:dof] for (a, seg, md) in zip(ego_qpos, rec['segment'], rec['mode']) if seg != 'gate' and md not in ('HOLD', 'DONE')]
            if _rows_d:
                _ta = np.asarray(_tl['arm_target'], dtype=float)
                _speed['left_path_dev_max'] = float(max((float(np.min(np.max(np.abs(_ta - r[None, :]), axis=1))) for r in _rows_d)))
    if _tape is not None:
        _n_tape = int(_tape.get('n_steps') or 0)
        _speed['nominal_step_tape'] = float(_ref_left_len) / float(-(-_n_tape // _m_tick)) if _n_tape > 0 and _ref_left_len > 0 else None
        _speed['stride_tape'] = _driver_stride(cfg, _n_tape, int(cfg['step_lim'])) if _n_tape > 0 else None
    _sync = str(getattr(ego, '_sync_class', 'coupled'))
    (_gates_v, _gate_problems) = (None, [])
    if _sync == 'handover' and _ego_gates is not None and (ref_arr is not None):
        (_gates_v, _gate_problems, _snotes) = handover_structure((_summary_safe(ego) or {}).get('gates') or [], ref_arr, _row_time if _row_time is not None else np.arange(len(ref_arr), dtype=float) / float(_nominal), clean, ctx, grip_force_hi=float(getattr(ego_cfg, 'grip_force_hi', cfg['handoff_secure_force'])), eps=float(getattr(ego_cfg, 'eps_deviation', _ego_default('eps_deviation', 0.03))))
        notes.extend(_snotes)
    _clear_v = None
    if _sync == 'handover' and _ego_gates is not None and (ref_arr is not None):
        (_cprob, _cnotes, _clear_v) = clearance_verdict(_summary_safe(ego) or {}, rec, ref_arr, clean, ctx, _gates_v, eps=float(getattr(ego_cfg, 'eps_deviation', _ego_default('eps_deviation', 0.03))), row_time=_row_time, partner_progress_ref=demo_partner_progress(partner_base, clean.get('ref_row_phys')))
        notes.extend(_cnotes)
        _gate_problems = list(_gate_problems) + _cprob
    _chs = clean_handoff_structure(clean.get('gripper_samples'))
    _cref = collision_ref_metrics(events, clean.get('ref_object_record'), float(cfg['collision_force']), persist=int(cfg.get('co_lift_persist_ticks', 2)))
    verdict = evaluate_acceptance(env, ctx, cfg, rec, events, ego_status=ego_status, cur_mode=cur_mode, final_success=final_success, stop_reason=stop_reason, planner_fail=planner_fail, step_lim=step_lim, success_step=success_step, speed_metrics=_speed, terminal=terminal, sync_class=str(getattr(ego, '_sync_class', 'coupled')), gate_nominal_tick=getattr(ego, '_gate_nominal_tick', None), gate_arrival_tick=getattr(ego, '_gate_arrival_t', None), hold_ticks_vs_recorded=getattr(ego, '_hold_vs_recorded', None), row_clock_source=_ego_clock, gates=_gates_v, gate_problems=_gate_problems, clean_n_handoffs=_chs['n_handoffs'] if _gates_v is not None else None, primary_idx=ctx.get('primary_idx'), collision_ref=_cref, clear=_clear_v)
    notes.extend(verdict.pop('notes', []))
    verdict['metrics'].update(_chs)
    verdict['metrics']['object_labels'] = list(ctx.get('object_labels') or [])
    verdict['metrics']['clean_object_record_error'] = clean.get('ref_object_record_error')
    verdict['metrics']['object_registry_error'] = ctx.get('object_registry_error')
    verdict['metrics'].update(_cref)
    _es18 = _summary_safe(ego) or {}
    verdict['metrics'].update(reaction_metrics(_sync, getattr(ego, '_gates', None), getattr(ego, '_clear_table', None), _shift_blocks, _row_time, ref_arr, clear_hold_ticks=_es18.get('clear_hold_ticks'), eps=float(getattr(ego_cfg, 'eps_deviation', _ego_default('eps_deviation', 0.03)))))
    verdict['metrics']['clear_hold_ticks'] = _es18.get('clear_hold_ticks')
    verdict['metrics']['clear_audit'] = _es18.get('clear_audit')
    _vm = verdict['metrics']
    _vm['replay_source'] = {'ego': 'tape' if _ego_tape else 'legacy', 'partner': 'tape' if _psrc.get('source') == 'tape' else 'legacy', 'ego_cause': None if _ego_tape else _ego_cause, 'partner_cause': _psrc.get('cause')}
    _vm['tape_init_match'] = _init_match
    _vm['rule_inputs_digest'] = rule_inputs_digest(_rule_kw)
    (_vm['replay_exact_until_step'], _vm['replay_exact_break_cause']) = replay_exact_until(_l_rows, _l_rates, _k2_all, _r_phi, _r_exact)
    _vm.update(_inv)
    if bottle_feedback is not None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:7826')
    _vm['partner_prefix_parity_max'] = partner_prefix_parity({'arm': _cat('right_stream', dof), 'arm_vel': _cat('right_stream_vel', dof), 'grip_target': _cat('right_grip_joint_stream', _G_R), 'grip_vel': _cat('right_grip_joint_vel', _G_R), 'grip_val': _cat('right_grip_stream')}, _tr_right, drive_channels)
    _vm.update(_tc if _ego_tape else dict.fromkeys(_tc))
    _vm['step_lim_timeline'] = step_lim if step_lim_timeline is None else int(step_lim_timeline)
    _vm['step_lim'] = int(step_lim)
    traj_npz = None
    if cfg['keep_full_traj'] and ego_qpos:
        traj_npz = os.path.join(out_dir, 'traj', f'{cell.episode_id}_reactive.npz')
        os.makedirs(os.path.dirname(traj_npz), exist_ok=True)
        _ref_dump = clean.get('ref_left_action')
        np.savez_compressed(traj_npz, ego_action=np.asarray(ego_qpos, dtype=np.float32), partner_action=np.asarray(drv_qpos, dtype=np.float32), ref_left_action=np.zeros((0, 7), dtype=np.float32) if _ref_dump is None else np.asarray(_ref_dump, dtype=np.float32), nominal_step=np.asarray([float(_nominal)], dtype=np.float32), obj_p=np.asarray([p if p is not None else [np.nan] * 3 for p in rec['obj_p']], dtype=np.float32), obj_q=np.asarray([q if q is not None else [np.nan] * 4 for q in rec['obj_q']], dtype=np.float32), alive=np.asarray(rec['alive'], dtype=bool), both_touch=np.asarray(rec['both_touch'], dtype=bool), left_stream=_left_stream if _left_stream is not None else np.zeros((0, dof), dtype=np.float32), tick_phys=np.asarray(rec['tick_phys'], dtype=np.int32), tick_include=np.asarray(tick_include, dtype=bool), gate_open=np.asarray(rec['gate_open'], dtype=bool), grip_offset=np.asarray([v if v is not None else 0.0 for v in rec['grip_offset']], dtype=np.float32), left_grip_stream=np.concatenate(left_grip_stream64).astype(np.float32) if left_grip_stream64 else np.zeros((0,), dtype=np.float32), left_grip_offset_steps=np.concatenate(left_grip_off64) if left_grip_off64 else np.zeros((0,), dtype=bool), **_object_npz(rec, len(ctx.get('object_labels') or [])), **_clear_npz(rec, len(ctx.get('left_link_names') or []), len(ctx.get('right_link_names') or [])), left_tape_row=_l_rows.astype(np.float64), left_tape_rate=_l_rates.astype(np.float64), right_tape_phi=_r_phi.astype(np.float64), right_stream=_cat('right_stream', dof).astype(np.float32), right_grip_stream=_cat('right_grip_stream').astype(np.float64), left_stream_vel=_cat('left_stream_vel', dof).astype(np.float32), right_stream_vel=_cat('right_stream_vel', dof).astype(np.float32), left_grip_joint_stream=_cat('left_grip_joint_stream', _G_L).astype(np.float32), right_grip_joint_stream=_cat('right_grip_joint_stream', _G_R).astype(np.float32), left_qpos_obs=_cat('left_qpos_obs', dof + 1).astype(np.float64), right_qpos_obs=_cat('right_qpos_obs', dof + 1).astype(np.float64))
    traces = {k: rec[k] for k in ('t', 'mode', 'status', 'alive', 'progress', 'psi', 'obj_z', 'left_force', 'right_force', 'left_env_force', 'left_obj_force', 'left_touch', 'right_touch', 'both_touch', 'collision', 'left_held', 'right_held', 'idle', 'success', 'gate_open', 'segment', 'stream_kind', 'tick_phys', 'dense_span', 'grip_offset', 'right_grip_obj_force', 'right_pinch', 'right_pinch_force', 'left_grasped', 'left_grip_cmd', 'right_grip_cmd', 'left_touch_objs', 'right_touch_objs', 'left_custody_objs', 'left_arm_moved', 'left_row_from', 'left_row_cmd', 'obj_supported', 'basket_placement', 'right_aperture', 'clear_k', 'clear_hold', 'clear_margin', 'clear_cond_source', 'partner_exec', 'ego_exec', 'tape_span', 'tape_jump')}
    traces['traj_npz'] = traj_npz
    if ctx.get('per_object_giver'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:7974')
    traces['stop_reason'] = stop_reason
    if bottle_feedback is not None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:7978')

    def _summary(obj):
        fn = getattr(obj, 'summary', None)
        if not callable(fn):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:7986')
        return fn()
    out = {'outcome_class': verdict['outcome_class'], 'fail_mode': verdict['fail_mode'], 'steps': int(steps_done), 'video': None, 'mode_sequence': mode_sequence, 'events': events, 'traces': traces, 'metrics': verdict['metrics'], 'stock_success': bool(stock_final), 'notes': notes, 'ego_summary': _summary(ego), 'ego_errors': list(getattr(ego, 'errors', []) or []), 'driver_summary': _summary(driver)}
    return (out, pmeta)

def _handoff_runs(rec: dict, cfg: dict, *, stop_reason: str | None=None, terminal: dict | None=None) -> list:
    """v3.9.2 (V5)."""
    n = len(rec['t'])
    persist = max(1, int(cfg.get('co_lift_persist_ticks', 2)))
    (lto, rto) = (list(rec.get('left_touch_objs') or []), list(rec.get('right_touch_objs') or []))
    objs = sorted({int(x) for v in lto + rto for x in v})
    chans = [(x, [x in v for v in lto], [x in v for v in rto]) for x in objs]
    out = []
    for (x, lt_, rt_) in chans:

        def _sole(i, lt_=lt_, rt_=rt_):
            if lt_[i] and (not rt_[i]):
                return 'left'
            if rt_[i] and (not lt_[i]):
                return 'right'
            return None
        for (s, e) in _runs_of([a and b for (a, b) in zip(lt_, rt_)]):
            if e - s + 1 < persist:
                continue
            before = next((_sole(i) for i in range(s - 1, -1, -1) if _sole(i) is not None), None)
            after = next((_sole(i) for i in range(e + 1, n) if _sole(i) is not None), None)
            if after is None and e == n - 1:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:8060')
            if before is not None and after is not None and (before != after):
                out.append((int(s), int(e), x))
            elif before is not None and after is None and (e == n - 1) and (stop_reason == 'success'):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:8064')
    return sorted(out)

def _engagement_metrics(rec: dict, cfg: dict, sync_class: str, *, n_handoffs: int | None=None, stop_reason: str | None=None, terminal: dict | None=None) -> tuple[float, bool, list[int] | None, str]:
    """Evaluate participation using the task's registered coordination structure."""
    n = len(rec['t'])
    alive = rec['alive']
    both = rec['both_touch']
    left_touch = rec['left_touch']
    ego_first = next((i for i in range(n) if left_touch[i]), None)
    if sync_class == 'handover':
        runs = _handoff_runs(rec, cfg, stop_reason=stop_reason, terminal=terminal)
        need = 1 if n_handoffs is None else max(0, int(n_handoffs))
        ok = len(runs) >= need
        window = [runs[0][0], runs[0][1]] if runs else None
        return (1.0 if need == 0 else min(1.0, len(runs) / need), bool(ok), window, 'handoff')
    last_alive = max((i for i in range(n) if alive[i]), default=None)
    both_first = next((i for i in range(n) if both[i] and alive[i]), None)
    if both_first is None:
        engagement = 0.0
        engagement_ok = last_alive is None or ego_first is None or last_alive < ego_first
        window = None
    else:
        idxs = [i for i in range(both_first, (last_alive if last_alive is not None else n - 1) + 1) if alive[i]]
        engagement = float(np.mean([1.0 if both[i] else 0.0 for i in idxs])) if idxs else 0.0
        engagement_ok = engagement >= float(cfg['engagement_min'])
        window = [int(both_first), int(idxs[-1]) if idxs else int(both_first)]
    return (engagement, engagement_ok, window, 'simultaneous-contact')

def evaluate_acceptance(env, ctx: dict, cfg: dict, rec: dict, events: list, *, ego_status: str, cur_mode: str | None, final_success: bool, stop_reason: str, planner_fail: bool, step_lim: int, success_step: int | None, speed_metrics: dict | None=None, terminal: dict | None=None, sync_class: str='coupled', gate_nominal_tick: int | None=None, gate_arrival_tick: int | None=None, hold_ticks_vs_recorded: float | None=None, row_clock_source: str | None=None, gates: list | None=None, gate_problems: list | None=None, clean_n_handoffs: int | None=None, primary_idx: int | None=None, collision_ref: dict | None=None, clear: ClearVerifier | None=None) -> dict:
    """Classify the reactive pass into the three accept classes or FAIL."""
    notes: list[str] = []
    n = len(rec['t'])
    collision_plain = bool(any(rec['collision']))
    collision_clause = 'plain'
    collision = collision_plain
    if collision_ref is not None and collision_ref.get('collision_steps_ref') is not None:
        collision_clause = 'demonstration'
        collision = int(collision_ref['collision_steps_ref']) > 0
        if collision_plain and (not collision):
            notes.append(f"v3.9.4 collision clause: every contact above collision_force stayed within the demonstration's own envelope on its pair ({sorted((collision_ref.get('collision_ref_explained') or {}).keys())})")
    alive = rec['alive']
    (engagement, engagement_ok, window, engagement_mode) = _engagement_metrics(rec, cfg, sync_class, n_handoffs=clean_n_handoffs if sync_class == 'handover' else None, stop_reason=stop_reason, terminal=terminal)
    obj_ext = _with_terminal(rec, terminal, ('obj_z', 'obj_p', 'obj_q'))
    rest_z = ctx['obj_rest_z']
    zs = [z for z in obj_ext['obj_z'] if z is not None]
    max_z = max(zs) if zs else None
    final_z = zs[-1] if zs else None
    _task_h_min = task_spec(str(ctx.get('task', ''))).get('height_min')
    if _task_h_min is not None and max_z is not None:
        lifted = bool(max_z > float(_task_h_min))
    else:
        lifted = bool(rest_z is not None and max_z is not None and (max_z > rest_z + float(cfg['lift_delta'])))
    dropped = bool(lifted and final_z is not None and (final_z < rest_z - float(cfg['drop_delta'])) if rest_z is not None else False)
    w = int(cfg['stable_window'])
    tail_p = [p for p in obj_ext['obj_p'][-w:] if p is not None]
    tail_q = [q for q in obj_ext['obj_q'][-w:] if q is not None]
    arr = np.asarray(tail_p, dtype=float)
    pos_spread = float(np.max(np.linalg.norm(arr - arr[-1], axis=1)))
    ang_spread = max((_quat_angle_deg(q, tail_q[-1]) for q in tail_q)) if len(tail_q) >= 2 else 0.0
    stable = bool(pos_spread < float(cfg['stable_pos_tol']) and ang_spread < float(cfg['stable_ang_tol_deg']))
    grasp_maintained = bool(rec['left_held'][-1] is not None) if n else False
    grasp_maintained = grasp_maintained and (bool(rec['left_touch'][-1]) if n else False)
    grasp_maintained = grasp_maintained and (not bool(env.is_left_gripper_open()))
    ego_open = False
    ego_open = bool(env.is_left_gripper_open())
    set_down = bool(lifted and (not dropped) and stable and ego_open and (final_z is not None) and (rest_z is not None) and (abs(final_z - rest_z) < float(cfg['drop_delta']) * 2))
    if not lifted and ego_open and stable:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:8291')

    def _count(pred) -> int:
        return int(sum((1 for ev in events if pred(_event_tokens(ev)))))
    metrics = {'time_to_success': int(success_step) if success_step is not None else None, 'idle_ratio': float(np.mean([1.0 if v else 0.0 for v in rec['idle']])) if n else None, 'engagement': float(engagement), 'replans': _count(lambda s: '|l1b|' in s or 'replan' in s), 'l0_free_fires': _count(lambda s: 'l0_free' in s), 'l0_grasp_shadow_fires': _count(lambda s: 'grasp_shadow' in s), 'engagement_ok': bool(engagement_ok), 'engagement_window': window, 'engagement_mode': engagement_mode, 'alive_steps': int(sum((1 for a in alive if a))), 'collision_steps': int(sum((1 for c in rec['collision'] if c))), 'collision_clause': collision_clause, 'collision_plain': collision_plain, 'lifted': lifted, 'object_rise_max': None if max_z is None or not zs else float(max_z - zs[0]), 'dropped': dropped, 'object_stable': stable, 'object_pos_spread': pos_spread, 'object_ang_spread_deg': ang_spread, 'grasp_maintained': bool(grasp_maintained), 'set_down': bool(set_down), 'takeover_events': _count(lambda s: 'takeover' in s), 'regrasp_events': _count(lambda s: 'regrasp' in s or 're_grasp' in s or 'realloc' in s or ('switch_contact_point' in s)), 'death_declarations': _count(lambda s: ('|l2_1|' in s or 'death' in s) and 'undeclare' not in s and ('resumed' not in s) and ('reprobe' not in s) and ('hold_budget' not in s))}
    _dt = float(ctx.get('dt') or 1.0 / 250.0)
    _ppt = (speed_metrics or {}).get('phys_per_tick')
    tick_s = float(_ppt if _ppt else cfg.get('driver_stride', 25)) * _dt
    coupled_task = bool(ctx['spec'].get('coupled'))
    coord = coordination_metrics(rec, cfg, terminal=terminal, tick_s=tick_s)
    metrics.update(coord)
    metrics['co_lift_gating'] = bool(coupled_task)
    metrics.update(speed_metrics or {'ego_joint_step_max': None, 'expert_joint_step_max': None, 'speed_ratio_max': None})
    handover_task = sync_class == 'handover'
    hand = handoff_metrics(rec, cfg, terminal=terminal, rest_z=rest_z, gate_nominal_tick=gate_nominal_tick, gate_arrival_tick=gate_arrival_tick, hold_ticks_vs_recorded=hold_ticks_vs_recorded, gates=gates, primary_idx=primary_idx, clear=clear, receiver_disposal_region=ctx.get('receiver_disposal_region'))
    metrics.update(hand)
    metrics['handoff_gating'] = bool(handover_task)
    close_on_air = [i for (i, c) in enumerate(hand.get('gate_certificates') or []) if c.get('receive_close_on_air')]
    metrics['receive_close_on_air_gates'] = close_on_air
    if handover_task and clean_n_handoffs is not None:
        metrics['handoff_runs'] = [list(r) for r in _handoff_runs(rec, cfg, stop_reason=stop_reason, terminal=terminal)]
        metrics['handoff_required'] = int(clean_n_handoffs)
    premature_fail = bool(handover_task and hand['premature_release'])
    departure_fail = bool(handover_task and hand.get('premature_departure', False))
    metrics['gate_problems'] = list(gate_problems or [])
    structure_fail = bool(handover_task and gate_problems)
    unsupported_fail = bool(handover_task and hand['handoff_unsupported_run_max'] >= max(1, int(cfg.get('co_lift_persist_ticks', 2))))
    metrics['row_clock_source'] = row_clock_source
    clock_fail = bool(handover_task and row_clock_source != 'recorded')
    co_lift_fail = bool(coupled_task and (not coord['co_lift']))
    if collision:
        (outcome, fail_mode) = ('FAIL', 'collision')
    elif premature_fail:
        (outcome, fail_mode) = ('FAIL', 'premature_release')
    elif departure_fail:
        (outcome, fail_mode) = ('FAIL', 'premature_departure')
    elif unsupported_fail:
        (outcome, fail_mode) = ('FAIL', 'drop')
    elif final_success and engagement_ok:
        (outcome, fail_mode) = ('task-success', None)
    elif dropped:
        (outcome, fail_mode) = ('FAIL', 'drop')
    elif stop_reason == 'timeout' or n >= step_lim:
        (outcome, fail_mode) = ('FAIL', 'timeout')
    else:
        (outcome, fail_mode) = ('FAIL', 'other')
    if final_success and (not engagement_ok):
        notes.append(f"success predicate met but engagement={engagement:.3f} < {cfg['engagement_min']} -> solo-completion loophole blocked")
    if outcome == 'task-success' and (not ctx['spec']['coupled']) and (not handover_task):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:8453')
    if premature_fail:
        notes.append(f"v3.9.1 premature release: the ego's release began at step {hand['release_onset_tick']} while the partner did not hold the object (antipodal pinch AND antipodal force >= {hand['handoff_secure_force']:.0f} N) on that step or the one before" + ('' if fail_mode == 'premature_release' else f' -> outcome stayed {outcome}/{fail_mode}'))
    if departure_fail:
        notes.append(f"v3.9.2 premature departure: the ego's arm left a {'/'.join(hand['premature_departure_kinds'])} gate while its formula did not hold on the privileged channels (onset tick or the one before)" + ('' if fail_mode == 'premature_departure' else f' -> outcome stayed {outcome}/{fail_mode}'))
    if handover_task and close_on_air:
        notes.append(f"v3.9.2 receive close on air (record-only): at approach gate(s) {close_on_air} the presented object was not in the ego's hand when its withdraw hold began (a partner stalled inside the approach's eps ball; DECISIONS v3.9.2 Q1) -> outcome {outcome}/{fail_mode}")
    if structure_fail:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:8474')
    if clock_fail:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:8480')
    if unsupported_fail:
        notes.append(f"v3.9.1 unsupported object: airborne with neither arm touching for {hand['handoff_unsupported_run_max']} consecutive steps" + ('' if (outcome, fail_mode) == ('FAIL', 'drop') else f' -> outcome stayed {outcome}/{fail_mode}'))
    if co_lift_fail:
        notes.append(f"v3.7 co_lift violated: object rose faster than {1000.0 * coord['co_lift_rate_eps'] * coord['co_lift_tick_s']:.0f} mm/tick ({1000.0 * coord['co_lift_rate_eps']:.0f} mm/s) for >= {coord['co_lift_persist_ticks']} consecutive ticks while both arms were not on it, reaching persistence at step {coord['co_lift_violation_step']} (peak solo delta {1000.0 * (coord['co_lift_solo_delta_max'] or 0.0):.1f} mm/tick, cumulative solo rise {1000.0 * (coord['co_lift_solo_rise_max'] or 0.0):.1f} mm)" + ('' if outcome == 'FAIL' and fail_mode == 'one_sided_lift' else f' -> outcome stayed {outcome}/{fail_mode}'))
    assert outcome in OUTCOME_CLASSES and (fail_mode is None or fail_mode in FAIL_MODES)
    return {'outcome_class': outcome, 'fail_mode': fail_mode, 'metrics': metrics, 'notes': notes}

def _blank_meta(cell: CellSpec) -> dict:
    return {'episode_id': cell.episode_id, 'rules_version': RULES_VERSION, 'task': cell.task, 'kind': cell.kind, 'scene_seed': int(cell.scene_seed), 'episode_index': int(cell.episode_index), 'perturb': {'kind': cell.kind}, 'clean': {'success': False, 'steps': 0, 'video': None}, 'reactive': {'outcome_class': 'FAIL', 'fail_mode': 'other', 'steps': 0, 'video': None, 'mode_sequence': [], 'events': [], 'traces': {}, 'metrics': {'time_to_success': None, 'idle_ratio': None, 'engagement': None, 'replans': 0, 'l0_free_fires': 0, 'l0_grasp_shadow_fires': 0}}, 'runtime_sec': 0.0, 'error': None}

def run_episode(rt_root: str, cell: CellSpec, out_dir: str, cfg=None, *, clean_reference=None) -> dict:
    """Run one counterfactual episode end to end."""
    cfg = merge_cfg(cfg)
    t0 = time.time()
    meta = _blank_meta(cell)
    rt_root = os.path.abspath(rt_root)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f'{cell.episode_id}.json')
    clean_sink = None
    react_sink = None
    env = None
    try:
        if cell.record_video:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:8621')
        if cell.record_video or cfg.get('capture_dataset', False):
            video_path = None
            if cell.record_video:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:8627')
            dataset_path = None
            if cfg.get('capture_dataset', False):
                dataset_path = os.path.join(out_dir, 'dataset', 'data', f'{cell.episode_id}.hdf5')
            react_sink = _ReactiveSink(video_path=video_path, video_fps=cfg['video_fps'], dataset_path=dataset_path, dataset_save_freq=cfg['dataset_save_freq'], video_save_freq=cfg['video_save_freq_clean'])
        import copy
        clean = copy.deepcopy(clean_reference)
        if not clean.get('success') or clean.get('drive_tape') is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:8649')
        clean['video_error'] = None
        clean['video'] = None
        try:
            env.close_env()
        except Exception:
            pass
        env = None
        meta['clean'] = {k: clean[k] for k in ('success', 'steps', 'video', 'traj', 'stock_success', 'plan_success', 'phys_steps_est')}
        meta['clean']['invariant_success'] = clean['invariant_success']
        meta['clean']['video_error'] = clean['video_error']
        meta['clean']['phys_steps_true'] = clean.get('phys_steps_true')
        meta['clean']['row_clock_errors'] = clean.get('row_clock_errors')
        meta['clean']['object_labels'] = (clean.get('ref_object_record') or {}).get('labels')
        meta['clean']['object_record_error'] = clean.get('ref_object_record_error')
        meta['clean']['sample_errors'] = list(clean.get('sample_errors') or [])
        meta['clean']['demo_arm_contact_max'] = clean.get('demo_arm_contact_max')
        meta['clean']['demo_arm_contact_reason'] = clean.get('demo_arm_contact_reason')
        meta['clean']['link_record_error'] = clean.get('ref_link_record_error')
        meta['clean']['drive_tape'] = clean_tape_meta(clean)
        if not clean['success'] or not clean['right_path']:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:8683')
        (reactive, pmeta) = run_reactive_pass(rt_root, cell, out_dir, cfg, clean, react_sink)
        if react_sink is not None:
            valid_label = reactive['outcome_class'] in ('task-success', 'stable-hold', 'safe-abort')
            react_sink.close(commit_dataset=valid_label)
            reactive['video'] = react_sink.video_path
            if react_sink.video is not None and react_sink.video.error:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:8706')
            if react_sink.dataset is not None:
                reactive['dataset'] = {'hdf5': None if react_sink.dataset_path is None else os.path.relpath(react_sink.dataset_path, out_dir), 'frames': react_sink.dataset.n, 'sample_every_physics_steps': int(react_sink.dataset.sample_every), 'action_alignment': 'joint_action/vector[1:]', 'schema': react_sink.dataset.schema, 'committed': bool(react_sink.dataset_path), 'error': react_sink.dataset.error}
        meta['perturb'] = pmeta
        meta['reactive'] = reactive
        meta['rules_version'] = (reactive.get('ego_summary') or {}).get('rules_version', RULES_VERSION)
    finally:
        if clean_sink is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:8729')
        if react_sink is not None:
            react_sink.close(commit_dataset=False)
        if env is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:8739')
        meta['runtime_sec'] = round(time.time() - t0, 3)
        write_json_atomic(out_json, meta)
    return meta
(_TOY_KP, _TOY_KD, _TOY_G, _TOY_C, _TOY_KC, _TOY_W) = (400.0, 40.0, 2.0, 0.3, 4000.0, 0.012)






_PINNED_LEGACY_LOGS = {'S8': '3325ec0f8794dfaea6f320495a292aa5f9f996e59e41eeb19a90aad91a97e290', "S8'": '09559f86a6da2a666de76ebe923362fb463a67a3fd127d7d2f402c26c3d0af32', 'S16': ('5cde1457013128c965c3b6fdae5fc26073c2bfc3be61304a46bc7015335c5325', 'c9425a31799a3c145dd6316166bf201538736796a289dbea66d489ec2af64752'), 'S16n': 'feba8e96e1c48d92562498e8e3e89900d233a8921051fe7baf69eece29f83696', 'S19': ('1301051510f29edf6f12ba68131aecca6c886e541a71411cbf6200a1dd2ad8a6', '53a486082a6313798246b4e5b81e923617c6da09a9d2be1c3af1b26714e833c0')}
_TAPE_LOG_KEYS = ('drive_tape', 'drive_tape_error')
if __name__ == '__main__':
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:13888')
