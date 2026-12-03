"""Right-arm (co-actor) driver — turns a perturbation spec into per-step commands."""
from __future__ import annotations
from copy import deepcopy
import numpy as np
from .perturb import CATEGORIES
RULES_VERSION = 'v0'
FPS = 250.0
DEFAULT_STRIDE = 25
E1_RELEASE_SEC = 0.2
E1_RETRACT_SEC = 1.0
E3_FREEZE_SEC = 0.5
S6_CLOSE_SEC = 0.4
FREEZE_EPS = 0.001
STANDARD_CONTACT_ID = {'left': 0, 'right': 1}
PHASES = ('task', 's6_approach', 's6_grasp', 's6_close', 's6_lift', 'e1_release', 'e1_retract', 'e1_hold', 'e3_frozen')
_PH = {name: i for (i, name) in enumerate(PHASES)}
COLLAPSE_KINDS = ('E1_leave', 'E3_drop')

def _seg_ok(seg) -> bool:
    return seg.get('status', 'Success') == 'Success'

def _flatten_vel(traj) -> np.ndarray | None:
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:156')

def _flatten(traj) -> np.ndarray:
    """(N, DOF) float array of commanded arm joint positions."""
    if isinstance(traj, list):
        blocks = [np.asarray(s['position'], dtype=float) for s in traj if _seg_ok(s)]
        if not blocks:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:176')
        return np.concatenate(blocks, axis=0)

class RightDriver:
    """Plays the perturbed co-actor."""
    _PATH_ALIASES = ('recorded_right_path', 'perturbed_path', 'right_path', 'path', 'segments', 'traj')
    _REF_ALIASES = ('ref_right_path', 'right_ref_path')
    _META_ALIASES = ('meta', 'perturb_meta')

    def __init__(self, env, recorded_right_path=None, kind=None, meta=None, rng=None, *, stride: int=DEFAULT_STRIDE, gripper_path=None, ref_right_path=None, right_ref_path=None, shared_object=None, seed=None, perturbed_path=None, right_path=None, path=None, segments=None, traj=None, perturb_meta=None, home_override=None, gripper_open_override=None, drive_channels=None):
        if kind not in CATEGORIES:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:288')
        supplied = {'recorded_right_path': recorded_right_path, 'perturbed_path': perturbed_path, 'right_path': right_path, 'path': path, 'segments': segments, 'traj': traj, 'ref_right_path': ref_right_path, 'right_ref_path': right_ref_path, 'meta': meta, 'perturb_meta': perturb_meta}

        def _pick(names):
            for n in names:
                v = supplied.get(n)
                if v is not None:
                    return v
            return None
        rec = _pick(self._PATH_ALIASES)
        if rec is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:312')
        self.env = env
        self.recorded = deepcopy(rec)
        self.kind = kind
        self.meta = dict(_pick(self._META_ALIASES) or {})
        self.seed = 0 if seed is None else int(seed)
        self.rng = rng if rng is not None else np.random.default_rng(self.seed)
        self.stride = max(int(stride), 1)
        self.gripper_path = None if gripper_path is None else np.asarray(gripper_path, dtype=float)
        self._shared_object = shared_object
        self._ref_right = _pick(self._REF_ALIASES)
        self._home_override = None if home_override is None else np.asarray(home_override, float)
        self._grip_open_override = gripper_open_override
        self._drive_channels = drive_channels
        self.rules_version = RULES_VERSION
        self.reset()

    def reset(self):
        """(Re)compile the script."""
        self.events: list[dict] = []
        self._emitted: set[str] = set()
        self._last_t = -1
        self.plan_failed = False
        self.s6_info: dict | None = None
        base = _flatten(self.recorded)
        self.dof = int(base.shape[1])
        self._grip_n = len(base)
        ref = self._reference_arc_source(base)
        nominal_arc = float(np.sum(np.linalg.norm(np.diff(ref, axis=0), axis=1)))
        self._nominal_n = len(ref)
        script = base
        grip = self._base_gripper(len(base))
        phase = np.full(len(base), _PH['task'], dtype=np.int8)
        (task_end, collapse_at) = (len(base), None)
        if self.kind == 'S6_roleswap' and (not self.plan_failed):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:377')
        self._denom_arc = nominal_arc if nominal_arc > 1e-09 else 1.0
        self._script = np.ascontiguousarray(script, dtype=float)
        self._grip = np.asarray(grip, dtype=float)
        self._vel = None
        if self.kind not in ('S6_roleswap', 'E1_leave', 'E3_drop') and self.meta.get('velocity') == 'recorded':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:389')
        self._tape = self._drive_channels is not None
        self._gj = self._gjv = self._qf = self._phi = self._rate = self._exact = None
        if self._tape:
            if self.kind in ('S6_roleswap', 'E1_leave', 'E3_drop'):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:400')
            dc = self._drive_channels
            _av = np.asarray(dc['arm_vel'], dtype=float)
            if _av.shape != self._script.shape:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:404')
            self._vel = _av
            n_ = len(self._script)
            self._gj = np.asarray(dc['grip_target'], dtype=float)
            self._gjv = np.asarray(dc['grip_vel'], dtype=float)
            self._qf = np.asarray(dc['qf'], dtype=bool)
            self._phi = np.asarray(dc['phi'], dtype=float)
            self._rate = np.asarray(dc['rate'], dtype=float)
            self._exact = np.asarray(dc['exact'], dtype=bool)
            for (k_, a_) in (('grip_target', self._gj), ('grip_vel', self._gjv)):
                if a_.ndim != 2 or len(a_) != n_:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:415')
            for (k_, a_) in (('qf', self._qf), ('phi', self._phi), ('rate', self._rate), ('exact', self._exact)):
                if a_.shape != (n_,):
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:418')
        self._phase = np.asarray(phase, dtype=np.int8)
        self._n = int(self._script.shape[0])
        self._task_end = int(np.clip(task_end, 1, self._n))
        self._collapse_at = None if collapse_at is None else int(collapse_at)
        (self._progress, self._progress_idx) = self._build_progress()
        self._alive = self._build_alive()
        self.n_ticks = int(np.ceil(self._n / self.stride))
        self.collapse_onset_tick = None if self._collapse_at is None else int(np.ceil(self._collapse_at / self.stride))

    def step(self, t: int) -> dict:
        """Command for control tick `t`."""
        t = int(t)
        if t < self._last_t:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:443')
        fresh_tick = t > self._last_t
        self._last_t = t
        i = min(t * self.stride, self._n - 1)
        arm = self._script[i]
        grip = self._grip[i]
        if not np.isfinite(grip):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:451')
        action7 = np.empty(self.dof + 1, dtype=float)
        action7[:self.dof] = arm
        action7[self.dof] = float(np.clip(grip, 0.0, 1.0))
        new_events: list[dict] = []
        if fresh_tick:
            new_events = self._fire_events(t, i)
        alive = bool(self._alive[i])
        collapsed = self._collapse_at is not None and i >= self._collapse_at
        return {'action7': action7, 'events': new_events, 'alive': alive, 'progress': float(self._progress[i]), 'progress_index': float(self._progress_idx[i]), 'sample_index': int(i), 'phase': PHASES[int(self._phase[i])], 'collapsed': collapsed, 'finished': bool(not collapsed and i >= self._task_end - 1)}

    def dense_block(self, t: int) -> dict:
        """The tick's DENSE command block for v3.6 streaming."""
        t = int(t)
        idx = np.clip(np.arange(t * self.stride + 1, (t + 1) * self.stride + 1), 0, self._n - 1)
        arm = self._script[idx].copy()
        grip = self._grip[idx].copy()
        bad = ~np.isfinite(grip)
        if np.any(bad):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:509')
        vel = None
        if self._vel is not None:
            vel = self._vel[idx].copy()
            vel[np.arange(t * self.stride + 1, (t + 1) * self.stride + 1) > self._n - 1] = 0.0
        if self._tape:
            past = np.arange(t * self.stride + 1, (t + 1) * self.stride + 1) > self._n - 1
            gjv = self._gjv[idx].copy()
            gjv[past] = 0.0
            (qf, exact) = (self._qf[idx].copy(), self._exact[idx] & ~past)
            return {'arm': arm, 'grip': np.clip(grip, 0.0, 1.0), 'vel': vel, 'sample_indices': idx, 'grip_target': self._gj[idx].copy(), 'grip_vel': gjv, 'qf': qf, 'phi': self._phi[idx].copy(), 'exact': exact, 'exact_qf0': exact & ~qf}

    def summary(self) -> dict:
        """Everything the episode record needs to know about how the partner was driven."""
        return {'rules_version': RULES_VERSION, 'kind': self.kind, 'stride': self.stride, 'velocity_source': 'tape' if self._tape else 'recorded' if self._vel is not None else 'difference', 'fps': FPS, 'dof': self.dof, 'n_samples': self._n, 'n_ticks': self.n_ticks, 'task_end_sample': self._task_end, 'collapse_sample': self._collapse_at, 'collapse_onset_tick': self.collapse_onset_tick, 'gripper_replay': self.gripper_path is not None, 'gripper_time_warped': bool(self.gripper_path is not None and str(self.kind).startswith('T_') and (self.meta or {}).get('events')), 'progress_denominator': self._progress_denom, 'plan_failed': self.plan_failed, 'planner_seed': self._planner_seed(), 's6': self.s6_info, 's6_info': self.s6_info, 'events': deepcopy(self.events), 'partner_source': 'tape' if self._tape else 'plan_timeline', 'tape_steps': int(self._n) if self._tape else None, 'phi_end': None if not self._tape else self._drive_channels.get('phi_end')}

    def _reference_arc_source(self, base: np.ndarray) -> np.ndarray:
        """The path whose arc length normalises `progress` (see `reset`)."""
        ref = self._ref_right
        if ref is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:582')
        self._progress_denom = 'own_script'
        return base

    def _base_gripper(self, n: int) -> np.ndarray:
        """Gripper channel for the FIRST `n` samples of the script's task portion."""
        if self.gripper_path is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:625')
        g = np.asarray(self.gripper_path, dtype=float).reshape(-1)
        total = max(self._grip_n, 1)
        if g.shape[0] != total:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:629')
        if n <= g.shape[0]:
            return g[:n].copy()

    def _planner_seed(self) -> int:
        """Deterministic seed for the S6 planning block."""
        from .perturb import stable_seed
        return int(stable_seed(RULES_VERSION, self.kind, 's6_plan', int(self.seed))) % (2 ** 31 - 1)

    def _build_progress(self):
        """Normalised progress along the partner's own (possibly warped) plan."""
        d = np.linalg.norm(np.diff(self._script, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(d)])
        end = self._task_end - 1
        prog = np.clip(arc / self._denom_arc, 0.0, 1.0)
        prog[end:] = prog[end]
        idx = np.minimum(np.arange(self._n), end) / max(self._nominal_n - 1, 1)
        return (prog, np.clip(idx, 0.0, 1.0))

    def _build_alive(self):
        """alive[i] = the partner is still an agent that can still make task progress."""
        (n, script) = (self._n, self._script)
        alive = np.zeros(n, dtype=bool)
        if n < 2:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:1066')
        fut_min = np.minimum.accumulate(script[::-1], axis=0)[::-1][1:]
        fut_max = np.maximum.accumulate(script[::-1], axis=0)[::-1][1:]
        q = script[:-1]
        spread = np.maximum((fut_max - q).max(axis=1), (q - fut_min).max(axis=1))
        alive[:-1] = spread > FREEZE_EPS
        if self._collapse_at is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:1074')
        return alive

    def _fire_events(self, t: int, i: int) -> list[dict]:
        """Edge-triggered driver events for the episode metadata."""
        out = []
        if self.kind in COLLAPSE_KINDS and self._collapse_at is not None and (i >= self._collapse_at) and (self.kind not in self._emitted):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:1085')
        if not bool(self._alive[i]) and 'partner_inactive' not in self._emitted:
            self._emitted.add('partner_inactive')
            collapsed = self._collapse_at is not None and i >= self._collapse_at
            out.append(self._event(t, 'partner_inactive', {'reason': 'collapse' if collapsed else 'plan_complete_or_frozen', 'progress': float(self._progress[i]), 'phase': PHASES[int(self._phase[i])]}))
        if i >= self._n - 1 and 'script_exhausted' not in self._emitted:
            self._emitted.add('script_exhausted')
            out.append(self._event(t, 'script_exhausted', {'n_samples': self._n, 'note': 'last row re-commanded from here on'}))
        self.events.extend(out)
        return out

    def _event(self, t, name, detail):
        return {'t': int(t), 'driver': name, 'detail': detail, 'rules_version': RULES_VERSION}
if __name__ == '__main__':
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): driver.py:1634')
