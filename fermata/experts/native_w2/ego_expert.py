"""Reactive ego (left-arm) expert for the W2 counterfactual-relabel sweep --- rules v1."""
from __future__ import annotations
import hashlib
import os
from dataclasses import dataclass, replace
import numpy as np
RULES_VERSION = 'v4.0.2'
LAYERS = ('L0-free', 'L0-grasp-shadow', 'L1a', 'L1b', 'L2-1', 'L2-2', 'L2-3')
MODES = ('SYNC', 'REPLAN', 'HOLD', 'TAKEOVER', 'REGRASP', 'ABORT', 'DONE')
SYNC_STRUCTURES = {'coupled': ('approach:auto_max_partner', 'gate:partner_grasp', 'lift:partner_bound'), 'handover': ('own_prep:own_clock', 'gate:handoff_observed', 'own_post:own_clock'), 'independent': ('all:auto',), 'single_arm': ('all:auto',)}
IMPLEMENTED_SYNC_CLASSES = ('coupled', 'handover')
GATE_GRIP_CLOSING_FRAC = 0.25
GATE_GRIP_OPEN_TOL_FRAC = 0.05
PRE_LIFT_GATE_SOURCES = ('object_at_rest', 'lift_onset_clamp', 'lift_rows_clamp', 'grasp_floor_clamp')
GATE_REST_WALK = '7col_end_6col_start'
PSI_ROW_TOL = 1e-09

def _quat2mat(q) -> np.ndarray:
    """wxyz quaternion -> 3x3 rotation matrix (SAPIEN / RoboTwin convention)."""
    (w, x, y, z) = np.asarray(q, dtype=float)
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:490')
    s = 2.0 / n
    return np.array([[1 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y)], [s * (x * y + w * z), 1 - s * (x * x + z * z), s * (y * z - w * x)], [s * (x * z - w * y), s * (y * z + w * x), 1 - s * (x * x + y * y)]])

def _mat2quat(m) -> np.ndarray:
    """3x3 rotation matrix -> wxyz quaternion (Shepperd's method; branch order is fixed, so the mapping is deterministic for every input, which P3 requires)."""
    m = np.asarray(m, dtype=float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    q = q / max(np.linalg.norm(q), 1e-12)
    return q if q[0] >= 0 else -q

def _pos(pose7) -> np.ndarray:
    return np.asarray(pose7, dtype=float)[:3]

def _round_half_up(x: float) -> int:
    """Deterministic round-half-up."""
    return int(np.floor(float(x) + 0.5))
PHASE_REMAINDER_MIN = 0.001
ARM_DOF = 6

def reference_joint_envelope(ref, nominal_step, dof: int=ARM_DOF):
    """The reference's OWN per-tick joint envelope --- "what the expert itself does" (v3.4 G3)."""
    if ref is None:
        return None
    a = np.asarray(ref, dtype=float)
    if a.ndim != 2 or a.shape[0] < 2 or a.shape[1] < dof:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:593')
    n = a.shape[0]
    s = float(nominal_step) if nominal_step and float(nominal_step) > 0 else 1.0
    idx = np.arange(n, dtype=float)
    starts = idx
    ends = np.minimum(starts + s, float(n - 1))
    env = np.zeros(dof, dtype=float)
    for j in range(dof):
        col = a[:, j]
        env[j] = float(np.max(np.abs(np.interp(ends, idx, col) - col)))
    env = np.maximum(env, np.max(np.abs(np.diff(a[:, :dof], axis=0)), axis=0))
    return env

def own_clock_target(T, idx_f) -> float:
    """v3.9.1 (S1)."""
    t = np.asarray(T, dtype=float)
    n = len(t)
    if n < 2:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:621')
    tau = float(np.interp(float(idx_f), np.arange(n, dtype=float), t)) + 1.0
    k = int(np.searchsorted(t, tau, side='right')) - 1
    if k >= n - 1:
        return float(n - 1)
    return float(k + (tau - t[k]) / (t[k + 1] - t[k]))

@dataclass
class EgoConfig:
    """Frozen v1 hyper-parameters."""
    enable_death_declaration: bool = False
    K_stall_frames: int = 60
    eps_deviation: float = 0.03
    match_window: int = 16
    match_tie_eps: float = 0.0005
    F_max: float = 250.0
    l0_debounce_frames: int = 3
    l0_release_frac: float = 0.5
    F_shadow: float = 15.0
    horizon_H: float = 0.3
    margin_coupled: float = 0.005
    margin_free: float = 0.05
    margin_floor: float = 0.001
    n_abort: int = 3
    W_abort_frames: int = 120
    plan_candidates: int = 3
    l0_grasp_shadow_only: bool = True
    dt_control: float = 0.04
    native_plan_clock: bool = False
    partner_cloud_link_mask: bool = False
    lift_trigger_m: float = 0.02
    stall_progress_eps: float = 0.002
    stall_motion_eps: float = 0.002
    resume_progress_eps: float = 0.01
    hold_reprobe_frames: int = 40
    hold_budget_frames: int = 160
    setdown_reserve_frames: int = 60
    replan_cooldown_frames: int = 25
    replan_max_attempts: int = 4
    replan_margin_relax: tuple = (1.0, 0.5, 0.25, 0.0)
    replan_backoff_frames: int = 25
    replan_escalation_limit: int = 3
    retreat_frames: int = 12
    release_frames: int = 8
    coupled_radius: float = 0.15
    grasp_close_radius: float = 0.03
    link_cube_half: float = 0.03
    object_exclusion_radius: float = 0.12
    solo_span_max: float = 0.12
    gripper_open: float = 1.0
    gripper_closed: float = 0.0
    n_extrap_samples: int = 3
    shortcut_check_steps: int = 8
    smooth_window: int = 3
    ref_gripper_fill: float = 0.0
    object_rest_eps: float = 0.005
    slew_mult: float = 2.0
    coupled_recorded_approach: bool = False
    coupled_paired_lift: bool = False
    coupled_contact_barrier: bool = False
    joint_speed_margin: float = 1.0
    hard_speed_margin: float = 1.5
    gate_lift_onset_eps: float = 0.002
    gate_min_lift_rows: int = 3
    grip_force_lo: float = 3.0
    grip_force_hi: float = 15.0
    grip_engage_ticks: int = 2
    grip_close_rate: float = 0.05
    done_pos_tol: float = 0.05
    done_settle_frames: int = 20

class EgoStrategyBase:
    """Reactive left-arm strategy --- the general pipeline every task class shares."""

    def __init__(self, env, task_spec, cfg: EgoConfig, rng, plan_fn=None):
        self.env = env
        self.task_spec = dict(task_spec or {})
        self.cfg = cfg
        self.rng = rng
        self.plan_fn = plan_fn
        self.rules_version = RULES_VERSION
        self.errors = []
        self._fk_ready = False
        self._fk_maps = None
        self.reset(reference_left_path=None, contact_points=None)

    def reset(self, reference_left_path, contact_points, phase_split_index=None, reference_right_tcp=None, reference_object_pos=None, ego_target_idx=None, reference_right_qpos=None, nominal_step=None, reference_left_tcp=None, reference_row_time=None, reference_right_grip=None, reference_object_record=None, reference_arm_bodies=None):
        """Arm the expert for one episode."""
        cfg = self.cfg
        self.errors = []
        if reference_left_path is None:
            self._ref = None
            self._N = 0
        else:
            ref = np.asarray(reference_left_path, dtype=float)
            if ref.ndim != 2:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1032')
            if ref.shape[1] != 7:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1037')
            self._ref = ref
            self._N = len(ref)
        self._ref_valid = self._ref is not None
        self._split = int(phase_split_index) if phase_split_index is not None else max(1, self._N // 2)
        self._w_split = self._split / max(self._N - 1, 1) if self._N > 1 else 0.5
        self._ref_right = self._as_xyz_ref(reference_right_tcp, 'reference_right_tcp')
        self._ref_obj = self._as_xyz_ref(reference_object_pos, 'reference_object_pos')
        self._ref_left_tcp = self._as_xyz_ref(reference_left_tcp, 'reference_left_tcp')
        self._ref_right_q = None if reference_right_qpos is None else np.asarray(reference_right_qpos, float)
        self._ref_row_time = reference_row_time
        self._ref_right_grip = reference_right_grip
        self._ref_object_record = reference_object_record
        self._ref_arm_bodies = reference_arm_bodies
        if self._ref is not None and self._ref_right is None and (self._ref_obj is None):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1065')
        if self._ref is not None and self._ref_right is None and (self._ref_right_q is None):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1069')
        self._contact_points_0 = list(contact_points or [])
        self._sync_structure = self._resolve_sync_structure()
        self._nominal_step = float(nominal_step) if nominal_step is not None and float(nominal_step) > 0 else 1.0
        self._idx_f = 0.0
        self._gate_open = False
        self._gate_cond_source = None
        self._gate_opened_t = None
        self._gate_wait_frames = 0
        self._joint_env = reference_joint_envelope(self._ref, self._nominal_step)
        if self._ref is not None and self._joint_env is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1097')
        self._speed_cap_binds = 0
        self._idx_f_tick_start = None
        self._has_prev_command = False
        self._psi_gate = None
        self._gate_detector_idx = None
        self._gate_rest_start = None
        self._gate_rest_walk = None
        self._psi_gate_observed = None
        self._gate_open_ego_grasped = None
        (self._gate_idx, self._gate_source) = self._derive_gate_idx()
        self._rows_shared = self._partner_rows_shared()
        if self._gate_rest_start is not None and (not self._rows_shared):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1131')
        self._grip_offset = 0.0
        self._grip_closing = False
        self._grip_low_run = 0
        self._grip_force_obs = False
        self._grip_force_obs_ever = False
        self._grip_engagements = 0
        self._mode = 'SYNC' if self._ref is not None else 'REPLAN'
        self._plan_buf = None
        self._plan_i = 0
        self._native_plans = {}
        self._native_plan_block = None
        self._native_plan_rejections = []
        self._ego_target_idx = ego_target_idx
        self._held_idx = None
        self._psi = 0.0
        self._d0 = None
        self._h0 = None
        self._lift_latched = False
        self._deviation = 0.0
        self._dev_above = False
        self._last_replan_t = -10 ** 9
        self._match_idx = 0
        self._prev_match_idx = 0
        self._match_resid = 0.0
        self._match_space = None
        self._progress_source = None
        self._end_frames = 0
        self._match_saturations = 0
        self._match_incompat_logged = False
        self._replan_fail_streak = 0
        self._replan_rounds = 0
        self._replan_backoff_until = -10 ** 9
        self._plan_attempts = 0
        self._last_plan_backend = None
        self._partner_cloud_unusable = 0
        self._partner_cloud_masks = []
        self._plans_not_partner_aware = 0
        self._cloud_warn_logged = False
        self._ego_blocked = False
        self._ego_block_frames = 0
        self._stall = 0
        self._partner_ever_moved = False
        self._prev_right_tcp = None
        self._prev_right_q = None
        self._right_qdot = np.zeros(6)
        self._death_declared = False
        self._hold_since = None
        self._psi_at_death = None
        self._fk_ready = False
        self._fk_maps = None
        self._l0_hits = []
        self._retreat_left = 0
        self._abort_phase = None
        self._abort_release_left = 0
        self._regrasp_latched = False
        self._occupied_above = False
        self._fwd_hist = []
        self._last_action = None
        self._gripper_cmd = cfg.gripper_open
        self._q_at_lift_start = None
        self._l0_run = 0
        self._expected_contact_mask = self._expected_contact_rows()
        self._l0_suppressed_in_window = 0
        self.traces = {k: [] for k in ('t', 'psi', 'deviation', 'stall_counter', 'wrench', 'mode', 'ref_index', 'match_idx', 'match_resid', 'idx_f_start', 'idx_f_end', 'gate_open', 'segment', 'ego_block', 'grip_offset')}
        self.events = []
        self._t = -1

    def _as_xyz_ref(self, arr, name):
        """(M,>=3) -> (M,3) positions; anything narrower is refused (and recorded), not guessed."""
        if arr is None:
            return None
        a = np.asarray(arr, dtype=float)
        if a.ndim != 2 or a.shape[1] < 3:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1269')
        if a.shape[1] > 3:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1274')
        return a[:, :3].copy()

    @property
    def mode(self) -> str:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1286')

    def step(self, obs_state) -> dict:
        """One reactive control step."""
        o = obs_state
        self._t = int(o.get('t', self._t + 1))
        step_events = []
        self._idx_f_tick_start = None
        self._native_plan_block = None
        left_q = np.asarray(o['left_qpos'], dtype=float)
        if self._last_action is None:
            self._gripper_cmd = float(left_q[6]) if len(left_q) > 6 else self.cfg.gripper_open
            self._last_action = np.concatenate([left_q[:6], [self._gripper_cmd]]) if len(left_q) < 7 else left_q[:7].copy()
        self._update_ego_block()
        self._update_progress(o)
        self._update_deviation(o)
        self._update_stall(o)
        self._update_partner_velocity(o)
        self._update_grip_force(o)
        if self._ego_target_idx is None:
            self._ego_target_idx = self._initial_target_idx(o)
        if bool(o.get('grasped', False)) and self._held_idx is None:
            self._held_idx = self._nearest_contact_idx(o, _pos(o['left_tcp']))
        step_events += self._layer_l0(o)
        if self._mode != 'ABORT':
            step_events += self._layer_l2_3(o)
        if self._mode not in ('ABORT', 'DONE'):
            step_events += self._layer_l2_1(o)
        if self._mode not in ('ABORT', 'DONE', 'HOLD'):
            step_events += self._layer_l2_2(o)
        (action, l1_events) = self._act(o)
        step_events += l1_events
        action = np.asarray(action, dtype=float).reshape(-1)
        if action.shape[0] != 7:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1343')
        requested = action.copy()
        (action, capped) = self._apply_joint_speed_cap(action)
        if capped:
            self._speed_cap_binds += 1
            if self._mode == 'SYNC' and self._idx_f_tick_start is not None:
                self._idx_f = float(self._idx_f_tick_start)
            elif self._plan_buf is not None and self._plan_i > 0:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1359')
            if self._fwd_hist and np.array_equal(self._fwd_hist[-1], requested):
                self._fwd_hist[-1] = action.copy()
        self._last_action = action.copy()
        self._gripper_cmd = float(action[6])
        self._has_prev_command = True
        emitted = action
        if (self._grip_offset > 0.0 or self._grip_closing) and (not self._grip_in_grasp_regime(float(action[6]))):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1379')
        if self._grip_offset > 0.0:
            emitted = action.copy()
            emitted[6] = float(max(self.cfg.gripper_closed, float(action[6]) - self._grip_offset))
        cur = {'t': self._t, 'psi': float(self._psi), 'deviation': float(self._deviation), 'stall_counter': int(self._stall), 'wrench': float(o.get('wrench_left', 0.0) or 0.0), 'mode': self._mode, 'ref_index': self._ref_index(), 'match_idx': int(self._match_idx), 'match_resid': float(self._match_resid), 'ego_block': int(self._ego_block_frames), 'idx_f_start': None if self._idx_f_tick_start is None else float(self._idx_f_tick_start), 'idx_f_end': float(self._idx_f), 'gate_open': bool(self._gate_open), 'segment': 'lift' if self._gate_open else 'gate' if self._idx_f >= float(self._gate_idx) else 'approach', 'grip_offset': float(self._grip_offset)}
        cur.update(self._trace_extra())
        if self._native_plan_block is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1420')
        for (k, v) in cur.items():
            self.traces.setdefault(k, []).append(v)
        self.events += step_events
        return {'action7': emitted, 'events': step_events, 'mode': self._mode, 'traces': cur, **({'native_plan_block': self._native_plan_block} if self._native_plan_block is not None else {})}

    def _update_ego_block(self):
        """True when the ego is itself unable to make progress this frame."""
        blocked = bool(self._retreat_left > 0 or self._replan_fail_streak > 0 or self._t < self._replan_backoff_until or (self._abort_phase is not None) or (self._mode in ('REPLAN', 'REGRASP', 'TAKEOVER') and self._plan_buf is None))
        self._ego_blocked = blocked
        self._ego_block_frames = self._ego_block_frames + 1 if blocked else 0

    def _update_lift_latch(self, o):
        """Monotone APPROACH -> LIFT latch."""
        cfg = self.cfg
        h = float(o.get('object_height', 0.0) or 0.0)
        if self._h0 is None:
            self._h0 = h
        if not self._lift_latched and h > self._h0 + cfg.lift_trigger_m:
            self._lift_latched = True
            self._q_at_lift_start = self._fwd_hist[-1].copy() if self._fwd_hist else self._last_action.copy() if self._last_action is not None else None

    def _partner_path_available(self, o):
        """Can the D1 estimator actually MATCH against the supplied partner reference?."""
        if self._ref_right is not None and len(self._ref_right) >= 2 and (o.get('right_tcp') is not None):
            if np.asarray(self._ref_right).shape[1:] == (3,):
                return True

    def _match_partner_index(self, o):
        """Index of the partner's CURRENT configuration along its own recorded trajectory."""
        cfg = self.cfg
        (ref, key, space) = (None, None, None)
        ref = self._ref_right
        key = _pos(o['right_tcp'])
        space = 'ee'
        aperture = getattr(self, '_match_right_aperture', None)
        if aperture is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1538')
        if ref is None or key is None or key.shape[0] != ref.shape[1]:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1551')
        n = len(ref)
        lo = int(np.clip(self._match_idx, 0, n - 1))
        hi = int(min(n - 1, lo + max(1, int(cfg.match_window))))
        d = np.linalg.norm(ref[lo:hi + 1] - key[None, :], axis=1)
        j = lo + int(np.argmin(d))
        resid = float(d[j - lo])
        if j == hi and hi < n - 1:
            self._match_saturations += 1
        return (int(j), resid, space)

    def _progress_partner_path(self, o):
        """v1 default."""
        (j, resid, space) = self._match_partner_index(o)
        if j is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1591')
        self._match_idx = int(max(self._match_idx, j))
        self._match_resid = float(resid)
        self._match_space = space
        n = len(self._ref_right if space in ('ee', 'ee_aperture') else self._ref_right_q)
        return float(self._match_idx) / float(max(n - 1, 1))

    def _coupled_available(self, o):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1599')

    def _progress_coupled(self, o):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1602')

    def _update_progress(self, o):
        """psi(t) = max_{u<=t} p(u), with p produced by the first AVAILABLE registered source."""
        self._update_lift_latch(o)
        p = None
        for name in PROGRESS_PRIORITY:
            (avail, fn) = PROGRESS_SOURCES[name]
            if avail(self, o):
                self._progress_source = name
                p = fn(self, o)
                break
        if p is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1644')
        self._psi = float(max(self._psi, np.clip(p, 0.0, 1.0)))

    def _update_deviation(self, o):
        """PATH deviation of the partner / shared object from the CLEAN reference."""
        if self._ref_right is None and self._ref_obj is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1665')
        if self._progress_source == 'partner_path':
            dev = float(self._match_resid)
            if self._ref_obj is not None and len(self._ref_obj) and (o.get('object_pose') is not None):
                w = max(1, int(self.cfg.match_window))
                n = len(self._ref_obj)
                lo = int(np.clip(self._match_idx - w, 0, n - 1))
                hi = int(np.clip(self._match_idx + w, 0, n - 1))
                seg = self._ref_obj[lo:hi + 1]
                dev = max(dev, float(np.min(np.linalg.norm(seg - _pos(o['object_pose'])[None, :], axis=1))))
            self._deviation = dev
            return

    def _update_stall(self, o):
        """Stall = the PARTNER is making no progress AND is not moving, on a frame where the ego could have moved."""
        cfg = self.cfg
        rt = _pos(o['right_tcp'])
        moved = 0.0 if self._prev_right_tcp is None else float(np.linalg.norm(rt - self._prev_right_tcp))
        self._prev_right_tcp = rt
        if moved > cfg.stall_motion_eps:
            self._partner_ever_moved = True
        no_progress = int(self._match_idx) <= int(self._prev_match_idx)
        self._prev_match_idx = int(self._match_idx)
        still = moved <= cfg.stall_motion_eps
        if self._ego_blocked:
            return
        counting = self._partner_ever_moved or self._t >= cfg.K_stall_frames
        self._stall = self._stall + 1 if counting and no_progress and still else 0

    def _update_partner_velocity(self, o):
        """Partner joint velocity, finite-differenced ONCE PER FRAME."""
        rq = o.get('right_qpos', None)
        if rq is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1737')
        qr = np.asarray(rq, dtype=float).reshape(-1)[:6]
        if qr.size != 6:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1740')
        dt = float(o['physics_dt_seconds']) * int(o['control_physics_steps']) if self.cfg.native_plan_clock else self.cfg.dt_control
        self._right_qdot = np.zeros(6) if self._prev_right_q is None else (qr - self._prev_right_q) / max(dt, 1e-06)
        self._prev_right_q = qr.copy()

    def _layer_l0(self, o):
        (cfg, ev) = (self.cfg, [])
        w = float(o.get('wrench_left', 0.0) or 0.0)
        grasped = bool(o.get('grasped', False))
        if grasped:
            self._l0_run = 0
            if w > cfg.F_shadow:
                ev.append(self._event('L0-grasp-shadow', {'wrench_left': round(w, 4), 'F_max': cfg.F_max, 'F_shadow': cfg.F_shadow, 'grasped': True, 'psi': round(self._psi, 4)}, 'would_comply__no_action_taken', {'shadow_only': bool(cfg.l0_grasp_shadow_only), 'mode_unchanged': self._mode}))
            return ev
        if w > cfg.F_max:
            self._l0_run += 1
        elif w < cfg.F_max * cfg.l0_release_frac:
            self._l0_run = 0
        if self._l0_run < int(cfg.l0_debounce_frames):
            return ev

    def _expected_contact_rows(self):
        """v3.7 (J2, R18)."""
        if self._ref is None or self._N < 2:
            return None
        g = self._ref[:, 6]
        span = float(np.max(g) - np.min(g))
        if span <= 1e-09:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1844')
        run_max = np.maximum.accumulate(g)
        return run_max - g > GATE_GRIP_CLOSING_FRAC * span

    def _l0_hits_in_window(self):
        lo = self._t - self.cfg.W_abort_frames
        self._l0_hits = [h for h in self._l0_hits if h >= lo]
        return len(self._l0_hits)

    def _layer_l2_3(self, o):
        (cfg, ev) = (self.cfg, [])
        if self._abort_phase is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:1904')
        n = self._l0_hits_in_window()
        if n < cfg.n_abort:
            return ev

    def _layer_l2_1(self, o):
        (cfg, ev) = (self.cfg, [])
        if not getattr(cfg, 'enable_death_declaration', True):
            return ev

    def _layer_l2_2(self, o):
        """Switch contact point when the ego's target is (or is about to be) taken."""
        ev = []
        cps = o.get('contact_points') or []
        if not cps or self._ego_target_idx is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2147')
        tgt = int(self._ego_target_idx)
        if not 0 <= tgt < len(cps):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2150')
        ego_p = _pos(o['left_tcp'])
        pdists = np.asarray(o.get('partner_contact_dists') or [], dtype=float)
        gi = o.get('partner_grasped_idx', None)
        occupied = gi is not None and int(gi) == tgt
        contested = False
        if not occupied and (not self._death_declared) and (pdists.size > tgt):
            partner_target = int(np.argmin(pdists))
            ego_d = float(np.linalg.norm(ego_p - _pos(cps[tgt])))
            contested = partner_target == tgt and float(pdists[tgt]) < ego_d
        cond = bool(occupied or contested)
        if not cond:
            self._occupied_above = False
            self._regrasp_latched = False
            return ev
        if self._occupied_above:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2175')
        self._occupied_above = True
        if self._regrasp_latched:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2178')
        cands = self._regrasp_candidates(o, exclude=tgt)
        if not cands:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2182')
        new_idx = cands[0]
        goal = self._grasp_pose_for(o, new_idx)
        self._plan(o, goal, tag='regrasp')
        self._ego_target_idx = new_idx
        self._regrasp_latched = True
        self._ref_valid = False
        (self._plan_buf, self._plan_i) = (None, 0)
        self._mode = 'REPLAN'
        decision = 'switch_contact_point__plan_failed'
        ev.append(self._event('L2-2', {'target_idx': tgt, 'occupied': occupied, 'contested': contested, 'partner_grasped_idx': None if gi is None else int(gi), 'partner_contact_dists': [round(float(d), 4) for d in pdists]}, decision, {'new_target_idx': int(new_idx), 'candidate_order': cands, 'ref_reindex_disabled': True}))
        return ev

    def _regrasp_candidates(self, o, exclude):
        """FREE points compatible with the partner's current grasp, ordered by (distance from the ego TCP, contact index)."""
        cps = o.get('contact_points') or []
        gi = o.get('partner_grasped_idx', None)
        ego_p = _pos(o['left_tcp'])
        free = []
        for i in range(len(cps)):
            if i == exclude:
                continue
            if gi is not None and i == int(gi):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2236')
            if not self._compatible_with_partner(o, i):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2238')
            free.append((round(float(np.linalg.norm(ego_p - _pos(cps[i]))), 6), i))
        free.sort()
        return [i for (_, i) in free]

    def _compatible_with_partner(self, o, idx):
        """A candidate point is compatible if it is not the one the partner holds and is far enough from it that two grippers can coexist."""
        gi = o.get('partner_grasped_idx', None)
        cps = o.get('contact_points') or []
        if gi is None or not 0 <= int(gi) < len(cps) or (not 0 <= idx < len(cps)):
            return True

    def _free_contact_indices(self, o):
        cps = o.get('contact_points') or []
        gi = o.get('partner_grasped_idx', None)
        ego_p = _pos(o['left_tcp'])
        out = [(round(float(np.linalg.norm(ego_p - _pos(cps[i]))), 6), i) for i in range(len(cps)) if not (gi is not None and i == int(gi))]
        out.sort()
        return [i for (_, i) in out]

    def _initial_target_idx(self, o):
        """Pick the ego's first contact point from the observation, not from a hardcoded index."""
        free = self._free_contact_indices(o)
        return free[0] if free else 0

    def _nearest_contact_idx(self, o, p):
        cps = o.get('contact_points') or []
        if not cps:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2274')
        d = [(round(float(np.linalg.norm(p - _pos(c))), 6), i) for (i, c) in enumerate(cps)]
        d.sort()
        return d[0][1]

    def _act(self, o):
        """Produce action7 for the current mode, running L1a / L1b where they apply."""
        ev = []
        if self._retreat_left > 0 and self._mode not in ('ABORT', 'DONE'):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2288')
        if self._mode == 'ABORT':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2292')
        if self._mode == 'DONE':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2294')
        if self._mode == 'HOLD':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2296')
        ev += self._layer_l1b(o)
        if self._mode == 'REPLAN' and self._plan_buf is None:
            ev += self._maybe_resume_sync(o)
        if self._mode in ('REPLAN', 'REGRASP', 'TAKEOVER'):
            if self._plan_buf is None:
                ev += self._refresh_plan(o)
            if self._mode == 'ABORT':
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2316')
            if self._plan_buf is not None:
                if self.cfg.native_plan_clock:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2320')
                a = self._plan_buf[min(self._plan_i, len(self._plan_buf) - 1)].copy()
                self._plan_i += 1
                if self._plan_i >= len(self._plan_buf):
                    self._on_plan_exhausted()
                a = self._apply_derived_grip(o, a)
                self._push_fwd(a)
                return (a, ev)
            return (self._hold_action(o), ev)
        return self._layer_l1a(o, ev)

    def _maybe_resume_sync(self, o):
        """Return to reference tracking once the reason for leaving it has gone away."""
        (cfg, ev) = (self.cfg, [])
        if not self._ref_valid or self._ref is None or self._death_declared:
            return ev
        if self._dev_above or self._deviation > cfg.eps_deviation:
            return ev

    def _hold_action(self, o):
        """Zero-velocity command."""
        return self._last_action.copy()

    def _attempt_plan(self, o, reason, layer='L1b'):
        """Derive the goal, plan to it under the current relaxation step, and book the outcome."""
        (cfg, ev) = (self.cfg, [])
        attempt = int(self._replan_fail_streak)
        k = min(attempt, len(cfg.replan_margin_relax) - 1)
        relax = float(cfg.replan_margin_relax[k])
        goal = self._derive_goal(o)
        margin = self._margin(o, goal=goal, relax=relax)
        self._last_replan_t = self._t
        self._plan_attempts += 1
        path = self._plan(o, goal, tag=reason, margin=margin) if goal is not None else None
        detail = {'goal_pose7': None if goal is None else [round(float(v), 5) for v in goal], 'plan_len': None if path is None else len(path), 'margin_m': round(float(margin), 5), 'margin_relax': relax, 'attempt': attempt, 'replan_rounds': int(self._replan_rounds), 'planner': self._last_plan_backend, 'target_idx': None if self._ego_target_idx is None else int(self._ego_target_idx)}
        if cfg.native_plan_clock:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2441')
        trigger = {'deviation_m': round(self._deviation, 4), 'eps_deviation': cfg.eps_deviation, 'psi': round(self._psi, 4), 'mode': self._mode, 'reason': reason}
        if path is not None:
            (self._plan_buf, self._plan_i) = (path, 0)
            self._replan_fail_streak = 0
            self._replan_rounds = 0
            self._replan_backoff_until = -10 ** 9
            if self._mode == 'SYNC':
                self._mode = 'REPLAN'
            ev.append(self._event(layer, trigger, 'replan_from_live_state', detail))
            return ev
        (self._plan_buf, self._plan_i) = (None, 0)
        if self._mode == 'SYNC':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2464')
        if goal is None or self._planner() is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2468')
        self._replan_fail_streak = attempt + 1
        if self._replan_fail_streak < int(cfg.replan_max_attempts):
            ev.append(self._event(layer, trigger, 'replan_failed__hold_and_retry', detail))
            return ev
        self._replan_fail_streak = 0
        self._replan_rounds += 1
        if self._replan_rounds >= int(cfg.replan_escalation_limit):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2483')
        self._replan_backoff_until = self._t + int(cfg.replan_backoff_frames)
        detail = dict(detail, backoff_frames=int(cfg.replan_backoff_frames))
        ev.append(self._event(layer, trigger, 'replan_failed__hold_and_backoff', detail))
        return ev

    def _refresh_plan(self, o):
        """Re-plan for a committed mode that has no plan buffer."""
        cfg = self.cfg
        if self._last_replan_t == self._t:
            return []
        if self._replan_fail_streak > 0:
            pass
        elif self._t < self._replan_backoff_until:
            return []
        elif self._t - self._last_replan_t < cfg.replan_cooldown_frames:
            return []
        if self._planner() is None and self._replan_fail_streak == 0:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2516')
        return self._attempt_plan(o, reason='committed_mode_without_plan', layer='L1b')

    def _apply_derived_grip(self, o, a):
        """Close the gripper when the ego has arrived at a RE-DERIVED goal."""
        if self._ref_valid:
            return a
        if bool(o.get('grasped', False)):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2534')
        if self._lift_latched:
            return a

    def _push_fwd(self, a):
        """Append to the forward-command history, skipping exact repeats."""
        if self._fwd_hist and np.array_equal(self._fwd_hist[-1], a):
            return
        self._fwd_hist.append(np.asarray(a, dtype=float).copy())

    def _layer_l1a(self, o, ev):
        if self._ref is None or not self._ref_valid:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2559')
        cfg = self.cfg
        self._idx_f_tick_start = float(self._idx_f)
        ev += self._advance_sync_index(o)
        i = self._ref_index()
        a = self._ref[i].copy()
        self._push_fwd(a)
        if self._done_ready(i):
            self._end_frames += 1
            q = np.asarray(o.get('left_qpos', []), dtype=float).reshape(-1)
            settled = q.size >= 6 and float(np.max(np.abs(q[:6] - a[:6]))) <= cfg.done_pos_tol
            if settled or self._end_frames >= int(cfg.done_settle_frames):
                self._mode = 'DONE'
        else:
            self._end_frames = 0
        segment = 'lift' if self._gate_open else 'gate' if self._idx_f >= float(self._gate_idx) else 'approach'
        ev.append(self._event('L1a', {'psi': round(self._psi, 4)}, 'sync_point_progression', {'ref_index': int(i), 'ref_len': int(self._N), 'segment': segment, 'gate_idx': int(self._gate_idx), 'match_idx': int(self._match_idx), 'progress_source': self._progress_source}))
        return (a, ev)

    def _done_ready(self, i):
        """v3.9.1 (S4)."""
        return i >= self._N - 1 and self._psi >= 1.0 - 1e-06

    def _layer_l1b(self, o):
        """Replan when the partner or the shared object has genuinely left the reference PATH."""
        (cfg, ev) = (self.cfg, [])
        if self._ref_right is None and self._ref_obj is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2620')
        above = self._deviation > cfg.eps_deviation
        if not above:
            self._dev_above = False
            return ev
        if self._dev_above or self._t - self._last_replan_t < cfg.replan_cooldown_frames:
            return ev
        self._dev_above = True
        return ev + self._attempt_plan(o, reason='deviation', layer='L1b')

    def _on_plan_exhausted(self):
        self._mode = 'SYNC' if self._ref_valid else 'REPLAN'
        (self._plan_buf, self._plan_i) = (None, 0)

    def _ref_index(self):
        """The reference row the ego is currently commanding."""
        if self._N <= 1:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2655')
        return int(np.clip(_round_half_up(self._idx_f), 0, self._N - 1))

    def _resolve_sync_structure(self):
        """Pick this episode's sync structure from the registry (the v3 dispatch input)."""
        cls = self.task_spec.get('sync_class', getattr(type(self), 'sync_class', 'coupled'))
        if cls not in SYNC_STRUCTURES:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2679')
        if cls not in IMPLEMENTED_SYNC_CLASSES:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2688')
        self._sync_class = cls
        return SYNC_STRUCTURES[cls]

    def _grip_close_onset_idx(self):
        """The gate row per the gripper-column detector."""
        g = self._ref[:, 6]
        span = float(np.max(g) - np.min(g))
        if span <= 1e-09:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2702')
        run_max = np.maximum.accumulate(g)
        onset = np.nonzero(run_max - g > GATE_GRIP_CLOSING_FRAC * span)[0]
        if not onset.size:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2706')
        k = int(onset[0]) - 1
        while k > 0 and run_max[k] - g[k] > GATE_GRIP_OPEN_TOL_FRAC * span:
            k -= 1
        return int(np.clip(k, 0, self._N - 1))

    def _grip_closing_idx(self):
        """The first reference row on which the ego's OWN hand is detectably closing --- the same quarter-of-travel detector `_grip_close_onset_idx` runs, taken BEFORE it walks back to the last still-open row."""
        g = self._ref[:, 6]
        span = float(np.max(g) - np.min(g))
        if span <= 1e-09:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2728')
        run_max = np.maximum.accumulate(g)
        onset = np.nonzero(run_max - g > GATE_GRIP_CLOSING_FRAC * span)[0]
        if not onset.size:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2732')
        return int(np.clip(int(onset[0]), 0, self._N - 1))

    def _geometric_gate_boundary(self):
        """v3.1 (F1)."""
        if self._ref_left_tcp is None or self._N < 2:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2748')
        tcp = np.asarray(self._ref_left_tcp, dtype=float)
        m = min(len(tcp), self._N)
        if m < 2:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2752')
        tcp = tcp[:m]
        pts = []
        for c in self._contact_points_0:
            if c is None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2757')
            p = np.asarray(c, dtype=float).reshape(-1)[:3]
            if p.size == 3 and np.all(np.isfinite(p)):
                pts.append(p)
        if not pts:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2762')
        dists = np.stack([np.linalg.norm(tcp - p[None, :], axis=1) for p in pts], axis=1)
        assigned = int(np.argmin(np.min(dists, axis=0)))
        d = dists[:, assigned]
        eps = self._grasp_eps_prior()
        within = np.nonzero(d <= eps)[0]
        if not within.size:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2771')
        return int(np.clip(int(within[0]) - 1, 0, self._N - 1))

    def _grasp_eps_prior(self):
        """grasp_eps available at reset (task_spec, else the ego's own close radius) --- the same task-level value `_grasp_eps_obs` prefers, without needing an observation."""
        v = self.task_spec.get('grasp_eps')
        if v is not None and float(v) > 0:
            return float(v)

    def _object_at_rest_boundary(self):
        """v3.3 (Change A)."""
        if self._ref_obj is None or len(self._ref_obj) < 2 or self._N < 2:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2796')
        obj = np.asarray(self._ref_obj, dtype=float)
        eps = float(self.cfg.object_rest_eps)
        dz = np.abs(obj[:, 2] - obj[0, 2])
        dxy = np.linalg.norm(obj[:, :2] - obj[0, :2], axis=1)
        moving = np.nonzero((dz >= eps) | (dxy >= eps))[0]
        if not moving.size:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2803')
        return int(np.clip(int(moving[0]) - 1, 0, self._N - 1))

    def _ego_lift_onset_idx(self):
        """v3.4 (G1)."""
        eps = float(self.cfg.gate_lift_onset_eps)
        if self._ref_left_tcp is not None and self._N >= 2:
            z = np.asarray(self._ref_left_tcp, dtype=float)[:self._N, 2]
            lo = int(np.clip(getattr(self, '_gate_geom_idx', None) or 0, 0, max(self._N - 2, 0)))
            if z.size >= 2 and np.all(np.isfinite(z)):
                zw = z[lo:]
                k_min = lo + int(np.argmin(zw))
                rise = np.nonzero(z[k_min:] - z[k_min] > eps)[0]
                if rise.size:
                    return int(np.clip(k_min + int(rise[0]), 0, self._N - 1))

    def _partner_rows_shared(self):
        """v3.9.20 (C3's rows_shared guard)."""
        if self._ref is None:
            return False
        paths = [p for p in (self._ref_right, self._ref_right_q) if p is not None]
        return bool(paths) and all((len(p) == self._N for p in paths))

    def _derive_gate_idx(self):
        """The sync-gate row on the ego's OWN reference."""
        self._gate_onset_idx = None
        self._gate_geom_idx = None
        self._gate_rest_idx = None
        self._gate_lift_onset_idx = None
        self._gate_lift_floor = None
        self._gate_grasp_floor = None
        if self._ref is None or self._N < 2:
            return (0, 'none')
        onset = self._grip_close_onset_idx()
        geom = self._geometric_gate_boundary()
        rest = self._object_at_rest_boundary()
        self._gate_onset_idx = onset
        self._gate_geom_idx = geom
        self._gate_rest_idx = rest
        (gate, src) = (rest, 'object_at_rest')
        detector = int(gate)
        lift_onset = self._ego_lift_onset_idx()
        self._gate_lift_onset_idx = lift_onset
        floor = int(self._N - 1 - max(0, int(self.cfg.gate_min_lift_rows)))
        self._gate_lift_floor = floor
        if lift_onset is not None and gate > lift_onset:
            (gate, src) = (lift_onset, 'lift_onset_clamp')
        if gate > floor:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:2980')
        closing = self._grip_closing_idx()
        pre_grasp = max([x for x in (closing, geom) if x is not None], default=None)
        self._gate_grasp_floor = pre_grasp
        if pre_grasp is not None:
            lo = int(min(int(pre_grasp), detector, floor))
            if gate < lo:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3001')
        gate = int(np.clip(gate, 0, self._N - 1))
        self._gate_detector_idx = gate
        src_bound = src
        if src in PRE_LIFT_GATE_SOURCES:
            arm = self._ref[:, :ARM_DOF]
            cmd = self._ref[:, :ARM_DOF + 1]
            r0 = gate
            while r0 - 1 >= 0 and np.array_equal(arm[r0 - 1], arm[gate]):
                r0 -= 1
            hi = floor if lift_onset is None else min(floor, int(lift_onset))
            r1 = gate
            while r1 + 1 <= hi and np.array_equal(cmd[r1 + 1], cmd[gate]):
                pass
            self._gate_rest_start = int(r0)
            self._gate_rest_walk = GATE_REST_WALK
            if r1 > gate:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3021')
        if gate != self._gate_detector_idx and src_bound not in PRE_LIFT_GATE_SOURCES:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3023')
        return (gate, src)

    def _gate_condition(self, o):
        """`gate:partner_contact` --- is the partner IN CONTACT with the shared object right now?."""
        if self._gate_open:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3069')
        v = o.get('partner_object_contact')
        if v is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3072')
        self._gate_cond_source = 'partner_object_contact'
        return bool(v)

    def _update_grip_force(self, o):
        """v3.8 (K2)."""
        cfg = self.cfg
        v = o.get('left_obj_force')
        self._grip_force_obs = v is not None
        self._grip_force_obs_ever = self._grip_force_obs_ever or self._grip_force_obs
        active = self._ref is not None and self._ref_valid and (float(self._idx_f) >= float(self._gate_idx)) and self._grip_in_grasp_regime(float(self._gripper_cmd))
        if not (active and self._grip_force_obs):
            self._grip_low_run = 0
            self._grip_closing = False
            return
        f = float(v)
        if f >= float(cfg.grip_force_hi):
            self._grip_closing = False
            self._grip_low_run = 0
        elif f < float(cfg.grip_force_lo):
            self._grip_low_run += 1
            if not self._grip_closing and self._grip_low_run >= int(cfg.grip_engage_ticks):
                self._grip_closing = True
                self._grip_engagements += 1
        else:
            self._grip_low_run = 0
        if self._grip_closing:
            span = abs(float(cfg.gripper_open) - float(cfg.gripper_closed))
            self._grip_offset = float(min(self._grip_offset + float(cfg.grip_close_rate), span))

    def _grip_in_grasp_regime(self, w):
        """v3.8 (K2, audit fix)."""
        if self._ref is None or self._ref.shape[1] < 7:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3171')
        g = self._ref[:, 6]
        grasp_w = float(g[int(np.clip(int(self._gate_idx), 0, len(g) - 1))])
        span = float(np.max(g) - np.min(g))
        if span <= 1e-09:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3176')
        return float(w) <= grasp_w + GATE_GRIP_CLOSING_FRAC * span

    def _index_slew_cap(self):
        """v3.1 (F3)."""
        return float(np.ceil(self.cfg.slew_mult * self._nominal_step))

    def _speed_margin(self):
        """v3.6 (H2)."""
        return float(self.cfg.hard_speed_margin if self._gate_open else self.cfg.joint_speed_margin)

    def _apply_joint_speed_cap(self, a):
        """v3.4 (G3)."""
        env = getattr(self, '_joint_env', None)
        if env is None or self._last_action is None or (not self._has_prev_command):
            return (a, False)
        prev = np.asarray(self._last_action, dtype=float)[:ARM_DOF]
        d = np.asarray(a, dtype=float)[:ARM_DOF] - prev
        lim = self._speed_margin() * np.asarray(env, dtype=float)
        mag = np.abs(d)
        if not np.any(mag > lim + 1e-12):
            return (a, False)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(mag > 1e-12, lim / np.maximum(mag, 1e-12), np.inf)
        s = float(min(1.0, float(np.min(ratio))))
        out = np.asarray(a, dtype=float).copy()
        out[:ARM_DOF] = prev + s * d
        return (out, True)

    def _joint_cap_row_ceiling(self, i_cur):
        """v3.4 (G3)."""
        n1 = self._N - 1
        env = getattr(self, '_joint_env', None)
        if env is None or self._ref is None or n1 <= 0:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3242')
        i = int(np.clip(i_cur, 0, n1))
        lim = self._speed_margin() * np.asarray(env, dtype=float)
        base = self._ref[i, :ARM_DOF]
        k = i
        while k < n1:
            if np.any(np.abs(self._ref[k + 1, :ARM_DOF] - base) > lim + 1e-12):
                break
            k += 1
        return int(max(k, min(i + 1, n1)))

    def _lift_map_degenerate(self, psi_open):
        """The v3.4 degeneracy test of the phase-relative lift map (parameter-free)."""
        return (1.0 - float(psi_open)) * (float(self._N - 1) - float(self._gate_idx)) < 1.0

    def _build_row_clock(self):
        """The ego's own recorded clock."""
        if self._ref is None or self._N < 2:
            return (None, None)
        raw = getattr(self, '_ref_row_time', None)
        t = np.asarray(raw, dtype=float).reshape(-1)
        if t is not None and t.shape == (self._N,) and bool(np.all(np.isfinite(t))) and bool(np.all(np.diff(t) >= 0.0)) and (float(t[-1]) > float(t[0])):
            return (t, 'recorded')

    def _own_clock_joint_envelope(self):
        """The class's per-tick joint envelope."""
        n1 = self._N - 1
        arm = self._ref[:, :ARM_DOF]
        env = np.zeros(ARM_DOF, dtype=float)
        for r in range(n1):
            hi = min(n1, _round_half_up(own_clock_target(self._T, min(r + 0.5, float(n1)))))
            env = np.maximum(env, np.max(np.abs(arm[r:hi + 1] - arm[r]), axis=0))
        return env

    def _use_paired_lift_origin(self):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3320')

    def _sync_advance_budget(self, psi_idx):
        ceiling = min(self._idx_f + self._index_slew_cap(), float(self._joint_cap_row_ceiling(self._ref_index())) + 0.4999)
        return (max(self._idx_f + self._nominal_step, psi_idx), max(ceiling, self._idx_f))

    def _advance_sync_index(self, o):
        """One step of the registered sync structure --- the single v3 dispatch point."""
        ev = []
        n1 = self._N - 1
        psi_idx = self._psi * n1
        (approach_target, idx_hi) = self._sync_advance_budget(psi_idx)
        if not self._gate_open:
            if self._idx_f < float(self._gate_idx):
                self._idx_f = float(min(float(self._gate_idx), approach_target, idx_hi))
            if self._idx_f >= float(self._gate_idx):
                self._idx_f = float(self._gate_idx)
                cond = self._gate_condition(o)
                if cond:
                    _g = o.get('grasped')
                    self._gate_open_ego_grasped = None if _g is None else bool(_g)
                    self._gate_open = True
                    self._gate_opened_t = int(self._t)
                    self._psi_gate_observed = float(self._psi)
                    self._psi_gate = float(self._psi)
                    if self._use_paired_lift_origin():
                        self._psi_gate = float(self._gate_idx) / float(max(n1, 1))
                    ev.append(self._event('L1a', {'psi': round(self._psi, 4), 'gate_idx': int(self._gate_idx)}, 'gate_open__partner_grasp_observed', {'gate_wait_frames': int(self._gate_wait_frames), 'gate_source': self._gate_source, 'gate_cond_source': self._gate_cond_source, 'psi_gate': round(float(self._psi_gate), 4), 'lift_rows': int(n1 - self._gate_idx), 'gate_open_ego_grasped': self._gate_open_ego_grasped}))
                else:
                    if self._gate_wait_frames == 0:
                        ev.append(self._event('L1a', {'psi': round(self._psi, 4), 'gate_idx': int(self._gate_idx)}, 'gate_reached__hold_pre_lift', {'gate_source': self._gate_source}))
                    self._gate_wait_frames += 1
        if self._gate_open:
            g = float(self._gate_idx)
            psi_g = float(self._psi_gate if self._psi_gate is not None else 0.0)
            remainder = 1.0 - psi_g
            psi_obs = float(self._psi_gate_observed if self._psi_gate_observed is not None else psi_g)
            if self._lift_map_degenerate(psi_obs):
                target = self._idx_f + self._nominal_step
            else:
                frac = float(np.clip((self._psi - psi_g) / remainder, 0.0, 1.0))
                target = g + frac * (float(n1) - g)
            target = float(np.clip(target, g, float(n1)))
            self._idx_f = float(max(self._idx_f, min(target, idx_hi)))
        return ev

    def _derive_goal(self, o):
        """Current ego goal pose7, derived from LIVE state and from the contact point the ego is actually holding / heading for."""
        cps = o.get('contact_points') or []
        if self._lift_latched:
            tcp = np.asarray(o['left_tcp'], dtype=float).copy()
            tcp[2] = float(self.task_spec.get('lift_height', tcp[2] + 0.14))
            return tcp
        idx = self._held_idx if self._held_idx is not None else self._ego_target_idx
        if idx is None or not 0 <= int(idx) < len(cps):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3569')
        return self._grasp_pose_for(o, int(idx))

    def _grasp_pose_for(self, o, idx, pre_dis=0.0):
        """Contact-point pose7 -> gripper goal pose7."""
        cps = o.get('contact_points') or []
        if not 0 <= idx < len(cps):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3583')
        cp = np.asarray(cps[idx], dtype=float)
        R = _quat2mat(cp[3:7])
        Rg = R @ np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        p = cp[:3] + Rg @ np.array([-0.12 - pre_dis, 0.0, 0.0])
        return np.concatenate([p, _mat2quat(Rg)])

    def _planner(self):
        if self.plan_fn is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3595')
        return self.env.robot if self.env is not None else None

    def _coupled_zone(self, o, goal=None):
        """Is this plan a coupled-phase plan?."""
        cfg = self.cfg
        if bool(o.get('grasped', False)) or self._lift_latched:
            return True
        op = o.get('object_pose', None)
        if op is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3618')
        opos = _pos(op)
        if float(np.linalg.norm(_pos(o['left_tcp']) - opos)) < cfg.coupled_radius:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3621')
        return goal is not None and float(np.linalg.norm(_pos(goal) - opos)) < cfg.coupled_radius

    def _margin(self, o, goal=None, relax=1.0):
        """Obstacle inflation for one plan call."""
        cfg = self.cfg
        m = cfg.margin_coupled if self._coupled_zone(o, goal) else cfg.margin_free
        return float(max(cfg.margin_floor, m * float(relax)))

    def _partner_swept_pcd(self, o):
        """Point cloud of the partner arm's swept volume over horizon_H."""
        cfg = self.cfg
        pts = []
        qr = np.asarray(o['right_qpos'], dtype=float).reshape(-1)[:6]
        qdot = np.asarray(self._right_qdot, dtype=float).reshape(-1)[:6]
        if qdot.size != 6:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3657')
        moving = float(np.linalg.norm(qdot)) > 0.001
        taus = [0.0] if not moving else list(np.linspace(0.0, cfg.horizon_H, max(1, cfg.n_extrap_samples)))
        for tau in taus:
            q = qr + qdot * tau
            origins = self._partner_link_origins(q, o, tau)
            for c in origins:
                pts.append(self._cube(c, cfg.link_cube_half))
        if not pts:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3667')
        pcd = np.concatenate(pts, axis=0)
        op = o.get('object_pose', None)
        if op is not None:
            keep = np.linalg.norm(pcd - _pos(op)[None, :], axis=1) > cfg.object_exclusion_radius
            pcd = pcd[keep]
        return pcd if len(pcd) else None

    def _partner_link_origins(self, right_q6, o, tau):
        """FK over the actual partner links in the ego planner's articulation model."""
        self._ensure_fk()
        if self._fk_maps is not None:
            (pin, link_ids, jnt_ids, q_order, entity) = self._fk_maps
            q = np.asarray(entity.get_qpos(), dtype=float)[q_order].copy()
            for (k, ji) in enumerate(jnt_ids):
                if k < len(right_q6):
                    q[ji] = right_q6[k]
            pin.compute_forward_kinematics(q)
            root = entity.get_root_pose().to_transformation_matrix()
            out = []
            for li in link_ids:
                pose = pin.get_link_pose(li)
                p = pose.p if hasattr(pose, 'p') else np.asarray(pose)[:3]
                out.append(root[:3, :3] @ np.asarray(p, dtype=float) + root[:3, 3])
            return out

    def _ensure_fk(self):
        if self._fk_ready:
            return
        self._fk_ready = True
        robot = self.env.robot if self.env is not None else None
        planner = robot.left_planner.planner if robot is not None else None
        if planner is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3713')
        links = list(planner.user_link_names)
        joints = list(planner.user_joint_names)
        entity = robot.right_entity
        active = [j.get_name() for j in entity.get_active_joints()]
        names = list(robot.right_arm_joints_name)
        if len(names) != ARM_DOF or any((n not in joints for n in names)):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3721')
        partner_links = {j.child_link.get_name() for j in robot.right_arm_joints}
        all_links = list(entity.get_links())
        changed = True
        while changed:
            changed = False
            for link in all_links:
                parent = link.get_parent()
                name = link.get_name()
                if parent is not None and parent.get_name() in partner_links and (name not in partner_links):
                    partner_links.add(name)
                    changed = True
        link_ids = [i for (i, name) in enumerate(links) if name in partner_links]
        if not link_ids:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3737')
        self._fk_maps = (planner.pinocchio_model, link_ids, [joints.index(n) for n in names], [active.index(n) for n in joints], entity)

    @staticmethod
    def _cube(center, half, k=3):
        g = np.linspace(-half, half, k)
        d = np.array([[a, b, c] for a in g for b in g for c in g])
        return np.asarray(center, dtype=float)[None, :] + d

    def _plan(self, o, goal_pose7, tag='', margin=None):
        """Plan the ego arm to `goal_pose7` with the partner inserted as an obstacle."""
        if goal_pose7 is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3763')
        cfg = self.cfg
        now_q = np.asarray(o['left_qpos'], dtype=float)
        margin = self._margin(o, goal=goal_pose7) if margin is None else float(margin)
        self._last_plan_backend = None
        if self.plan_fn is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3770')
        robot = self._planner()
        if robot is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3779')
        arm_q = now_q.reshape(-1)[:6]
        pcd = self._partner_swept_pcd(o)
        partner_aware = False
        if pcd is not None:
            robot.left_planner.update_point_cloud(pcd, resolution=margin)
            if cfg.partner_cloud_link_mask:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3800')
            partner_aware = True
            chk = self._collision_checker(o)
            if chk is not None and (not chk(arm_q)):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3820')
        (best, best_cost, best_backend, _best_clock) = (None, np.inf, None, None)
        try:
            for _ in range(max(1, cfg.plan_candidates)):
                res = robot.left_plan_path(np.asarray(goal_pose7, dtype=float), last_qpos=arm_q)
                if not isinstance(res, dict) or res.get('status') != 'Success':
                    continue
                pos = np.asarray(res['position'], dtype=float)
                if cfg.native_plan_clock:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3845')
                cost = float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1))) if len(pos) > 1 else 0.0
                if cost < best_cost:
                    (best, best_cost) = (pos, cost)
                    best_backend = res.get('planner', 'primary')
            self._last_plan_backend = best_backend
            if best is not None and (not cfg.native_plan_clock):
                best = self._shortcut(best, o)
        finally:
            robot.left_planner.clear_point_cloud()
        if best is None:
            return None
        if not partner_aware or str(best_backend or '').startswith('curobo'):
            self._plans_not_partner_aware += 1
        if not cfg.native_plan_clock:
            best = self._smooth(best)
        action_path = self._as_action_path(best, now_q)
        if cfg.native_plan_clock:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3895')
        return action_path

    def _as_action_path(self, arm_path, now_q):
        """(M,6) arm path -> (M,7) action path, carrying the current gripper command forward."""
        p = np.asarray(arm_path, dtype=float)
        if p.ndim == 1:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3902')
        if p.shape[1] >= 7:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3904')
        grip = np.full((len(p), 1), float(now_q[6]) if len(now_q) > 6 else self._gripper_cmd)
        return np.concatenate([p[:, :6], grip], axis=1)

    def _shortcut(self, path, o=None):
        """Deterministic greedy shortcut."""
        p = np.asarray(path, dtype=float)
        if len(p) < 3:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:3913')
        check = self._collision_checker(o)
        if check is None:
            return p

    def _collision_checker(self, o=None):
        """Collision predicate over the ego arm's 6 joints."""
        robot = self.env.robot if self.env is not None else None
        planner = robot.left_planner.planner if robot is not None else None
        if planner is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4002')
        joints = list(planner.user_joint_names)
        native = self.cfg.native_plan_clock
        left_names = list(robot.left_arm_joints_name) if native else [f'fl_joint{i}' for i in range(1, 7)]
        idx = [joints.index(name) for name in left_names if name in joints]
        if len(idx) != ARM_DOF:
            return None

    def _smooth(self, path):
        """Fixed-window moving average, endpoints preserved."""
        p = np.asarray(path, dtype=float)
        w = int(self.cfg.smooth_window)
        if len(p) <= 2 or w < 2:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4047')
        out = p.copy()
        h = w // 2
        for i in range(1, len(p) - 1):
            (lo, hi) = (max(0, i - h), min(len(p), i + h + 1))
            out[i] = p[lo:hi].mean(axis=0)
        return out

    def _event(self, layer, trigger, decision, detail=None):
        if layer not in LAYERS:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4061')
        return {'t': int(self._t), 'layer': layer, 'trigger': dict(trigger), 'decision': str(decision), 'detail': dict(detail or {}), 'rules_version': self.rules_version}

    def _trace_extra(self):
        """v3.9.18 hook."""
        return {}

    def summary(self):
        """Compact per-episode summary for the metadata record."""
        by_layer = {}
        for e in self.events:
            by_layer[e['layer']] = by_layer.get(e['layer'], 0) + 1
        return {'rules_version': self.rules_version, 'final_mode': self._mode, **({'native_plan_clock': True, 'native_collision_rejections': self._native_plan_rejections} if self.cfg.native_plan_clock else {}), 'psi_final': round(float(self._psi), 4), 'max_deviation': round(float(max(self.traces['deviation'])), 4) if self.traces['deviation'] else 0.0, 'max_stall': int(max(self.traces['stall_counter'])) if self.traces['stall_counter'] else 0, 'events_by_layer': by_layer, 'death_declared': bool(self._death_declared), 'held_contact_idx': None if self._held_idx is None else int(self._held_idx), 'ego_target_idx': None if self._ego_target_idx is None else int(self._ego_target_idx), 'progress_source': self._progress_source, 'match_space': self._match_space, 'match_idx_final': int(self._match_idx), 'partner_path_len': None if self._ref_right is None else len(self._ref_right), 'max_match_resid': round(float(max(self.traces['match_resid'])), 4) if self.traces['match_resid'] else 0.0, 'match_window_saturations': int(self._match_saturations), 'sync_class': getattr(self, '_sync_class', None), 'gate_idx': int(self._gate_idx), 'gate_source': self._gate_source, 'gate_rest_idx': None if getattr(self, '_gate_rest_idx', None) is None else int(self._gate_rest_idx), 'gate_onset_idx': None if self._gate_onset_idx is None else int(self._gate_onset_idx), 'gate_geom_idx': None if self._gate_geom_idx is None else int(self._gate_geom_idx), 'gate_lift_onset_idx': None if getattr(self, '_gate_lift_onset_idx', None) is None else int(self._gate_lift_onset_idx), 'gate_lift_floor': None if getattr(self, '_gate_lift_floor', None) is None else int(self._gate_lift_floor), 'gate_grasp_floor': None if getattr(self, '_gate_grasp_floor', None) is None else int(self._gate_grasp_floor), 'lift_rows': None if self._N < 1 else int(self._N - 1 - self._gate_idx), 'psi_gate': None if getattr(self, '_psi_gate', None) is None else round(float(self._psi_gate), 4), 'joint_envelope_max': None if getattr(self, '_joint_env', None) is None else round(float(np.max(self._joint_env)), 5), 'joint_speed_margin': float(self.cfg.joint_speed_margin), 'hard_speed_margin': float(getattr(self.cfg, 'hard_speed_margin', 1.5)), 'speed_cap_binds': int(getattr(self, '_speed_cap_binds', 0)), 'index_slew_cap': float(self._index_slew_cap()), 'gate_opened_t': None if self._gate_opened_t is None else int(self._gate_opened_t), 'gate_wait_frames': int(self._gate_wait_frames), 'l0_suppressed_in_window': int(getattr(self, '_l0_suppressed_in_window', 0)), 'grip_close_engagements': int(getattr(self, '_grip_engagements', 0)), 'grip_offset_final': round(float(getattr(self, '_grip_offset', 0.0)), 4), 'grip_force_observed': bool(getattr(self, '_grip_force_obs_ever', False)), 'nominal_step': float(self._nominal_step), 'ref_index_final': int(self._ref_index()), 'max_ego_block': int(max(self.traces['ego_block'])) if self.traces['ego_block'] else 0, 'plan_attempts': int(self._plan_attempts), 'replan_rounds': int(self._replan_rounds), 'partner_cloud_unusable': int(self._partner_cloud_unusable), 'partner_cloud_self_masks': self._partner_cloud_masks, 'plans_not_partner_aware': int(self._plans_not_partner_aware), 'n_errors': len(self.errors), 'gate_detector_idx': None if getattr(self, '_gate_detector_idx', None) is None else int(self._gate_detector_idx), 'gate_rest_start': None if getattr(self, '_gate_rest_start', None) is None else int(self._gate_rest_start), 'psi_gate_observed': None if getattr(self, '_psi_gate_observed', None) is None else round(float(self._psi_gate_observed), 4), 'gate_open_ego_grasped': getattr(self, '_gate_open_ego_grasped', None), 'gate_rest_walk': getattr(self, '_gate_rest_walk', None)}

class CoupledStrategy(EgoStrategyBase):
    """Two arms jointly manipulate one shared object --- the implemented task class."""
    sync_class = 'coupled'

    def _gate_condition(self, o):
        if os.environ.get('W2_COUPLED_BOTHCONTACT_EXIT') == '1':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4244')
        return super()._gate_condition(o)

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self._match_right_aperture = None
        if self._ref is not None and os.environ.get('W2_COUPLED_MEASURED_APERTURE_MATCH') == '1':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4255')
        self._native_grasp_rest = None
        if self._ref is not None and os.environ.get('W2_COUPLED_NATIVE_GRASP_REST') == '1':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4262')
        self.rules_version = RULES_VERSION
        self._approach_clock = None
        self._execution_clock = 'coupled'
        if self.cfg.coupled_recorded_approach and self._ref is not None:
            self.rules_version = RULES_VERSION + '+recorded-approach-probe1'
            (self._T, source) = self._build_row_clock()
            if source != 'recorded':
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4290')
            self._approach_clock = source
            self._joint_env = self._own_clock_joint_envelope()
        if self.cfg.coupled_paired_lift:
            self.rules_version += '+paired-lift-probe1'
        self._contact_barrier = None
        self._contact_barrier_released = False
        if self.cfg.coupled_contact_barrier and self._ref is not None:
            rec = self._ref_object_record or {}
            touches = rec.get('touch_l', [])
            primary = rec.get('primary_idx')
            first = next((i for (i, row) in enumerate(touches) if row and primary in row), None)
            if not self._rows_shared or first is None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4304')
            self._contact_barrier = max(0, first - 1)
            self.rules_version += '+contact-barrier-probe1'

    def _use_paired_lift_origin(self):
        if self.cfg.coupled_paired_lift:
            return self._rows_shared and self._gate_rest_start is not None and (not self._lift_map_degenerate(self._psi))

    def _sync_advance_budget(self, psi_idx):
        (target, ceiling) = super()._sync_advance_budget(psi_idx)
        self._execution_clock = 'coupled'
        if self._approach_clock and (not self._gate_open) and (self._idx_f < self._gate_idx):
            own = own_clock_target(self._T, self._idx_f)
            (target, ceiling) = (max(own, psi_idx), max(own, ceiling))
            self._execution_clock = 'recorded'
        if self._contact_barrier is not None and (not self._contact_barrier_released):
            if psi_idx >= self._contact_barrier:
                self._contact_barrier_released = True
            else:
                target = min(target, float(self._contact_barrier))
        if os.environ.get('W2_COUPLED_PARTNER_BOUND_APPROACH') == '1' and (not self._gate_open) and (self._idx_f < self._gate_idx):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4332')
        return (target, ceiling)

    def _trace_extra(self):
        extra = super()._trace_extra()
        if self.cfg.coupled_recorded_approach:
            extra.update(execution_clock=self._execution_clock, approach_revision='recorded-approach-probe1')
        if self.cfg.coupled_paired_lift:
            extra.update(lift_revision='paired-lift-probe1')
        if self.cfg.coupled_contact_barrier:
            extra.update(contact_barrier=self._contact_barrier, contact_barrier_released=self._contact_barrier_released)
            if self._contact_barrier is not None and (not self._contact_barrier_released) and (self._idx_f >= self._contact_barrier) and (self._idx_f_tick_start == self._idx_f):
                extra['segment'] = 'contact_wait'
        if self._match_right_aperture is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4361')
        if os.environ.get('W2_COUPLED_PARTNER_BOUND_APPROACH') == '1':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4363')
        if self._native_grasp_rest is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4365')
        return extra

@dataclass(frozen=True)
class DepGate:
    """One dependency gate of the ego's own reference (reset-time, prior artefacts only)."""
    a: int
    b: int
    obj: int
    obj_label: str | None
    rel: str
    custody: bool
    release_next: bool
    x_ref: tuple | None
    kind: str
    recorded_hold: float
    yardstick: float | None
    clean_ready_row: int | None
    clean_lead: float | None
    objs: tuple = ()
    x_refs: tuple = ()
    open_min: float | None = None
    open_channel: str | None = None
    preshape: bool = False
    target_region: tuple | None = None

def gate_members(g):
    """(obj, x_ref) pairs a gate's formula conjoins."""
    get = g.get if isinstance(g, dict) else lambda k, d=None: getattr(g, k, d)
    (objs, refs) = (tuple(get('objs', ()) or ()), tuple(get('x_refs', ()) or ()))
    if objs:
        return [(int(o), None if r is None else tuple(r)) for (o, r) in zip(objs, refs or (None,) * len(objs))]

@dataclass
class GateRun:
    """One gate's runtime record (per episode)."""
    arrival_t: int | None = None
    arrival_clock: float | None = None
    nominal_t: int | None = None
    opened_t: int | None = None
    wait_frames: int = 0
    cond_source: str | None = None
    hold_vs_recorded: float | None = None

def give_gate_rows(ref, T):
    """Give-gate rows on an ego reference (v3.9.1's class detector, verbatim, as a function)."""
    ref = np.asarray(ref, dtype=float)
    g = ref[:, 6]
    arm = ref[:, :ARM_DOF]
    drive = ref[:, :ARM_DOF + 1]
    (n, T) = (len(ref), np.asarray(T, dtype=float))
    (g_min, g_max) = (float(np.min(g)), float(np.max(g)))
    span = g_max - g_min
    if span <= 1e-09:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4493')
    closed = g <= g_min + GATE_GRIP_OPEN_TOL_FRAC * span
    rise = g_min + GATE_GRIP_CLOSING_FRAC * span
    open_lvl = g_max - GATE_GRIP_OPEN_TOL_FRAC * span
    gates = []
    i = 0
    while i < n:
        if not closed[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and closed[j + 1]:
            j += 1
        k = j + 1
        while k < n and (not closed[k]) and (g[k] <= rise):
            k += 1
        if k < n and (not closed[k]):
            hold = g[i:j + 1]
            b = a = i + int(np.flatnonzero(hold == np.min(hold))[-1])
            while a > 0 and np.array_equal(drive[a - 1], drive[b]):
                a -= 1
            e = b
            while e + 1 < n and g[e + 1] >= g[e]:
                e += 1
                if g[e] >= open_lvl:
                    break
            grip_only = bool(np.all(arm[b:e + 1] == arm[b]))
            if grip_only and float(T[b] - T[a]) >= float(T[e] - T[b]):
                gates.append((int(a), int(b)))
        i = j + 1
    return gates

def own_gripper_yardstick(g, T):
    """D."""
    g = np.asarray(g, dtype=float)
    T = np.asarray(T, dtype=float)
    (g_min, g_max) = (float(np.min(g)), float(np.max(g)))
    span = g_max - g_min
    if span <= 1e-09:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4537')
    band = np.where(g <= g_min + GATE_GRIP_OPEN_TOL_FRAC * span, -1, np.where(g >= g_max - GATE_GRIP_OPEN_TOL_FRAC * span, 1, 0))
    (best, last_row, last_band) = (None, None, 0)
    for r in range(len(g)):
        if band[r] == 0:
            continue
        if last_band != 0 and band[r] != last_band:
            d = float(T[r] - T[last_row])
            best = d if best is None else min(best, d)
        (last_row, last_band) = (r, int(band[r]))
    return best
_DEP_KINDS = {('touch', False): 'approach', ('clear', True): 'withdraw', ('clear', False): 'precede'}
_GATE_EVENTS = {'give': ('gate_reached__hold_pre_release', 'gate_open__partner_grasp_seated'), 'approach': ('gate_reached__wait_presented', 'gate_open__partner_presented'), 'withdraw': ('gate_reached__hold_pre_withdraw', 'gate_open__partner_released'), 'precede': ('gate_reached__wait_placed', 'gate_open__partner_placed'), 'clear_path': ('gate_reached__wait_path_clear', 'gate_open__partner_arm_clear')}

def _record_rows(rec, n):
    """Validate the clean object record against the reference length and return its per-row columns (sets of object indices, pose arrays)."""
    poses = np.asarray(rec['object_poses'], dtype=float)
    cols = {k: [frozenset((int(x) for x in (() if row is None else row))) for row in rec[k]] for k in ('touch_r', 'custody_l')}
    if poses.ndim != 3 or poses.shape[0] != n or poses.shape[2] < 3 or any((len(v) != n for v in cols.values())):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4577')
    (pinch, force) = (rec.get('pinch_r_primary'), rec.get('pinch_force_r_primary'))
    ok = pinch is not None and force is not None and (len(pinch) == n) and (len(force) == n)
    ap = rec.get('aperture_r')
    ap = np.asarray([np.nan if v is None else float(v) for v in ap], dtype=float) if ap is not None else None
    if ap is not None and (len(ap) != n or not np.all(np.isfinite(ap))):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4587')
    per_object_force = {}
    for side in ('r', 'l'):
        value = rec.get(f'pinch_force_{side}_objects')
        if value is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4592')
        per_object_force[f'force_{side}_objects'] = value
    region = rec.get('receiver_disposal_region')
    if region is not None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4598')
    return {'poses': poses, **cols, 'pinch': pinch if ok else None, 'force': force if ok else None, 'aperture': ap, 'target_region': region, 'supported': rec.get('supported_objs'), **per_object_force}

def _record_formula(rows, r, x, rel, custody, release_next, x_ref, f_hi, eps, open_ok=True, target_region=None):
    """The gate formula evaluated on row r of the clean record (the witness)."""
    touch = x in rows['touch_r'][r]
    if touch != (rel == 'touch'):
        return False
    if rel == 'clear' and (not open_ok):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4624')
    if custody:
        if x not in rows['custody_l'][r]:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4627')
    else:
        p = rows['poses'][r, x, :3]
        if not (np.all(np.isfinite(p)) and float(np.linalg.norm(p - np.asarray(x_ref))) <= eps):
            return False
    if release_next:
        if rows.get('force_r_objects') is not None and rows.get('force_l_objects') is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4638')
        f = rows['force'][r]
        return bool(rows['pinch'][r]) and f is not None and (float(f) >= f_hi)
    return True

def _empty_hand_preshape(ref, rec, start):
    """Recognize a free-space partial close immediately before arm motion."""
    touch = rec.get('touch_l') if isinstance(rec, dict) else None
    if touch is None or len(touch) != len(ref):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4652')
    end = start
    while end + 1 < len(ref) and np.array_equal(ref[end + 1, :ARM_DOF], ref[start, :ARM_DOF]):
        end += 1
    if end + 1 == len(ref):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4657')
    grip = ref[:, ARM_DOF]
    (low, high) = (float(np.min(grip)), float(np.max(grip)))
    margin = GATE_GRIP_OPEN_TOL_FRAC * (high - low)
    return bool(grip[start] >= high - margin and low + margin < grip[end] < high - margin and np.all(np.diff(grip[start:end + 1]) <= 0) and all((row is not None and len(row) == 0 for row in touch[start:end + 1])))

def dependency_gates(ref, T, right_grip, rec=None, primary=0, *, grip_force_hi=None, eps=None):
    """v3.9.2 (T1)."""
    f_hi = float(EgoConfig.grip_force_hi if grip_force_hi is None else grip_force_hi)
    eps = float(EgoConfig.eps_deviation if eps is None else eps)
    ref = np.asarray(ref, dtype=float)
    T = np.asarray(T, dtype=float).reshape(-1)
    audit = {'yardstick': None, 'runs': 0, 'admitted': 0, 'errors': [], 'notes': []}
    if ref.ndim != 2 or ref.shape[1] < ARM_DOF + 1 or len(ref) < 2 or (len(T) != len(ref)):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4700')
    n = len(ref)
    gives = set(give_gate_rows(ref, T))
    g = ref[:, ARM_DOF]
    D = own_gripper_yardstick(g, T)
    audit['yardstick'] = D
    drive = ref[:, :ARM_DOF + 1]
    cands = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and np.array_equal(drive[j + 1], drive[i]):
            j += 1
        (a, b, i) = (i, j, j + 1)
        if b >= n - 1:
            continue
        audit['runs'] += 1
        if (a, b) in gives:
            cands.append((a, b, True))
            continue
        if D is None or float(T[b] - T[a]) < D:
            continue
        if np.array_equal(ref[b + 1, :ARM_DOF], ref[b, :ARM_DOF]) and (not _empty_hand_preshape(ref, rec, b)):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4723')
        cands.append((a, b, False))
    audit['admitted'] = len(cands)
    if not cands:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4730')
    rows = None if rec is None else _record_rows(rec, n)
    labels = None if rec is None else rec.get('labels')
    (g_min, g_max) = (float(np.min(g)), float(np.max(g)))
    span = g_max - g_min
    rg = None
    if any((not c[2] for c in cands)):
        if right_grip is None or rows is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4738')
        rg = np.asarray(right_grip, dtype=float).reshape(-1)
        if len(rg) != n or not np.all(np.isfinite(rg)):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4744')
    gates = []
    for (a, b, is_give) in cands:
        target_region = None
        (open_min, open_channel, open_col) = (None, None, None)
        if is_give:
            (rel, custody, release_next, x_ref) = ('touch', True, True, None)
            xs = rows['touch_r'][b]
            if len(xs) != 1:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4756')
            x = next(iter(xs))
            if x != int(primary) and (rows.get('force_r_objects') is None or rows.get('force_l_objects') is None):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4759')
        else:
            if span <= 1e-09:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4765')
            if g[a] <= g_min + GATE_GRIP_OPEN_TOL_FRAC * span:
                closed = True
            else:
                closed = False
            (r_min, r_max) = (float(np.min(rg)), float(np.max(rg)))
            r_span = r_max - r_min
            if r_span > 1e-09 and rg[b] <= r_min + GATE_GRIP_CLOSING_FRAC * r_span:
                rel = 'touch'
            else:
                rel = 'clear'
                ap = rows['aperture']
                ap_span = None if ap is None else float(np.max(ap) - np.min(ap))
                (open_channel, open_col) = ('aperture', ap)
                open_min = float(ap[b] - GATE_GRIP_OPEN_TOL_FRAC * ap_span)
            xs = rows['touch_r'][b] if rel == 'touch' else frozenset().union(*rows['touch_r'][a:b + 1])
            if len(xs) == 0 or (len(xs) > 1 and (rel != 'clear' or closed)):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4793')
            objs = tuple(sorted((int(v) for v in xs)))
            x = objs[0]
            custody = bool(closed and x in rows['custody_l'][b])
            if closed != bool(rows['custody_l'][b]):
                audit['errors'].append(f"run ({a}, {b}): ego band {('closed' if closed else 'open')} but recorded custody {sorted(rows['custody_l'][b])}")
            if rel == 'touch' and custody:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4806')
            release_next = False
            x_ref = None if custody else tuple((float(v) for v in rows['poses'][b, x, :3]))
        if is_give:
            (objs, x_refs) = ((int(x),), (None,))
        else:
            x_refs = tuple((None if custody else tuple((float(v) for v in rows['poses'][b, o, :3])) for o in objs))
            if rel == 'clear' and (not custody) and (rows.get('target_region') is not None):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4817')
        ready = None
        truth = [all((_record_formula(rows, r, o, rel, custody, release_next, xr, f_hi, eps, open_ok=open_min is None or float(open_col[r]) >= open_min, target_region=target_region) for (o, xr) in zip(objs, x_refs))) for r in range(a, b + 1)]
        if truth[0] or not truth[-1]:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4847')
        ready = a + truth.index(True)
        kind = 'give' if release_next else _DEP_KINDS[rel, custody]
        labs = [labels[o] for o in objs if isinstance(labels, (list, tuple)) and 0 <= o < len(labels)]
        lab = '+'.join((str(v) for v in labs)) if labs else None
        gates.append(DepGate(a=int(a), b=int(b), obj=int(x), obj_label=None if lab is None else str(lab), rel=rel, custody=bool(custody), release_next=bool(release_next), x_ref=x_ref, kind=kind, recorded_hold=float(T[b] - T[a]), yardstick=D, clean_ready_row=ready, clean_lead=None if ready is None else float(T[b] - T[ready]), objs=tuple((int(o) for o in objs)), x_refs=x_refs, open_min=open_min, open_channel=open_channel, target_region=target_region, preshape=bool(not release_next and _empty_hand_preshape(ref, rec, b))))
    return (tuple(sorted(gates, key=lambda d: d.a)), audit)
GRID_CELLS_MAX = 64
_OFFSETS27 = np.array(sorted([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], key=lambda o: (abs(o[0]) + abs(o[1]) + abs(o[2]), o)), dtype=np.int64)

def arm_rest_segments(ref):
    """The ego reference's rest boundaries and the sub-motion each one starts -> [(s, e)]."""
    arm = np.asarray(ref, dtype=float)
    if arm.ndim != 2 or len(arm) < 2:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4912')
    n = len(arm)
    arm = arm[:, :ARM_DOF]
    same = np.all(arm[1:] == arm[:-1], axis=1)
    (runs, i) = ([], 0)
    while i < n:
        j = i
        while j < n - 1 and same[j]:
            j += 1
        if j > i:
            runs.append((i, j))
        i = j + 1
    starts = ([0] if not same[0] else []) + [j for (_, j) in runs if j < n - 1]
    return [(int(s), int(next((a for (a, _) in runs if a > s), n - 1))) for s in starts]

def _quat2mat_batch(q) -> np.ndarray:
    """(n, 4) wxyz quaternions -> (n, 3, 3) rotation matrices (`_quat2mat`, vectorised)."""
    q = np.asarray(q, dtype=float).reshape(-1, 4)
    (w, x, y, z) = q.T
    nn = w * w + x * x + y * y + z * z
    s = np.where(nn < 1e-12, 0.0, 2.0 / np.where(nn < 1e-12, 1.0, nn))
    r = np.empty((len(q), 3, 3), dtype=float)
    (r[:, 0, 0], r[:, 0, 1], r[:, 0, 2]) = (1 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y))
    (r[:, 1, 0], r[:, 1, 1], r[:, 1, 2]) = (s * (x * y + w * z), 1 - s * (x * x + z * z), s * (y * z - w * x))
    (r[:, 2, 0], r[:, 2, 1], r[:, 2, 2]) = (s * (x * z - w * y), s * (y * z + w * x), 1 - s * (x * x + y * y))
    return r

def arm_body_model(samples, names):
    """One arm's body."""
    (pts, start, count, ctr, rad) = ([], [], [], [], [])
    n_pts = 0
    for nm in names:
        p = None if samples is None else samples.get(nm)
        p = None if p is None else np.asarray(p, dtype=float).reshape(-1, 3)
        if p is None or len(p) == 0 or (not np.all(np.isfinite(p))):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4955')
        c = 0.5 * (p.min(axis=0) + p.max(axis=0)) if len(p) else np.zeros(3)
        start.append(n_pts)
        count.append(len(p))
        ctr.append(c)
        rad.append(float(np.sqrt(((p - c) ** 2).sum(-1)).max()) if len(p) else 0.0)
        pts.append(p)
        n_pts += len(p)
    return {'names': tuple(names), 'pts': np.concatenate(pts) if pts else np.zeros((0, 3)), 'start': np.asarray(start, dtype=np.int64), 'count': np.asarray(count, dtype=np.int64), 'ctr': np.asarray(ctr, dtype=float).reshape(-1, 3), 'rad': np.asarray(rad, dtype=float), 'n_points': int(n_pts)}

def body_points(model, poses7):
    """The body of `model` placed by one pose row."""
    if model is None or poses7 is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4980')
    p = np.asarray(poses7, dtype=float)
    if p.shape != (len(model['names']), 7) or not np.all(np.isfinite(p)):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:4983')
    r = _quat2mat_batch(p[:, 3:7])
    t = p[:, :3]
    return {'model': model, 'rot': r, 't': t, 'ctr': np.einsum('lij,lj->li', r, model['ctr']) + t}

def body_distances(bodies, b, cap, stop_below=None) -> np.ndarray:
    """min(D(A_i, B), cap) for every placed body A_i of `bodies` (one model) against one placed body B."""
    cap = float(cap)
    out = np.full(len(bodies), cap)
    idx = [i for (i, a) in enumerate(bodies) if a is not None]
    if b is None or not idx or (not cap > 0.0):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5011')
    (ma, mb) = (bodies[idx[0]]['model'], b['model'])
    (va, vb) = (ma['count'] > 0, mb['count'] > 0)
    if not va.any() or not vb.any():
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5015')
    ca = np.stack([bodies[i]['ctr'] for i in idx])
    gap = np.sqrt(((ca[:, :, None, :] - b['ctr'][None, None, :, :]) ** 2).sum(-1)) - ma['rad'][None, :, None] - mb['rad'][None, None, :]
    near = (gap < cap) & va[None, :, None] & vb[None, None, :]
    if not near.any():
        return out
    la = near.any(axis=2)
    lbs = np.flatnonzero(near.any(axis=(0, 1)))
    bp = np.concatenate([mb['pts'][mb['start'][j]:mb['start'][j] + mb['count'][j]] @ b['rot'][j].T + b['t'][j] for j in lbs])
    lo = bp.min(axis=0)
    c = max(cap, float((bp.max(axis=0) - lo).max()) / GRID_CELLS_MAX)
    ib = np.floor((bp - lo) / c).astype(np.int64) + 2
    dims = ib.max(axis=0) + 3
    lin_b = (ib[:, 0] * dims[1] + ib[:, 1]) * dims[2] + ib[:, 2]
    order = np.argsort(lin_b, kind='stable')
    bs = bp[order]
    cnt = np.bincount(lin_b, minlength=int(np.prod(dims)))
    first = np.cumsum(cnt) - cnt
    occ = (cnt > 0).reshape(tuple(dims))
    dil = np.zeros_like(occ)
    for o in _OFFSETS27:
        dil |= np.roll(occ, tuple(o), axis=(0, 1, 2))
    dil = dil.ravel()
    cells = np.flatnonzero(cnt)
    slot = np.full(len(cnt), -1, dtype=np.int64)
    slot[cells] = np.arange(len(cells))
    box_lo = np.minimum.reduceat(bs, first[cells], axis=0)
    box_hi = np.maximum.reduceat(bs, first[cells], axis=0)
    rot = np.stack([bodies[i]['rot'] for i in idx])
    tra = np.stack([bodies[i]['t'] for i in idx])
    (aps, rows) = ([], [])
    for li in np.flatnonzero(la.any(axis=0)):
        rr = np.flatnonzero(la[:, li])
        p = ma['pts'][ma['start'][li]:ma['start'][li] + ma['count'][li]]
        w = np.einsum('rij,pj->rpi', rot[rr, li], p) + tra[rr, li][:, None, :]
        aps.append(w.reshape(-1, 3))
        rows.append(np.repeat(rr, len(p)))
    (ap, row) = (np.concatenate(aps), np.concatenate(rows))
    ia = np.floor((ap - lo) / c).astype(np.int64) + 2
    keep = np.all((ia >= 1) & (ia <= dims - 2), axis=1)
    (ap, row, ia) = (ap[keep], row[keep], ia[keep])
    lin_a = (ia[:, 0] * dims[1] + ia[:, 1]) * dims[2] + ia[:, 2]
    keep = dil[lin_a]
    (ap, row, lin_a) = (ap[keep], row[keep], lin_a[keep])
    rb = np.full(len(idx), cap * cap)
    stop2 = -1.0 if stop_below is None else float(stop_below) ** 2
    shift = (_OFFSETS27[:, 0] * dims[1] + _OFFSETS27[:, 1]) * dims[2] + _OFFSETS27[:, 2]

    def _sweep(pts, rw, lin):
        for dlt in shift:
            if stop2 > 0.0:
                live = rb[rw] >= stop2
                if not live.all():
                    (pts, rw, lin) = (pts[live], rw[live], lin[live])
            if len(pts) == 0:
                return
            sl = slot[lin + int(dlt)]
            sel = np.flatnonzero(sl >= 0)
            if sel.size == 0:
                continue
            g = np.maximum(np.maximum(box_lo[sl[sel]] - pts[sel], pts[sel] - box_hi[sl[sel]]), 0.0)
            sel = sel[(g * g).sum(-1) < rb[rw[sel]]]
            if sel.size == 0:
                continue
            cell = lin[sel] + int(dlt)
            kk = cnt[cell]
            off = np.cumsum(kk) - kk
            bi = np.repeat(first[cell] - off, kk) + np.arange(int(kk.sum()))
            d2 = ((np.repeat(pts[sel], kk, axis=0) - bs[bi]) ** 2).sum(-1)
            np.minimum.at(rb, rw[sel], np.minimum.reduceat(d2, off))
    _sweep(ap[::8], row[::8], lin_a[::8])
    _sweep(ap, row, lin_a)
    out[np.asarray(idx)] = np.minimum(cap, np.sqrt(rb))
    return out

def body_distance(a, b, cap=None, stop_below=None) -> float:
    """D(A, B) capped (`body_distances` for one body; uncapped when cap is None)."""
    return float(body_distances([a], b, float('inf') if cap is None else cap, stop_below)[0])

def arm_body_models(arm_bodies, n_rows=None):
    """Validate `reference_arm_bodies` ({"names_l", "names_r", "poses_l" (N, nl, 7), "poses_r" (N, nr, 7), "samples" {link."""
    nl = tuple((str(x) for x in arm_bodies['names_l']))
    nr = tuple((str(x) for x in arm_bodies['names_r']))
    pl = np.asarray(arm_bodies['poses_l'], dtype=float)
    pr = np.asarray(arm_bodies['poses_r'], dtype=float)
    samples = arm_bodies['samples']
    if not nl or not nr or pl.ndim != 3 or (pr.ndim != 3) or (pl.shape[1:] != (len(nl), 7)) or (pr.shape[1:] != (len(nr), 7)) or (len(pl) != len(pr)) or (n_rows is not None and len(pl) != int(n_rows)) or (not np.all(np.isfinite(pl))) or (not np.all(np.isfinite(pr))):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5120')
    (ml, mr) = (arm_body_model(samples, nl), arm_body_model(samples, nr))
    if ml['n_points'] == 0 or mr['n_points'] == 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5137')
    return (ml, mr, pl, pr)

@dataclass(frozen=True)
class ClearGate:
    """One clearance stop of the ego's own reference (v3.9.18, kind "clear_path"; reset-time, prior artefacts only)."""
    s: int
    e: int
    thr: tuple
    vacuous: bool
    witness_margin: float | None
    fused_with: int | None
    final_pose_blocks: bool
    digest: str

def _clear_digest(s, e, thr) -> str:
    txt = f'{int(s)},{int(e)},' + ','.join((f'{float(t):.9f}' for t in thr))
    return hashlib.sha1(txt.encode('ascii')).hexdigest()[:16]

def path_clear(cg, ego_body, pn, eps, *, at=None):
    """The clearance formula of stop `cg` against the partner's body NOW -> (open, margin, cond_source)."""
    if cg.vacuous:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5194')
    if pn is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5196')
    s = int(cg.s)
    r0 = s if at is None else int(np.floor(float(at) + 0.5))
    lo = float(s) if at is None else float(at)
    ks = [s + j for (j, th) in enumerate(cg.thr) if th > 0.0 and s + j > lo and (s + j != r0)]
    if not ks:
        return (True, float('inf'), 'partner_arm_clear')
    d = body_distances([ego_body(r0)] + [ego_body(k) for k in ks], pn, float(eps))
    (d_s, dk) = (float(d[0]), d[1:])
    th = np.asarray([cg.thr[k - s] for k in ks], dtype=float)
    appr = dk < d_s
    mg = float((dk[appr] - th[appr]).min()) if appr.any() else float('inf')
    if bool(np.any(appr & (dk < th))):
        return (False, mg, 'partner_arm_in_path')
    return (True, mg, 'partner_arm_clear')

def clearance_gates(ref, arm_bodies, eps=None, dep_gates=()):
    """v3.9.18."""
    eps = float(EgoConfig.eps_deviation if eps is None else eps)
    ref = np.asarray(ref, dtype=float)
    n = len(ref)
    (ml, mr, pl, pr) = arm_body_models(arm_bodies, n_rows=n)
    cap = 2.0 * eps
    cache: dict = {}

    def ego(k):
        if k not in cache:
            cache[k] = body_points(ml, pl[k])
        return cache[k]
    get = lambda g, k: g[k] if isinstance(g, dict) else getattr(g, k)
    fused = {int(get(g, 'b')): i for (i, g) in enumerate(dep_gates or ()) if not get(g, 'release_next')}
    arrivals = {int(get(g, 'a')) for g in dep_gates or ()}
    segments = arm_rest_segments(ref)
    starts = {s for (s, _) in segments}
    for b in fused.keys() - starts:
        following = next((s for (s, _) in segments if s > b), None)
        if following is not None and np.all(ref[b:following + 1, :ARM_DOF] == ref[b, :ARM_DOF]):
            segments.append((b, following))
    p_end = body_points(mr, pr[n - 1])
    out = []
    for (s, e) in sorted(segments):
        if s in arrivals:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5262')
        ks = list(range(s, e + 1))
        body = [ego(k) for k in ks]
        w = body_distances(body, body_points(mr, pr[s]), cap, stop_below=eps)
        d_ref = w.copy()
        groups: dict = {}
        for (j, k) in enumerate(ks):
            if w[j] >= eps and (not np.array_equal(pr[k], pr[s])):
                groups.setdefault(pr[k].tobytes(), []).append(j)
        for js in groups.values():
            d_ref[js] = body_distances([body[j] for j in js], body_points(mr, pr[ks[js[0]]]), cap, stop_below=eps)
        thr = [float(v) for v in np.maximum(0.0, np.minimum(eps, np.minimum(d_ref, w) - eps))]
        wit = [float(w[j] - t) for (j, t) in enumerate(thr) if t > 0.0]
        vac = not wit
        cg = ClearGate(s=int(s), e=int(e), thr=tuple(thr), vacuous=bool(vac), witness_margin=None if vac else min(wit), fused_with=fused.get(int(s)), final_pose_blocks=False, digest=_clear_digest(s, e, thr))
        if not vac and (not path_clear(cg, ego, body_points(mr, pr[s]), eps)[0]):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5288')
        fpb = bool(not vac and (not path_clear(cg, ego, p_end, eps)[0]))
        out.append(replace(cg, final_pose_blocks=fpb))
        cache.clear()
    missing = [i for (b, i) in fused.items() if b not in {c.s for c in out}]
    if missing:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5294')
    audit = {'stops': len(out), 'vacuous': sum((1 for c in out if c.vacuous)), 'fused': sum((1 for c in out if c.fused_with is not None)), 'standalone': sum((1 for c in out if c.fused_with is None and (not c.vacuous))), 'final_pose_blocks': sum((1 for c in out if c.final_pose_blocks)), 'eps': eps, 'points_l': ml['n_points'], 'points_r': mr['n_points'], 'digest': (arm_bodies or {}).get('digest')}
    return (tuple(out), audit)

class SequentialStrategy(EgoStrategyBase):
    """Sequential / hand-over coordination --- v3.9.2."""
    sync_class = 'handover'

    def _derive_gate_idx(self):
        """The class's gates."""
        self._gate_onset_idx = None
        self._gate_geom_idx = None
        self._gate_rest_idx = None
        self._gate_lift_onset_idx = None
        self._gate_lift_floor = None
        self._gate_grasp_floor = None
        (self._gates, self._gate_runs) = ((), [])
        (self._gate_ptr, self._gate_k, self._legacy_k) = (0, 0, None)
        self._dep_gate_audit = None
        self._n_give_gates = 0
        self._gate_nominal_tick = None
        self._release_row = max(0, self._N - 1)
        self._gate_recorded_hold = None
        self._gate_arrival_t = None
        self._gate_arrival_clock = None
        self._hold_vs_recorded = None
        (self._clear_table, self._clear_audit, self._clear_model) = (None, None, None)
        (self._gate_clear, self._clear_gates, self._clear_runs, self._clear_ptr) = ({}, (), [], 0)
        (self._clear_hold_ticks, self._clear_body_cache, self._clear_pn) = (0, {}, (None, None))
        self._clear_memo = (None, None)
        self._clear_tr = {'k': None, 'hold': False, 'margin': None, 'src': None}
        (self._T, self._row_clock_source) = self._build_row_clock()
        if self._ref is None or self._N < 2:
            return (0, 'none')
        self._joint_env = self._own_clock_joint_envelope()
        rec = getattr(self, '_ref_object_record', None)
        primary = rec.get('primary_idx') if isinstance(rec, dict) else None
        self._primary_obj = 0 if primary is None else int(primary)
        (gates, audit) = dependency_gates(self._ref, self._T, getattr(self, '_ref_right_grip', None), rec=rec, primary=self._primary_obj, grip_force_hi=self.cfg.grip_force_hi, eps=self.cfg.eps_deviation)
        self._dep_gate_audit = audit
        for msg in audit['errors']:
            self.errors.append({'where': 'reset', 'exc': f'dependency gates: {msg}', 'traceback': ''})
        (self._gates, self._gate_runs) = (gates, [GateRun() for _ in gates])
        self._n_give_gates = sum((1 for g in gates if g.release_next))
        self._derive_clear_table(gates)
        if not gates:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5452')
        g0 = gates[0]
        self._release_row = int(g0.b)
        self._gate_runs[0].nominal_t = self._nominal_arrival_tick(g0.a)
        self._legacy_k = next((k for (k, g) in enumerate(gates) if g.release_next), None)
        if self._legacy_k is not None:
            self._gate_recorded_hold = float(gates[self._legacy_k].recorded_hold)
            self._gate_nominal_tick = self._gate_runs[self._legacy_k].nominal_t
        return (int(g0.a), self._gate_tag(g0))

    def _derive_clear_table(self, gates):
        """v3.9.18."""
        bodies = getattr(self, '_ref_arm_bodies', None)
        if bodies is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5479')
        (ml, mr, pl, _) = arm_body_models(bodies, n_rows=self._N)
        (table, audit) = clearance_gates(self._ref, bodies, self.cfg.eps_deviation, gates)
        self._clear_model = (ml, mr, pl)
        (self._clear_table, self._clear_audit) = (table, audit)
        self._gate_clear = {int(gates[c.fused_with].b): c for c in table if c.fused_with is not None}
        self._clear_gates = tuple((c for c in table if not c.vacuous))
        self._clear_runs = [GateRun() for _ in self._clear_gates]

    def _clear_ego_body(self, k):
        """The ego's recorded body at row k (a lookup; cached for the stop being read)."""
        cache = self._clear_body_cache
        if k not in cache:
            (ml, _, pl) = self._clear_model
            cache[k] = body_points(ml, pl[int(k)])
        return cache[k]

    def _clear_partner_body(self, o):
        """The partner's body NOW."""
        if self._clear_pn[0] != self._t:
            q = o.get('partner_link_poses')
            self._clear_pn = (self._t, None if q is None else body_points(self._clear_model[1], q))
        return self._clear_pn[1]

    def _read_clear(self, o, cg):
        """One reading of stop `cg`'s formula (`path_clear`) on this tick's observation (one per stop and tick."""
        key = (int(self._t), int(cg.s))
        if self._clear_memo[0] != key:
            pn = self._clear_partner_body(o)
            self._clear_memo = (key, path_clear(cg, self._clear_ego_body, pn, self.cfg.eps_deviation))
        (opened, margin, src) = self._clear_memo[1]
        self._clear_tr = {'k': int(cg.s), 'hold': not opened, 'margin': margin, 'src': src}
        return (opened, src)

    def _clear_event(self, i, o, *, opened):
        """A standalone stop's reached / opened event (`_GATE_EVENTS["clear_path"]`)."""
        (cg, r) = (self._clear_gates[i], self._clear_runs[i])
        (reached, opened_s) = _GATE_EVENTS['clear_path']
        detail = {'gate_source': 'clear_path', 'gate_cond_source': r.cond_source, 'gate_arrival_tick': r.arrival_t, 'fused_with': cg.fused_with, 'clear_margin': None if self._clear_tr.get('margin') is None or not np.isfinite(self._clear_tr['margin']) else round(float(self._clear_tr['margin']), 6)}
        if opened:
            detail.update(gate_wait_frames=int(r.wait_frames), hold_ticks_vs_recorded=round(float(r.hold_vs_recorded), 4))
        trig = {'gate_idx': int(cg.s), 'release_row': int(cg.s)}
        return self._event('L1a', trig, opened_s if opened else reached, detail)

    @staticmethod
    def _gate_tag(g):
        """A gate's source tag."""
        return 'grip_release_onset' if g.release_next else f'dep_{g.kind}'

    def _clock_at(self, x):
        """The recorded time (control ticks) at fractional row `x`."""
        return float(np.interp(float(x), np.arange(self._N, dtype=float), self._T))

    def _nominal_arrival_tick(self, a, x0=0.0, t0=0):
        """The tick at which the ego's own clock brings the cursor to the arrival row `a` from the cursor `x0` at the start of tick `t0` (the arithmetic of `_advance_sync_index`)."""
        idx = float(x0)
        for i in range(int(np.ceil(float(self._T[-1] - self._T[0]))) + self._N + 2):
            nxt = own_clock_target(self._T, idx)
            if nxt >= float(a):
                return int(t0) + i
            if nxt >= float(self._N - 1):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5567')
            idx = nxt

    def _advance_sync_index(self, o):
        """One tick of `handover` = [own_prep:own_clock, gate:handoff_observed, own_post:own_clock], looped over the ordered gates (T3)."""
        ev = []
        n1 = float(self._N - 1)
        (gates, runs) = (self._gates, self._gate_runs)
        (stops, sruns) = (self._clear_gates, self._clear_runs)
        target = own_clock_target(self._T, self._idx_f)
        while True:
            a_dep = float(gates[self._gate_ptr].a) if self._gate_ptr < len(gates) else float('inf')
            s_clr = float(stops[self._clear_ptr].s) if self._clear_ptr < len(stops) else float('inf')
            if s_clr < a_dep:
                if not (target > s_clr or self._idx_f >= s_clr):
                    break
                i = self._clear_ptr
                r = sruns[i]
                if r.arrival_t is None:
                    r.arrival_t = int(self._t)
                    r.arrival_clock = self._clock_at(self._idx_f)
                (opened, r.cond_source) = self._read_clear(o, stops[i])
                if opened:
                    r.opened_t = int(self._t)
                    if self._idx_f >= s_clr:
                        elapsed = float(r.arrival_clock + (self._t - r.arrival_t))
                        self._idx_f = self._idx_f_tick_start = s_clr
                        target = own_clock_target(self._T, s_clr)
                        r.hold_vs_recorded = float(elapsed - self._clock_at(s_clr))
                        if r.wait_frames > 0:
                            ev.append(self._clear_event(i, o, opened=True))
                    self._clear_ptr = i + 1
                    self._clear_body_cache = {}
                    continue
                target = s_clr
                if r.wait_frames == 0:
                    ev.append(self._clear_event(i, o, opened=False))
                r.wait_frames += 1
                break
            if target < a_dep:
                break
            k = self._gate_ptr
            (g, r) = (gates[k], runs[k])
            if r.arrival_t is None:
                r.arrival_t = int(self._t)
                r.arrival_clock = self._clock_at(self._idx_f)
                self._alias_arrive(k)
            opened = self._gate_predicate(o, g)
            r.cond_source = self._gate_cond_source
            if opened:
                r.opened_t = int(self._t)
                b = float(g.b)
                elapsed = float(r.arrival_clock + (self._t - r.arrival_t))
                self._idx_f = self._idx_f_tick_start = b
                target = own_clock_target(self._T, b)
                r.hold_vs_recorded = float(elapsed - self._clock_at(b))
                self._alias_open(k)
                ev.append(self._gate_event(k, o, opened=True))
                self._gate_ptr = k + 1
                if self._gate_ptr < len(gates):
                    a_next = float(gates[self._gate_ptr].a)
                    x_end = max(self._idx_f, min(target, n1))
                    nom = int(self._t) if x_end >= a_next else self._nominal_arrival_tick(a_next, x_end, int(self._t) + 1)
                    runs[self._gate_ptr].nominal_t = nom
                    if self._gate_ptr == self._legacy_k:
                        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5703')
                self._clear_body_cache = {}
                continue
            target = float(g.a)
            if r.wait_frames == 0:
                ev.append(self._gate_event(k, o, opened=False))
            r.wait_frames += 1
            self._gate_wait_frames += 1
            break
        self._idx_f = float(max(self._idx_f, min(target, n1)))
        return ev

    def _alias_arrive(self, k):
        """The base fields follow the gate the cursor has reached (the base's segment trace, K2's width reference and the runner's `segment == "gate"` read them); the v3.9.1 arrival scalars follow the first release_next gate."""
        (g, r) = (self._gates[k], self._gate_runs[k])
        self._gate_k = k
        (self._gate_idx, self._release_row, self._gate_open) = (int(g.a), int(g.b), False)
        if k == self._legacy_k:
            (self._gate_arrival_t, self._gate_arrival_clock) = (r.arrival_t, r.arrival_clock)

    def _alias_open(self, k):
        self._gate_open = True
        if k == 0:
            self._gate_opened_t = int(self._t)
        if k == self._legacy_k:
            self._hold_vs_recorded = self._gate_runs[k].hold_vs_recorded

    def _gate_event(self, k, o, *, opened):
        """The gate's reached / opened event."""
        (g, r) = (self._gates[k], self._gate_runs[k])
        (reached, opened_s) = _GATE_EVENTS[g.kind]
        if opened:
            return self._event('L1a', {'gate_idx': int(g.a), 'release_row': int(g.b), 'partner_pinch_obj': o.get('partner_pinch_obj'), 'partner_pinch_force': o.get('partner_pinch_force')}, opened_s, {'gate_wait_frames': int(r.wait_frames), 'gate_source': self._gate_tag(g), 'gate_cond_source': self._gate_cond_source, 'gate_nominal_tick': r.nominal_t, 'gate_arrival_tick': r.arrival_t, 'hold_ticks_vs_recorded': round(r.hold_vs_recorded, 4)})
        return self._event('L1a', {'gate_idx': int(g.a), 'release_row': int(g.b)}, reached, {'gate_source': self._gate_tag(g), 'gate_cond_source': self._gate_cond_source, 'gate_nominal_tick': r.nominal_t})

    def _gate_predicate(self, o, g):
        """The gate's whole formula."""
        if not self._dependency_term(o, g):
            return False
        cg = self._gate_clear.get(int(g.b)) if self._gate_clear else None
        if cg is None or cg.vacuous:
            return True
        (opened, src) = self._read_clear(o, cg)
        if not opened:
            self._gate_cond_source = 'missing' if src == 'missing' else 'partner_arm_in_path'
        return opened

    def _dependency_term(self, o, g):
        """open(g, o) = REL[g.rel](o, X) AND (EGO_HOLDS(o, X) if g.custody else AT_REF(o, X, g.x_ref)) AND (LOADED(o, X) if g.release_next else True) --- present readings only, sets `_gate_cond_source`."""
        if g.release_next:
            if g.obj != getattr(self, '_primary_obj', 0):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5798')
            _g = o.get('grasped')
            return self._partner_loaded(o, g.obj) and (_g is None or bool(_g))
        if g.rel == 'clear' and getattr(g, 'open_min', None) is not None:
            pa = o.get('partner_aperture')
            pg = None if pa is None or not np.isfinite(float(pa)) else float(pa)
            if pg is None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5822')
            if float(pg) < float(g.open_min):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5825')
        for (x, x_ref) in gate_members(g):
            touch = self._obj_reading(o, 'touch', x)
            if touch is None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5831')
            self._gate_cond_source = 'partner_touch' if g.rel == 'touch' else 'partner_clear'
            if bool(touch) != (g.rel == 'touch'):
                return False
            if g.custody:
                own = self._obj_reading(o, 'custody', x)
                if own is None:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5839')
                if not bool(own):
                    return False
                continue
            p = self._obj_reading(o, 'pose', x)
            if p is None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5846')
            placement = o.get('basket_placement')
            if g.kind == 'precede' and placement is not None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5850')
            if float(np.linalg.norm(p - np.asarray(x_ref, dtype=float))) > float(self.cfg.eps_deviation):
                return False
        return True

    def _partner_loaded(self, o, obj=None):
        """LOADED."""
        per_object = o.get('partner_object_pinch_force')
        if obj is not None and per_object is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5875')
        if obj is not None and obj != getattr(self, '_primary_obj', 0):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5879')
        (pinch, force) = (o.get('partner_pinch_obj'), o.get('partner_pinch_force'))
        if pinch is None or force is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5883')
        self._gate_cond_source = 'partner_pinch_and_force'
        return bool(pinch) and float(force) >= float(self.cfg.grip_force_hi)

    def _obj_reading(self, o, key, x):
        """The present reading `key` of object `x`."""
        per = {'touch': 'partner_touch_objs', 'custody': 'ego_custody_objs', 'pose': 'object_poses'}[key]
        v = o.get(per)
        if v is not None:
            if key == 'pose':
                p = np.asarray(v, dtype=float)
                if p.ndim != 2 or not 0 <= int(x) < len(p) or p.shape[1] < 3 or (not np.all(np.isfinite(p[int(x), :3]))):
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5899')
                return p[int(x), :3]
            return int(x) in {int(i) for i in v}

    def _gate_condition(self, o):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:5916')

    def _update_grip_force(self, o):
        gates = getattr(self, '_gates', ())
        current = getattr(self, '_gate_k', None)
        if current is not None and gates and (gates[current].obj != getattr(self, '_primary_obj', 0)):
            obj = gates[current].obj
            values = o.get('ego_object_pinch_force')
            force = values[obj] if values is not None and 0 <= obj < len(values) else None
            o = {**o, 'left_obj_force': force}
        return super()._update_grip_force(o)

    def _grip_in_grasp_regime(self, w):
        """K2's mandate in this class is an unopened release_next HOLD, nothing else (T4)."""
        gates = getattr(self, '_gates', ())
        if not gates or self._gate_open or (not gates[self._gate_k].release_next):
            return False
        return super()._grip_in_grasp_regime(w)

    def _speed_margin(self):
        """Never faster than the recorded envelope."""
        return float(self.cfg.joint_speed_margin)

    def _layer_l1b(self, o):
        """Inert."""
        return []

    def _layer_l2_1(self, o):
        """Inert."""
        return []

    def _layer_l2_2(self, o):
        """Inert."""
        return []

    def _done_ready(self, i):
        """Never."""
        return False

    def summary(self):
        s = super().summary()
        (gates, runs) = (getattr(self, '_gates', ()), getattr(self, '_gate_runs', []))
        kinds = [g.kind for g in gates]
        (give, recv) = ('give' in kinds, 'withdraw' in kinds)
        role = 'giver+receiver' if give and recv else 'giver' if give else 'receiver' if recv else 'waiter' if gates else 'none'
        s.update({'ego_role': role, 'n_give_gates': int(getattr(self, '_n_give_gates', 0)), 'gate_release_row': int(getattr(self, '_release_row', 0)), 'gate_nominal_tick': getattr(self, '_gate_nominal_tick', None), 'gate_arrival_tick': getattr(self, '_gate_arrival_t', None), 'gate_recorded_hold_ticks': None if getattr(self, '_gate_recorded_hold', None) is None else round(self._gate_recorded_hold, 4), 'hold_ticks_vs_recorded': None if getattr(self, '_hold_vs_recorded', None) is None else round(self._hold_vs_recorded, 4), 'row_clock_source': getattr(self, '_row_clock_source', None), 'gates': [{**{f: getattr(g, f) for f in DepGate.__dataclass_fields__}, 'x_ref': None if g.x_ref is None else [float(v) for v in g.x_ref], 'objs': [int(v) for v in g.objs], 'open_min': None if g.open_min is None else float(g.open_min), 'open_channel': g.open_channel, 'target_region': g.target_region, 'x_refs': [None if r is None else [float(v) for v in r] for r in g.x_refs], **{f: getattr(r, f) for f in GateRun.__dataclass_fields__}} for (g, r) in zip(gates, runs)], 'gate_kinds': kinds, 'dep_gate_audit': getattr(self, '_dep_gate_audit', None), 'clear_gates': self._clear_summary(), 'clear_hold_ticks': int(getattr(self, '_clear_hold_ticks', 0)), 'clear_audit': getattr(self, '_clear_audit', None)})
        return s

    def _clear_summary(self):
        """Per clearance stop."""
        table = getattr(self, '_clear_table', None)
        if table is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:6050')
        runs = {c.s: r for (c, r) in zip(self._clear_gates, self._clear_runs)}
        out = []
        for c in table:
            r = runs.get(c.s)
            out.append({'s': int(c.s), 'e': int(c.e), 'fused_with': c.fused_with, 'vacuous': bool(c.vacuous), 'digest': c.digest, 'witness_margin': None if c.witness_margin is None else round(float(c.witness_margin), 6), 'final_pose_blocks': bool(c.final_pose_blocks), 'thr_min_pos': min((float(t) for t in c.thr if t > 0.0), default=None), **{f: None if r is None else getattr(r, f) for f in GateRun.__dataclass_fields__}})
        return out

    def _trace_extra(self):
        """v3.9.18 per-tick fields (only when the clearance term is armed)."""
        if getattr(self, '_clear_table', None) is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:6076')
        tr = self._clear_tr
        self._clear_tr = {'k': None, 'hold': False, 'margin': None, 'src': None}
        if tr['hold']:
            self._clear_hold_ticks += 1
        return {'clear_k': tr['k'], 'clear_hold': bool(tr['hold']), 'clear_margin': None if tr['margin'] is None else float(tr['margin']), 'clear_cond_source': tr['src']}

class IndependentStrategy(EgoStrategyBase):
    """DECLARED SLOT --- two arms on independent subtasks (no shared object, no gates)."""
    sync_class = 'independent'

    def __init__(self, env, task_spec, cfg, rng, plan_fn=None):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:6096')

class SingleArmStrategy(EgoStrategyBase):
    """DECLARED SLOT --- single-arm tasks (the partner is scenery)."""
    sync_class = 'single_arm'

    def __init__(self, env, task_spec, cfg, rng, plan_fn=None):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:6109')

class LiftPotStrategy(CoupledStrategy):
    """lift_pot."""

class GrabRollerStrategy(CoupledStrategy):
    """grab_roller."""

class HandoverBlockStrategy(SequentialStrategy):
    """handover_block."""

class HandoverMicStrategy(SequentialStrategy):
    """handover_mic."""

class PutBottlesDustbinStrategy(SequentialStrategy):
    """put_bottles_dustbin."""

class ScanObjectStrategy(SequentialStrategy):
    """scan_object."""

class PlaceObjectBasketStrategy(SequentialStrategy):
    """place_object_basket."""

class HangingMugStrategy(SequentialStrategy):
    """hanging_mug."""

class StackBlocksThreeStrategy(SequentialStrategy):
    """stack_blocks_three."""
TASK_STRATEGIES = {'lift_pot': LiftPotStrategy, 'grab_roller': GrabRollerStrategy, 'handover_block': HandoverBlockStrategy, 'pick_dual_bottles': CoupledStrategy, 'scan_object': ScanObjectStrategy, 'put_bottles_dustbin': PutBottlesDustbinStrategy, 'handover_mic': HandoverMicStrategy, 'dump_bin_bigbin': CoupledStrategy, 'place_bread_skillet': CoupledStrategy, 'pick_diverse_bottles': CoupledStrategy, 'place_dual_shoes': CoupledStrategy, 'place_burger_fries': CoupledStrategy, 'place_cans_plasticbox': CoupledStrategy, 'place_bread_basket': CoupledStrategy, 'place_object_basket': PlaceObjectBasketStrategy, 'place_can_basket': CoupledStrategy, 'put_object_cabinet': CoupledStrategy, 'stack_blocks_two': CoupledStrategy, 'stack_blocks_three': StackBlocksThreeStrategy, 'stack_bowls_two': CoupledStrategy, 'stack_bowls_three': CoupledStrategy, 'hanging_mug': HangingMugStrategy, 'blocks_ranking_rgb': CoupledStrategy, 'blocks_ranking_size': CoupledStrategy}
CLASS_STRATEGIES = {'coupled': CoupledStrategy, 'handover': SequentialStrategy, 'independent': IndependentStrategy, 'single_arm': SingleArmStrategy}

def resolve_strategy_class(task_spec) -> type:
    """Strategy class for one episode's task_spec."""
    spec = dict(task_spec or {})
    name = spec.get('name')
    if name in TASK_STRATEGIES:
        return TASK_STRATEGIES[name]

class EgoExpert:
    """Facade over the strategy hierarchy (v3.3, Change C)."""

    def __init__(self, env, task_spec, cfg: EgoConfig, rng, plan_fn=None):
        self.env = env
        self.task_spec = dict(task_spec or {})
        self.cfg = cfg
        self.rng = rng
        self.plan_fn = plan_fn
        self.rules_version = RULES_VERSION
        cls = resolve_strategy_class(self.task_spec)
        self.strategy_class = cls.__name__
        self._strategy = cls(env, self.task_spec, cfg, rng, plan_fn=plan_fn)

    def reset(self, reference_left_path, contact_points, phase_split_index=None, reference_right_tcp=None, reference_object_pos=None, ego_target_idx=None, reference_right_qpos=None, nominal_step=None, reference_left_tcp=None, reference_row_time=None, reference_right_grip=None, reference_object_record=None, reference_arm_bodies=None):
        return self._strategy.reset(reference_left_path, contact_points, phase_split_index=phase_split_index, reference_right_tcp=reference_right_tcp, reference_object_pos=reference_object_pos, ego_target_idx=ego_target_idx, reference_right_qpos=reference_right_qpos, nominal_step=nominal_step, reference_left_tcp=reference_left_tcp, reference_row_time=reference_row_time, reference_right_grip=reference_right_grip, reference_object_record=reference_object_record, reference_arm_bodies=reference_arm_bodies)

    def step(self, obs_state) -> dict:
        return self._strategy.step(obs_state)

    @property
    def mode(self) -> str:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:6308')

    def summary(self):
        s = self._strategy.summary()
        s['strategy'] = self.strategy_class
        return s

    def __getattr__(self, name):
        st = self.__dict__.get('_strategy')
        if st is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:6323')
        return getattr(st, name)
PROGRESS_SOURCES = {'partner_path': (EgoStrategyBase._partner_path_available, EgoStrategyBase._progress_partner_path), 'coupled': (EgoStrategyBase._coupled_available, EgoStrategyBase._progress_coupled)}
PROGRESS_PRIORITY = ('partner_path', 'coupled')
D0 = 0.3
SPLIT = 100
NREF = 200
_DS_SPAWN = np.array([[-0.2, 0.15, 0.76], [0.2, 0.1, 0.76], [0.25, 0.2, 0.76]])
(_DS_MEET, _DS_PLACE) = (np.array([0.0, 0.0, 0.88]), np.array([0.1, -0.1, 0.8]))
(_DS_BIN_TOP, _DS_BIN_IN) = (np.array([-0.45, 0.0, 0.95]), np.array([-0.45, 0.0, 0.8]))
_DS_Q_MEET = np.array([0.3, 0.1, -0.5, 0.1, 0.25, 0.0])
_DS_Q_DUMP = np.array([-0.3, 0.2, -0.2, 0.0, 0.1, 0.1])
_DS_Q_PICK = np.array([-0.2, 0.3, -0.3, 0.05, 0.15, 0.05])
_DS_NUDGE = np.array([0.0, 0.0, 0.0005])
if __name__ == '__main__':
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): ego_expert.py:11152')
