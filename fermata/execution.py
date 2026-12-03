"""Chunk execution rules for an H-step LEFT7 action-chunk policy: Fermata prefix re-planning, fixed K, TE, RTC.

- ``prefix`` (Fermata, paper default ``stationary_prefix=4``): if the first ``stationary_prefix`` predicted targets all
  stay within ``joint_eps`` rad / ``gripper_eps`` of the commanded state ("hold"), execute ``wait_steps`` actions and
  re-query; otherwise execute the whole chunk. A predicted command is never replaced by a synthesized hold.
- ``fixed``: always execute ``fixed_execute_steps`` actions per query (``full`` = the whole horizon).
- ``te``: ACT temporal ensembling; query every step, execute the exp(-m i) average (i = 0 oldest) of all overlapping
  predictions for this step (m = 0.01).
- ``rtc``: real-time chunking (Black et al. 2025), d = 0, s = 4: each chunk is sampled with soft-masked inpainting toward
  the previous chunk's unexecuted actions. The sampler is policy-specific; the executor adds ``obs['guide']=(prev, offset)``.

- ``gate`` (Fermata-gate): fixed-K execution wrapped by a learned binary wait gate (``fermata.gate``). A p(wait) is computed every
  ``gate_every`` (4) control steps; ``gate_confirmations`` (2) consecutive p>0.5 engage a hold of the last issued command, but only
  if over the last 3 control steps both the measured and the commanded LEFT7 range <= ``gate_range`` (0.01) in every component
  (stable rule); the same number of consecutive p<0.5 release it, flush the chunk and force a fresh policy query.

Config keys are those of the paper's ``execution.adaptive_wait_replan``.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

TE_M = 0.01
RTC_S, RTC_BETA = 4, 5.0


@dataclass(frozen=True)
class Rule:
    mode: str = "prefix"            # full | prefix | fixed | te | rtc | gate
    wait_steps: int = 4
    joint_eps: float = 0.01
    gripper_eps: float = 0.01
    stationary_prefix: int = 4
    fixed_execute_steps: int | None = None
    gate_every: int = 4
    gate_confirmations: int = 2
    gate_range: float = 0.01

    @classmethod
    def from_config(cls, cfg: dict | None):
        """Accept the paper's ``adaptive_wait_replan`` dict (``enabled=False`` or None = execute whole chunks)."""
        if not cfg or not cfg.get("enabled", False):
            return cls(mode="full")
        extra = set(cfg) - {"enabled", "wait_steps", "joint_eps", "gripper_eps", "stationary_prefix",
                            "fixed_execute_steps", "chunk_exec", "gate_every", "gate_confirmations", "gate_range"}
        if extra:
            raise ValueError(f"unknown execution keys {sorted(extra)}")
        mode = cfg.get("chunk_exec") or ("fixed" if cfg.get("fixed_execute_steps") else "prefix")
        if mode not in ("prefix", "fixed", "te", "rtc", "gate"):
            raise ValueError("chunk_exec must be te, rtc or gate")
        if mode == "gate" and not cfg.get("fixed_execute_steps"):
            raise ValueError("chunk_exec gate wraps fixed-K execution: set fixed_execute_steps")
        if mode in ("te", "rtc") and cfg.get("fixed_execute_steps") is not None:
            raise ValueError("chunk_exec excludes fixed_execute_steps")
        r = cls(mode, **{k: cfg[k] for k in ("wait_steps", "joint_eps", "gripper_eps", "stationary_prefix",
                                             "fixed_execute_steps", "gate_every", "gate_confirmations", "gate_range") if k in cfg})
        if min(r.wait_steps, r.stationary_prefix) < 1 or not (r.joint_eps > 0 and r.gripper_eps > 0):
            raise ValueError("wait_steps/stationary_prefix must be >= 1 and hold thresholds positive")
        return r

    def length(self, prefix_hold: bool, horizon: int) -> int:
        """Actions to execute from a fresh chunk."""
        if self.mode == "te":
            return 1
        if self.mode == "rtc":
            return RTC_S
        if self.mode in ("fixed", "gate"):
            return self.fixed_execute_steps
        if self.mode == "full":
            return horizon
        return self.wait_steps if prefix_hold else horizon


def deviation(targets, commanded):
    """Per-row max |joint delta| and |gripper delta| of absolute LEFT7 targets from the commanded state (gripper clipped to [0,1])."""
    targets, commanded = np.asarray(targets, np.float64), np.asarray(commanded, np.float64)
    if targets.shape[-1] != 7 or commanded.shape != (7,) or not (np.isfinite(targets).all() and np.isfinite(commanded).all()):
        raise ValueError("expected finite absolute LEFT7 targets and commanded state")
    return (np.max(np.abs(targets[..., :6] - commanded[:6]), axis=-1),
            np.abs(np.clip(targets[..., 6], 0, 1) - commanded[6]))


def rtc_weights(offset: int, total: int):
    """RTC soft mask (d=0): c_i=(H-s-i)/(H-s+1), W_i=c_i(e^c_i-1)/(e-1) for i<H-s, else 0 (s = executed offset)."""
    end = total - offset
    w = np.zeros(total, np.float32)
    if end > 0:
        c = (end - np.arange(end)) / (end + 1)
        w[:end] = c * np.expm1(c) / (math.e - 1)
    return w


class WaitGate:
    """Controller of the binary wait gate with the stability rule, pure numpy.

    Per control step call ``observe_state(measured, command, t)`` (measured / commanded LEFT7, t seconds), then ``step(p, command, t)``
    on a gate step (a fresh p(wait)) or ``cached()`` otherwise. A hold keeps the command issued when it engaged; a gap in the gate
    clock resets the confirmation counts. Returns {hold, released, flush_chunk, query_fresh_policy, hold_command, stable, suppressed_engage}.
    """

    def __init__(self, confirmations=2, every=4, state_range=0.01, dt=0.06):
        self.confirmations, self.period, self.state_range, self.dt = confirmations, every * dt, state_range, dt
        self.on = self.off = 0
        self.holding, self.held, self.prev_t, self.state_t, self.stable = False, None, None, None, False
        self.window = deque(maxlen=3)

    def observe_state(self, measured, command, t):
        measured, command = np.asarray(measured, np.float32), np.asarray(command, np.float32)
        if measured.shape != (7,) or command.shape != (7,) or not np.isfinite([measured, command]).all():
            raise ValueError("expected finite measured/command LEFT7")
        if self.state_t is not None:
            if t - self.state_t <= 0:
                raise ValueError("repeated control observation")
            if abs(t - self.state_t - self.dt) > 1e-5:
                self.window.clear()
                self.on = self.off = 0
        self.state_t = t
        self.window.append(np.stack((measured, command)))
        self.stable = len(self.window) == 3 and np.ptp(np.stack(self.window), axis=0).max() <= self.state_range

    def _result(self, released=False, suppressed=False, evaluated=False):
        flush = bool(self.holding or released) and not suppressed
        return {"hold": self.holding, "released": released, "flush_chunk": flush,
                "query_fresh_policy": released and not suppressed,
                "hold_command": None if self.held is None else self.held.copy(),
                "stable": bool(self.stable), "suppressed_engage": suppressed, "gate_evaluated": evaluated}

    def cached(self):
        return self._result()

    def step(self, p, command, t):
        if not (math.isfinite(p) and 0 <= p <= 1 and math.isfinite(t)):
            raise ValueError("invalid gate observation")
        if self.state_t is None or abs(t - self.state_t) > 1e-5:
            raise ValueError("the gate needs the current measured state")
        if self.prev_t is not None:
            if t <= self.prev_t:
                raise ValueError("repeated or reordered observation")
            if abs(t - self.prev_t - self.period) > 1e-5:
                self.on = self.off = 0
        self.prev_t = t
        self.on = self.on + 1 if p > 0.5 else 0
        self.off = self.off + 1 if p < 0.5 else 0
        released = suppressed = False
        if not self.holding and self.on >= self.confirmations:
            self.holding, self.held = True, np.asarray(command, np.float32).copy()
            if not self.stable:   # engage only on a still arm; the counts stay, so the next gate step may engage
                self.holding, self.held, suppressed = False, None, True
        elif self.holding and self.off >= self.confirmations:
            self.holding, self.held, released = False, None, True
        return self._result(released, suppressed, True)


class ChunkExecutor:
    """Per-episode state: turns a chunk policy into one LEFT7 target per 60 ms control step.

    ``policy.predict(obs)`` must return an (H, 7) array of absolute LEFT7 targets. ``obs['state']`` is the commanded LEFT7
    and ``obs['step']`` the control step (noise seed); under RTC ``obs['guide']=(previous chunk, offset)``."""

    def __init__(self, rule: Rule, policy, gate=None):
        self.rule, self.policy, self.gate = rule, policy, gate   # gate: fermata.gate.GatePredictor (mode gate only)
        if rule.mode == "gate":
            self.wait = WaitGate(rule.gate_confirmations, rule.gate_every, rule.gate_range)
            self.last_command = None
        self.buffer = []          # remaining actions of the current chunk
        self.history = []         # TE: (control_step, chunk)
        self.prev = None          # RTC: (control_step, chunk)
        self.queries = self.short_chunks = 0

    @property
    def needs_query(self) -> bool:
        return not self.buffer

    def needs_images(self, control_step: int) -> bool:
        """Head RGB is needed for a fresh policy query, and in gate mode for every gate step."""
        return control_step % self.rule.gate_every == 0 if self.rule.mode == "gate" else self.needs_query

    def next_target(self, obs: dict, control_step: int):
        """-> (target (7,), info) where info is the query record on a fresh chunk and None otherwise.
        Gate mode also needs ``obs['measured_left7']`` every step and ``obs['physics_tick']``."""
        info = None
        if self.rule.mode == "gate":
            command = np.asarray(obs["state"] if self.last_command is None else self.last_command, np.float32)[:7]
            t = int(obs["physics_tick"]) / 250.0
            self.wait.observe_state(obs["measured_left7"], command, t)
            if control_step % self.rule.gate_every == 0:
                d = self.wait.step(self.gate.probability(obs["images"]["head"], obs["measured_left7"], obs["task_name"],
                                                         obs["physics_tick"]), command, t)
            else:
                d = self.wait.cached()
            if d["flush_chunk"]:
                self.buffer.clear()
            if d["hold"]:
                self.last_command = d["hold_command"]
                return np.asarray(self.last_command, dtype=np.float64), None
        if not self.buffer:
            if self.rule.mode == "rtc" and self.prev is not None:
                offset = control_step - self.prev[0]
                if 0 < offset < len(self.prev[1]):
                    obs = {**obs, "guide": (self.prev[1], offset)}
            chunk = np.asarray(self.policy.predict(obs), np.float32)
            if chunk.ndim != 2 or chunk.shape[1] < 7:
                raise ValueError(f"policy returned {chunk.shape}, expected (H, 7)")
            chunk = chunk[:, :7]
            horizon = len(chunk)
            arm, grip = deviation(chunk, np.asarray(obs["state"])[:7])
            nonhold = (arm > self.rule.joint_eps) | (grip > self.rule.gripper_eps)
            hold = not bool(np.any(nonhold[: self.rule.stationary_prefix]))
            length = self.rule.length(hold, horizon)
            if self.rule.mode == "te":
                self.history.append((control_step, chunk))
                self.history[:] = [(s, a) for s, a in self.history if 0 <= control_step - s < len(a)]
                preds = np.stack([a[control_step - s] for s, a in self.history])  # oldest first
                w = np.exp(-TE_M * np.arange(len(preds)))
                self.buffer = [((w / w.sum())[:, None] * preds).sum(0).astype(np.float32)]
            else:
                self.buffer = list(chunk[:length])
                if self.rule.mode == "rtc":
                    self.prev = (control_step, chunk)
            self.queries += 1
            self.short_chunks += int(length < horizon and self.rule.mode not in ("te", "rtc"))
            info = {"control_step": control_step, "K_exec": length, "model_horizon": horizon, "prefix_hold": hold,
                    "prefix_max_joint_delta_rad": float(arm[: self.rule.stationary_prefix].max()),
                    "prefix_max_grip_delta": float(grip[: self.rule.stationary_prefix].max())}
        target = np.asarray(self.buffer.pop(0), dtype=np.float64)
        if self.rule.mode == "gate":
            self.last_command = target.astype(np.float32)
        return target, info
