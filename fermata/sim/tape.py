"""Partner tape: the RIGHT arm's recorded 250 Hz drive state (one row per physics tick).

A tape is ``<episode>_right.npz`` (arrays) + ``<episode>_right.json`` (meta). The arrays are the drive-state channels
of schema 2: arm joint targets/velocity targets, gripper value, gripper joint targets/velocity targets and (optional)
passive efforts. Row ``i`` is the state applied at physics tick ``i`` (row 0 is the reset state); after the last row the
partner stands still.

Perturbations (see ``fermata.tasks``):

* pause: ``with_pause(anchor_tick, seconds)`` inserts a zero-velocity hold after row ``anchor_tick``;
  ``extend_pause(seconds)`` stretches an existing hold (the 8/16 s tapes are 1/2 s tapes extended this way).
  The tape data are the same for ``mode='tape'`` (native: only the tape holds) and ``'both_arms'`` (mug/fabrica: the
  collection also holds the LEFT arm physically); ``mode`` is recorded in ``meta['collection_pause']`` for the collector.
* speed: ``Tape.speed`` (0.5 or 1.5) rescales the source clock at replay (``fermata.sim.partner``); it is defined for
  clean (unpaused) tapes only, and ``with_speed`` enforces that.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

PHYSICS_HZ = 250
# npz key of each channel (float64 variants win when present).
ARRAYS = {"arm": "right_arm_250hz", "grip": "right_grip_250hz"}
CHANNELS = {"arm_vel": "right_arm_vel_250hz_f64", "grip_target": "right_grip_joint_250hz_f64",
            "grip_vel": "right_grip_joint_vel_250hz_f64", "qf": "right_qf_250hz", "phi": "right_phi_250hz_f64",
            "exact": "right_exact_250hz", "efforts": "right_efforts_250hz_f64"}
_REQUIRED = ("arm_vel", "grip_target", "grip_vel", "qf", "phi", "exact")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Tape:
    """Immutable tape. ``data`` maps channel name -> array (first axis = tick)."""

    data: dict
    meta: dict
    speed: float = 1.0
    _extra: dict = field(default_factory=dict, repr=False)  # untouched npz arrays (e.g. fps) kept for save()

    @property
    def arm(self): return self.data["arm"]
    @property
    def grip(self): return self.data["grip"]
    @property
    def arm_vel(self): return self.data["arm_vel"]
    @property
    def grip_target(self): return self.data["grip_target"]
    @property
    def grip_vel(self): return self.data["grip_vel"]
    @property
    def efforts(self): return self.data.get("efforts")
    @property
    def n_samples(self): return len(self.arm)
    @property
    def episode_id(self): return str(self.meta["episode_id"])
    @property
    def pause(self): return self.meta.get("collection_pause") or {}
    @property
    def drive_changes(self): return self.meta.get("right_drive_changes") or ()

    @classmethod
    def load(cls, directory, episode_id, *, verify=True, speed=1.0):
        """Load ``<directory>/<episode_id>_right.{npz,json}``; ``verify`` checks the npz sha256 recorded in the json."""
        directory = Path(directory)
        npz, js = directory / f"{episode_id}_right.npz", directory / f"{episode_id}_right.json"
        meta = json.loads(js.read_text())
        if str(meta.get("episode_id", episode_id)) != episode_id:
            raise ValueError(f"{episode_id}: cell json belongs to {meta.get('episode_id')!r}")
        meta.setdefault("episode_id", episode_id)
        if verify and meta.get("npz_sha256") and sha256(npz) != meta["npz_sha256"]:
            raise ValueError(f"{episode_id}: npz checksum differs from its json (file regenerated or corrupted)")
        with np.load(npz) as z:
            files = set(z.files)
            data = {name: np.asarray(z[key + "_f64"] if key + "_f64" in files else z[key], float)
                    for name, key in ARRAYS.items()}
            for name, key in CHANNELS.items():
                if key in files:
                    data[name] = np.asarray(z[key])
            extra = {k: z[k] for k in files if k not in data and k not in
                     {v + s for v in ARRAYS.values() for s in ("", "_f64")} | set(CHANNELS.values())}
        n = len(data["arm"])
        if data["arm"].ndim != 2 or len(data["grip"]) != n or n != int(meta.get("n_samples", n)):
            raise ValueError(f"{episode_id}: tape shape/n_samples inconsistent")
        if int(meta.get("schema_version") or 1) < 2 or any(k not in data for k in _REQUIRED) or any(
                len(v) != n for v in data.values()):
            raise ValueError(f"{episode_id}: a schema-2 tape needs complete drive-state channels")
        if "efforts" in data and data["efforts"].shape != (n, 8):
            raise ValueError(f"{episode_id}: invalid recorded right effort shape")
        return cls(data, meta, speed, extra)

    def save(self, directory, episode_id=None):
        """Write npz + json; the json gets the new npz hash and sample count."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        eid = episode_id or self.episode_id
        arrays = {**self._extra, ARRAYS["arm"] + "_f64": self.arm, ARRAYS["grip"] + "_f64": self.grip,
                  **{CHANNELS[k]: v for k, v in self.data.items() if k in CHANNELS}}
        npz = directory / f"{eid}_right.npz"
        np.savez(npz, **arrays)
        meta = {**self.meta, "episode_id": eid, "n_samples": self.n_samples, "npz_sha256": sha256(npz)}
        (directory / f"{eid}_right.json").write_text(json.dumps(meta, indent=2) + "\n")
        return npz

    def _map(self, fn, **meta):
        return replace(self, data={k: fn(k, v) for k, v in self.data.items()}, meta={**self.meta, **meta})

    def with_pause(self, anchor_tick: int, seconds: float, *, mode: str = "tape", protocol: str = "tape-hold-v1"):
        """Insert ``seconds`` of hold after row ``anchor_tick`` of an unpaused tape.

        Positions repeat row ``anchor_tick`` for ``steps`` rows. Velocity channels hold zero on rows ``[anchor, anchor+steps)`` and
        resume with the original ``v[anchor]`` at row ``anchor+steps``. The recorded right drive-gain changes after the anchor move
        by ``steps`` rows (a change at row ``i > anchor`` lands at ``i + steps``)."""
        if self.pause.get("pause_steps"):
            raise ValueError("tape already has a pause; use extend_pause")
        if mode not in ("tape", "both_arms") or not 0 <= anchor_tick < self.n_samples - 1:
            raise ValueError("pause needs mode tape|both_arms and an interior anchor tick")
        steps = round(seconds * PHYSICS_HZ)

        def insert(key, v):
            hold = np.repeat(v[anchor_tick:anchor_tick + 1], steps, axis=0)
            if key == "exact":
                hold = np.zeros_like(hold)
            out = np.concatenate((v[:anchor_tick + 1], hold, v[anchor_tick + 1:]))
            if key in ("arm_vel", "grip_vel"):
                out[anchor_tick:anchor_tick + steps] = 0
                out[anchor_tick + steps] = v[anchor_tick]
            elif key == "exact":
                out[anchor_tick:anchor_tick + steps] = 0   # no exact-replay flag inside the hold
            return out
        pause = {"protocol": protocol, "mode": mode, "anchor_tick": int(anchor_tick), "pause_seconds": float(seconds),
                 "pause_steps": steps}
        changes = [{**c, "index": c["index"] + steps if c["index"] > anchor_tick else c["index"]} for c in self.drive_changes]
        out = self._map(insert, collection_pause=pause, **({"right_drive_changes": changes} if changes else {}))
        return replace(out, meta={**out.meta, "n_samples": out.n_samples})

    def extend_pause(self, seconds: float):
        """Replace the measured hold of a 1 or 2 s paused tape with ``seconds`` (1/2/8/16) of hold.

        The hold is rows ``[anchor, anchor+steps)``: constant on every channel and zero velocity (checked). Every pre/post-hold row
        is preserved and later drive-gain changes shift by the length difference."""
        pause = self.pause
        steps, anchor = int(pause.get("pause_steps", 0)), int(pause.get("anchor_tick", -1))
        first = anchor
        target = round(seconds * PHYSICS_HZ)
        if steps not in (250, 500) or seconds not in (1, 2, 8, 16) or not 0 < first < first + steps < self.n_samples:
            raise ValueError("expected an interior, measured 1/2-second pause")
        for key, v in self.data.items():
            if not np.all(v[first:first + steps] == v[first]):
                raise ValueError(f"source pause is not constant on channel {key}")
            if key in ("arm_vel", "grip_vel", "exact") and np.any(v[first:first + steps]):
                raise ValueError(f"source pause must have zero velocity: {key}")
        changes = [{**c, "index": c["index"] + target - steps if c["index"] >= first + steps else c["index"]}
                   for c in self.drive_changes]
        out = self._map(lambda k, v: np.concatenate((v[:first], np.repeat(v[first:first + 1], target, axis=0),
                                                     v[first + steps:])),
                        collection_pause={**pause, "pause_seconds": float(seconds), "pause_steps": target},
                        **({"right_drive_changes": changes} if changes else {}))
        return replace(out, meta={**out.meta, "n_samples": out.n_samples})

    def with_speed(self, factor: float):
        """Replay the (clean, unpaused) tape's source clock at ``factor`` x (0.5 or 1.5) while the left arm stays on 250 Hz."""
        if factor not in (1.0, 0.5, 1.5) or (factor != 1.0 and (self.meta.get("kind") != "clean" or self.pause.get("pause_steps"))):
            raise ValueError("speed changes are defined for clean, unpaused tapes at 0.5x/1.5x only")
        return replace(self, speed=float(factor))
