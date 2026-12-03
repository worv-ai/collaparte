"""One collection loop for all 11 tasks.

reset scene -> run LEFT expert + RIGHT partner (``Family.source``) -> apply the perturbation at the task's pause
anchor (``Family.run``; ``TaskSpec.pause`` says whether the hold is a RIGHT-tape hold or a both-arm physical hold)
-> write one Epishelf episode (same content and layout for every family, see ``Episode``).

Families (native / mug / fabrica) live in ``fermata.experts`` and register themselves with ``register``; everything
that is not physics (pause/speed sampling, A/B/C mixtures, output layout) is here.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

HZ = 250
SAMPLER = "variational-pause-loguniform-v1"
PAUSE_RANGE_S = (0.5, 4.0)


class IneligibleScene(ValueError):
    """The scene has no usable pause/anchor; the seed is skipped, not an error."""


@dataclass(frozen=True)
class Perturbation:
    kind: str = "clean"          # clean | pause | slow | fast
    seconds: float = 0.0         # pause length (physics-tick quantized)
    rate: float = 1.0            # slow/fast tape rate
    anchor_tick: int | None = None
    sampling: dict | None = field(default=None, compare=False)


@dataclass
class Source:
    """What a family records for one scene before any perturbation."""
    task: str
    seed: int
    meta: dict                   # anchors, checkpoint interval, tape length, ... (family-specific)
    payload: object = None       # family-private handle (tape arrays, controls, left reference)


@dataclass
class Episode:
    """One collected episode, identical for every family: ``frames`` are the per-control-step (15 physics ticks) observation leaves of
    the training corpus ({'observation/head_camera/rgb': [N,...], 'joint_action/vector': [N,14], 'endpose/...', ...}), ``labels`` one
    row per frame (physics_step, subtask/segment, physical_label_valid, instruction, partner exit inputs, ...), ``tape`` the RIGHT
    partner stream as replayed."""
    task: str
    seed: int
    kind: str                    # clean | pause
    frames: dict
    labels: list
    tape: dict
    meta: dict                   # episode metadata (goal, perturbation, ...); episode_id/frames are filled in by write_episode
    subgoals: list = field(default_factory=list)      # executed expert events


KINDS = {"clean": "clean", "pause": "T_pause"}


def episode_id(task: str, kind: str, seed: int) -> str:
    return f"{task}__{KINDS[kind]}__s{seed:06d}__e000"


class Family(Protocol):
    def source(self, task: str, seed: int, split: str) -> Source: ...
    def run(self, src: Source, pert: Perturbation) -> Episode: ...


FAMILIES: dict[str, Family] = {}


def register(name: str, family: Family) -> None:
    FAMILIES[name] = family



def assign_regions(scene_seeds, split: str, seed: int = 42) -> dict[int, str]:
    """Exact 13:13 (train) / 3:3 (validation) old/new pause regions, independent of collection order."""
    seeds = sorted(scene_seeds)
    n = {"train": 26, "validation": 6}[split]
    if len(seeds) != n or len(set(seeds)) != n:
        raise ValueError("region assignment needs 26 train or 6 validation source scenes")
    order = np.random.default_rng(seed).permutation(seeds)
    return {int(v): "old" if i < n // 2 else "new" for i, v in enumerate(order)}


def sample_pause(task, scene_seed, split, region, *, old_intervals, checkpoint_start, checkpoint_exit,
                 evaluation_anchor, tape_steps, old_pause_anchor=None, new_intervals=None, salt=42) -> dict:
    """C pause: log-uniform [0.5, 4] s at an anchor tick from the old region or its extension to the witnessed exit.

    Seeded by sha256 of (task, scene, split, region), so a re-run draws the same pause.
    """
    if region not in ("old", "new") or not 0 < checkpoint_start <= checkpoint_exit < tape_steps:
        raise IneligibleScene("a witnessed, nonempty checkpoint interval is required")
    old = np.zeros(tape_steps, bool)
    old_domain = np.zeros_like(old)
    for start, end, step in old_intervals:
        if not (0 < start <= end < tape_steps and step > 0):
            raise IneligibleScene("the original collection interval is invalid")
        old[int(start):int(end) + 1:int(step)] = True
        old_domain[int(start):int(end) + 1] = True
    expanded = np.zeros_like(old)
    expanded[int(checkpoint_start):int(checkpoint_exit) + 1] = True
    if not 0 <= evaluation_anchor < tape_steps or not expanded[int(evaluation_anchor)]:
        raise IneligibleScene("the evaluation anchor lies outside the physical checkpoint interval")
    anchor = max(end for _, end, _ in old_intervals) if old_pause_anchor is None else int(old_pause_anchor)
    if new_intervals is None:
        additional = expanded & ~old_domain & (np.arange(tape_steps) >= anchor)
    else:
        additional = np.zeros_like(old)
        for start, end, step in new_intervals:
            if not checkpoint_start <= start <= end <= checkpoint_exit or step < 1:
                raise IneligibleScene("a new interval must stay within the witnessed checkpoint")
            additional[int(start):int(end) + 1:int(step)] = True
        additional &= ~old_domain
    if not (old | additional)[int(evaluation_anchor)]:
        raise IneligibleScene("the old/new pause candidates exclude the evaluation anchor")
    candidates = np.flatnonzero(old if region == "old" else additional)
    if not len(candidates):
        raise IneligibleScene("the requested old/new pause region is empty")
    key = f"{SAMPLER}:{salt}:{task}:{scene_seed}:{split}:{region}".encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    requested = float(math.exp(rng.uniform(math.log(PAUSE_RANGE_S[0]), math.log(PAUSE_RANGE_S[1]))))
    steps = int(round(requested * HZ))
    tick = int(rng.choice(candidates))
    return {"protocol": SAMPLER, "region": region, "random_seed": seed, "task": task, "scene_seed": scene_seed,
            "split": split, "kind": "T_pause", "alpha": 0., "outside_dependency": False,
            "duration_distribution": "log-uniform[0.5,4]", "requested_seconds": requested, "pause_steps": steps,
            "pause_seconds": steps / HZ, "duration_quantization_seconds": 1 / HZ, "anchor_tick": tick,
            "old_intervals": old_intervals, "checkpoint_start": checkpoint_start, "old_pause_anchor": anchor,
            "new_intervals": new_intervals, "checkpoint_exit": checkpoint_exit,
            "evaluation_anchor": evaluation_anchor, "tape_steps": tape_steps,
            "event_fraction": (tick + .5) / tape_steps,
            "wait_target": "actual own-arrival and observed partner-dependency hold; not the sampled region"}


def plan(mixture: str, seeds: list[int], split: str) -> list[tuple[int, str, float | None]]:
    """(scene_seed, kind, pause_seconds_or_None) rows for a data mixture.

    A: clean only.  B: a clean + a 1 s / 2 s pause per scene, alternating.  C: pause rows are sampled later by
    ``sample_pause`` from the scene's own checkpoint; slow/fast rows are the 0.5x / 1.5x tape rescalings.
    """
    if mixture == "A":
        return [(s, "clean", None) for s in seeds]
    if mixture == "B":
        return [row for i, s in enumerate(seeds) for row in ((s, "clean", None), (s, "pause", 1.0 + i % 2))]
    if mixture == "C":
        return [(s, "pause", None) for s in seeds]
    raise ValueError(f"unknown mixture {mixture!r}")



def write_episode(ep: Episode, root: Path, split: str = "train") -> Path:
    """The one output format. The simulator environment writes the episode content (``frames.npz``, ``labels.jsonl``, ``meta.json``,
    ``subgoals.json``, ``tape.npz``, ``events.json`` = partner exit / departure timing sidecar of ``data.events``, ``row.json`` = its
    manifest row); ``data.epishelf.pack`` turns it into ``episode/`` (the stored episode ``data.dataset`` reads), here when PyAV, cv2 and
    pyarrow are importable and otherwise with ``scripts/pack.py`` in the train environment."""
    from fermata.data import epishelf, events

    eid = episode_id(ep.task, ep.kind, ep.seed)
    d = root / eid
    d.mkdir(parents=True, exist_ok=True)
    n = len(ep.labels)
    meta = {**ep.meta, "episode_id": eid, "task": ep.task, "scene_seed": ep.seed, "split": split, "kind": KINDS[ep.kind], "frames": n}
    np.savez_compressed(d / "frames.npz", **ep.frames)
    np.savez_compressed(d / "tape.npz", **ep.tape)
    for name, value in (("meta", meta), ("subgoals", ep.subgoals)):
        (d / f"{name}.json").write_text(epishelf.dumps(value, indent=1) + "\n")
    (d / "labels.jsonl").write_text("".join(epishelf.dumps(r) + "\n" for r in ep.labels))
    ticks, q = np.asarray([r["physics_step"] for r in ep.labels]), np.asarray(ep.frames["joint_action/vector"])
    timing = events.episode_events(ep.task, ep.labels, ticks, q, events.checkpoints(ep.task, ep.labels))
    (d / "events.json").write_text(epishelf.dumps(timing) + "\n")
    row = {"episode_id": eid, "task": ep.task, "split": split, "kind": KINDS[ep.kind], "scene_seed": ep.seed, "frames": n,
           "epishelf": f"{eid}/episode", "invalid_frame_indices": [r["frame_index"] for r in ep.labels if not r["physical_label_valid"]],
           "full_task_prompt": meta["goal"]}
    (d / "row.json").write_text(json.dumps(row) + "\n")
    try:
        import av, cv2, pyarrow  # noqa: F401,E401
    except ImportError:
        return d
    epishelf.pack(d)
    return d


def write_manifest(root: Path):
    """``manifest.json`` (training episode list, paths relative to it) and ``timing_sidecar.json`` of every episode under ``root``."""
    from fermata.data import events

    rows = [json.loads(p.read_text()) for p in sorted(root.glob("*/row.json"))]
    (root / "manifest.json").write_text(json.dumps({"episodes": rows}, indent=1) + "\n")
    events.write_sidecar(rows, {r["episode_id"]: json.loads((root / r["episode_id"] / "events.json").read_text()) for r in rows},
                         root / "timing_sidecar.json")


def condition_rows(condition: str, seeds: list[int]) -> list[tuple[int, str, float | None]]:
    """(seed, kind, pause_seconds) rows for one evaluation-style condition name (``fermata.tasks.CONDITIONS``)."""
    from fermata.tasks import CONDITIONS, PAUSE_SECONDS

    if condition == "Demo":
        return [(s, "clean", None) for s in seeds]
    if condition in PAUSE_SECONDS:
        return [(s, "pause", float(PAUSE_SECONDS[condition])) for s in seeds]
    raise ValueError(f"{condition!r}: collection supports Demo and Pause<N> ({CONDITIONS}); speed tapes are released data")


def collect(spec, seeds, mixture, split, out: Path, *, sample=None, rows=None) -> list[Path]:
    """Collect ``mixture`` for ``spec`` (a TaskSpec: .name/.family) into ``out``; returns the episode directories.

    ``sample(src, seed, kind, seconds)`` may build the C pause; else ``family.perturbation`` (if any), else the fixed pause
    at the family anchor ``src.meta['anchor_tick']``. ``rows`` replaces the mixture plan (see ``condition_rows``).
    """
    family = FAMILIES[spec.family]
    done, sources = [], {}
    for seed, kind, seconds in (rows if rows is not None else plan(mixture, seeds, split)):
        try:
            src = sources.get(seed) or sources.setdefault(seed, family.source(spec.name, seed, split))
            pert = Perturbation("clean")
            if kind != "clean":
                make = sample or getattr(family, "perturbation", None)   # a family may sample its own C pause (native)
                pert = make(src, seed, kind, seconds) if make else Perturbation(
                    kind, seconds, anchor_tick=src.meta.get("anchor_tick"))
            ep = family.run(src, pert)
        except IneligibleScene as err:
            (out / "rejected").mkdir(parents=True, exist_ok=True)
            (out / "rejected" / f"{spec.name}_s{seed}.json").write_text(json.dumps({"seed": seed, "why": str(err)}))
            continue
        ep.meta["perturbation"] = asdict(pert)
        done.append(write_episode(ep, out, split))
    write_manifest(out)
    return done
