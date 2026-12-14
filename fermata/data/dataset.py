"""Stored episodes (fermata.data.epishelf) -> (images, left state, H32 LEFT7 targets, valid mask), sampler weights and held-pose targets.

One weighted anchor list is shared by every policy family. Targets are the next observed left-arm joints;
only real 15-physics-tick edges are supervised and the valid mask is a cumulative prefix.
"""

import hashlib
import json
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

# Training mixtures = per-task sampling probability of each episode kind (None: uniform over the kinds present).
# A: clean demonstrations only. A+C: A (clean) 1 : C 1, C = pause 0.5 / slow+fast 0.5.
MIXTURES = {"A": None, "A+C": {"clean": 0.5, "T_pause": 0.25, "T_slowfast": 0.25}}
CAMERAS = ("head", "wrist_left")


def manifest_signature(manifest):
    rows = [{k: r[k] for k in ("episode_id", "epishelf", "frames", "invalid_frame_indices")} for r in manifest["episodes"]]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def continuous_targets(q, ticks, anchor, horizon, physical_valid=None, dims=7):
    """Next observed joint targets from `anchor`; only 15-physics-tick edges are valid, as a cumulative prefix."""
    steps = anchor + np.arange(horizon)
    source = np.minimum(steps, len(q) - 1)
    target = np.minimum(steps + 1, len(q) - 1)
    valid = (steps + 1 < len(q)) & (ticks[target] - ticks[source] == 15)
    if physical_valid is not None:
        valid &= physical_valid[source] & physical_valid[target]
    valid = np.logical_and.accumulate(valid)
    target = np.minimum(target, anchor + int(valid.sum()))
    return q[target, :dims].copy(), valid


def held_pose_slots(valid, q, t, events):
    """(d, slots): the next partner exit's pre-departure frame d_proxy_frame and the valid slots t + k + 1 >= d, or None."""
    upcoming = [e for e in events if int(e["e_frame"]) > int(t)]
    if not upcoming:
        return None
    d = int(min(upcoming, key=lambda e: (int(e["e_frame"]), int(e["gate_index"])))["d_proxy_frame"])
    if not 0 < d < len(q):
        raise ValueError("Held pose needs a recorded pre-departure frame q[d-1]")
    return d, (int(t) + np.arange(len(valid)) + 1 >= d) & valid


def held_pose_targets(action, valid, q, t, events):
    """Fermata held-pose targets (M1): inside a partner wait, supervise the pose the ego held before it stopped.

    events: the episode's partner-checkpoint exits [{"e_frame", "d_proxy_frame", "gate_index"}, ...] from the timing
    sidecar (data/events.py). For the next exit after anchor t, every valid slot k with t + k + 1 >= d_proxy_frame
    becomes q[d_proxy_frame - 1, :7]. Invalid slots and the mask are left untouched. (Fermata-mask keeps the targets and
    drops the same slots from the loss mask instead: `loss_mask=True` in EpishelfDataset.)
    """
    found = held_pose_slots(valid, q, t, events)
    if found is None:
        return action
    d, slots = found
    action = action.copy()
    action[slots] = q[d - 1, : action.shape[1]]
    return action


def text_contexts(rows, cache):
    """Frozen generic T5 embeddings (DP / FastWAM / VPP2 text input); no text encoder is loaded."""
    import torch

    contexts = {}
    for text in {row["full_task_prompt"].strip().lower() for row in rows}:
        path = Path(cache) / (hashlib.sha256(text.encode()).hexdigest() + ".t5_len128.wan22ti2v5b.pt")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        context, mask = payload["context"], payload["mask"].bool()
        if context.shape != (128, 4096) or mask.shape != (128,) or not torch.isfinite(context).all():
            raise ValueError(f"Invalid text cache: {path}")
        context[~mask] = 0
        contexts[text] = context, mask
    return contexts


class EpishelfDataset:
    """Lazy images and compact joint arrays; `weights` give the shared sampler: uniform task, kind (per mixture),
    episode, valid frame. `held_pose` is a timing-sidecar path (train split only): held-pose targets (Fermata-hold), or with
    `loss_mask=True` the original targets with the held-pose slots removed from `action_valid` (Fermata-mask; the
    unmasked mask stays in `action_valid_original`). Row paths (`epishelf`) may be relative to the manifest."""

    def __init__(self, manifest, split, horizon=32, statistics=None, held_pose=None, mixture=None, loss_mask=False):
        from fermata.data.epishelf import EpisodeReader

        self.index = Path(manifest)
        manifest = json.loads(self.index.read_text())
        self.held_pose = json.loads(Path(held_pose).read_text())["episodes"] if held_pose and split == "train" else None
        if loss_mask and not held_pose:
            raise ValueError("loss_mask needs the held_pose timing sidecar")
        self.loss_mask = loss_mask and split == "train"
        self.rows = [row for row in manifest["episodes"] if row["split"] == split]
        if not self.rows:
            raise ValueError(f"No {split} episodes in {self.index}")
        self.horizon = horizon
        self.statistics = json.loads(Path(statistics).read_text()) if statistics else None
        self.readers = OrderedDict()
        self.joints, self.ticks, self.physical_valid, anchors, weights = [], [], [], [], []
        counts = Counter((r["task"], r["kind"]) for r in self.rows)
        task_kinds = {r["task"]: {s["kind"] for s in self.rows if s["task"] == r["task"]} for r in self.rows}
        kind_weights = MIXTURES[mixture] if isinstance(mixture, str) else (mixture or manifest.get("kind_sampling_weights"))
        if kind_weights is not None and (
            any(set(kind_weights) != kinds for kinds in task_kinds.values())
            or any(not np.isfinite(v) or v <= 0 for v in kind_weights.values())
            or not np.isclose(sum(kind_weights.values()), 1)
        ):
            raise ValueError("kind weights must assign positive probabilities summing to one to every task's kinds")
        for episode_index, row in enumerate(self.rows):
            if not row["full_task_prompt"].strip():
                raise ValueError("Every episode requires full_task_prompt")
            episode = EpisodeReader(self.index.parent / row["epishelf"] / "epishelf")
            if episode.id != row["episode_id"]:
                raise ValueError("Manifest and stored episode IDs differ")
            q = episode.column("proprio")[: row["frames"]].astype(np.float32)
            ticks = episode.column("physics_step")[: row["frames"]].astype(np.int64)
            if q.shape != (row["frames"], 14) or not np.isfinite(q).all():
                raise ValueError("Expected finite bilateral observed joint samples")
            physical = np.ones(len(q), dtype=bool)
            physical[row["invalid_frame_indices"]] = False
            valid = np.flatnonzero((np.diff(ticks) == 15) & physical[:-1] & physical[1:])
            if not len(valid):
                raise ValueError(f"No valid temporal anchors: {row['episode_id']}")
            if self.held_pose is not None:
                timing = self.held_pose[row["episode_id"]]
                if any(timing[k] != row[k] for k in ("task", "split", "frames", "scene_seed")):
                    raise ValueError(f"Held-pose sidecar and manifest differ: {row['episode_id']}")
            self.joints.append(q)
            self.ticks.append(ticks)
            self.physical_valid.append(physical)
            anchors.extend((episode_index, int(t)) for t in valid)
            kind_probability = kind_weights[row["kind"]] if kind_weights is not None else 1 / len(task_kinds[row["task"]])
            weights.extend([kind_probability / (len(task_kinds) * counts[row["task"], row["kind"]] * len(valid))] * len(valid))
        self.anchors = np.asarray(anchors, dtype=np.int64)
        self.weights = np.asarray(weights, dtype=np.float64)

    def __len__(self):
        return len(self.anchors)

    def close(self):
        for episode in self.readers.values():
            episode.close()
        self.readers.clear()

    def episode(self, episode_index):
        from fermata.data.epishelf import EpisodeReader

        if episode_index not in self.readers:
            self.readers[episode_index] = EpisodeReader(self.index.parent / self.rows[episode_index]["epishelf"] / "epishelf")
            if len(self.readers) > 4:
                self.readers.popitem(last=False)[1].close()
        self.readers.move_to_end(episode_index)
        return self.readers[episode_index]

    def normalize(self, value, kind):
        if self.statistics is None:
            return np.asarray(value, dtype=np.float32)
        stats = self.statistics[kind]
        return np.clip((value - np.asarray(stats["mean"])) / np.asarray(stats["std"]), -5, 5).astype(np.float32)

    def __getitem__(self, index):
        episode_index, t = self.anchors[index]
        row, episode = self.rows[episode_index], self.episode(episode_index)
        q = self.joints[episode_index]
        action, valid = continuous_targets(q, self.ticks[episode_index], t, self.horizon, self.physical_valid[episode_index])
        loss_valid = valid
        if self.held_pose is not None:
            events = self.held_pose[row["episode_id"]]["events"]
            if self.loss_mask:
                found = held_pose_slots(valid, q, t, events)
                loss_valid = valid & ~found[1] if found else valid
            else:
                action = held_pose_targets(action, valid, q, t, events)
        return {
            "images": {camera: episode.frames(camera, [t])[0] for camera in CAMERAS},
            "state": self.normalize(q[t, :7], "state"),
            "action": self.normalize(action, "action"),
            "action_valid": loss_valid,
            "action_valid_original": valid,
            "prompt": row["full_task_prompt"].strip().lower(),
        }

    def video(self, index, offsets):
        """Frames at anchor + offsets, clipped to the last supervised step (FastWAM video target)."""
        episode_index, t = self.anchors[index]
        episode = self.episode(episode_index)
        _, valid = continuous_targets(
            self.joints[episode_index], self.ticks[episode_index], t, max(offsets), self.physical_valid[episode_index]
        )
        indices = np.minimum(t + np.asarray(offsets), t + int(valid.sum()))
        return {camera: episode.frames(camera, indices) for camera in CAMERAS}


def check_data(train, validation):
    """Scene-disjoint splits, normalized sampler weights, left-arm shapes and a valid first target."""
    if {(r["task"], r["scene_seed"]) for r in train.rows} & {(r["task"], r["scene_seed"]) for r in validation.rows}:
        raise ValueError("Train and validation share scene seeds")
    for data in (train, validation):
        if not np.isclose(data.weights.sum(), 1):
            raise ValueError("Unnormalized sampling weights")
        for i in (0, len(data) - 1):
            item = EpishelfDataset.__getitem__(data, i)
            if item["state"].shape != (7,) or item["action"].shape != (data.horizon, 7) or not item["action_valid_original"][0]:
                raise ValueError("Unexpected left-arm item")
        data.close()
    return {"train_anchors": len(train), "validation_anchors": len(validation)}


def compute_statistics(manifest, output=None):
    """Train-split mean/std/q01/q99 of the 7 left joints (state q[t], action q[t+1]) over valid anchors."""
    manifest = Path(manifest)
    train = EpishelfDataset(manifest, "train")
    state, action = [], []
    for q, ticks, physical in zip(train.joints, train.ticks, train.physical_valid, strict=True):
        valid = np.flatnonzero((np.diff(ticks) == 15) & physical[:-1] & physical[1:])
        state.append(q[valid, :7])
        action.append(q[valid + 1, :7])
    statistics = {"source_manifest": str(manifest.resolve()), "split": "train", "action_dim": 7,
                  "manifest_signature": manifest_signature(json.loads(manifest.read_text()))}
    for kind, values in (("state", state), ("action", action)):
        array = np.concatenate(values)
        statistics[kind] = {
            "mean": array.mean(axis=0, dtype=np.float64).tolist(),
            "std": np.maximum(array.std(axis=0, dtype=np.float64), 1e-6).tolist(),
            "q01": np.quantile(array, 0.01, axis=0).tolist(),
            "q99": np.quantile(array, 0.99, axis=0).tolist(),
            "count": len(array),
        }
    if output:
        Path(output).write_text(json.dumps(statistics, indent=2) + "\n")
    return statistics
