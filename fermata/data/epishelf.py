"""Episode store (the one output format of every collection family; ``fermata.data.dataset`` reads it back).

The on-disk layout is Epishelf's (``<episode>/epishelf/``: ``episodes.arrow`` + ``steps.arrow`` Arrow IPC streams, one lossless
FFV1 video per camera in ``media/pack-0000.zip``), read and written here with pyarrow and PyAV only; the released corpora
are in this layout. Images go through the same cv2 JPEG encode/decode that RoboTwin's HDF5 writer applies, so stored
pixels equal the recorded dataset (already-encoded ``S`` byte arrays pass through). Columns: proprio (joint_action/vector),
action (next observed joint sample), action_valid, physics_step, timestamp_ns, plus every other per-frame observation leaf.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

VIDEO_RATE = 25  # frame i is stamped i / 25 s; the reader looks frames up by the stored pts
CAMERAS = {"head_camera": "head", "left_camera": "wrist_left", "right_camera": "wrist_right", "front_camera": "front"}


def dumps(value, **kw):
    return json.dumps(value, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x), **kw)


def segment_key(row):
    return row.get("segment_id"), row["subtask"], row.get("instruction")


def action_targets(q, rows):
    """One future observed joint target, never a claimed 250 Hz controller command."""
    ticks = np.asarray([r["physics_step"] for r in rows], dtype=np.int64)
    if len(q) != len(rows) or len(rows) < 2 or np.any(np.diff(ticks) < 0):
        raise ValueError("Joint samples and labels need the same nondecreasing clock")
    valid = np.zeros(len(rows), dtype=bool)
    for i, (a, b) in enumerate(itertools.pairwise(rows)):
        valid[i] = (b["physics_step"] - a["physics_step"] == 15 and a["physical_label_valid"]
                    and b["physical_label_valid"] and a.get("next_action_valid", True) and segment_key(a) == segment_key(b))
    targets = q[np.minimum(np.arange(len(q)) + 1, len(q) - 1)].copy()
    targets[~valid] = q[~valid]          # invalid boundary/terminal slot: HOLD, never next-stage motion
    return ticks, targets[:, None], valid


def flatten(obs_frames, extra=None):
    """{'observation/head_camera/rgb': array[N,...], ...}; rgb leaves become JPEG bytes (padded, as in HDF5)."""
    import cv2

    leaves: dict[str, list] = {}

    def walk(prefix, value):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(f"{prefix}/{k}" if prefix else k, v)
        else:
            leaves.setdefault(prefix, []).append(value)

    for frame in obs_frames:
        walk("", frame)
    out = {}
    for key, values in leaves.items():
        arr = np.array(values)
        if "rgb" in key and arr.dtype.kind != "S":
            enc = [cv2.imencode(".jpg", img)[1].tobytes() for img in arr]
            width = max(map(len, enc))
            arr = np.array(enc, dtype=f"S{width}")
        out[key] = arr
    out.update(extra or {})
    return out


def _encode_video(frames):
    """Lossless FFV1 (bgr0, every frame a keyframe), bit-exact Matroska bytes."""
    import io

    import av

    buf = io.BytesIO()
    with av.open(buf, "w", format="matroska", options={"fflags": "+bitexact"}) as container:
        stream = container.add_stream("ffv1", rate=VIDEO_RATE)
        stream.width, stream.height, stream.pix_fmt = frames.shape[2], frames.shape[1], "bgr0"
        stream.options = {"g": "1"}
        stream.codec_context.thread_count = 1
        for i, frame in enumerate(frames):
            out = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")
            out.pts = i
            container.mux(stream.encode(out))
        container.mux(stream.encode())
    return buf.getvalue()


def write_epishelf(dest, metadata, labels, subgoals, data):
    """``data``: output of ``flatten``. ``metadata`` needs episode_id, goal, frames."""
    import zipfile

    import cv2
    import pyarrow as pa

    dest = Path(dest)
    n = len(labels)
    if metadata["frames"] != n:
        raise ValueError("Summary and label frame counts differ")
    q = np.asarray(data["joint_action/vector"])
    if q.shape != (n, 14) or not np.isfinite(q).all():
        raise ValueError("Expected finite bilateral joint samples [N,14]")
    ticks, targets, valid = action_targets(q, labels)
    columns, videos = {}, {}
    for key, arr in data.items():
        if len(arr) != n:
            raise ValueError(f"Unaligned dataset: {key}")
        if key.endswith("/rgb"):
            videos[CAMERAS[key.split("/")[-2]]] = np.stack(
                [cv2.imdecode(np.frombuffer(bytes(arr[i]), np.uint8), cv2.IMREAD_COLOR) for i in range(n)])
        else:
            columns[key] = arr
    columns.update(proprio=q, action=targets, action_valid=valid, physics_step=ticks, timestamp_ns=ticks * 4_000_000)
    root = dest / "epishelf"
    (root / "media").mkdir(parents=True, exist_ok=True)
    episode = {"id": metadata["episode_id"], "start": 0, "length": n}
    with zipfile.ZipFile(root / "media/pack-0000.zip", "w", zipfile.ZIP_STORED) as z:
        for camera, frames in videos.items():
            z.writestr(zipfile.ZipInfo(f"00000000/{camera}.mkv", (1980, 1, 1, 0, 0, 0)), _encode_video(frames))
            episode[f"video.{camera}"] = f"zip://00000000/{camera}.mkv::media/pack-0000.zip"
            columns[f"pts.{camera}"] = np.arange(n) / VIDEO_RATE
    for name, table in (("episodes", pa.table({k: [v] for k, v in episode.items()})),
                        ("steps", pa.table({k: pa.array(np.asarray(v).tolist()) for k, v in columns.items()}))):
        with pa.OSFile(str(root / f"{name}.arrow"), "wb") as f, pa.ipc.new_stream(f, table.schema) as w:
            w.write_table(table)
    (root / "mapping.json").write_text(dumps({"schema": "fermata/episode@1", "streams": {
        k: {"dtype": str(np.asarray(v).dtype), "shape": list(np.asarray(v).shape[1:])} for k, v in columns.items()}}, indent=1) + "\n")
    (dest / "metadata.json").write_text(dumps(metadata, indent=2) + "\n")
    (dest / "subgoals.json").write_text(dumps(labels) + "\n")
    return {"episode_id": metadata["episode_id"], "frames": n, "valid_action_targets": int(valid.sum())}


class EpisodeReader:
    """One stored episode (``<episode>/epishelf``): per-frame columns and camera frames by frame index."""

    def __init__(self, root):
        import pyarrow as pa

        self.root = Path(root)
        with pa.OSFile(str(self.root / "episodes.arrow")) as f:
            (row,) = pa.ipc.open_stream(f).read_all().to_pylist()
        with pa.OSFile(str(self.root / "steps.arrow")) as f:
            self.steps = pa.ipc.open_stream(f).read_all().slice(row["start"], row["length"])
        self.id, self.refs, self.videos = row["id"], {k[6:]: v for k, v in row.items() if k.startswith("video.")}, {}

    def column(self, name):
        return np.asarray(self.steps.column(name).to_pylist())

    def frames(self, camera, indices):
        """RGB uint8 (len(indices), H, W, 3): frame i is the one stored at ``pts.<camera>[i]`` (every frame is a keyframe)."""
        if camera not in self.videos:
            import zipfile

            import av

            member, archive = self.refs[camera].removeprefix("zip://").split("::")
            z = zipfile.ZipFile(self.root / archive)
            f = z.open(member)
            container = av.open(f)
            container.streams.video[0].thread_count = 1
            self.videos[camera] = (z, f, container, self.column(f"pts.{camera}"))
        _, _, container, pts = self.videos[camera]
        stream = container.streams.video[0]
        out = []
        for i in indices:
            target = round(pts[i] / stream.time_base)
            container.seek(target, stream=stream, backward=True, any_frame=False)
            frame = next((fr for fr in container.decode(stream) if fr.pts >= target), None)
            if frame is None or frame.pts != target:
                raise ValueError(f"{self.id}: no {camera} frame at pts {target}")
            out.append(frame.to_ndarray(format="rgb24"))
        return np.stack(out)

    def close(self):
        for z, f, container, _ in self.videos.values():
            container.close(), f.close(), z.close()
        self.videos.clear()


def pack(d):
    """``<d>/{frames.npz,labels.jsonl,meta.json,subgoals.json}`` (written by ``collect.write_episode``) -> ``<d>/episode/`` (Epishelf)."""
    d = Path(d)
    with np.load(d / "frames.npz") as f:
        data = {k: f[k] for k in f.files}
    labels = [json.loads(line) for line in (d / "labels.jsonl").read_text().splitlines()]
    receipt = write_epishelf(d / "episode", json.loads((d / "meta.json").read_text()), labels,
                             json.loads((d / "subgoals.json").read_text()), data)
    (d / "frames.npz").unlink()
    return receipt
