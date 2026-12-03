"""Fermata-gate: a binary wait head p(wait) on H=4 head-camera DINO frames + task + measured LEFT7, and its training.

p(wait) = "the ego is waiting at a critical point for the partner cue" = [s, e): s = entry into the critical pose, e = partner completion
onset (the timing sidecar's e_frame). The controller that turns p into hold / release lives in ``fermata.execution`` (``WaitGate``,
rule ``chunk_exec: gate``). Inference (``GatePredictor``): head RGB -> bilinear 224 (antialias) -> ImageNet norm -> frozen DINOv2-small patch
tokens (bf16, kept as fp16) -> causal window of the last H gate frames (a gap other than 4 control steps restarts it) -> head.

Training data (``train``): per episode a DINO patch cache [frames, 256, 384] fp16 (``encode`` over the head frames) plus a label .npz with
``ticks`` (physics tick per frame), ``measured_left7`` (observed proprio[:7]) and either ``wait`` + ``valid`` (bool) or the dense label
arrays ``critical / critical_valid / complete / complete_valid`` + ``checkpoint_count`` (``wait_labels``).
"""

import json
import random
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fermata.policies.common import wsd_scheduler

TASKS = ("fabrica_beam", "fabrica_plumbers_block", "fabrica_stool", "grab_roller", "handover_block", "handover_mic",
         "hanging_mug", "lift_pot", "place_object_basket", "put_bottles_dustbin", "stack_blocks_three")
DINO, REVISION = "facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056"


class PatchQueries(nn.Module):
    def __init__(self, feature_dim=384, width=128, queries=4):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, width))
        self.query = nn.Parameter(torch.randn(queries, width) * 0.02)
        self.attention = nn.MultiheadAttention(width, 4, dropout=0.0, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, patches):
        batch, history, count, channels = patches.shape
        values = self.project(patches.float().reshape(batch * history, count, channels))
        query = self.query[None].expand(batch * history, -1, -1)
        result = self.attention(query, values, values, need_weights=False)[0]
        return self.norm(query + result).reshape(batch, history, len(self.query), -1)


class CompletionHead(nn.Module):
    """Head-image history + task -> `slots` features (the binary gate uses it as its vision trunk)."""

    def __init__(self, tasks=11, history=4, feature_dim=384, width=128, slots=4):
        super().__init__()
        self.history = history
        self.pool = PatchQueries(feature_dim, width)
        self.task = nn.Embedding(tasks, width)
        self.position = nn.Parameter(torch.randn(1, history, 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, 4, width * 4, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        self.temporal = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, slots))

    def forward(self, head_patches, task):
        if head_patches.ndim != 4 or head_patches.shape[1] != self.history:
            raise ValueError("Expected the configured causal head-image history")
        tokens = self.pool(head_patches) + self.position + self.task(task)[:, None, None, :]
        return self.output(self.temporal(tokens.flatten(1, 2)).mean(dim=1))


class BinaryWait(nn.Module):
    def __init__(self, tasks=11, history=4, feature_dim=384, width=128):
        super().__init__()
        self.vision = CompletionHead(tasks, history, feature_dim, width, slots=width)
        self.proprio = nn.Sequential(nn.Linear(7, width), nn.SiLU())
        self.out = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, head_patches, measured_left7, task):
        x = torch.cat((self.vision(head_patches, task), self.proprio(measured_left7)), dim=-1)
        return {"wait": self.out(x)[:, 0]}



def dino(cache=None, device="cuda"):
    """(frozen DINOv2-small, ImageNet mean, std) at the pinned revision."""
    from transformers import Dinov2Model

    encoder = Dinov2Model.from_pretrained(DINO, revision=REVISION, cache_dir=cache, token=False).to(device).eval()
    encoder.requires_grad_(False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    return encoder, mean, std


def encode(encoder, mean, std, images, device="cuda", batched=False):
    """uint8 [N, H, W, 3] head frames -> fp16 patch tokens [N, 256, 384]. The default converts and resizes frame by frame exactly like the
    online gate; ``batched=True`` is the layout of the original training cache (one permute of the stack, bf16-noise different)."""
    dev = torch.device(device)
    resize = lambda x: F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)  # noqa: E731
    if batched:
        x = resize(torch.from_numpy(np.ascontiguousarray(images)).to(dev).permute(0, 3, 1, 2).float() / 255)
    else:
        x = torch.cat([resize(torch.from_numpy(np.ascontiguousarray(i)).to(dev).permute(2, 0, 1)[None].float() / 255) for i in images])
    with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        return encoder(pixel_values=(x - mean) / std).last_hidden_state[:, 1:].to(torch.float16)


class GatePredictor:
    """One episode session: ``probability`` once per gate step (every 4th control step, i.e. physics ticks 60 apart)."""

    def __init__(self, checkpoint, model_cache=None, device="cuda"):
        payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        config = payload["config"]
        if config["tasks"] != list(TASKS) or config.get("scope") != "binary-wait":
            raise ValueError("Not a binary wait gate checkpoint")
        self.device, self.history = torch.device(device), config["history"]
        self.model = BinaryWait(history=self.history).to(self.device).eval()
        self.model.load_state_dict(payload["model"], strict=True)
        self.encoder, self.mean, self.std = dino(model_cache, device)
        self.left_mean, self.left_std = (np.asarray(v, np.float32) for v in config["normalization"])
        self.reset()

    def reset(self):
        self.values, self.last_tick, self.task = deque(maxlen=self.history), None, None

    @torch.inference_mode()
    def probability(self, head_rgb, measured_left7, task, physics_tick):
        if task not in TASKS or (self.task is not None and task != self.task):
            raise ValueError("The gate is trained on the eleven tasks and is reset between episodes")
        self.task, tick = task, int(physics_tick)
        left = np.asarray(measured_left7, np.float32)
        if left.shape != (7,) or not np.isfinite(left).all():
            raise ValueError("Expected measured LEFT7")
        if self.last_tick is not None and tick <= self.last_tick:
            raise ValueError("Duplicate or reversed observation is not new evidence")
        if self.last_tick is not None and tick - self.last_tick != 60:
            self.values.clear()
        self.last_tick = tick
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            self.values.append(encode(self.encoder, self.mean, self.std, np.asarray(head_rgb)[None], self.device.type)[0])
            window = [self.values[max(0, len(self.values) - 1 - k)] for k in reversed(range(self.history))]
            state = torch.from_numpy((left - self.left_mean) / self.left_std).to(self.device)[None]
            wait = self.model(torch.stack(window)[None], state, torch.tensor([TASKS.index(task)], device=self.device))["wait"]
        return float(wait.float().sigmoid().cpu())



def wait_labels(row, z):
    """(wait, valid) per frame from the dense labels: wait = any checkpoint slot (critical & ~complete); known only if every slot is."""
    k = row["checkpoint_count"]
    crit, cv = z["critical"][:, :k] > 0.5, z["critical_valid"][:, :k]
    comp, mv = z["complete"][:, :k] > 0.5, z["complete_valid"][:, :k]
    target = (crit & ~comp & cv & mv).any(axis=1)
    valid = (cv & (mv | ~crit)).all(axis=1) & z.get("input_valid", np.ones(len(target), bool))
    return target, valid


def training_mask(ticks, target, valid, exclusion_ticks=50):
    """Drop +-0.2 s around label flips and repeated captures from the loss (evaluation labels are untouched)."""
    result = valid.copy()
    adjacent = valid[1:] & valid[:-1] & (np.diff(ticks) == 15)
    for change in np.flatnonzero(adjacent & (target[1:] != target[:-1])) + 1:
        result &= np.abs(ticks - ticks[change]) > exclusion_ticks
    result[1:] &= np.diff(ticks) > 0
    return result


def causal_indices(ticks, anchor, history, stride, valid):
    beginning = anchor
    while beginning > max(0, anchor - (history - 1) * stride):
        if not valid[beginning - 1] or ticks[beginning] - ticks[beginning - 1] != 15:
            break
        beginning -= 1
    return [max(beginning, anchor - offset * stride) for offset in reversed(range(history))]


def balanced_weights(records, anchors):
    """Equal task/label mass, then equal scenes (A and C of one scene share it), then frames."""
    cell_scenes, counts, keys = defaultdict(set), Counter(), []
    for episode, frame in anchors:
        row = records[episode]
        cell = row["task"], bool(row["target"][frame])
        key = (*cell, int(row["scene_seed"]))
        cell_scenes[cell].add(key[-1])
        counts[key] += 1
        keys.append(key)
    return np.asarray([1.0 / (len(cell_scenes) * len(cell_scenes[k[:2]]) * counts[k]) for k in keys])


def load_records(manifest, partitions):
    """manifest rows: task, scene_seed, partition (fit / tune / test), frames, features (.npy), labels (.npz); optional
    checkpoint_count (dense labels), invalid_frame_indices."""
    records = []
    for row in manifest["episodes"]:
        if row["partition"] not in partitions:
            continue
        with np.load(row["labels"], allow_pickle=False) as source:
            z = {k: source[k] for k in source.files}
        target, valid = (z["wait"], z["valid"]) if "wait" in z else wait_labels(row, z)
        valid = valid.copy()
        valid[row.get("invalid_frame_indices", [])] = False
        valid[1:] &= np.diff(z["ticks"]) > 0
        records.append(dict(row, ticks=z["ticks"], measured_left7=z["measured_left7"], target=target, valid=valid))
    return records


class Windows(torch.utils.data.Dataset):
    def __init__(self, records, history, norm, training):
        self.rows, self.history, self.norm, self.training = records, history, norm, training
        self.maps = [np.load(r["features"], mmap_mode="r") for r in records]
        self.anchors = []
        for e, row in enumerate(records):
            mask = training_mask(row["ticks"], row["target"], row["valid"]) if training else row["valid"]
            self.anchors.extend((e, int(t)) for t in np.flatnonzero(mask))
        self.weights = balanced_weights(records, self.anchors)

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, index):
        e, t = self.anchors[index]
        row = self.rows[e]
        stride = random.choice((2, 3, 4, 5)) if self.training else 3
        window = causal_indices(row["ticks"], t, self.history, stride, row["valid"])
        return {"patches": torch.from_numpy(self.maps[e][window].copy()),
                "left": torch.from_numpy(((row["measured_left7"][t] - self.norm[0]) / self.norm[1]).astype(np.float32)),
                "task": TASKS.index(row["task"]), "target": float(row["target"][t])}


@torch.inference_mode()
def predict(model, data, device, batch_size=512):
    model.eval()
    out = []
    for b in torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=4):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(b["patches"].to(device), b["left"].to(device), b["task"].to(device))["wait"].float().sigmoid()
        out.append(p.cpu().numpy())
    return np.concatenate(out)


def frame_metrics(data, p):
    y = np.asarray([data.rows[e]["target"][t] for e, t in data.anchors])
    yhat = p > 0.5
    tp, fp, fn, tn = (yhat & y).sum(), (yhat & ~y).sum(), (~yhat & y).sum(), (~yhat & ~y).sum()
    rec, spec, prec = tp / max(1, tp + fn), tn / max(1, tn + fp), tp / max(1, tp + fp)
    return {"accuracy": float((yhat == y).mean()), "balanced_accuracy": float((rec + spec) / 2), "precision_wait": float(prec),
            "recall_wait": float(rec), "f1_wait": float(2 * prec * rec / max(1e-9, prec + rec)), "frames": int(len(y)),
            "positive_rate": float(y.mean())}


def train(cfg, output):
    """cfg keys: manifest, history, epochs, batch_size, lr, seed, weight_decay, workers, max_steps (smoke only). The tune split picks the
    epoch (balanced accuracy); the test split is only reported. Writes config.json, metrics.jsonl, selected.pt, TEST.json."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    random.seed(cfg["seed"]), np.random.seed(cfg["seed"]), torch.manual_seed(cfg["seed"])
    device = torch.device("cuda")
    records = load_records(json.loads(Path(cfg["manifest"]).read_text()), ("fit", "tune", "test"))
    fit_left = np.concatenate([r["measured_left7"][r["valid"]] for r in records if r["partition"] == "fit"])
    norm = fit_left.mean(0).astype(np.float32), np.maximum(fit_left.std(0), 1e-3).astype(np.float32)
    split = lambda name, training=False: Windows([r for r in records if r["partition"] == name], cfg["history"], norm, training)  # noqa: E731
    fit, tune = split("fit", True), split("tune")
    config = {"scope": "binary-wait", "history": cfg["history"], "tasks": list(TASKS), "normalization": [v.tolist() for v in norm],
              "label": "any slot (critical & ~complete) = [s, e)", "epochs": cfg["epochs"], "batch_size": cfg["batch_size"],
              "lr": cfg["lr"], "selected_on": "tune balanced accuracy", "test_used_for_selection": False}
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    model = BinaryWait(history=cfg["history"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loader = torch.utils.data.DataLoader(
        fit, batch_size=cfg["batch_size"], num_workers=cfg["workers"], persistent_workers=True,
        sampler=torch.utils.data.WeightedRandomSampler(fit.weights, len(fit), replacement=True, generator=torch.Generator().manual_seed(cfg["seed"])))
    total = cfg.get("max_steps") or len(loader) * cfg["epochs"]
    sched = wsd_scheduler(opt, total, max(1, total // 20), cfg["wsd_decay_fraction"])
    step, best, start = 0, -1.0, time.monotonic()
    log = (output / "metrics.jsonl").open("a")
    for epoch in range(cfg["epochs"]):
        model.train()
        losses = []
        for b in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(b["patches"].to(device), b["left"].to(device), b["task"].to(device))["wait"]
            loss = F.binary_cross_entropy_with_logits(logit.float(), b["target"].float().to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step()
            step += 1
            losses.append(float(loss.detach()))
            if step % 200 == 0 or step == 1:
                log.write(json.dumps({"step": step, "loss": float(np.mean(losses[-200:])), "elapsed_s": time.monotonic() - start}) + "\n"), log.flush()
            if step >= total:
                break
        m = frame_metrics(tune, predict(model, tune, device))
        log.write(json.dumps({"epoch": epoch + 1, "step": step, "fit_loss": float(np.mean(losses)), "tune": m}) + "\n"), log.flush()
        if m["balanced_accuracy"] > best:
            best = m["balanced_accuracy"]
            torch.save({"model": model.state_dict(), "config": config, "epoch": epoch + 1, "step": step, "tune": m}, output / "selected.pt")
        if step >= total:
            break
    selected = torch.load(output / "selected.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(selected["model"])
    test = split("test")
    report = {"selected": {k: selected[k] for k in ("epoch", "step", "tune")}, "test_frames": frame_metrics(test, predict(model, test, device))}
    (output / "TEST.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["test_frames"]), flush=True)
