"""pi0.5 (lerobot) on the monolithic H32 LEFT7 recipe: processor, dataset, WSD training and serving.

Inputs are head + left-wrist RGB (the pretrained right-wrist slot stays zero), the left state as a quantile-binned
text prompt and the full-task sentence. Targets are 32 absolute LEFT7 joint targets, quantile-normalized; padded
action dims are masked at the action projection and in the loss. Needs `lerobot` (pin: lerobot/pi05_base
22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0) and `sentencepiece` on PYTHONPATH / in the environment.
"""

import dataclasses
import functools
import json
import math
import random
import shutil
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_model
from torch.utils.data import DataLoader, Subset

from fermata.data.dataset import EpishelfDataset, check_data
from fermata.policies import Policy
from fermata.policies.common import Run, distributed, sampled_indices, split_batch

CAMERAS = {"head": "observation.images.cam_high", "wrist_left": "observation.images.cam_left_wrist"}
BASE_REPOSITORY, BASE_REVISION = "lerobot/pi05_base", "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"


def mask_action_input(module, args, dims=7):
    """Unsupervised action coordinates (>= dims) cannot enter the action projection."""
    x = args[0]
    return (torch.cat((x[..., :dims], torch.zeros_like(x[..., dims:])), dim=-1),)


def load_policy(checkpoint, training=True, *, monolithic=False, horizon=50, device="cuda"):
    """PI05Policy with a complete, strict weight load (the upstream loader can silently return random weights).

    monolithic=True adapts the public base: three camera slots renamed to our cameras, chunk `horizon`, bf16."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi05 import PI05Policy

    checkpoint = Path(checkpoint)
    config = PreTrainedConfig.from_pretrained(str(checkpoint))
    config.compile_model = False
    config.gradient_checkpointing = training
    config.freeze_vision_encoder = False
    config.train_expert_only = False
    config.device = device
    if monolithic:
        config.dtype = "bfloat16"
        cameras = list(config.image_features.values())
        config.input_features = {k: v for k, v in config.input_features.items() if k not in config.image_features}
        for key, feature in zip((*CAMERAS.values(), "observation.images.cam_right_wrist"), cameras, strict=True):
            config.input_features[key] = feature
        config.chunk_size = horizon
        config.n_action_steps = 5
    config.output_features["action"] = dataclasses.replace(config.output_features["action"], shape=(7,))
    policy = PI05Policy(config)
    weights = policy._fix_pytorch_state_dict_keys(load_file(str(checkpoint / "model.safetensors")), config)
    weights = {k if k.startswith("model.") else "model." + k: v for k, v in weights.items()}
    tied = (
        "model.paligemma_with_expert.paligemma.lm_head.weight",
        "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight",
    )
    if tied[0] not in weights and tied[1] in weights:
        weights[tied[0]] = weights[tied[1]]
    if tied[1] not in weights and tied[0] in weights:
        weights[tied[1]] = weights[tied[0]]
    policy.load_state_dict(weights, strict=True)
    del weights
    policy.model.action_in_proj.register_forward_pre_hook(functools.partial(mask_action_input, dims=7))
    policy.train(training)
    return policy


class Processor:
    """Native pi0.5 quantile normalization (LeRobot QUANTILES, no clipping) and state-in-prompt tokenization."""

    def __init__(self, stats, tokenizer):
        import sentencepiece

        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer))
        self.stats = stats

    @classmethod
    def from_statistics(cls, statistics, tokenizer):
        """Fit on the train split's statistics.json (data.dataset.compute_statistics)."""
        stats = json.loads(Path(statistics).read_text())
        return cls({
            "normalization": "quantiles", "eps": 1e-8, "manifest_signature": stats["manifest_signature"],
            "observation.state.q01": stats["state"]["q01"][:7], "observation.state.q99": stats["state"]["q99"][:7],
            "action.q01": stats["action"]["q01"][:7], "action.q99": stats["action"]["q99"][:7],
        }, tokenizer)

    @classmethod
    def from_checkpoint(cls, checkpoint, tokenizer):
        return cls(json.loads((Path(checkpoint) / "normalization.json").read_text()), tokenizer)

    def _quantiles(self, values, kind, *, inverse=False):
        lower = np.asarray(self.stats[f"{kind}.q01"], np.float32)
        upper = np.asarray(self.stats[f"{kind}.q99"], np.float32)
        denominator = upper - lower
        denominator = np.where(denominator == 0, np.float32(self.stats["eps"]), denominator)
        return (values + 1.0) * denominator / 2.0 + lower if inverse else 2.0 * (values - lower) / denominator - 1.0

    def prompt_text(self, q, instruction):
        q = np.asarray(q, np.float32)
        state = np.pad(self._quantiles(q[:7], "observation.state"), (0, 32 - 7))
        bins = np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1
        goal = instruction.strip().replace("_", " ").replace("\n", " ")
        return f"Task: {goal}, State: {' '.join(map(str, bins))};\nAction: "

    def inputs(self, images, q, instruction):
        ids = self.tokenizer.encode(self.prompt_text(q, instruction), add_bos=True)
        assert len(ids) <= 200, "Do not silently truncate the state prompt"
        batch = {
            key: torch.from_numpy(np.ascontiguousarray(images[camera].transpose(2, 0, 1))).float() / 255
            for camera, key in CAMERAS.items()
        }
        batch["observation.images.cam_right_wrist"] = torch.zeros_like(batch["observation.images.cam_high"])
        batch["observation.language.tokens"] = torch.tensor(ids + [0] * (200 - len(ids)))
        batch["observation.language.attention_mask"] = torch.arange(200) < len(ids)
        return batch

    def actions(self, q):
        return self._quantiles(np.asarray(q, np.float32)[..., :7], "action")

    def unnormalize(self, actions):
        return self._quantiles(np.asarray(actions, np.float32), "action", inverse=True)


class Pi05Dataset:
    """Shared Epishelf anchors as pi0.5 tensors. Normalization happens here (raw targets from the base dataset)."""

    def __init__(self, manifest, split, processor, horizon=32, held_pose=None, mixture=None, loss_mask=False):
        self.base = EpishelfDataset(manifest, split, horizon=horizon, statistics=None, held_pose=held_pose, mixture=mixture, loss_mask=loss_mask)
        self.processor = processor
        self.weights = torch.from_numpy(self.base.weights)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = self.base[index]
        batch = self.processor.inputs(item["images"], item["state"], item["prompt"])
        batch["action"] = torch.from_numpy(self.processor.actions(item["action"]))
        batch["action_valid"] = torch.from_numpy(item["action_valid"])
        return batch


def masked_mean(losses, mask):
    # a window whose slots are all masked (Fermata-mask) contributes 0
    return ((losses * mask).sum(dim=(1, 2)) / (losses.shape[-1] * mask.sum(dim=(1, 2)).clamp_min(1))).mean()


def training_loss(policy, batch, model=None, per_dimension=False):
    """Flow-matching loss with the valid-target mask. `model` is a DDP wrapper of policy.model (carries the sync)."""
    images, image_masks = policy._preprocess_images(batch)
    actions = policy.prepare_action(batch)
    losses = (model or policy.model)(
        images, image_masks, batch["observation.language.tokens"], batch["observation.language.attention_mask"],
        actions, policy.model.sample_noise(actions.shape, actions.device),
        policy.model.sample_time(actions.shape[0], actions.device),
    )[..., :7]
    mask = batch["action_valid"].unsqueeze(-1)
    return (losses, mask) if per_dimension else masked_mean(losses, mask)


def learning_rate(update, cfg):
    """schedule {"kind": "wsd", peak, warmup, decay_start, floor}: linear warmup, constant peak, linear decay to floor
    at `steps` (paper WSD20k: 2.5e-5, 1000, 16000, 0)."""
    s, steps = cfg["schedule"], cfg["steps"]
    if s["kind"] != "wsd":
        raise ValueError(f"unsupported schedule {s['kind']!r}; only 'wsd' is supported")
    if update <= s["warmup"]:
        return s["peak"] * max(0, update) / s["warmup"]
    decay = max(0, update - s["decay_start"]) / (steps - s["decay_start"])
    return s["peak"] + (s["floor"] - s["peak"]) * decay


def ensure_base(directory):
    """The pinned public pi0.5 base in `directory` (downloaded once, 14.5 GB)."""
    directory = Path(directory)
    if not all((directory / n).is_file() for n in ("config.json", "model.safetensors")):
        from huggingface_hub import hf_hub_download

        for name in ("config.json", "model.safetensors"):
            hf_hub_download(BASE_REPOSITORY, name, revision=BASE_REVISION, local_dir=str(directory))
    return directory


def train(cfg, output):
    """Fresh (or --resume'd) training. cfg keys: manifest, statistics, tokenizer, init, mixture, held_pose, loss_mask, steps, batch,
    microbatch_per_gpu, schedule, checkpoint_steps, validation_interval/samples/seed, workers, seed, execute,
    outer_checkpoint (False: skip the outer recompute, native memory-only option), resume."""
    rank, world, local = distributed()
    output = Path(output)
    torch.cuda.set_device(local)
    if world > 1:
        torch.distributed.init_process_group("nccl", timeout=timedelta(hours=1))
    micro, accumulation = split_batch(cfg["batch"], cfg["microbatch_per_gpu"], world)
    seed = cfg.get("seed", 42)
    random.seed(seed + rank), np.random.seed(seed + rank), torch.manual_seed(seed + rank), torch.cuda.manual_seed_all(seed + rank)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run = Run(output, rank)
    (output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    processor = Processor.from_statistics(cfg["statistics"], cfg["tokenizer"])
    data = {"manifest": cfg["manifest"], "processor": processor, "horizon": 32, "mixture": cfg.get("mixture")}
    train_set = Pi05Dataset(split="train", held_pose=cfg.get("held_pose"), loss_mask=cfg.get("loss_mask", False), **data)
    val_set = Pi05Dataset(split="validation", **data)
    if not rank:
        (output / "data-check.json").write_text(json.dumps(check_data(train_set.base, val_set.base), indent=2) + "\n")
    steps, workers = cfg["steps"], cfg.get("workers", 4)

    start, state = 0, None
    states = sorted((output / "checkpoints").glob("step_*/training_state.pt")) if cfg.get("resume") else []
    if states:
        state = torch.load(states[-1], map_location="cpu", weights_only=False)
        start = state["update"]
    if rank == 0 and not states:
        ensure_base(cfg["init"])
    if world > 1:
        torch.distributed.barrier()  # rank 0 restores the shared base first
    source = states[-1].parent if states else Path(cfg["init"])
    indices = sampled_indices(train_set.weights, steps, cfg["batch"], seed, rank, world)
    per_update = micro * accumulation
    loader = DataLoader(
        train_set, batch_size=micro, sampler=indices[start * per_update:], num_workers=workers, pin_memory=True,
        persistent_workers=workers > 0, prefetch_factor=2 if workers else None,
    )
    generator = torch.Generator().manual_seed(cfg.get("validation_seed", 7))
    val_indices = torch.multinomial(val_set.weights, cfg["validation_samples"], replacement=True, generator=generator).tolist()
    val_loader = DataLoader(Subset(val_set, val_indices), batch_size=micro, num_workers=min(workers, 2), pin_memory=True)

    policy = load_policy(source, monolithic=True, horizon=32)
    if cfg.get("outer_checkpoint", True) is False:
        policy.model.gradient_checkpointing_enabled = False
    policy.config.n_action_steps = cfg.get("execute", 32)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=2.5e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, foreach=False)
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
    model = None
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel

        # pi0.5 has parameters outside the flow-matching loss (e.g. the PaliGemma LM head).
        model = DistributedDataParallel(policy.model, device_ids=[local], gradient_as_bucket_view=True, find_unused_parameters=True)

    def evaluate():
        policy.eval()
        total, count = 0.0, 0
        with torch.random.fork_rng(devices=[local]), torch.no_grad():
            torch.manual_seed(cfg.get("validation_seed", 7))
            torch.cuda.manual_seed_all(cfg.get("validation_seed", 7))
            for batch in val_loader:
                batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
                losses, mask = training_loss(policy, batch, per_dimension=True)
                total += float(masked_mean(losses, mask)) * len(batch["action"])
                count += len(batch["action"])
        policy.train()
        return total / count

    def save(update, val_loss):
        if rank:
            return
        directory = output / "checkpoints" / f"step_{update:06d}"
        partial = directory.with_name(directory.name + ".partial")
        partial.mkdir(parents=True)
        save_model(policy, str(partial / "model.safetensors"))
        if cfg.get("save_training_state", False):
            torch.save({"update": update, "optimizer": optimizer.state_dict()}, partial / "training_state.pt")
            for old in (output / "checkpoints").glob("step_*/training_state.pt"):
                old.unlink()  # only the newest checkpoint keeps the (large) optimizer state
        policy.config.save_pretrained(partial)
        (partial / "normalization.json").write_text(json.dumps(processor.stats, indent=2) + "\n")
        (partial / "selection.json").write_text(json.dumps({"update": update, "validation_loss": val_loss}) + "\n")
        if directory.exists():
            shutil.rmtree(directory)
        partial.rename(directory)

    batches = iter(loader)
    run.status(status="training", steps=steps, batch=cfg["batch"], microbatch=micro, accumulation=accumulation, gpus=world)
    for update in range(start + 1, steps + 1):
        lr = learning_rate(update, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for step in range(accumulation):
            batch = {k: v.cuda(non_blocking=True) for k, v in next(batches).items()}
            assert batch["action"].shape[1:] == (32, 7)
            with model.no_sync() if model is not None and step < accumulation - 1 else nullcontext():
                loss = training_loss(policy, batch, model)
                (loss / accumulation).backward()  # DDP reduces gradients on the last micro-batch only
            losses.append(float(loss.detach()))
        grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        if world > 1:
            mean = torch.tensor(losses, device="cuda")
            torch.distributed.all_reduce(mean)
            losses = (mean / world).tolist()
        if not math.isfinite(float(grad)) or not np.isfinite(losses).all():
            raise RuntimeError("Nonfinite gradient or loss")
        optimizer.step()
        row = {"update": update, "loss": float(np.mean(losses)), "grad_norm": float(grad), "lr": lr,
               "peak_gpu_GiB": torch.cuda.max_memory_allocated() / 1024**3}
        if update % cfg["validation_interval"] == 0 or update == steps:
            row["val_loss"] = evaluate()
        run.log(row)
        if update in cfg["checkpoint_steps"] or update == steps and cfg.get("save_final", True):
            save(update, row.get("val_loss"))
    run.status(status="completed", final_update=steps)
    return {"final": row}


class Pi05Policy(Policy):
    """Serve a trained checkpoint directory (model.safetensors, config.json, normalization.json).

    `sampler(policy, batch, noise) -> normalized chunk (B, T, 7)` optionally replaces the flow sampler (RTC)."""

    def __init__(self, checkpoint, tokenizer, device="cuda", sampler=None):
        self.processor = Processor.from_checkpoint(checkpoint, tokenizer)
        self.policy = load_policy(checkpoint, training=False, device=device)
        self.device, self.sampler = device, sampler
        if hasattr(sampler, "bind"):
            sampler.bind(self)  # RTC needs the batch's observations (obs['guide'], episode ids)
        torch.set_num_threads(4)

    def reset(self, episode_id=None):
        if hasattr(self.sampler, "reset"):
            self.sampler.reset(episode_id)

    @torch.inference_mode()
    def predict_batch(self, observations):
        self.observations = observations
        records, noises = [], []
        for obs in observations:
            records.append(self.processor.inputs(obs["images"], np.asarray(obs["state"], np.float32), obs["prompt"].strip().lower()))
            generator = torch.Generator(device=self.device).manual_seed(int(obs["step"]))
            noises.append(torch.randn((self.policy.config.chunk_size, 32), generator=generator, device=self.device))
        batch = {key: torch.stack([r[key] for r in records]).to(self.device) for key in records[0]}
        noise = torch.stack(noises)
        chunk = self.sampler(self.policy, batch, noise) if self.sampler else self.policy.predict_action_chunk(batch, noise=noise)
        actions = self.processor.unnormalize(chunk.cpu().numpy())[..., :7].astype(np.float32)
        assert np.isfinite(actions).all()
        return actions

    def predict(self, obs):
        return self.predict_batch([obs])[0]
