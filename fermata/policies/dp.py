"""Diffusion Policy baseline: scratch ResNet18 (GroupNorm) + native ConditionalUnet1D, frozen pooled T5 text.

Needs RoboTwin's `policy/DP` source (`diffusion_policy`, pin c3ddfa8) on PYTHONPATH and `diffusers`.
Targets are the shared H32 LEFT7 chunk, mean/std normalized and clipped to +-5 by the dataset.
"""

import copy
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler, DDPMScheduler
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.ema_model import EMAModel
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from torchvision.transforms import functional as TF

from fermata.data.dataset import CAMERAS, EpishelfDataset, check_data, text_contexts
from fermata.policies import Policy
from fermata.policies.common import Run, sampled_indices, wsd_scheduler


def images_tensor(images, size):
    frames = []
    for name in CAMERAS:
        image = np.asarray(images[name])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected uint8 HWC RGB for {name}")
        frame = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255
        frames.append(TF.resize(frame, [size, size], antialias=True) * 2 - 1)
    return torch.stack(frames)


def pooled_text(rows, cache):
    return {
        prompt: (context.float() * mask[:, None]).sum(0) / mask.sum().clamp_min(1)
        for prompt, (context, mask) in text_contexts(rows, cache).items()
    }


class DPDataset(EpishelfDataset):
    def __init__(self, manifest, split, statistics, text_cache, image_size=224, horizon=32, **kwargs):
        super().__init__(manifest, split, horizon, statistics, **kwargs)
        self.text, self.image_size = pooled_text(self.rows, text_cache), image_size

    def __getitem__(self, index):
        item = super().__getitem__(index)
        return {
            "images": images_tensor(item["images"], self.image_size),
            "state": torch.from_numpy(item["state"]),
            "action": torch.from_numpy(item["action"]),
            "action_valid": torch.from_numpy(item["action_valid"]),
            "text": self.text[item["prompt"]],
        }


def masked_noise_loss(prediction, target, valid):
    if valid.shape != prediction.shape[:2]:
        raise ValueError("Action validity must match the prediction window")
    error = (prediction.float() - target.float()).square().mean(-1)
    return ((error * valid).sum(-1) / valid.sum(-1).clamp_min(1)).mean()  # an all-masked window contributes 0


class ImageDiffusionPolicy(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.horizon, self.inference_steps = settings["action_horizon"], settings["inference_steps"]
        # GroupNorm has no running statistics that the native EMA would omit.
        self.vision = resnet18(weights=None, norm_layer=lambda channels: nn.GroupNorm(channels // 16, channels))
        self.vision.fc = nn.Identity()
        self.text_projection = nn.Sequential(nn.LayerNorm(4096), nn.Linear(4096, 256), nn.Mish())
        self.noise_model = ConditionalUnet1D(
            input_dim=7, global_cond_dim=512 * 2 + 7 + 256, diffusion_step_embed_dim=256,
            down_dims=settings["unet_dims"], kernel_size=5, n_groups=8, cond_predict_scale=True,
        )
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=settings["diffusion_train_steps"], beta_schedule="squaredcos_cap_v2",
            clip_sample=False, prediction_type="epsilon",
        )

    def condition(self, batch):
        images = batch["images"]
        features = self.vision(images.flatten(0, 1)).reshape(len(images), -1)
        return torch.cat((features, batch["state"], self.text_projection(batch["text"])), dim=-1)

    def loss(self, batch):
        actions = batch["action"]
        noise = torch.randn_like(actions)
        timestep = torch.randint(self.noise_scheduler.config.num_train_timesteps, (len(actions),), device=actions.device)
        noisy = self.noise_scheduler.add_noise(actions, noise, timestep)
        prediction = self.noise_model(noisy, timestep, global_cond=self.condition(batch))
        return masked_noise_loss(prediction, noise, batch["action_valid"])

    @torch.no_grad()
    def predict(self, batch, generator=None):
        condition = self.condition(batch)
        actions = torch.randn((len(condition), self.horizon, 7), device=condition.device, generator=generator)
        scheduler = DDIMScheduler.from_config(self.noise_scheduler.config)
        scheduler.set_timesteps(self.inference_steps, device=condition.device)
        for timestep in scheduler.timesteps:
            noise = self.noise_model(actions, timestep, global_cond=condition)
            actions = scheduler.step(noise.float(), timestep, actions, eta=0).prev_sample
        return actions.clamp(-5, 5)


def train(cfg, output):
    """cfg keys: manifest, statistics, text_cache, steps, batch (= microbatch x accumulation), microbatch_per_gpu, lr,
    warmup_steps, wsd_decay_fraction, checkpoint_steps/interval, validation_*, unet_dims, diffusion_train_steps, inference_steps,
    image_size, seed, workers, mixture, held_pose, loss_mask, resume."""
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    output, run = Path(output), Run(output)
    common = {"manifest": cfg["manifest"], "statistics": cfg["statistics"], "text_cache": cfg["text_cache"],
              "image_size": cfg["image_size"], "horizon": 32, "mixture": cfg.get("mixture")}
    train_set = DPDataset(split="train", held_pose=cfg.get("held_pose"), loss_mask=cfg.get("loss_mask", False), **common)
    val_set = DPDataset(split="validation", **common)
    check_data(train_set, val_set)
    statistics, task_prompts = train_set.statistics, sorted(train_set.text)
    policy = ImageDiffusionPolicy(cfg).cuda().train()
    ema = EMAModel(copy.deepcopy(policy), power=0.75)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg["lr"], weight_decay=1e-6)
    scheduler = wsd_scheduler(optimizer, cfg["steps"], cfg["warmup_steps"], cfg["wsd_decay_fraction"])
    start, latest = 0, Path(output) / "last.pt"
    if cfg.get("resume") and latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        policy.load_state_dict(saved["policy"]), ema.averaged_model.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"]), scheduler.load_state_dict(saved["scheduler"])
        start = ema.optimization_step = saved["step"]
        torch.set_rng_state(saved["rng_cpu"]), torch.cuda.set_rng_state(saved["rng_cuda"])
    steps, batch = cfg["steps"], cfg["batch"]
    micro = cfg["microbatch_per_gpu"]
    accumulation = max(1, batch // micro)
    indices = sampled_indices(train_set.weights, steps, batch, cfg["seed"])
    indices = indices[start * batch :]
    loader = DataLoader(
        train_set, batch_size=micro, sampler=indices, num_workers=cfg["workers"], pin_memory=True,
        persistent_workers=cfg["workers"] > 0, generator=torch.Generator().manual_seed(cfg["seed"]),
    )
    val_seed = cfg.get("validation_seed", 7)
    val_indices = torch.multinomial(
        torch.as_tensor(val_set.weights), cfg["validation_samples"], replacement=True, generator=torch.Generator().manual_seed(val_seed)
    ).tolist()
    val_loader = DataLoader(val_set, batch_size=micro, sampler=val_indices)
    move = lambda b: {k: v.cuda(non_blocking=True) for k, v in b.items()}  # noqa: E731

    def save(step):
        payload = {"step": step, "settings": cfg, "statistics": statistics, "task_prompts": task_prompts,
                   "policy": policy.state_dict(), "ema": ema.averaged_model.state_dict(), "optimizer": optimizer.state_dict(),
                   "scheduler": scheduler.state_dict(), "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}
        torch.save(payload, latest.with_suffix(".partial"))
        latest.with_suffix(".partial").replace(latest)
        if step in cfg["checkpoint_steps"]:  # selected weights: EMA only, what serving reads
            torch.save({k: payload[k] for k in ("step", "settings", "statistics", "task_prompts")} | {"ema": payload["ema"]},
                       output / f"step_{step:06d}.pt")

    stream = iter(loader)
    run.status(status="training", steps=steps, batch=batch)
    for step in range(start + 1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(accumulation):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = policy.loss(move(next(stream))) / accumulation
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at optimizer update {step}")
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        ema.step(policy)
        row = {"update": step, "loss": total, "lr": optimizer.param_groups[0]["lr"]}
        if step % cfg["validation_interval"] == 0 or step == steps:
            values = []
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.no_grad():
                torch.manual_seed(val_seed)
                for b in val_loader:
                    b = move(b)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        values.extend([ema.averaged_model.loss(b).item()] * len(b["state"]))
            row["val_loss"] = sum(values) / len(values)
        run.log(row)
        if step % cfg["checkpoint_interval"] == 0 or step == steps:
            save(step)
    run.status(status="completed", final_update=steps)
    train_set.close(), val_set.close()
    return {"final": row}


class DPPolicy(Policy):
    """Serve a `step_*.pt` EMA checkpoint. The noise generator persists across calls (as in the paper's server)."""

    def __init__(self, checkpoint, text_cache):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.settings, self.statistics = payload["settings"], payload["statistics"]
        self.policy = ImageDiffusionPolicy(self.settings)
        self.policy.load_state_dict(payload["ema"], strict=True)
        self.policy.cuda().eval().requires_grad_(False)
        self.text = pooled_text([{"full_task_prompt": p} for p in payload["task_prompts"]], text_cache)
        self.generator = torch.Generator(device="cuda").manual_seed(self.settings["seed"])
        torch.set_num_threads(4)

    @torch.inference_mode()
    def predict(self, obs):
        prompt = obs["prompt"].strip().lower()
        if prompt not in self.text:
            raise ValueError(f"No shared full-task T5 embedding for instruction: {prompt!r}")
        state, a = np.asarray(obs["state"], np.float32)[:7], self.statistics
        batch = {
            "images": images_tensor(obs["images"], self.settings["image_size"])[None].cuda(),
            "state": torch.from_numpy(np.clip((state - a["state"]["mean"]) / a["state"]["std"], -5, 5).astype(np.float32))[None].cuda(),
            "text": self.text[prompt][None].cuda(),
        }
        with torch.autocast("cuda", dtype=torch.bfloat16):
            normalized = self.policy.predict(batch, self.generator).float().cpu().numpy()[0]
        actions = (normalized * np.asarray(a["action"]["std"]) + np.asarray(a["action"]["mean"])).astype(np.float32)
        if not np.isfinite(actions).all():
            raise FloatingPointError("DP returned a nonfinite joint target")
        return actions
