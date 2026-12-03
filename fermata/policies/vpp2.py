"""VPP2 baseline: frozen generic Stage-2 video DiT + native basic action expert, monolithic H32 LEFT7 recipe.

Thin over upstream VPP2 (pin a103a1e1, weights Haodong082399/VPP2@04824ddb; it also needs the FastWAM source on
PYTHONPATH, README "train"). Input: head | left-wrist RGB side by side (224x448), left state as proprio,
frozen generic T5 text. Only the action expert trains, from `action_init` (the generic-Wan interpolation of the Stage-2
backbone, a released asset). Train under accelerate like FastWAM.
"""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF

from fermata.data.dataset import CAMERAS, EpishelfDataset, check_data, text_contexts
from fermata.policies import Policy
from fermata.policies.common import Run, sampled_indices
from fermata.policies.common import wsd_scheduler
from fermata.policies.fastwam import route_deepspeed_training_loss


def side_by_side(head, wrist):
    """Two HxWx3 uint8-derived [0,1] CHW tensors -> one 3x224x448 frame (head | wrist)."""
    return torch.cat([TF.resize(x, [224, 224], antialias=True) for x in (head, wrist)], dim=-1)


class VPP2Dataset(EpishelfDataset):
    def __init__(self, manifest, split, statistics, text_cache, **kwargs):
        super().__init__(manifest, split, horizon=32, statistics=statistics, **kwargs)
        self.weights = torch.from_numpy(self.weights)
        self.contexts = text_contexts(self.rows, text_cache)

    def __getitem__(self, index):
        item = super().__getitem__(index)
        frame = side_by_side(*(torch.from_numpy(item["images"][c]).permute(2, 0, 1).float() / 255 for c in CAMERAS))
        context, mask = self.contexts[item["prompt"]]
        return {
            "video": (frame * 2 - 1).unsqueeze(1),
            "video_num_frames": 17,
            "action": torch.from_numpy(item["action"]),
            "proprio": torch.from_numpy(item["state"]).unsqueeze(0),
            "context": context,
            "context_mask": torch.ones_like(mask),
            "action_is_pad": ~torch.from_numpy(item["action_valid"]),
            "image_is_pad": torch.zeros(1, dtype=torch.bool),
        }


def model_config(cfg, output):
    """The upstream basic-action config with this recipe's data, batch and optimizer settings."""
    from omegaconf import OmegaConf

    vp = OmegaConf.load(Path(cfg["source"]) / "configs/libero/train_action.yaml")
    vp.output_dir = str(Path(output) / "training")
    vp.batch_size, vp.gradient_accumulation_steps = cfg["microbatch_per_gpu"], cfg["gradient_accumulation"]
    vp.max_steps, vp.num_workers, vp.log_every = cfg["steps"], cfg["workers"], 1
    vp.save_every, vp.eval_every = cfg["checkpoint_interval"], cfg["validation_interval"]
    vp.learning_rate, vp.seed = cfg["learning_rate"], cfg["seed"]
    vp.reference_global_batch_size = cfg["batch"]
    if cfg.get("init_weights"):
        vp.resume_ckpt, vp.resume_ckpt_load_video = cfg["init_weights"], False
    vp.model.model_id = str(cfg["assets"])
    vp.model.dit_checkpoint_path = str(Path(cfg["assets"]) / "video-stage2-bf16.pt")
    vp.model.action_dit_pretrained_path = str(cfg["action_init"])
    vp.model.proprio_dim = 7
    vp.evaluation = {"kind": "held-out action flow loss", "samples": cfg["validation_samples"]}
    vp.wandb.enabled = False
    return vp


def train(cfg, output):
    """cfg keys: source (VPP2 checkout), assets (VPP2 weights dir), action_init, manifest, statistics, text_cache,
    init_weights (optional trained weights), steps, batch, microbatch_per_gpu, gradient_accumulation, learning_rate,
    warmup_steps, wsd_decay_fraction, checkpoint_interval, validation_interval/samples/seed, seed, workers,
    mixture, held_pose, loss_mask."""
    from torch.utils.data import DataLoader, Subset
    from vpp2.libero.runtime import create_action_model
    from vpp2.libero.trainer import LiberoTrainer
    from vpp2.utils.pytorch_utils import set_global_seed
    from vpp2.utils.samplers import ResumableEpochSampler

    rank, local = int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))
    gpus = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local)
    set_global_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    output = Path(output)
    run = Run(output, rank)
    vp = model_config(cfg, output)
    if not rank:
        from omegaconf import OmegaConf

        OmegaConf.save(vp, output / "config.yaml")
        shutil.copyfile(cfg["statistics"], output / "statistics.json")
    data = {"manifest": cfg["manifest"], "statistics": cfg["statistics"], "text_cache": cfg["text_cache"], "mixture": cfg.get("mixture")}
    train_set = VPP2Dataset(split="train", held_pose=cfg.get("held_pose"), loss_mask=cfg.get("loss_mask", False), **data)
    val_set = VPP2Dataset(split="validation", **data)
    if not rank:
        (output / "data-check.json").write_text(json.dumps(check_data(train_set, val_set), indent=2) + "\n")
    train_set.close(), val_set.close()
    steps, batch = cfg["steps"], cfg["batch"]

    class Sampler(ResumableEpochSampler):
        def __len__(self):
            return steps * batch

        def __iter__(self):
            return iter(sampled_indices(self.dataset.weights, steps, batch, cfg["seed"]))

    class Trainer(LiberoTrainer):
        def _build_scheduler(self, scheduler_type, total_train_steps, warmup_steps=0):
            return wsd_scheduler(self.optimizer, cfg["steps"], cfg["warmup_steps"], cfg["wsd_decay_fraction"])

        def _build_loader(self, dataset, worker_init_fn=None):
            self.train_sampler = Sampler(dataset, self.seed, self.batch_size, self.accelerator.num_processes)
            return DataLoader(dataset, batch_size=self.batch_size, sampler=self.train_sampler, num_workers=self.num_workers,
                              pin_memory=True, persistent_workers=self.num_workers > 0, worker_init_fn=worker_init_fn)

        def save_checkpoint(self):
            self.accelerator.wait_for_everyone()
            path = Path(self.weights_dir) / f"step_{self.global_step:06d}.pt"
            if self.accelerator.is_main_process:
                temporary = path.with_suffix(".partial")
                self.accelerator.unwrap_model(self.model).save_action_checkpoint(
                    str(temporary), vp.model.dit_checkpoint_path, step=self.global_step, resolved_cfg=vp
                )
                temporary.replace(path)
                (output / "checkpoint.json").write_text(json.dumps({"update": self.global_step, "weights": str(path)}) + "\n")
            self.accelerator.wait_for_everyone()
            return {"weights_path": str(path), "state_path": None}

        def _wandb_log(self, payload):
            if self.accelerator.is_main_process:
                run.log({"update": self.global_step, **payload})

        @torch.no_grad()
        def evaluate(self):
            model = self.accelerator.unwrap_model(self.model)
            model.eval()
            seed = cfg.get("validation_seed", 7)
            indices = torch.multinomial(val_set.weights, cfg["validation_samples"], True, generator=torch.Generator().manual_seed(seed)).tolist()
            loader = DataLoader(Subset(val_set, indices[rank::gpus]), batch_size=self.batch_size)
            total = torch.zeros(2, device=self.accelerator.device, dtype=torch.float64)
            with torch.random.fork_rng(devices=[local]):
                torch.manual_seed(seed + rank)
                for sample in loader:
                    with self.accelerator.autocast():
                        loss, _ = model.training_loss(sample)
                    n = len(sample["action"])
                    total += torch.tensor([float(loss) * n, n], device=total.device)
            total = self.accelerator.reduce(total, reduction="sum")
            self._wandb_log({"validation/action_loss": float(total[0] / total[1])})
            self._apply_train_mode(model)

    from omegaconf import OmegaConf

    kwargs = OmegaConf.to_container(vp.model, resolve=True)
    kwargs.pop("_target_")
    model = create_action_model(**kwargs, device=f"cuda:{local}", model_dtype=torch.bfloat16)
    trainer = Trainer(model, train_set, val_set, cfg=vp)
    route_deepspeed_training_loss(trainer)
    run.status(status="training", steps=steps, batch=batch, gpus=gpus)
    trainer.train()
    run.status(status="completed", updates=trainer.global_step)
    return {"updates": trainer.global_step}


class VPP2Policy(Policy):
    """Serve a trained action checkpoint (+ the config.yaml and statistics.json written by training)."""

    def __init__(self, run_dir, weights, text_cache, device="cuda"):
        from omegaconf import OmegaConf
        from vpp2.libero.runtime import create_action_model

        run_dir = Path(run_dir)
        kwargs = OmegaConf.to_container(OmegaConf.load(run_dir / "config.yaml").model, resolve=True)
        kwargs.pop("_target_")
        kwargs.update(load_text_encoder=False, action_dit_pretrained_path=None, mot_checkpoint_mixed_attn=False)
        kwargs["video_dit_config"]["use_gradient_checkpointing"] = False
        kwargs["action_dit_config"]["use_gradient_checkpointing"] = False
        self.policy = create_action_model(**kwargs, device=device, model_dtype=torch.bfloat16)
        self.policy.load_checkpoint(str(weights), load_video_from_action_checkpoint=False)
        self.policy.eval().requires_grad_(False)
        self.stats = json.loads((run_dir / "statistics.json").read_text())
        rows = [{"full_task_prompt": p} for p in json.loads((Path(text_cache) / "prompts.json").read_text())]
        self.contexts = text_contexts(rows, text_cache)

    @torch.inference_mode()
    def predict(self, obs):
        s, prompt = self.stats, obs["prompt"].strip().lower()
        context, mask = self.contexts[prompt]
        to_tensor = lambda c: torch.from_numpy(np.asarray(obs["images"][c]).copy()).permute(2, 0, 1).float() / 255  # noqa: E731
        frame = side_by_side(to_tensor("head"), to_tensor("wrist_left")) * 2 - 1
        state = np.clip((np.asarray(obs["state"], np.float32)[:7] - s["state"]["mean"]) / np.asarray(s["state"]["std"]), -5, 5)
        result = self.policy.infer_action(
            prompt=None, input_image=frame, action_horizon=32, proprio=torch.from_numpy(state.astype(np.float32)),
            context=context.unsqueeze(0).cuda(), context_mask=torch.ones_like(mask).unsqueeze(0).cuda(),
            num_video_frames=17, num_inference_steps=10, seed=int(obs["step"]),
        )["action"].numpy()
        actions = (result[:32] * np.asarray(s["action"]["std"]) + s["action"]["mean"]).astype(np.float32)
        if not np.isfinite(actions).all():
            raise RuntimeError("VPP2 emitted nonfinite actions")
        return actions
