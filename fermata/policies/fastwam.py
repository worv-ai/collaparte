"""FastWAM (Wan2.2-TI2V-5B video DiT + action DiT) baseline on the monolithic H32 LEFT7 recipe.

Thin over upstream FastWAM (pin 45d8e145 + third_party/fastwam-45d8e145-leftright.patch, README; DeepSpeed
ZeRO-1, bf16): head + left-wrist RGB in one 384x320 canvas, left joint state (7, zero-padded to 14) as proprio,
frozen generic T5 text, 9 video frames at stride 4. The 7 right-arm action channels are masked at the encoder.
Train under accelerate (see scripts/train.py): `accelerate launch ... scripts/train.py --policy fastwam ...`.
"""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF

from fermata.data.dataset import EpishelfDataset, check_data, text_contexts
from fermata.policies import Policy
from fermata.policies.common import Run, sampled_indices, wsd_scheduler
from fermata.policies.pi05 import mask_action_input

TASK = "robotwin_uncond_3cam_384_1e-4"


def canvas(head, wrist):
    """Head (256x320) over wrist (128x160) + an empty right-wrist slot, in [0, 1] -> one 384x320 frame stack."""
    head = TF.resize(head, [256, 320], antialias=True)
    wrist = TF.resize(wrist, [128, 160], antialias=True)
    return torch.cat((head, torch.cat((wrist, torch.zeros_like(wrist)), dim=-1)), dim=-2)


class FastWAMDataset(EpishelfDataset):
    def __init__(self, manifest, split, statistics, text_cache, **kwargs):
        super().__init__(manifest, split, horizon=32, statistics=statistics, **kwargs)
        self.weights = torch.from_numpy(self.weights)
        self.contexts = text_contexts(self.rows, text_cache)

    def __getitem__(self, index):
        item = super().__getitem__(index)
        images = self.video(index, range(0, 33, 4))
        cameras = {c: torch.from_numpy(np.stack(v)).permute(0, 3, 1, 2).float() / 255 for c, v in images.items()}
        video = canvas(cameras["head"], cameras["wrist_left"])
        context, mask = self.contexts[item["prompt"]]
        pad = lambda x: torch.nn.functional.pad(torch.from_numpy(x), (0, 7))  # noqa: E731
        return {
            "video": (video * 2 - 1).permute(1, 0, 2, 3),
            "action": pad(item["action"]),
            "proprio": pad(item["state"]).repeat(32, 1),
            "prompt": item["prompt"],
            "context": context,
            "context_mask": torch.ones_like(mask),
            "image_is_pad": torch.arange(0, 33, 4) > int(item["action_valid_original"].sum()),
            "action_is_pad": ~torch.from_numpy(item["action_valid"]),
            "action_dim_is_pad": torch.arange(14) >= 7,
            "proprio_is_pad": torch.zeros(33, dtype=torch.bool),
            "idx": int(index),
        }


def route_deepspeed_training_loss(trainer):
    """Keep native loss calls inside DeepSpeed's forward/backward hooks (accumulation scaling lives there)."""
    if trainer.accelerator.distributed_type.name == "DEEPSPEED":
        engine = trainer.model
        engine.module.forward = engine.module.training_loss
        engine.training_loss = engine.__call__


def deepspeed_config(base, output):
    """ZeRO-1 + bf16 + clip 1.0 from the upstream ZeRO-2 json (pass to `accelerate launch --deepspeed_config_file`)."""
    ds = json.loads(Path(base).read_text())
    ds.update(bf16={"enabled": True}, gradient_clipping=1.0)
    ds["zero_optimization"]["stage"] = 1
    Path(output).write_text(json.dumps(ds, indent=2) + "\n")


def train(cfg, output):
    """cfg keys: source (FastWAM checkout), manifest, statistics, text_cache, action_init, init_weights (optional trained
    .pt to start from), steps, batch, microbatch_per_gpu, gradient_accumulation, learning_rate, warmup_steps,
    wsd_decay_fraction, checkpoint_interval, validation_interval/samples/seed, seed, workers, mixture, held_pose, loss_mask.
    DIFFSYNTH_MODEL_BASE_PATH must point at the pinned Wan2.2-TI2V-5B weights."""
    from fastwam.runtime import create_fastwam
    from fastwam.trainer import Wan22Trainer
    from fastwam.utils import misc
    from fastwam.utils.pytorch_utils import set_global_seed
    from fastwam.utils.samplers import ResumableEpochSampler
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader, Subset

    rank, local = int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))
    gpus = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_global_seed(cfg["seed"])
    output = Path(output)
    run = Run(output, rank)
    with initialize_config_dir(config_dir=str(Path(cfg["source"]) / "configs"), version_base="1.3"):
        fw = compose(config_name="train", overrides=[f"task={TASK}"])
    OmegaConf.set_struct(fw, False)
    fw.output_dir = str(output / "training")
    Path(fw.output_dir).mkdir(parents=True, exist_ok=True)
    misc.register_work_dir(fw.output_dir)
    fw.batch_size, fw.gradient_accumulation_steps = cfg["microbatch_per_gpu"], cfg["gradient_accumulation"]
    fw.max_steps, fw.num_workers = cfg["steps"], cfg.get("workers", 4)
    fw.learning_rate, fw.weight_decay, fw.seed = cfg["learning_rate"], 0.01, cfg["seed"]
    fw.save_every, fw.state_save_every = cfg["checkpoint_interval"], 0
    fw.eval_every, fw.log_every = cfg["validation_interval"], 1
    trained = cfg.get("init_weights")
    fw.resume = trained
    fw.model.skip_dit_load_from_pretrain = bool(trained)
    fw.model.load_text_encoder = False
    fw.model.redirect_common_files = False
    fw.model.mot_checkpoint_mixed_attn = True
    fw.model.action_dit_pretrained_path = None if trained else cfg["action_init"]
    fw.wandb.enabled = False
    if not rank:
        OmegaConf.save(fw, output / "config.yaml")
        shutil.copyfile(cfg["statistics"], output / "statistics.json")

    data = {"manifest": cfg["manifest"], "statistics": cfg["statistics"], "text_cache": cfg["text_cache"], "mixture": cfg.get("mixture")}
    train_set = FastWAMDataset(split="train", held_pose=cfg.get("held_pose"), loss_mask=cfg.get("loss_mask", False), **data)
    val_set = FastWAMDataset(split="validation", **data)
    if not rank:
        (output / "data-check.json").write_text(json.dumps(check_data(train_set, val_set), indent=2) + "\n")
    train_set.close(), val_set.close()  # close preflight handles before DataLoader forks its workers
    steps, batch = cfg["steps"], cfg["batch"]

    class Sampler(ResumableEpochSampler):
        def __len__(self):
            return steps * batch

        def __iter__(self):
            return iter(sampled_indices(self.dataset.weights, steps, batch, cfg["seed"]))

    class Trainer(Wan22Trainer):
        def _build_scheduler(self, scheduler_type, total_train_steps, warmup_steps=0):
            return wsd_scheduler(self.optimizer, cfg["steps"], cfg["warmup_steps"], cfg["wsd_decay_fraction"])

        def save_checkpoint(self):
            self.accelerator.wait_for_everyone()
            path = Path(self.weights_dir) / f"step_{self.global_step:06d}.pt"
            if self.accelerator.is_main_process and not path.exists():
                temporary = path.with_suffix(".pt.partial")
                self.accelerator.unwrap_model(self.model).save_checkpoint(str(temporary), optimizer=None, step=self.global_step)
                temporary.replace(path)
                (output / "checkpoint.json").write_text(json.dumps({"update": self.global_step, "weights": str(path)}) + "\n")
            self.accelerator.wait_for_everyone()
            return {"weights_path": str(path), "state_path": None}

        def _build_loader(self, dataset, worker_init_fn=None):
            self.train_sampler = Sampler(dataset, self.seed, self.batch_size, self.accelerator.num_processes)
            return DataLoader(dataset, batch_size=self.batch_size, sampler=self.train_sampler, num_workers=self.num_workers,
                              pin_memory=True, persistent_workers=self.num_workers > 0, worker_init_fn=worker_init_fn)

        def _wandb_log(self, payload):
            if self.accelerator.is_main_process:
                run.log({"update": self.global_step, **payload})

        @torch.no_grad()
        def evaluate(self):
            self.model.eval()
            seed = cfg.get("validation_seed", 7)
            indices = torch.multinomial(val_set.weights, cfg["validation_samples"], True, generator=torch.Generator().manual_seed(seed)).tolist()
            loader = DataLoader(Subset(val_set, indices[rank::gpus]), batch_size=self.batch_size)
            total = torch.zeros(3, device=self.accelerator.device, dtype=torch.float64)
            model = self.accelerator.unwrap_model(self.model)
            with torch.random.fork_rng(devices=[local]):
                torch.manual_seed(seed + rank)
                for sample in loader:
                    with self.accelerator.autocast():
                        _, metrics = model.training_loss(sample)
                    n = len(sample["action"])
                    total += torch.tensor([metrics["loss_action"] * n, metrics["loss_video"] * n, n], device=total.device)
            total = self.accelerator.reduce(total, reduction="sum")
            self._wandb_log({"validation/action_loss": float(total[0] / total[2]), "validation/video_loss": float(total[1] / total[2])})
            self._set_dit_only_train_mode()

    kwargs = OmegaConf.to_container(fw.model, resolve=True)
    kwargs.pop("_target_")
    model = create_fastwam(**kwargs, model_dtype=torch.bfloat16, device=f"cuda:{local}")
    model.action_expert.action_encoder.register_forward_pre_hook(mask_action_input)
    trainer = Trainer(model, train_set, val_set, cfg=fw)
    route_deepspeed_training_loss(trainer)
    run.status(status="training", steps=steps, batch=batch, gpus=gpus)
    trainer.train()
    run.status(status="completed", updates=trainer.global_step)
    return {"updates": trainer.global_step}


class FastWAMPolicy(Policy):
    """Serve a trained weights `.pt` (+ the config.yaml and statistics.json written by training)."""

    def __init__(self, run_dir, weights, text_cache, device="cuda"):
        from fastwam.runtime import create_fastwam
        from omegaconf import OmegaConf

        run_dir = Path(run_dir)
        model = OmegaConf.to_container(OmegaConf.load(run_dir / "config.yaml").model, resolve=True)
        model.pop("_target_")
        model.update(mot_checkpoint_mixed_attn=False, skip_dit_load_from_pretrain=True, action_dit_pretrained_path=None,
                     load_text_encoder=False)
        model["video_dit_config"]["use_gradient_checkpointing"] = False
        model["action_dit_config"]["use_gradient_checkpointing"] = False
        self.policy = create_fastwam(**model, model_dtype=torch.bfloat16, device=device)
        payload = torch.load(weights, map_location="cpu", weights_only=False)
        self.policy.mot.load_state_dict(payload["mot"], strict=True)
        self.policy.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        self.policy.action_expert.action_encoder.register_forward_pre_hook(mask_action_input)
        self.policy.eval().requires_grad_(False)
        self.stats = json.loads((run_dir / "statistics.json").read_text())
        rows = [{"full_task_prompt": p} for p in json.loads((Path(text_cache) / "prompts.json").read_text())]
        self.contexts = {p: (c.to(device, torch.bfloat16), torch.ones_like(m, device=device)) for p, (c, m) in text_contexts(rows, text_cache).items()}
        torch.set_num_threads(4)

    @torch.inference_mode()
    def predict(self, obs):
        s = self.stats
        f32 = lambda v: np.asarray(v, np.float32)  # noqa: E731
        state = np.clip((f32(obs["state"])[:7] - f32(s["state"]["mean"])) / (f32(s["state"]["std"]) + 1e-8), -5, 5)
        state = np.concatenate([state, np.zeros(7, np.float32)])  # right-arm slots stay zero
        to_tensor = lambda c: torch.from_numpy(np.asarray(obs["images"][c]).copy()).permute(2, 0, 1).float() / 255  # noqa: E731
        image = canvas(to_tensor("head"), to_tensor("wrist_left")) * 2 - 1
        context, mask = self.contexts[obs["prompt"].strip().lower()]
        result = self.policy.infer_action(
            prompt=None, input_image=image, action_horizon=32, proprio=torch.from_numpy(state), context=context[None],
            context_mask=mask[None], num_inference_steps=10, seed=0,
        )["action"].numpy()[:32, :7]
        actions = result * f32(s["action"]["std"]) + f32(s["action"]["mean"])
        assert np.isfinite(actions).all()
        return actions
