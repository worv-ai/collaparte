"""Download the pinned public weights the recipes start from (train env, needs huggingface_hub).

    python tools/fetch_weights.py pi05 DEST      # pi0.5 base (DEST/pi05_base: init=) + PaliGemma tokenizer (DEST/paligemma.model: tokenizer=)
    python tools/fetch_weights.py fastwam DEST   # Wan2.2-TI2V-5B (DiT shards, VAE, T5 tokenizer, config): DIFFSYNTH_MODEL_BASE_PATH=DEST
    python tools/fetch_weights.py vpp2 DEST      # VPP2 VAE + CLIP, and video-stage2-bf16.pt: the `assets` directory of the VPP2 recipes

video-stage2-bf16.pt is the published fp32 checkpoints_video/vpp2-video-stage2-17f.pth (65.6 GB) cast to a flat bf16 state
dict (32.8 GB) and checked against the fingerprints of the file the paper used; the download needs about 100 GB of scratch.
The `action-init.pt` files of both recipes are in the fermata-fastwam / fermata-vpp2 checkpoint releases (`init/`).
"""
import hashlib
import math
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

WAN = ("Wan-AI/Wan2.2-TI2V-5B", "921dbaf3f1674a56f47e83fb80a34bac8a8f203e")
VPP2 = ("Haodong082399/VPP2", "04824ddb3aae11f13db50984ed7d540c3b77dd9f")
STAGE2_FINGERPRINT = {  # (shape, sum, sum of |x|) of three tensors of the bf16 file used for the paper
    "blocks.0.cross_attn.k.bias": ([5120], -0.1355256736278534, 58.328941345214844),
    "blocks.27.cross_attn.v.bias": ([5120], 0.06963447481393814, 2.399784803390503),
    "time_projection.1.weight": ([30720, 5120], -38962.234375, 1074462.25),
}


TOKENIZER = ("https://storage.googleapis.com/big_vision/paligemma_tokenizer.model",
             "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6")


def pi05(dest):
    from fermata.policies.pi05 import ensure_base

    ensure_base(dest / "pi05_base")
    target = dest / "paligemma.model"
    if not target.is_file():
        data = urllib.request.urlopen(TOKENIZER[0]).read()
        if hashlib.sha256(data).hexdigest() != TOKENIZER[1]:
            raise ValueError("paligemma tokenizer differs from the pinned file")
        target.write_bytes(data)


def fastwam(dest):
    snapshot_download(WAN[0], revision=WAN[1], local_dir=dest / WAN[0], allow_patterns=[
        "config.json", "configuration.json", "diffusion_pytorch_model*", "Wan2.2_VAE.pth", "google/umt5-xxl/*"])
    snapshot_download("Wan-AI/Wan2.1-T2V-1.3B", local_dir=dest / "Wan-AI/Wan2.1-T2V-1.3B", allow_patterns=[
        "google/umt5-xxl/tokenizer.json", "google/umt5-xxl/tokenizer_config.json", "google/umt5-xxl/special_tokens_map.json"])


def vpp2(dest):
    import torch

    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        for name in ("Wan2.1_VAE.pth", "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"):
            if not (dest / name).is_file():
                shutil.copyfile(hf_hub_download(VPP2[0], f"checkpoints/Wan2.1-I2V-14B-480P/{name}", revision=VPP2[1],
                                                local_dir=scratch), dest / name)
        target = dest / "video-stage2-bf16.pt"
        if target.is_file():
            return
        path = hf_hub_download(VPP2[0], "checkpoints_video/vpp2-video-stage2-17f.pth", revision=VPP2[1], local_dir=scratch)
        source = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        while not any(torch.is_tensor(v) for v in source.values()):  # unwrap {"dit"|"state_dict"|"module"|...: {...}}
            (source,) = [v for v in source.values() if isinstance(v, dict)]
        flat = {k.removeprefix("module."): v.to(torch.bfloat16) for k, v in source.items() if torch.is_tensor(v)}
        if len(flat) != 1303:
            raise ValueError(f"expected 1303 tensors, got {len(flat)}")
        for key, (shape, total, absolute) in STAGE2_FINGERPRINT.items():
            t = flat[key].float()
            if list(t.shape) != shape or not math.isclose(float(t.sum()), total, rel_tol=1e-3, abs_tol=1e-3) \
                    or not math.isclose(float(t.abs().sum()), absolute, rel_tol=1e-4):
                raise ValueError(f"video-stage2 fingerprint differs at {key}")
        torch.save(flat, target.with_suffix(".partial"))
        target.with_suffix(".partial").replace(target)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("pi05", "fastwam", "vpp2"):
        raise SystemExit(__doc__)
    {"pi05": pi05, "fastwam": fastwam, "vpp2": vpp2}[sys.argv[1]](Path(sys.argv[2]))
