"""DINO feature cache for Fermata-gate training (train env, 1 GPU): released gate labels + corpora episodes -> a train_gate manifest.

    python scripts/gate_features.py <corpora>/gate/manifest.json <corpora> runs/gate-features
    python scripts/train_gate.py configs/train/gate_binary_wait.json --output runs/gate --set manifest='"runs/gate-features/manifest.json"'

``<corpora>`` is the collaparte-corpora root with every shard and gate.tar extracted. Per episode: all head frames -> frozen DINOv2-small
patch tokens [frames, 256, 384] fp16 (``fermata.gate.encode``, batches of 32 as in the paper cache). Finished episodes are skipped.
"""
import json
import sys
from pathlib import Path

import numpy as np

from fermata.data.epishelf import EpisodeReader
from fermata.gate import dino, encode


def main():
    manifest, corpora, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rows = json.loads(manifest.read_text())["episodes"]
    (out / "features").mkdir(parents=True, exist_ok=True)
    encoder, mean, std = dino()
    for i, row in enumerate(rows):
        path = out / "features" / f"{row['episode_id']}.npy"
        labels = manifest.parent / row["labels"]
        if not path.exists():
            episode = EpisodeReader(corpora / row["episode"] / "epishelf")
            with np.load(labels, allow_pickle=False) as z:
                if not np.array_equal(episode.column("physics_step")[:row["frames"]], z["ticks"]):
                    raise ValueError(f"{row['episode_id']}: label ticks differ from the episode clock")
            cache = np.lib.format.open_memmap(path.with_suffix(".partial.npy"), mode="w+", dtype=np.float16,
                                              shape=(row["frames"], 256, 384))
            for start in range(0, row["frames"], 32):
                index = list(range(start, min(start + 32, row["frames"])))
                cache[start:start + len(index)] = encode(encoder, mean, std, episode.frames("head", index), batched=True).cpu().numpy()
            cache.flush()
            del cache
            path.with_suffix(".partial.npy").replace(path)
            print(f"{i + 1}/{len(rows)} {row['episode_id']}", flush=True)
        row.update(features=str(path.resolve()), labels=str(labels.resolve()))
    (out / "manifest.json").write_text(json.dumps({"episodes": rows}, indent=1) + "\n")
    print(out / "manifest.json")


if __name__ == "__main__":
    main()
