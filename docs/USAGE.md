# CollaParte usage

- 11 tasks: 7 native RoboTwin, Hanging Mug, 3 Fabrica assemblies. The paper reports 10 (`fabrica_stool` excluded).
- The LEFT arm is the ego policy; the RIGHT arm replays a recorded partner tape.
- The simulator (sim env) and the policies (train env) are separate processes connected by a loopback socket (`fermata.remote`).

## Install: two environments

| env | Python | used for |
|---|---|---|
| sim | 3.10, SAPIEN + RoboTwin `c3ddfa8` | collect, evaluate |
| train | 3.12, torch 2.8 + lerobot 0.6.0 | train, policy server, pack |
| fastwam | 3.10, FastWAM's pinned stack | FastWAM / VPP2 only |

**sim env** (Linux, NVIDIA GPU with Vulkan):

    conda create -n collaparte-sim python=3.10 -y && conda activate collaparte-sim
    git clone https://github.com/RoboTwin-Platform/RoboTwin.git robotwin && git -C robotwin checkout c3ddfa8
    (cd robotwin && bash script/_install.sh && bash script/_download_assets.sh)
    pip install -e .[sim]
    pip install transformers==4.49.0          # Fermata-gate only
    huggingface-cli download SeonghuJeon/collaparte-assets --repo-type dataset --local-dir data/assets
    # swap in the corrected-GJK engine (keep the stock one for stock-engine collections)
    LIB=$(python -c "import importlib.util as u, pathlib; print(pathlib.Path(u.find_spec('sapien').origin).parents[1] / 'sapien.libs/libsapien.so')")
    cp "$LIB" "$LIB.stock" && cp data/assets/engine-physx531-gjk246-v1/libsapien.so "$LIB"
    export FERMATA_ROBOTWIN=$PWD/robotwin FERMATA_ASSETS=$PWD/data/assets FERMATA_AUTHKEY=any-string
    export LEFTRIGHT_SAPIEN_LIBRARY=$LIB LEFTRIGHT_ENGINE_PROTOCOL=sapien3b1-physx531-gjk2m46-v1 \
           LEFTRIGHT_GJK_TRIANGLE_THRESHOLD=1.4210854715202004e-14

- Evaluation and collection check the loaded engine first and stop if it is not the announced one.
- Stock-engine collection: copy `$LIB.stock` back and unset the three `LEFTRIGHT_*` variables.

**train env**:

    conda create -n collaparte-train python=3.12 -y && conda activate collaparte-train
    pip install torch==2.8.0 "lerobot[pi]==0.6.0" sentencepiece
    pip install -e .[train]
    pip install diffusers && export PYTHONPATH=$PWD/robotwin/policy/DP:$PYTHONPATH   # DP only
    python tools/fetch_weights.py pi05 weights      # pi0.5 base + PaliGemma tokenizer

**fastwam env** (FastWAM and VPP2; both upstreams pinned and on `PYTHONPATH`):

    git clone https://github.com/yuantianyuan01/FastWAM.git fastwam && git -C fastwam checkout 45d8e1458921d83f8ad6cf9ce993d371208dabd0
    patch -d fastwam -p1 < third_party/fastwam-45d8e145-leftright.patch
    git clone https://github.com/roboterax/video-prediction-policy-2 vpp2 && git -C vpp2 checkout a103a1e1784d3e45014549a82238894d3ed85959
    conda create -n collaparte-fastwam python=3.10 -y && conda activate collaparte-fastwam
    pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
    pip install -e ./fastwam && pip install -e .[train] numpy==1.26.4
    export PYTHONPATH=$PWD/fastwam/src:$PWD/fastwam:$PWD/vpp2/src:$PYTHONPATH
    python tools/fetch_weights.py fastwam weights/wan && export DIFFSYNTH_MODEL_BASE_PATH=$PWD/weights/wan
    python tools/fetch_weights.py vpp2 weights/vpp2

## Data and checkpoints

| Hugging Face repo | contents |
|---|---|
| `SeonghuJeon/collaparte-eval` | frozen evaluation set: 11 tasks x 200 episodes (`eval.tar`) |
| `SeonghuJeon/collaparte-assets` | YAM + Fabrica assets, corrected-GJK `libsapien.so` |
| `SeonghuJeon/collaparte-corpora` | corpora A / B / C / T: manifests, task shards, statistics, timing sidecars, text cache, `collect.tar`, `gate.tar` |
| `SeonghuJeon/fermata-{pi05,dp,fastwam,vpp2}` | `base-A20k/`, `fermata-hold/`, `fermata-mask/` |
| `SeonghuJeon/fermata-gate` | the Fermata-gate wait head |

    hf download SeonghuJeon/collaparte-eval eval.tar --repo-type dataset --local-dir data/eval && tar -xf data/eval/eval.tar -C data/eval
    hf download SeonghuJeon/collaparte-corpora --repo-type dataset --local-dir data/corpora \
        --include "*.json" --include collect.tar --include gate.tar --include "text_cache/*" --include "shards/lift_pot__*"
    for f in data/corpora/shards/*.tar; do tar -xf $f -C data/corpora; done
    hf download SeonghuJeon/fermata-pi05 --include "fermata-hold/*" --local-dir ckpt/pi05

- `hf` needs huggingface_hub >= 0.34 (train env). With an older one: `huggingface-cli download ... --include "a" "b"`.
- Download `eval.tar`, not the 4,425 loose files: without a login those hit the Hugging Face rate limit.
- A shard holds the episodes shared by the corpora in its name (`lift_pot__ABC.tar` serves A, B and C): corpus A of a task needs every
  `<task>__*.tar` whose name contains A.
- `manifest_A.json` needs every task's shard. With only some tasks extracted, use `manifest_A.<task>.json`.

## The three commands

**Collect** (sim env; `pack.py` in the train env):

    tar -xf data/corpora/collect.tar -C data/corpora
    C=data/corpora/collect/collect.json
    python scripts/collect.py --task handover_block --mixture C --seeds 8002 --out runs/collect --config $C
    python scripts/collect.py --task hanging_mug --condition Demo --seeds 620095 --out runs/collect --config $C
    python scripts/collect.py --task fabrica_beam --condition Pause1 --seeds 1000 --out runs/collect --config $C
    python scripts/pack.py runs/collect

- `--mixture A|B|C` = paper data (clean / fixed pause / sampled pause); `--condition` = one evaluation-style condition.
- Paper seeds per task: `configs/collect/coverage_seeds.json`. Engine per source: `configs/collect/engine_table.json`.
- Train on the output with `--set manifest='"runs/collect/manifest.json"' held_pose='"runs/collect/timing_sidecar.json"'`.

**Train** (train env; recipes in [configs/train/README.md](../configs/train/README.md)):

    torchrun --nproc-per-node 7 scripts/train.py configs/train/pi05_A_M1_wsd20k.json --output runs/a-m1 \
        --set manifest='"data/corpora/manifest_A.json"' statistics='"data/corpora/statistics.json"' \
              held_pose='"data/corpora/timing_sidecar_A.json"' tokenizer='"weights/paligemma.model"' init='"weights/pi05_base"'

- **Fermata-hold**: the `*_M1_*` recipes (held-pose targets via `held_pose`).
- **Fermata-mask**: the `*_lossmask_*` recipes (same `held_pose` sidecar, held slots removed from the loss).
- **Fermata-gate**: extract the A, C, T shards, then

      tar -xf data/corpora/gate.tar -C data/corpora
      python scripts/gate_features.py data/corpora/gate/manifest.json data/corpora runs/gate-features
      python scripts/train_gate.py configs/train/gate_binary_wait.json --output runs/gate --set manifest='"runs/gate-features/manifest.json"'

- FastWAM / VPP2 recipes: `source` = the upstream checkout, `action_init` = `init/action-init.pt` of the checkpoint release,
  `text_cache` = `data/corpora/text_cache` (DP uses it too).

**Evaluate** (policy server in the train env, simulator in the sim env):

    python tools/serve.py pi05    <ckpt dir> weights/paligemma.model 47123 &
    python tools/serve.py dp      <step_020000.pt> data/corpora/text_cache 47123 &
    python tools/serve.py fastwam <run dir> <run dir>/weights/step_020000.pt data/corpora/text_cache 47123 &   # fastwam env; also vpp2

    python scripts/evaluate.py --manifest data/eval/lift_pot/eval-manifest.json --condition Pause2 \
        --policy remote:47123 --out results.jsonl --config configs/eval/prefix4.yaml
    python scripts/summarize.py results*.jsonl

- `configs/eval/prefix4.yaml` is the paper protocol.
- Fermata-gate: `--config configs/eval/gate.yaml --gate ckpt/gate/binary-wait-H4/selected.pt` (the gate runs on a GPU in the evaluation process).
- Other execution rules: fixed K (`{enabled: true, fixed_execute_steps: 32}`), `{chunk_exec: te}`, `{chunk_exec: rtc}` (serve with `--rtc`).

**Evaluate with [vla-eval](https://pypi.org/project/vla-eval/)** (`pip install vla-eval==0.8.0` in both envs; 0.9+ needs Python 3.11):

    python -m fermata.vla_eval --address 127.0.0.1:8000 --args.policy remote:47123 --args.config configs/eval/prefix4.yaml &   # train env
    vla-eval run --no-docker -c configs/vla_eval/collaparte.yaml                                                            # sim env
    vla-eval export results/vla-eval/recording-<eval-id>.sqlite && python scripts/summarize.py results/vla-eval/*.json

- One frozen episode = one vla-eval task `<task>/<condition>`.
- Sharded runs: give every shard the same `--eval-id`, then export once.
- Any vla-eval model server works if it returns absolute LEFT7 targets.
