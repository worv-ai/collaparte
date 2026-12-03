# CollaParte usage details

Full reference for installation, collection, training, evaluation and the released data. The short version is in the [README](../README.md).

The code covers eleven tasks (7 native RoboTwin tasks, Hanging Mug and 3 Fabrica assemblies); the paper reports ten of them
(`fabrica_stool` excluded). The LEFT arm is the ego policy; the RIGHT arm replays a recorded 250 Hz "tape".

## Install: two environments

The simulator and the models cannot share one Python environment (SAPIEN + RoboTwin vs torch + lerobot), so they run as two processes
that talk through `fermata.remote.RemotePolicy` (loopback socket, authkey in `FERMATA_AUTHKEY`).

| env | contents | used by |
|---|---|---|
| sim | Python 3.10, SAPIEN 3.0.0b1 with the corrected-GJK PhysX build (2**-46, see `fermata/sim/physics.py`), RoboTwin @ `c3ddfa8`, numpy, scipy, pyyaml, trimesh, transforms3d (curobo/mplib for collection) | collect, evaluate (client side) |
| train | Python 3.12, torch 2.8, lerobot 0.6.0, sentencepiece, `pip install -e .[train]` (PyAV, pyarrow, OpenCV: the episode store) | train, policy server, pack |

**sim env** (Linux, NVIDIA GPU with Vulkan). RoboTwin's own installer sets up SAPIEN 3.0.0b1, mplib 0.2.1 and cuRobo (the two planners
are needed only for collection); then the RoboTwin assets, ours, and the corrected-GJK engine:

    conda create -n collaparte-sim python=3.10 -y && conda activate collaparte-sim
    git clone https://github.com/RoboTwin-Platform/RoboTwin.git robotwin && git -C robotwin checkout c3ddfa8
    (cd robotwin && bash script/_install.sh && bash script/_download_assets.sh)
    pip install -e .[sim]
    huggingface-cli download SeonghuJeon/collaparte-assets --repo-type dataset --local-dir data/assets
    # the engine: SAPIEN's libsapien.so with the 19-byte GJK patch (assets/engine-physx531-gjk246-v1, apply_gjk_patch.py rebuilds it)
    LIB=$(python -c "import importlib.util as u, pathlib; print(pathlib.Path(u.find_spec('sapien').origin).parents[1] / 'sapien.libs/libsapien.so')")
    cp "$LIB" "$LIB.stock"                                                # keep the stock engine (stock-engine collections)
    cp data/assets/engine-physx531-gjk246-v1/libsapien.so "$LIB"           # corrected engine: evaluation, corrected collections
    export FERMATA_ROBOTWIN=$PWD/robotwin FERMATA_ASSETS=$PWD/data/assets FERMATA_AUTHKEY=any-string
    export LEFTRIGHT_SAPIEN_LIBRARY=$LIB LEFTRIGHT_ENGINE_PROTOCOL=sapien3b1-physx531-gjk2m46-v1 \
           LEFTRIGHT_GJK_TRIANGLE_THRESHOLD=1.4210854715202004e-14

Every evaluation and collection first checks that the mapped `libsapien.so` is byte for byte the announced engine (`verify_loaded`), so a
wrong library stops before the first episode. For a stock-engine collection copy `$LIB.stock` back and unset the three `LEFTRIGHT_*`.

**train env** (the policy side; also runs `tools/serve.py`):

    conda create -n collaparte-train python=3.12 -y && conda activate collaparte-train
    pip install torch==2.8.0 "lerobot[pi]==0.6.0" sentencepiece
    pip install -e .[train]
    python tools/fetch_weights.py pi05 weights      # weights/pi05_base (init), weights/paligemma.model (tokenizer)

## Layout and environment variables

    FERMATA_ROBOTWIN   RoboTwin checkout (pinned commit, assets downloaded)
    FERMATA_ASSETS     embodiment + Fabrica assets: yam-120c3c8-r14-blackcam/, fabrica-215a30fe/,
                       fabrica-plumbers_block-215a30fe/, fabrica-stool_circular-215a30fe/
    FERMATA_AUTHKEY    shared secret of the policy bridge (any string)
    LEFTRIGHT_SAPIEN_LIBRARY, LEFTRIGHT_ENGINE_PROTOCOL, LEFTRIGHT_GJK_TRIANGLE_THRESHOLD   engine announcement (sim env, above)

Frozen evaluation set (per task `<task>/eval-manifest.json` + `exports/<condition>/<episode>_right.{npz,json}`; conditions Demo, Pause1/2/8/16,
Speed0.5/1.5; 200 episodes per task, 2200 total) and checkpoints are data releases, not code: point `--manifest` and `--checkpoint` at them.
Tape json files name their assets (`embodiment_dir`, `assembly_assets`) by folder; `make_env` resolves them under `FERMATA_ASSETS`.

## The three commands

**collect** (sim env, then train env; `scripts/collect.py`, `scripts/pack.py`): one loop (`fermata.collect.collect`) for all 11 tasks. The task's family
(native / mug / fabrica, `fermata/experts/`) supplies `source` (the recorded run or reference) and `run` (the reactive LEFT teacher over the possibly
perturbed RIGHT tape); everything else (pause sampling, A / B / C mixtures, the recorder `fermata.sim.record`, output layout) is shared. Every family
returns the same `Episode` (per control step of 15 physics ticks: head + left wrist RGB, joint state, endpose, per-frame labels, the partner tape) and the
loop writes one format: `<task>__<kind>__s<seed>__e000/{frames.npz, labels.jsonl, meta.json, subgoals.json, tape.npz, events.json, row.json}`, plus
`manifest.json` and `timing_sidecar.json` for the run (rejected scenes: `rejected/<task>_s<seed>.json`). The last step needs PyAV, pyarrow and OpenCV,
so it usually runs in the train env: `python scripts/pack.py <out>` turns `frames.npz` into the stored episode `episode/` that `fermata.data.dataset` reads
(`collect` does it itself when those are importable). The store (`fermata/data/epishelf.py`) is the Epishelf on-disk layout (Arrow tables + lossless FFV1
video per camera), read and written by this package alone. `events.json` is the partner exit / departure timing sidecar of the episode, annotated by the one annotator in `fermata/data/events.py` (`GATES`: per task, the dependent LEFT stage and the recorder signal that defines the partner exit); the native W2 gate predicates are recorded by `GateRecorder` in `fermata/experts/native.py`. Training on the result: `--set manifest='"<out>/manifest.json"' held_pose='"<out>/timing_sidecar.json"'`.

    tar -xf collect.tar -C data/corpora                       # collaparte-corpora: the collection inputs of the paper corpora
    C=data/corpora/collect/collect.json
    python scripts/collect.py --task lift_pot --mixture C --seeds 3008 --out runs/collect --config $C
    python scripts/collect.py --task hanging_mug --condition Demo --seeds 620095 --out runs/collect --config $C
    python scripts/collect.py --task fabrica_beam --condition Pause1 --seeds 1000 --out runs/collect --config $C

`--mixture A|B|C` is the paper data (clean / fixed pause / sampled pause), `--condition Demo|Pause<N>` one evaluation-style condition (speed tapes are
released data, not regenerated). The seeds of the paper corpora are listed per task in `configs/collect/coverage_seeds.json`. `--config` is a JSON
file with the family inputs (`fermata/experts/families.py`, paths relative to the file), and `collect/collect.json` of collaparte-corpora holds all of
them: native `{"seed_registry", "common", "corpus"}` (seed registry with the recorded clean reference of every source scene, common version and lift
profile), mug `{"setups"}` (`{seed: setup}` frozen scene setups), fabrica `{"exports", "controls"}` (scene exports and the recorded both-arm
controls per `<task>/<seed>`; without `controls` the live planner runs). The engine is explicit: stock by default, corrected for the native tasks
`corpus` names and the sources listed in `configs/collect/engine_table.json` (in the paper corpora: handover_block, handover_mic,
place_object_basket, put_bottles_dustbin, stack_blocks_three and the mug); the launcher provides it (sim env, above) and collection checks it.

**train** (train env; `configs/train/`, see its README for the paper recipes A, A-M1 (held-pose + WSD20k), AC-M1, DP, FastWAM, VPP2):

    torchrun --nproc-per-node 7 scripts/train.py configs/train/pi05_A_M1_wsd20k.json --output runs/a-m1 \
        --set manifest='"data/corpora/manifest_A.json"' statistics='"data/corpora/statistics.json"' \
              held_pose='"data/corpora/timing_sidecar_A.json"' tokenizer='"weights/paligemma.model"' init='"weights/pi05_base"'

FastWAM and VPP2 run on their upstream code, pinned and on `PYTHONPATH` (VPP2 imports FastWAM's Wan modules too):

    git clone https://github.com/yuantianyuan01/FastWAM.git fastwam && git -C fastwam checkout 45d8e1458921d83f8ad6cf9ce993d371208dabd0
    patch -d fastwam -p1 < third_party/fastwam-45d8e145-leftright.patch     # padded action dims out of the loss, bf16 DeepSpeed config
    git clone https://github.com/roboterax/video-prediction-policy-2 vpp2 && git -C vpp2 checkout a103a1e1784d3e45014549a82238894d3ed85959
    export PYTHONPATH=$PWD/fastwam/src:$PWD/fastwam:$PWD/vpp2/src:$PYTHONPATH
    python tools/fetch_weights.py fastwam weights/wan && export DIFFSYNTH_MODEL_BASE_PATH=$PWD/weights/wan   # Wan2.2-TI2V-5B
    python tools/fetch_weights.py vpp2 weights/vpp2                                                          # VPP2 `assets`

The recipes' `source` is the FastWAM / VPP2 checkout, `action_init` the `init/action-init.pt` of the fermata-fastwam / fermata-vpp2 release,
`text_cache` the `text_cache/` of collaparte-corpora (frozen T5 embeddings of the eleven task prompts; DP uses it too).

The paper's three fixes: **Fermata-hold** (held-pose targets, `held_pose` + the prefix4 rule), **Fermata-mask** and **Fermata-gate**.
Fermata-mask keeps the original targets and removes the held-pose slots (the same slots as Fermata-hold) from the loss mask: use the
`*_A_lossmask_*` recipes (`loss_mask: true`, with the same `held_pose` sidecar; a window with no valid slot contributes 0 to the loss).
Fermata-gate is a binary head p(wait) on four head-camera DINOv2 frames + task + measured LEFT7, used as an execution rule on top of fixed
K32. Its training set is A + C plus 352 partner slow / fast episodes (corpus `T` of collaparte-corpora, `manifest_T.json`); `gate.tar` holds
the per-frame wait labels and the fit / tune / test / calibration scene partition. Extract the A, C and T shards and `gate.tar` at the corpora
root, cache the DINO features (1 GPU), then train:

    tar -xf gate.tar -C data/corpora
    python scripts/gate_features.py data/corpora/gate/manifest.json data/corpora runs/gate-features
    python scripts/train_gate.py configs/train/gate_binary_wait.json --output runs/gate --set manifest='"runs/gate-features/manifest.json"'

**evaluate**: start the policy server in the train env, then the evaluation in the sim env:

    # train env (one of)
    python tools/serve.py pi05    <ckpt dir> <paligemma.model> 47123 [--rtc] [--pad 16] &
    python tools/serve.py dp      <step_020000.pt> <corpora>/text_cache 47123 &
    python tools/serve.py fastwam <run dir> <run dir>/weights/step_020000.pt <corpora>/text_cache 47123 &   # also vpp2
    # sim env (one frozen task/condition unit)
    python scripts/evaluate.py --manifest <frozen>/lift_pot/eval-manifest.json --condition Pause2 \
        --policy remote:47123 --out results.jsonl --config configs/eval/prefix4.yaml

`configs/eval/prefix4.yaml` is the paper protocol (source clock, 15 ticks per action, prefix4 execution, lift-level profile, GJK 2**-46); other rules:
`{enabled: true, fixed_execute_steps: 32}` (fixed K), `{chunk_exec: te}`, `{chunk_exec: rtc}` (serve with `--rtc`: `fermata/policies/rtc.py`).
Fermata-gate: `--config configs/eval/gate.yaml --gate <runs/gate/selected.pt>` (`chunk_exec: gate`, the gate runs in the evaluation process on a GPU
and needs the DINOv2-small weights from the Hugging Face hub). A p(wait) is computed every 4th control step; 2 consecutive p>0.5 hold the last
command, but only if over the last 3 control steps both the measured and the commanded LEFT7 range are <= 0.01 in every component; 2
consecutive p<0.5 release the hold and force a fresh policy query (`fermata.execution.WaitGate`).
Each result line has success, termination tick/reason, policy queries and K4 chunk count, scorer evidence. The table (success % per task and
condition, and the mean over the ten paper tasks): `python scripts/summarize.py results*.jsonl` (also reads vla-eval result files).

**evaluate with vla-eval**: CollaParte is also a [vla-eval](https://pypi.org/project/vla-eval/) benchmark (developed against its revision `41bd8a44`). Install it in the model env for `FermataServer` (`pip install vla-eval`) and in the sim env with
`pip install --ignore-requires-python vla-eval`: the package asks for Python 3.11, the sim env is 3.10, and the parts used here run on 3.10. `fermata.vla_eval.CollaParteBenchmark` steps the
same `fermata.evaluate.Episode` one 60 ms LEFT7 target per vla-eval step and returns the same result dict as `scripts/evaluate.py` (plus
`condition`, `eval_episode_id`); each frozen episode is one vla-eval task `<task>/<condition>`. The execution rule is the model server's job:
`fermata.vla_eval.FermataServer` wraps a policy server (`remote:<port>`, above) or a `module:factory` with `ChunkExecutor` and a rule config
(`configs/eval/prefix4.yaml`, `gate.yaml` + `gate=<selected.pt>`, ...). Any other vla-eval model server works if it returns absolute LEFT7
targets; observations carry `images.head`, `images.wrist_left`, `state` (commanded LEFT7), `measured_left7`, `task_description`.

    python -m fermata.vla_eval --address 127.0.0.1:8000 --args.policy remote:47123 --args.config configs/eval/prefix4.yaml &
    vla-eval run --no-docker -c configs/vla_eval/collaparte.yaml

Sharded: give every shard the same `--eval-id` (each shard otherwise opens its own recording DB and runs every episode), then export once:

    for i in 0 1 2 3; do vla-eval run --no-docker -c configs/vla_eval/collaparte.yaml --eval-id run1 --shard-id $i --num-shards 4 & done; wait
    vla-eval export results/vla-eval/recording-run1.sqlite
    python scripts/summarize.py results/vla-eval/*.json

Python API: `fermata.evaluate.evaluate_episode(task, Tape.load(dir, id, speed=...), policy, deadline_seconds=..., rule=Rule.from_config(...))`;
`policy.predict(obs) -> (32, 7)` absolute LEFT7 (see `fermata/policies/__init__.py`).

## Data and checkpoints

Released on Hugging Face; each repo has a card with its contents and license:

| repo | what |
|---|---|
| `SeonghuJeon/collaparte-eval` | frozen evaluation set (CC BY 4.0); the paper tables use 10 of the 11 tasks (`fabrica_stool` excluded) |
| `SeonghuJeon/collaparte-assets` | YAM + Fabrica simulator assets and the corrected-GJK `libsapien.so` |
| `SeonghuJeon/collaparte-corpora` | training corpora A / B / C and the gate's T (CC BY 4.0): manifests, task shards, statistics, timing sidecars, text cache, collection inputs, gate labels |
| `SeonghuJeon/fermata-{pi05,dp,fastwam,vpp2}` | `base-A20k/`, `fermata-hold/`, `fermata-mask/` checkpoints (model cards state the upstream terms) |
| `SeonghuJeon/fermata-gate` | binary wait gate used by "Fermata-gate" |

    huggingface-cli download SeonghuJeon/collaparte-eval    --repo-type dataset --local-dir data/eval      # assets: sim env, above
    huggingface-cli download SeonghuJeon/collaparte-corpora --repo-type dataset --local-dir data/corpora --include "*.json" "*.tar" "text_cache/*" "shards/lift_pot__*"
    for f in data/corpora/shards/*.tar; do tar -xf $f -C data/corpora; done

Training data: extract the wanted `shards/<task>__<corpora>.tar` at the corpora root and pass `--set manifest='"<root>/manifest_A.json"'
statistics='"<root>/statistics.json"' held_pose='"<root>/timing_sidecar_A.json"'` (`_AC` for corpus C); manifests hold paths relative to themselves.
`collect.tar` (collection inputs) and `gate.tar` (gate labels) extract to `collect/` and `gate/` there.

