<h1 align="center">CollaParte</h1>

<p align="center"><b>Benchmarking and Improving Robot Policies under Timing Shifts of Uncontrolled Partners</b></p>

<p align="center">
Hyeongmin Lee<sup>1*</sup>, Seonghu Jeon<sup>2,4*</sup>, Sunghwan Hong<sup>3</sup>, Jaeyoon Jung<sup>4</sup>, Suhwan Choi<sup>5</sup>,
Jin Hyeon Kim<sup>2,4</sup>, Seungryong Kim<sup>2,6†</sup>, Yunsung Lee<sup>4†</sup>
</p>

<p align="center">
<sup>1</sup>Seoul National University of Science and Technology &nbsp; <sup>2</sup>KAIST &nbsp; <sup>3</sup>ETH Zurich &nbsp;
<sup>4</sup>Maum.ai &nbsp; <sup>5</sup>Seoul National University &nbsp; <sup>6</sup>Intent Robotics<br>
<sub>* equal contribution &nbsp; † co-corresponding authors</sub>
</p>

![CollaParte overview](docs/teaser.png)

<p align="center">
<a href="https://worv-ai.github.io/collaparte/"><img src="docs/badges/project-page.svg" alt="Project Page" height="32"></a>
<!-- TODO: replace with the arXiv abstract URL -->
<a href="https://arxiv.org/abs/placeholder"><img src="docs/badges/paper.svg" alt="Paper" height="32"></a>
<a href="docs/USAGE.md"><img src="docs/badges/usage.svg" alt="Usage" height="32"></a>
<a href="#citation"><img src="docs/badges/bibtex.svg" alt="BibTeX" height="32"></a>
</p>

When the partner arm pauses 8–16 s, pi0.5 drops from 46% to 10% success.
**Fermata** stops it from leaving the wait early and recovers 27–34%.

- **CollaParte**: the ego policy runs the left arm, and a partner that replays a recorded motion runs the right. At test time the
  partner pauses before its cue (1/2/8/16 s) or moves at 0.5x/1.5x speed.
- **Fermata-hold** trains on the held pose during waits. **Fermata-mask** drops the departure from the loss.
  **Fermata-gate** holds the unchanged policy while a binary gate detects a wait.

The package `fermata` covers collection, training (pi0.5, DP, FastWAM, VPP2, the wait gate) and evaluation.

## Quick start

Two environments: **sim** (Python 3.10, SAPIEN + RoboTwin) and **train** (Python 3.12, torch + lerobot 0.6.0).
Install steps, versions and environment variables are in [docs/USAGE.md](docs/USAGE.md#install-two-environments).

    # collect (sim env)
    python scripts/collect.py --task lift_pot --mixture C --seeds 3008 --out runs/collect --config data/corpora/collect/collect.json

    # train (train env)
    torchrun --nproc-per-node 7 scripts/train.py configs/train/pi05_A_M1_wsd20k.json --output runs/a-m1 --set ...

    # evaluate: policy server (train env), then the simulator (sim env)
    python tools/serve.py pi05 <ckpt> weights/paligemma.model 47123 &
    python scripts/evaluate.py --manifest <eval>/lift_pot/eval-manifest.json --condition Pause2 \
        --policy remote:47123 --out results.jsonl --config configs/eval/prefix4.yaml

Training recipes are in [configs/train/README.md](configs/train/README.md). Fermata-gate evaluation uses `configs/eval/gate.yaml`.
vla-eval runs and the success table (`scripts/summarize.py`) are in [docs/USAGE.md](docs/USAGE.md#the-three-commands).

## Data and checkpoints

Released on Hugging Face: the frozen evaluation set, simulator assets, training corpora, and checkpoints of every policy with and
without Fermata. Repository names and download steps are in [docs/USAGE.md](docs/USAGE.md#data-and-checkpoints).

## License

Apache License 2.0. RoboTwin, SAPIEN, LeRobot, pi0.5, FastWAM, VPP2 and the Fabrica assets keep their own licenses.

## Citation

```bibtex
@article{lee2026collaparte,
  title   = {Benchmarking and Improving Robot Policies under Timing Shifts of Uncontrolled Partners},
  author  = {Lee, Hyeongmin and Jeon, Seonghu and Hong, Sunghwan and Jung, Jaeyoon and
             Choi, Suhwan and Kim, Jin Hyeon and Kim, Seungryong and Lee, Yunsung},
  journal = {arXiv preprint},
  year    = {2026}
}
```
