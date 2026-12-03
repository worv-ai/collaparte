# Training recipes

| config | policy / data | steps, global batch | GPUs x micro | schedule |
|---|---|---|---|---|
| pi05_A_wsd20k | pi05, A | 20k, 128 | 8 x 16 | WSD: warmup 1000, peak 2.5e-5, hold to 16000, linear to 0 |
| pi05_A_M1_wsd20k | pi05, A + held-pose (M1) | 20k, 126 | 7 x 18, outer checkpoint off | same WSD |
| pi05_AC_M1_wsd20k | pi05, A+C (1:1) + M1 | 20k, 126 | 7 x 18, outer checkpoint off | same WSD |
| pi05_A_lossmask_wsd20k | pi05, A + Fermata-mask | 20k, 128 | 8 x 16 | same WSD |
| gate_binary_wait | Fermata-gate head, A+C DINO features (`scripts/train_gate.py`) | 5 epochs (5390 updates in the paper run), 256 | 1 | WSD: AdamW 3e-4, 5% warmup, decay last 20% |
| dp_A_20k / dp_A_M1_20k | DP, A (+M1) | 20k, 128 | 1 x 128 | WSD: warmup 500, decay last 20%, lr 1e-4 |
| fastwam_A_20k | FastWAM, A | 20k, 128 | 16 x 8 (4 nodes) | WSD: warmup 500, decay last 20%, lr 1e-4 |
| vpp2_A_20k | VPP2, A | 20k, 128 | 32 x 4 (8 nodes) | WSD: warmup 500, decay last 20%, lr 1e-4 |

All recipes, including the gate head, use a WSD (warmup-stable-decay) learning-rate schedule. All: seed 42, validation every 500 (2500 for fastwam/vpp2) on 160 fixed draws. Fill the "REQUIRED" paths (manifest, statistics,
text cache / tokenizer, init base, held_pose sidecar for M1) with `scripts/train.py --set`.

Fermata-mask recipes (`*_A_lossmask_*`, `loss_mask: true`) need the same `held_pose` timing sidecar as M1 but keep the original targets
and remove the held-pose slots from `action_valid`; they are otherwise the A recipe of the same policy (dp / fastwam / vpp2 rows:
`dp_A_lossmask_20k`, `fastwam_A_lossmask_20k`, `vpp2_A_lossmask_20k`).
