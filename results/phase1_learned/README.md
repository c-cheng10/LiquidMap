# Phase 1 learned models: CfC vs GRU packet classifiers (workstream A4)

**Bottom line.** On clean events the CfC and the GRU are tied (pooled eval AUC 0.698 ± 0.008 vs
0.701 ± 0.007, 5 seeds each). When events are dropped at eval time the CfC holds up better: at 90% drop
it scores 0.647 ± 0.010 against the GRU's 0.612 ± 0.019. That repeats the cfc_dronetracking pattern.
But neither model beats plain event count inside a sequence. Count's mean per-sequence AUC is 0.650.
The CfC gets 0.631 ± 0.013 and the GRU 0.633 ± 0.013. The learned models only win on pooled AUC, and
that edge comes from scoring whole sequences higher or lower, not from finding the movers within one.
So H1 holds only in a narrow, relative sense. The CfC is more robust to drop than an equal-size GRU, but
on this data both are worse than counting events.

## What was run

- **Evaluation unit.** The PLAN.md unit, taken from A3's `phase1_baselines` (`window_bounds`, the
  exact `events` slice, `iter_patch_labels`, `roc_auc`, `best_threshold`, `iou_at_threshold`). I checked
  that my samples match `iter_patch_labels` exactly, on (window, patch, label), for train scene15_06
  and eval scene13_05. My count AUC (0.6245 pooled, 0.6504 per-sequence mean) matches A3's.
- **Samples** (`src/liquidmap/phase1_data.py`). Each sample is one patch in one window. Its events are
  split, in time order, into packets of 8 events, at most 64 packets. Denser patches are subsampled
  evenly to 512 events, but the readout still gets the true count. Each packet has 12 features: log1p
  gap since the previous packet (ms), ON fraction, mean x/y offset in the patch, spatial spread, gyro in
  the camera frame (3), the rotational flow that gyro predicts at the patch centre (2, from K), and the
  observed centroid velocity versus the previous packet (2). The gyro uses A3's correction,
  `gyro_cam = R_CI @ gyro_at(t + IMU_DT)`. My own Kabsch fit against Vicon also gave about
  diag(-1, -1, 1), which agrees.
- **Models** (`src/liquidmap/phase1_models.py`). The CfCCell, PacketCfC, PacketGRU and readout are
  copied from cfc_dronetracking. The readout is mean + max of the hidden states plus log count. The CfC
  also takes the raw gap (ms) in its time gate. Parameters: CfC 4,900 (hidden 27, backbone 32) and GRU
  4,966 (hidden 34), 1.3% apart.
- **Training** (`scripts/phase1_train.py`). CPU, 4 threads. Adam at lr 3e-3, batch 256, BCE with
  pos_weight = neg/pos. Up to 25 epochs of 250 steps, with early stopping (patience 4) on the AUC of the
  held-out train sequence scene15_dyn_test_03 (camera travels 0.50 m, all 56,744 patches kept). Each
  of the other 10 train sequences keeps all its mover patches plus 12,000 random static ones.
  Features are standardised using train statistics. Seeds: cfc and gru 0–4; gru_drop and cfc_drop 0–2.
  The `_drop` arms see every training sample at a random drop rate from {0, 25, 50, 75, 90}%.
- **Drop test.** Each event in a window gets one uniform draw (fixed seed per window), and it is
  dropped if the draw is below the rate. The drops are therefore nested, and every model sees exactly
  the same thinned events. Labels always come from the full events. The eval split was only scored
  with frozen best-validation weights.

Commands (from the repo root):

```
PYTHONPATH=src .venv/Scripts/python -m liquidmap.phase1_data          # build cache (4 workers, ~15 min)
PYTHONPATH=src .venv/Scripts/python scripts/phase1_train.py train --arm cfc --seed 0   # one run
#   arms cfc/gru seeds 0-4, gru_drop/cfc_drop seeds 0-2; I ran them 3 at a time with xargs -P 3
PYTHONPATH=src .venv/Scripts/python scripts/phase1_train.py report     # metrics.json, table.md, figure
```

Cache: `D:/datasets/liquidmap_cache/phase1/{train,eval}/*.npz` (all 5 drop rates per sequence).
Per-run scores and weights: `runs/`. Training logs: `logs/`. Wall time for all 16 runs was about 2.3 h,
3 at a time on a shared CPU.

## Results (eval split, 8 sequences, 293,716 patches, 13% movers)

![AUC vs drop rate](auc_vs_drop.png)

Pooled AUC, mean ± std over seeds:

| model | params | seeds | drop 0% | 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|---|---|
| event count | 0 | – | 0.624 | 0.624 | 0.624 | 0.624 | 0.623 |
| CfC | 4900 | 5 | 0.698 ± 0.008 | 0.696 ± 0.007 | 0.689 ± 0.006 | 0.672 ± 0.005 | **0.647 ± 0.010** |
| GRU | 4966 | 5 | 0.701 ± 0.007 | 0.697 ± 0.008 | 0.686 ± 0.010 | 0.657 ± 0.016 | 0.612 ± 0.019 |
| GRU, drop-trained | 4966 | 3 | 0.684 ± 0.010 | 0.681 ± 0.010 | 0.672 ± 0.010 | 0.648 ± 0.013 | 0.612 ± 0.024 |
| CfC, drop-trained | 4900 | 3 | 0.683 ± 0.010 | 0.681 ± 0.009 | 0.676 ± 0.009 | 0.661 ± 0.007 | 0.639 ± 0.004 |

Mean of the per-sequence AUCs. This is the fairer view, because pooling rewards models that score
whole sequences differently:

| model | drop 0% | 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|
| event count | **0.650** | **0.650** | **0.650** | **0.650** | **0.649** |
| CfC | 0.631 ± 0.013 | 0.635 ± 0.013 | 0.638 ± 0.013 | 0.635 ± 0.012 | 0.619 ± 0.014 |
| GRU | 0.633 ± 0.013 | 0.634 ± 0.014 | 0.631 ± 0.016 | 0.618 ± 0.019 | 0.592 ± 0.021 |
| GRU, drop-trained | 0.608 ± 0.004 | 0.607 ± 0.004 | 0.602 ± 0.003 | 0.587 ± 0.004 | 0.564 ± 0.013 |
| CfC, drop-trained | 0.615 ± 0.010 | 0.617 ± 0.010 | 0.618 ± 0.010 | 0.614 ± 0.008 | 0.600 ± 0.004 |

Camera-moving subset: **empty**. No eval camera travels more than 0.4 m (the maximum is 0.37 m), so I
used A3's stand-in of travel > 0.2 m (scene13_05 and scene14_03/04/05). On that subset at drop 0,
count scores 0.651, the CfC 0.595 ± 0.023 and the GRU 0.587 ± 0.023. Count wins there too.

Patch-level mover IoU, at a threshold picked on the validation sequence at drop 0% and then held fixed:
CfC 0.115 ± 0.015, GRU 0.089 ± 0.011, gru_drop 0.073 ± 0.002, cfc_drop 0.085 ± 0.018, count 0.052.
**All of these are below what you get by calling every patch a mover (0.126).** The validation
sequence has only 2.8% mover patches, against 13% on eval, so the threshold it picks is far too strict.
A3 picked its threshold on all of train and got 0.145 for count. As a diagnostic only, with the
threshold picked on eval itself (not a valid score), the best reachable IoU is: count 0.154, CfC
0.189 ± 0.006, GRU 0.196 ± 0.005. These are **patch-level** numbers (20x20 cells). They are not the
pixel-mask IoU/mIoU that EVIMO2 papers report, and they cannot be compared with those papers.

Per-sequence AUCs, the IoU at every drop rate and the > 0.2 m subset at every drop rate are in
`table.md`. Everything, including the per-seed values, is in `metrics.json`.

## What this says about H1

- **Clean data: tie.** The CfC is 0.003 below the GRU pooled and 0.002 below on the per-sequence mean.
  Both gaps are well inside one std.
- **Under drop: the CfC is more robust.** From 0% to 90% drop the CfC loses 0.051 pooled AUC and the
  GRU loses 0.089. At 90% the gap is 0.035, with stds of 0.010 and 0.019 (n = 5). The per-sequence
  mean shows the same ordering (0.619 vs 0.592). This is the one result that favours H1. The CfC's gate
  sees the real time gap, so it can treat a long silence as elapsed time rather than as missing data.
- **Drop-training did not rescue the GRU.** In cfc_dronetracking, a GRU trained with drop matched the
  CfC. Here it did not. gru_drop is worse on clean data (0.684) and no better at 90% (0.612 ± 0.024).
  Drop-training hurt the CfC too. One possible reason: early stopping used the clean validation AUC,
  which favours checkpoints tuned for clean data. I did not test this.
- **The bigger finding is negative.** Count is invariant to uniform drop, because AUC only depends on
  rank, and it beats every learned model inside sequences. In 6 of 8 eval sequences, count's AUC is
  higher than every learned model's. The learned models win on 2 sequences (scene15_01 and
  scene15_05), which have many movers. Their pooled lead over count (0.70 vs 0.62) comes from
  between-sequence calibration. The gyro and flow features are not separating movers from ego-motion
  within a scene. That matches A3's finding that no motion-compensation baseline beats count either
  (best 0.569, privileged GT 6-DoF warp 0.570).

So H1 is **supported only as a relative robustness claim**: the CfC beats an equal-size GRU under
packet drop. It is **not supported** in the sense that matters, because neither learned model solves
the task better than counting events. For context, the nearest published learned baselines are MAS
(UZH, 2026, a ConvGRU that segments and forecasts) and the EV-IMO models. Both use full-frame
spatial context, which these per-patch models do not have.

## Caveats

- **Loader version.** All numbers come from the exact event slice: A3's `phase1_baselines.events`
  for windows, with labels from `Sequence.event_labels`. That slice gives the same events as the
  coordinator's fixed `evimo.Sequence.events`; I checked three windows, including scene13_01 at 1.00 s
  (292,441 events) and scene13_05. The scene13_05 cache was rebuilt after the mask-key fix and checked
  against `iter_patch_labels`. Nothing came from the old buggy `event_range`.
- **The IMU is corrected** using A3's `R_CI` and `IMU_DT = -25 ms`.
- **The camera barely moves** in IMO eval (0.02–0.37 m), so this is not the moving-camera test H1 was
  written for. Results could differ on sequences with real ego-motion.
- **Single validation sequence.** It has 2.8% movers, which makes the IoU thresholds badly calibrated
  and early stopping noisy. Validation AUC (about 0.77–0.80) does not track the eval per-sequence AUC.
- **Seed std only.** The ± values are std over seeds (population std, n = 5 or 3). They are not
  confidence intervals over sequences, and patches within a sequence are not independent.
- **Training data is subsampled.** Train sequences keep at most 12,000 static patches each. Patches
  with more than 512 events are subsampled evenly into packets, though the readout still sees the
  true count.
- **No tuning.** No hyperparameter search was done. The 5k-parameter budget, packet size 8 and the
  feature set were fixed in advance.
- No pip installs. No GPU. No git commits.
