# Phase 1, round 2: CfC vs GRU on the moving-camera protocol (workstream B1)

**Bottom line.** With per-window context features, both learned models now beat every baseline
*within a window* on moving-eval: within-window AUC at drop 0% is CfC 0.674 ± 0.017 and GRU
0.663 ± 0.034, against 0.568 for event count. The context is what makes the difference: the same
models without it score 0.617 and 0.605. **H1 is not supported as a robustness claim.** At n = 5,
the CfC's mean was a little higher than the GRU's at 0–75% drop, but every gap was inside the seed
spread (Welch t ≤ 1.7).

The n = 10 power check (drop-trained arms, section below) makes the CfC edge real at light to moderate
drop: +0.022 to +0.026 at 0–50%, p 0.010–0.053, bootstrap CIs above 0 at every one of these rates.
But the gap **shrinks** as drop rises: +0.010 at 75% (p 0.13, CI includes 0) and −0.005 at 90%
(p 0.55). That is a small general accuracy edge for the CfC, not the drop robustness H1 predicts. At
90% drop the two are tied (0.559 vs 0.564), and plain event count (0.570) is at least as good as both.
Round 1's CfC robustness edge (pooled AUC at 90% drop) does not reappear once between-sequence
effects are removed.

Every number here is on 3 eval sequences with handheld cameras (0.2–0.37 m travel, a few tenths of a
m/s), far below drone speeds.

## What was run

- **Protocol** (docs/PLAN.md, round 2). Train on moving-train: imo scene13_01, 13_02, 14_00, 14_01,
  15_03 and imo_ll scene16_d_00, 16_d_02. Validation is scene13_dyn_test_01 (80,705 patches, 5.3% movers).
  I picked it from train statistics only: it has the most validation mover patches, so its within-window
  AUC is the steadiest early-stopping signal. Eval is moving-eval: imo scene13_05 and imo_ll
  scene16_d_01_000001 and scene16_d_04 (42,010 patches, 13.6% movers, 191 windows that contain both
  classes). The unit is round 1's: 50 ms windows, 20x20 patches, at least 20 labelled events, majority label.
  The labels and slicing come from A3's `phase1_baselines` / round 1's `phase1_data`, imported unchanged.
  A self-check confirms the labels match `patch_labels`.
- **Static train sequences: built, tested, not used.** Adding them (7 sequences, about 430k extra patches)
  lowered validation within-window AUC from 0.68–0.71 to 0.66–0.68 (selection runs C vs B, seeds 0–1),
  so the final models train on moving-train only.
- **Features** (`src/liquidmap/phase1_data_v2.py`). Each packet keeps round 1's 12 features (8 events
  per packet, at most 64 packets, real gaps kept). Each patch also gets 8 context features, broadcast to
  every packet. They are computed only from the events the model sees after drop, comparing the patch
  with the rest of its window:
  1. log count minus the window median
  2. log count over the window mean
  3. A3's `imu_resid` (log sharpness gain from the gyro rotation warp, with `R_CI` and `IMU_DT`) minus the
     window median
  4. the extra sharpness gain from the best residual translation on top of the IMU warp (9x9 grid,
     ±600 px/s, A3's grid), minus the window median
  5. |patch residual flow − window median residual flow|, normalised by the window's median deviation
  6. |residual flow|, normalised the same way
  7. raw log count
  8. |IMU-predicted rotational flow| at the patch

  The reference set for the medians is the patches with at least 3 seen events. Sharpness uses at most
  300 events per patch, as A3 does.
- **Models** (`scripts/phase1_train_v2.py`, round 1's `PacketCfC`/`PacketGRU` imported unchanged; 20
  inputs). CfC hidden 26, backbone 32: **4,990 params**. GRU hidden 31: **4,993 params** (0.06% apart).
- **Training.** CPU, 2 threads per run. Adam at lr 1e-3, batch 256. Every (sequence, class) cell gets
  equal sampling mass, with plain BCE. Epochs are 100 steps, up to 40 of them. Early stopping (patience 8)
  uses the validation within-window AUC.
- **How the training config was chosen, on validation only.** I compared four configs on seeds 0–1:
  - v2a: uniform sampling with pos_weight, lr 3e-3. Best validation AUC came at epoch 0–1, then it fell.
  - B: balanced sampling. Peaks of 0.68–0.71.
  - C: B plus the static sequences. Peaks of 0.66–0.68.
  - D: B at lr 1e-3. Same peaks, steadier.

  I kept D. The v2a and selection runs are kept in `runs_v2a/` and `runs_selection/` and are not in the
  tables. Seeds 0–1 of D are reused as the final cfc/gru seeds 0–1.
- **Arms (5 seeds each):**
  - `cfc`, `gru`: trained on clean data.
  - `cfc_drop`, `gru_drop`: each training sample is taken at one drop rate from {0, 25, 50, 75, 90}%,
    drawn uniformly. Validation stays clean.
  - `cfc_noctx`, `gru_noctx`: the context features are zeroed, as an ablation.
- **Baselines**, all scored on the same patches:
  - event count. Its sign is chosen on train, as A3 did. Moving-train picks −count, so +count is reported
    too.
  - count relative to the window median and mean.
  - each context feature alone, with its sign chosen on train. `imu_resid_rel` is A3's `imu_resid`, so it
    ranks patches identically within a window.
  - a logistic regression on the 8 context features (torch, full batch, pos_weight, trained on
    moving-train).
- **Drop test.** Round 1's nested per-event drops (one uniform draw per event, fixed seed per window).
  Labels always come from the full events.
- **Eval was touched only to score frozen models.** One caveat on ordering: the `_drop` arms were added
  *after* the first eval scoring of `cfc`/`gru`/`_noctx`, because the clean-trained models fell to chance
  at 90% drop. They use the same hyperparameters with no eval-driven changes. Round 1 had the same arms.

## Commands

```
PYTHONPATH=src .venv/Scripts/python -m liquidmap.phase1_data_v2 check        # self-check (labels = A3 unit)
PYTHONPATH=src .venv/Scripts/python scripts/phase1_train_v2.py check          # within-window AUC self-check
PYTHONPATH=src .venv/Scripts/python -m liquidmap.phase1_data_v2               # cache: train drop 0 + eval all drops (~13 min, 8 workers)
PYTHONPATH=src .venv/Scripts/python -m liquidmap.phase1_data_v2 train_drop    # moving-train at all drop rates (~20 min)
F="--balance --steps 100 --patience 8 --epochs 40 --lr 1e-3"
PYTHONPATH=src .venv/Scripts/python scripts/phase1_train_v2.py train --arm cfc --seed 0 $F
#   arms cfc gru cfc_drop gru_drop cfc_noctx gru_noctx, seeds 0-4; 3-6 min each, 10 in parallel
PYTHONPATH=src .venv/Scripts/python scripts/phase1_train_v2.py report         # metrics.json, table.md, wauc_vs_drop.png
```

The cache is in `D:/datasets/liquidmap_cache/phase1_v2/`, one file per (sequence, drop rate). Logs are
in `logs/`. Per-run eval scores and weights are in `runs/`.

## Results (moving-eval, 3 sequences, 42,010 patches, 13.6% movers)

![within-window AUC vs drop](wauc_vs_drop.png)

**Within-window AUC (primary).** Mean ± std over 5 seeds. The std is the population std over seeds.

| method | params | drop 0% | 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|---|
| CfC | 4990 | **0.674 ± 0.017** | **0.667 ± 0.018** | 0.637 ± 0.018 | 0.570 ± 0.014 | 0.496 ± 0.014 |
| GRU | 4993 | 0.663 ± 0.034 | 0.652 ± 0.025 | 0.627 ± 0.015 | 0.565 ± 0.020 | 0.498 ± 0.026 |
| CfC, drop-trained | 4990 | 0.666 ± 0.007 | 0.666 ± 0.007 | **0.654 ± 0.011** | **0.625 ± 0.011** | 0.561 ± 0.014 |
| GRU, drop-trained | 4993 | 0.642 ± 0.037 | 0.640 ± 0.032 | 0.632 ± 0.024 | 0.609 ± 0.018 | 0.562 ± 0.022 |
| CfC, no context | 4990 | 0.617 ± 0.012 | 0.615 ± 0.012 | 0.601 ± 0.022 | 0.560 ± 0.032 | 0.518 ± 0.022 |
| GRU, no context | 4993 | 0.605 ± 0.016 | 0.597 ± 0.020 | 0.580 ± 0.021 | 0.540 ± 0.025 | 0.493 ± 0.025 |
| event count (+), = count / window median | 0 | 0.568 | 0.567 | 0.565 | 0.571 | **0.570** |
| logistic regression, 8 context features | 9 | 0.533 | 0.538 | 0.535 | 0.542 | 0.563 |
| flow deviation from the window median | 0 | 0.520 | 0.525 | 0.529 | 0.521 | 0.531 |
| IMU rotation residual (A3), train sign (−) | 0 | 0.455 | 0.463 | 0.481 | 0.475 | 0.489 |

Within a window, count and count relative to the window median rank patches identically, so they share
one row. A3's +sign for `imu_resid` would give 1 − 0.455 = 0.545 at drop 0%. The train-chosen sign for
count (−) gives 1 − 0.568.

CfC minus GRU, within-window, Welch t (n = 5 vs 5):

| arms | 0% | 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|
| clean-trained | +0.011 (t 0.6) | +0.015 (1.0) | +0.009 (0.8) | +0.005 (0.4) | −0.001 (−0.1) |
| drop-trained | +0.024 (1.3) | +0.025 (1.5) | +0.022 (1.7) | +0.016 (1.5) | −0.001 (−0.1) |

**Other metrics at drop 0%** (full drop curves are in `table.md` and `metrics.json`):

| method | pooled AUC | mean per-seq AUC | scene13_05 | scene16_d_01 | scene16_d_04 | patch IoU (val thr) | predicted mover rate |
|---|---|---|---|---|---|---|---|
| CfC | 0.580 ± 0.019 | 0.638 ± 0.017 | 0.683 | 0.561 | 0.669 | 0.115 ± 0.028 | 0.29 |
| GRU | 0.537 ± 0.069 | 0.618 ± 0.023 | 0.647 | 0.562 | 0.645 | 0.095 ± 0.020 | 0.19 |
| CfC, drop-trained | 0.619 ± 0.009 | 0.635 ± 0.010 | 0.680 | 0.555 | 0.670 | 0.124 ± 0.021 | 0.23 |
| GRU, drop-trained | 0.582 ± 0.054 | 0.601 ± 0.024 | 0.673 | 0.529 | 0.600 | 0.106 ± 0.020 | 0.24 |
| event count (+) | 0.359 | 0.556 | 0.579 | 0.488 | 0.599 | 0.110 | 0.84 |
| event count (−, train sign) | 0.641 | 0.444 | 0.421 | 0.512 | 0.401 | 0.154 | – |
| count / window median | 0.695 | 0.561 | 0.582 | 0.478 | 0.624 | 0.140 | 0.96 |
| logistic regression | **0.739** | 0.510 | 0.506 | 0.470 | 0.555 | **0.174** | 0.64 |

Calling every patch a mover gives a patch IoU of 0.136. **Validation mover rate: 5.3%. Eval: 13.6%**
(scene13_05 5.9%, scene16_d_01 52.2%, scene16_d_04 18.5%). The validation threshold transfers badly
again. Every learned model's IoU is below the all-mover baseline. As a diagnostic only, with the
threshold picked on eval (not a valid score), the best IoU is CfC 0.154, GRU 0.152, cfc_drop 0.163,
gru_drop 0.158 and logreg 0.276.

## What this says

- **The learned models now find movers within a window, and the context is why.** Without context, the
  same models reach 0.61–0.62 within-window. With it, 0.66–0.67. Every baseline is at or below 0.57.
  On their own, the hand features are weak and switch sign between sequences. For example,
  `imu_resid` is anti-correlated here, while A3 found it positive on the static split. A linear
  combination of them is worse than count within a window (0.533). The recurrent models get more out of
  the same features combined with the packet stream than a linear model does.
- **Pooled AUC misleads again, in the other direction.** The logistic regression has the best pooled AUC
  (0.739) and the best IoU, yet sits near chance within windows (0.533) and per sequence (0.510). It
  separates the low-light, mover-heavy sequence (scene16_d_01, 52% movers, few events) from the rest.
  That is the between-sequence effect the within-window metric was added to remove. The sign of event
  count flips the same way: −count gets 0.641 pooled, but +count is better within windows.
- **H1: not supported as a robustness claim.**
  - **Clean-trained:** the CfC is ahead by 0.005–0.015 from 0% to 75% drop. The largest t is 1.0.
  - **Drop-trained:** the CfC is ahead by 0.016–0.025, with t 1.3–1.7. That is a consistent direction
    but not significant at n = 5. At n = 10 the gap is significant at 0–50% but not at 75% or 90%.
    See the power check below.
  - **90% drop:** both pairs are exactly tied.
  - **Count:** both models fall to count's level at 90%. Clean-trained models fall to chance at 90%.
    Drop-trained models hold about 0.56, which is still not above count's 0.570.

  The evidence is "maybe a small CfC edge at moderate drop". That is not "the CfC has higher AUC under
  packet drop". Round 1's 90%-drop CfC advantage (pooled 0.647 vs 0.612) does not survive the
  within-window metric on moving cameras.
- **Drop-training helps both models under drop.** At 75% drop it adds about +0.055 for the CfC and +0.044
  for the GRU. It costs a little on clean data for the GRU (0.663 → 0.642). In round 1 it hurt; here,
  with balanced sampling, it helps.

## n = 10 power check (added after the main results)

Requested because the n = 5 CfC-vs-GRU gaps were inside the noise. I trained 5 more seeds (5–9) of
`cfc_drop` and `gru_drop` with the same frozen configuration and no changes. Eval was scored once
per new run. The n = 5 tables above are unchanged: `report` reads only seeds 0–4. The n = 10 numbers
are in `metrics.json["power_check_n10"]` and at the end of `table.md`.

```
F="--balance --steps 100 --patience 8 --epochs 40 --lr 1e-3"
PYTHONPATH=src .venv/Scripts/python scripts/phase1_train_v2.py train --arm cfc_drop --seed 5 $F   # seeds 5-9, both arms
PYTHONPATH=src .venv/Scripts/python scripts/phase1_train_v2.py power
```

Within-window AUC on moving-eval, mean ± sample std over 10 seeds. The difference is CfC minus GRU,
with a Welch t-test and a bootstrap 95% CI. The bootstrap resamples seeds within each arm, 10,000
times.

| drop | CfC, drop-trained | GRU, drop-trained | CfC − GRU | Welch t (df) | p, two-sided | bootstrap 95% CI |
|---|---|---|---|---|---|---|
| 0% | 0.667 ± 0.011 | 0.641 ± 0.036 | +0.026 | 2.17 (10.7) | 0.053 | [+0.005, +0.048] |
| 25% | 0.666 ± 0.011 | 0.640 ± 0.030 | +0.025 | 2.49 (11.5) | 0.029 | [+0.007, +0.045] |
| 50% | 0.653 ± 0.012 | 0.631 ± 0.020 | +0.022 | 2.94 (14.6) | **0.010** | [+0.008, +0.036] |
| 75% | 0.621 ± 0.013 | 0.611 ± 0.014 | +0.010 | 1.60 (18.0) | 0.126 | [−0.001, +0.021] |
| 90% | 0.559 ± 0.014 | 0.564 ± 0.018 | −0.005 | −0.62 (17.0) | 0.545 | [−0.018, +0.009] |

Event count, for reference: 0.568 at 0% drop and 0.570 at 90%.

What it shows:
- **The CfC edge at 0–50% drop is real across seeds.** All three CIs exclude 0. With 5 rates tested, a
  Bonferroni threshold of 0.01 leaves only the 50% point, and only just.
- **The edge does not grow with drop.** It shrinks, from +0.026 to +0.010 to −0.005. H1's mechanism, the
  CfC treating gaps as elapsed time, predicts the opposite. So this is a small accuracy advantage of the
  CfC on this task, not packet-drop robustness.
- **At 90% drop there is no difference**, and neither model beats event count.
- The CfC is also much more consistent across seeds: its std is 0.011 against the GRU's 0.036 at 0%.
- **Limits.** The CIs and t-tests cover seed variance only. They say nothing about the variance from
  having only 3 eval sequences and 191 mixed windows, which is likely larger. A different set of eval
  sequences could move both arms together, or apart.

## Round 3 follow-up: low false-alarm regime

See `results/phase1_lowfpr/README.md`. At 2% static-patch FPR every model flags only 3–6% of mover
patches. B2's k3 map rule needs about 50%. A partial-AUC loss and temporal features did not change that.

## Caveats

- **Only 3 eval sequences** (191 windows with both classes). Two of the three are low-light imo_ll.
  scene16_d_01 alone has 52% movers and only 4,906 patches. Every model is weakest on it (0.53–0.56).
- **Handheld speeds.** Camera travel is 0.22–0.37 m per eval sequence. The PLAN puts handheld at about
  0.2–0.3 m/s. A drone moves an order of magnitude faster, with much larger ego-motion blur in 50 ms.
  Nothing here says how these models behave at drone speeds.
- **Patch-level IoU** (20x20 cells) cannot be compared with the pixel-mask IoU/mIoU in the EVIMO2
  papers. Thresholds come from one validation sequence whose mover rate (5.3%) is far below eval's
  (13.6%).
- **The ± values are the seed std only.** They are not confidence intervals over sequences or windows.
  Patches within a window are not independent. The t values use the sample std (ddof 1).
- **One validation sequence, early stopping included.** Validation within-window AUC (about 0.70) tracks
  eval (about 0.67) far better than round 1's did, but it is still one sequence.
- **Model selection.** The model and protocol were chosen on validation (configs v2a/B/C/D). The drop
  arms were added after the first eval scoring (see above). No hyperparameter was changed after eval was
  seen.
- **Empty patches.** A patch with no seen events after drop has an empty packet sequence, and its context
  never reaches the readout. Its score is a constant. This only matters at 75–90% drop, on sparse
  patches.
- Context features at heavy drop come from very few events per patch: about 2 at 90% for a 20-event
  patch. The sharpness and flow features become noise there, which is part of why every motion feature
  flattens.
- No pip installs, no GPU, no git commits. No round-1 file was edited. I own `phase1_data_v2.py`,
  `phase1_train_v2.py` and this folder.
