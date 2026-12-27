# Phase 1 non-learned baselines (workstream A3)

These are the non-learned scores the learned CfC/GRU classifier (A4) has to beat on the common Phase 1
evaluation unit: 50 ms windows, 20x20 px patches, patches with at least 20 labelled events, and
label = mover if at least half the labelled events are movers (docs/PLAN.md).

**Bottom line: no motion-compensation baseline beats the trivial event count on the eval split.**
Count gets 0.624 pooled AUC. The best non-privileged motion score (IMU rotation residual) gets 0.549.
Even the privileged GT 6-DoF warp gets only 0.570. A4 should treat **count (0.624 AUC, 0.145 patch IoU)**
as the bar to clear, with contrast maximisation reported next to it.

## Commands

```
PYTHONPATH=src .venv/Scripts/python -m liquidmap.phase1_baselines                  # self-check
PYTHONPATH=src .venv/Scripts/python scripts/phase1_baselines.py --split eval          # ~45 min CPU
PYTHONPATH=src .venv/Scripts/python scripts/phase1_baselines.py --split train --stride 4   # ~40 min
PYTHONPATH=src .venv/Scripts/python scripts/phase1_baselines.py --report
PYTHONPATH=src .venv/Scripts/python scripts/phase1_baselines.py --figure scene13_dyn_test_05_000000 20
```

Per-sequence scores are cached in `D:/datasets/liquidmap_cache/A3/`. The outputs are `metrics.json`,
`table.md` and `example_window.png`. Eval uses every window (293,716 patches, 12.6% positive). Train
uses every 4th window. The only things tuned on train are each score's sign and the IoU thresholds.

## Shared evaluation unit (for A4)

`src/liquidmap/phase1_baselines.py`:

- `iter_patch_labels(seq, window_s=0.05, patch=20, min_events=20)` returns a dict of equal-length
  arrays: `win`, `row`, `col`, `label`, `n_lab`.
- `window_bounds(seq, window_s)` gives the `[n, 2]` window times: non-overlapping, starting at the first
  event, with any trailing partial window dropped.
- `patch_labels(x, y, lab)` returns `(pid, label, n_lab)` for a single window, where pid = row*32 + col.
- `events(seq, t0, t1)` is an exact event slice. It was written because the original
  `Sequence.event_range` assumed the coarse index starts at t=0, which dropped events at window
  starts. The coordinator has since fixed the loader too. All numbers here come from the exact slice.
- Metrics: `roc_auc(score, label)` (rank-sum, average ranks for ties), `best_threshold(score, label,
  weight=None) -> (thr, iou)` and `iou_at_threshold(score, label, thr, weight=None)`. For event-level IoU,
  pass `label` = the patch's mover share and `weight` = its labelled-event count.

## Baselines (per-patch score, higher = mover once the train-chosen sign is applied)

- **count**: the number of events in the patch.
- **raw_blur**: patch blur with no warp. Sharpness is defined as Σ(count per pixel)² / N, taken over the
  patch's own events on a local grid. Blur = -log sharpness.
- **imu_blur / imu_resid**: rotation-only warp to the window centre using the gyro.
  `imu_resid = imu_blur - raw_blur`, the log of how much the IMU warp sharpened the patch. This
  difference is density-normalised.
- **cmax_blur / cmax_resid / cmax_gain**: contrast maximisation (Gallego et al. 2018). Each window fits
  one global 3-DoF angular velocity that maximises the variance of the Gaussian-blurred (σ=1) IWE.
  The fit uses Nelder-Mead initialised from the gyro, on 30k uniformly subsampled events.
  `cmax_gain` is the log sharpness gain that the best per-patch residual translation (9x9 grid over
  ±600 px/s) adds on top of the global warp.
- **gt6dof_blur / gt6dof_resid (PRIVILEGED)**: first-order 6-DoF warp using GT camera linear and angular
  velocity (Vicon finite differences) and GT depth from the nearest frame. Pixels with missing depth get
  the median depth.

Per-patch scoring uses at most 300 random events per patch, so sparse patches keep all of theirs.

### IMU-to-camera calibration (what I found)

The gyro is not in the camera frame. A Procrustes fit of the gyro against GT camera angular velocity
(1,211 train frame pairs with |ω| > 0.3 rad/s) gives R_CI ≈ 180° about z: x and y are flipped.
After the fit, the residual is 0.07 rad/s rms against a 0.73 rad/s signal; with the identity it is
1.31. The gyro also **leads by 25 ms**: the true rate at time t is `gyro_at(t - 0.025)`. Two independent
checks agree on this offset: the Vicon fit and the IMU-warped IWE variance on train events both peak
at -25 ms. Both corrections are hard-coded as `R_CI` and `IMU_DT` in the module.

## Results (eval split)

| baseline | pooled AUC | per-seq mean AUC | AUC moving >0.2 m | train AUC | sign | patch IoU | event IoU |
|---|---|---|---|---|---|---|---|
| **count** | **0.624** | **0.650** | **0.651** | 0.531 | + | **0.145** | 0.195 |
| raw_blur | 0.569 | 0.453 | 0.388 | 0.573 | - | 0.127 | 0.159 |
| imu_blur | 0.532 | 0.420 | 0.340 | 0.526 | - | 0.120 | 0.198 |
| imu_resid | 0.549 | 0.559 | 0.590 | 0.572 | + | 0.140 | 0.269 |
| cmax_blur | 0.569 | 0.470 | 0.343 | 0.557 | - | 0.135 | 0.197 |
| cmax_resid | 0.531 | 0.500 | 0.398 | 0.504 | - | 0.128 | 0.198 |
| cmax_gain | 0.535 | 0.495 | 0.456 | 0.560 | - | 0.127 | 0.199 |
| gt6dof_blur (privileged) | 0.506 | 0.406 | 0.327 | 0.533 | - | 0.114 | 0.192 |
| gt6dof_resid (privileged) | 0.570 | 0.582 | 0.613 | 0.538 | + | 0.135 | 0.298 |

Predicting every patch as a mover gives a patch IoU of 0.126. Per-sequence AUCs are in `table.md`.

**There is no camera-moving subset at the planned 0.4 m threshold.** No eval sequence's camera travels
more than 0.37 m. The ">0.2 m" column is a stand-in I added (scene13_05 and scene14_03/04/05), not
the planned metric.

## Figure

`example_window.png` shows eval scene13_dyn_test_05, window 20. Panels: raw events, the IWE after the
IMU warp, the IWE after contrast maximisation, the GT mover mask, patch labels, and three score heatmaps.
The heatmaps show raw scores, before the train-chosen sign is applied. Contrast maximisation visibly
sharpens the background while the mover in the centre stays blurred, and in that window cmax_gain is
high on the mover. That is the intended behaviour, but it does not hold across the split.

## Why the motion baselines are weak (caveats)

- **The camera barely moves.** IMO eval cameras travel 0.02 to 0.37 m and rotate around 0.2 rad/s.
  Ego-motion blur over 50 ms is about 5 px, so compensating for it changes little, and a mover is
  mostly "where the events are". That is why count wins.
- **Score signs flip between sequences.** In the sequences with many movers (scene15_01/02, 33 to 40%
  positive), sharp patches are movers. In the others, sharp patches are static texture. The `*_blur`
  scores mostly measure density and texture. The `*_resid` scores, which are density-normalised, are
  more consistent: they sit above 0.5 on 7 of 8 sequences for imu and gt6dof.
- **CMax locks onto movers when they dominate a window.** In one scene13_05 window with 54% mover
  events, CMax returned 2.6 rad/s against a gyro reading of 0.1. This is the known failure mode, and
  it makes cmax_resid worse than imu_resid.
- **The privileged 6-DoF upper bound is not an upper bound in practice (0.570).** Possible causes:
  first-order constant-velocity warping from 60 Hz Vicon differences, nearest-frame depth, and
  patch-level sharpness on 20+ events being a noisy statistic. A pixel-level residual might do better.
  I did not try one.
- **The IoU numbers are not comparable to the papers.** Ours are patch-level (20x20 cells) or
  event-level (events in kept patches inherit their patch's score). EVIMO2 papers report pixel-mask
  IoU/mIoU, where plain CMax reportedly gets ~0.16. IoU thresholds were chosen on train. Event-level IoU
  ignores events in patches with fewer than 20 labelled events.
- Train was scored on every 4th window to save CPU. Eval is complete.
- The count baseline's train AUC (0.531) is much lower than its eval AUC (0.624). The splits differ in
  mover share and camera motion, so expect any model's train and eval numbers to diverge too.
- No pip installs were made. scikit-learn is not used; AUC and IoU are computed in the module.
