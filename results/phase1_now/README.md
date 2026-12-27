# Phase 1 on "moving now" labels (workstream D1)

**Bottom line.** Honest labels help the classifiers a little and leave the verdict unchanged.
- **Labels.** Only **34%** of moving-eval mover patches (1,944 of 5,722) are moving now, meaning the object
  moves ≥ 2 px on its own in that 50 ms window. On the train sequences it is 7–34%, except scene16_d_00 at 86%.
- **Rescoring the saved models** on the new labels raises within-window AUC by about 0.03–0.04. The round-2
  drop-trained CfC goes from 0.666 to 0.702. Recall at 2% FPR stays below 10% for every learned model. The
  privileged GT residual tops out at 21% pooled.
- **Retraining on the new labels** with the round-2 recipe gives the same within-window AUC at drop 0% (0.704),
  is better under heavy drop (0.624 vs 0.592 at 90%), and is better calibrated. At the validation threshold it
  catches 12% of movers at 5% realised FPR, against 3% at 0.4% before. That is still roughly 4× short of the
  ~50% recall at ≤ 2–3% FPR that k3 needs.
- **The classifier still does not help the map.** Driving k3 decay with the best new model gives the same
  ghost ratio as no decay: 0.212 at the strict threshold, 0.211 at the best-IoU threshold. Oracle-k3 gets 0.142.
- **H1 is not supported.** The CfC − GRU gap is small, never significant on within-window AUC, and *shrinks* as
  drop rises: +0.030 at 0%, +0.023 at 75%, +0.008 at 90% (drop-trained arms, p 0.09–0.31).
- **k3 under "moving now" labels** tolerates about **3.1%** pixel false alarms (4.0% with all-mover labels).
  A perfect moving-now detector still beats fixed decay: score 0.780 against 0.759, ghosts 0.021 against 0.043
  with no decay.

All of this is on 3 eval sequences filmed with a handheld camera (0.2–0.3 m/s), far below drone speeds.

## What changed in the protocol

- `src/liquidmap/moving_now.py` (new) holds C1's computation, moved out of `scripts/flow_residual.py`:
  - `distort_to_pix` and `object_indep_px`: an object's GT displacement from object + camera poses, minus
    what ego-motion alone gives.
  - `window_indep_px`: each event inherits its object's motion, and a patch takes the median over its mover
    events.
  - `now_labels`: static patches stay 0. Mover patches moving ≥ `NOW_PX` = 2 px stay 1. Every other mover
    patch (still, or motion unknown) becomes **IGNORE (−1)** and is left out of both classes.

  The 2 px threshold is frozen; it was not tuned.
- `scripts/flow_residual.py` now imports these functions. I checked that its default behaviour did not change:
  - `check` still passes.
  - Recomputing two cached eval windows with the shared function gives identical patch values.
  - Its `now` rows reproduce exactly here; see the GT rows below, which match `results/flow_residual/README.md`.
- `scripts/phase1_now.py labels` writes one independent-motion value per row of the round-2 cache, to
  `D:/datasets/liquidmap_cache/phase1_now/indep_px/<seq>.npy`. `check` asserts that these match
  flow_residual's cached patches on every moving-eval mover row, with the same label and patch set.

**How many old mover patches survive** (`rescore_table.md`):

| sequence | split | old movers | now movers | survive |
|---|---|---|---|---|
| scene13_dyn_test_01 | val | 4305 | 1246 | 28.9% |
| scene13_dyn_test_02 | train | 9302 | 626 | 6.7% |
| scene14_dyn_test_00 | train | 620 | 71 | 11.5% |
| scene14_dyn_test_01 | train | 1423 | 159 | 11.2% |
| scene15_dyn_test_03 | train | 1607 | 549 | 34.2% |
| scene16_d_dyn_test_00 | train | 12499 | 10782 | 86.3% |
| scene16_d_dyn_test_02 | train | 127 | 17 | 13.4% |
| scene13_dyn_test_05 | eval | 1722 | 819 | 47.6% |
| scene16_d_dyn_test_01 | eval | 2562 | 730 | 28.5% |
| scene16_d_dyn_test_04 | eval | 1438 | 395 | 27.5% |

Independent motion is unknown (no pose or depth) for 0.3–5% of mover patches. Those are ignored too.

## Commands

```
PYTHONPATH=src .venv/Scripts/python scripts/phase1_now.py labels      # indep px per cache row, ~40 s (10 workers)
PYTHONPATH=src .venv/Scripts/python scripts/phase1_now.py check       # rows == flow_residual's patches; prints ok
PYTHONPATH=src .venv/Scripts/python scripts/phase1_now.py rescore     # task 2 -> rescore_table.md, rescore_metrics.json (~2 min)
PYTHONPATH=src .venv/Scripts/python scripts/phase1_now.py train cfc 0 [--drop]   # task 3, CUDA; arms cfc/gru x plain/--drop, seeds 0-4
PYTHONPATH=src .venv/Scripts/python scripts/phase1_now.py report      # task 3 -> table.md, metrics.json
PYTHONPATH=src .venv/Scripts/python scripts/phase1_now.py map cfc_drop  # task 4: event_grid v2 stage -> map/table.md, map/metrics.json (~2.5 min)
PYTHONPATH=src .venv/Scripts/python scripts/phase1_now.py k3          # task 4: k3 tolerance -> k3_tolerance.md/.json (~8 min CPU)
```

Training took 4 parallel processes on the RTX 4060: about 4 min per CfC run and 0.5 min per GRU run, 20 runs in
about 20 min. Logs are in `logs/`. Runs are saved in `runs/<arm>_s<seed>.npz|.pt`, in round 2's format:
`val_score` and `score/<drop>/<seq>`, aligned row for row with the phase1_v2 cache, IGNORE rows included.

## Task 2: saved models rescored on the new labels (moving-eval, drop 0%, no retraining)

Columns:
- **recall@x** is the share of movers flagged when x of static patches are flagged, at the ROC point on eval.
- **window** means the within-window percentile rank.
- **val thr** is the validation sequence's 2%-FPR threshold applied to eval, with the realised FPR in brackets.
  For GT rows this comes from flow_residual's train cache, which is the same sequence at every 2nd window.

| method | within-window AUC (old labels) | within-window AUC | recall@2% pooled | recall@2% window | recall@5% pooled | recall at val thr (FPR) |
|---|---|---|---|---|---|---|
| event count (+) | 0.568 | 0.575 | 0.090 | 0.052 | 0.118 | 0.081 (0.013) |
| count / window median | 0.568 | 0.575 | 0.158 | 0.052 | 0.254 | 0.332 (0.090) |
| CfC (r2) | 0.674 | 0.707 ± 0.018 | 0.048 ± 0.006 | 0.067 ± 0.004 | 0.109 ± 0.012 | 0.015 (0.006) |
| GRU (r2) | 0.663 | 0.692 ± 0.025 | 0.064 ± 0.022 | 0.069 ± 0.010 | 0.108 ± 0.027 | 0.022 (0.004) |
| CfC drop-trained (r2) | 0.666 | 0.702 ± 0.011 | 0.083 ± 0.020 | 0.071 ± 0.009 | 0.141 ± 0.027 | 0.026 (0.004) |
| GRU drop-trained (r2) | 0.642 | 0.668 ± 0.034 | 0.074 ± 0.024 | 0.077 ± 0.012 | 0.127 ± 0.029 | 0.018 (0.004) |
| cfc_rank (r3) | 0.619 | 0.652 ± 0.017 | 0.089 ± 0.026 | 0.058 ± 0.006 | 0.135 ± 0.030 | 0.083 (0.017) |
| gru_rank (r3) | 0.628 | 0.651 ± 0.028 | 0.100 ± 0.021 | 0.065 ± 0.007 | 0.149 ± 0.023 | 0.089 (0.015) |
| cfc_t_rank (r3) | 0.631 | 0.676 ± 0.013 | 0.099 ± 0.031 | 0.075 ± 0.004 | 0.158 ± 0.039 | 0.107 (0.024) |
| gru_t_rank (r3) | 0.620 | 0.651 ± 0.032 | 0.071 ± 0.012 | 0.065 ± 0.014 | 0.120 ± 0.018 | 0.054 (0.013) |
| GT plane_r2_mean (privileged) | 0.500 | 0.639 | **0.211** | **0.115** | 0.339 | 0.419 (0.070) |
| GT dn_plane_r2_mean | 0.591 | 0.663 | 0.209 | 0.114 | 0.351 | 0.408 (0.064) |
| GT dn_ratio_s0.5_mean | 0.591 | **0.713** | 0.174 | 0.042 | **0.448** | 0.430 (0.047) |
| GT gain_flow | 0.534 | 0.654 | 0.139 | 0.056 | 0.296 | 0.380 (0.071) |

Mean ± population std over 5 seeds. Drop 50% and 90%, the r2 no-context arms (not rescored) and the GT rows on old
labels are in `rescore_table.md`.

- Every model gains 0.02–0.04 within-window AUC. So part of the old ceiling was label noise.
- Recall at 2% FPR barely moves: 5–10% pooled and 6–8% within-window for every learned model. The learned
  models now roughly match event count; before, they were slightly below it.
- The GT residual is the only score above 15% at 2% FPR, and it has GT poses and depth.

## Task 3: CfC vs GRU retrained on the new labels (H1)

**Recipe.** Round 2's final recipe, from `results/phase1_v2/README.md`:
- **Data:** moving-train minus the validation sequence, no static sequences.
- **Sampling and loss:** balanced (sequence, class) sampling, plain BCE.
- **Optimiser:** Adam at lr 1e-3, batch 256.
- **Schedule:** 100-step epochs, up to 40 of them, patience 8.
- **Early stopping:** within-window AUC on scene13_dyn_test_01, now computed on the new labels.

IGNORE rows are removed from train and validation. Models: CfC 4,990 params, GRU 4,993. There are 5 seeds per arm,
plain and drop-trained: each sample is taken at one drop rate from {0, 25, 50, 75, 90}%, fixed per seed. Each arm
was scored once on moving-eval. The best epoch came early: 0–4 for CfC, 0–13 for GRU.

**Within-window AUC** (moving-eval, mean ± population std):

| method | drop 0% | 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|
| CfC, now-trained | 0.704 ± 0.020 | 0.689 ± 0.018 | 0.671 ± 0.020 | 0.619 ± 0.014 | 0.560 ± 0.014 |
| GRU, now-trained | 0.687 ± 0.019 | 0.676 ± 0.020 | 0.663 ± 0.022 | 0.615 ± 0.018 | 0.566 ± 0.014 |
| **CfC drop-trained, now-trained** | **0.704 ± 0.017** | **0.706 ± 0.016** | **0.691 ± 0.019** | **0.671 ± 0.015** | **0.624 ± 0.011** |
| GRU drop-trained, now-trained | 0.674 ± 0.030 | 0.673 ± 0.028 | 0.662 ± 0.028 | 0.648 ± 0.022 | 0.616 ± 0.011 |
| CfC drop-trained (r2, rescored) | 0.702 ± 0.011 | 0.699 ± 0.011 | 0.686 ± 0.014 | 0.649 ± 0.014 | 0.592 ± 0.014 |
| GRU drop-trained (r2, rescored) | 0.668 ± 0.034 | 0.663 ± 0.027 | 0.656 ± 0.026 | 0.626 ± 0.013 | 0.585 ± 0.009 |
| event count | 0.575 | 0.578 | 0.576 | 0.578 | 0.573 |

**Low-FPR, drop 0%:**

| method | recall@2% pooled | recall@2% window | recall@5% pooled | recall at val 2% thr | realised FPR |
|---|---|---|---|---|---|
| CfC, now-trained | 0.037 ± 0.020 | 0.096 ± 0.011 | 0.097 ± 0.034 | 0.086 ± 0.034 | 0.043 |
| GRU, now-trained | 0.061 ± 0.008 | 0.088 ± 0.008 | 0.114 ± 0.007 | 0.107 ± 0.026 | 0.046 |
| CfC drop-trained, now-trained | 0.052 ± 0.014 | **0.115 ± 0.008** | 0.119 ± 0.019 | **0.121 ± 0.021** | 0.052 |
| GRU drop-trained, now-trained | 0.063 ± 0.019 | 0.103 ± 0.005 | 0.126 ± 0.021 | 0.112 ± 0.030 | 0.042 |
| CfC drop-trained (r2, rescored) | 0.083 ± 0.020 | 0.071 ± 0.009 | 0.141 ± 0.027 | 0.026 ± 0.018 | 0.004 |

**CfC − GRU** (Welch t, seed-bootstrap 95% CI; n = 5 vs 5; full list in `table.md`):

| pair | metric | drop 0% | 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|---|
| plain | within-window AUC | +0.016 (p 0.27) | +0.013 (0.37) | +0.008 (0.59) | +0.003 (0.78) | −0.006 (0.57) |
| drop-trained | within-window AUC | +0.030 (p 0.13) [−0.002, +0.058] | +0.032 (0.09) [+0.002, +0.058] | +0.029 (0.13) | +0.023 (0.13) | +0.008 (0.31) [−0.005, +0.021] |
| drop-trained | recall@2% window | +0.011 (p 0.05) | +0.013 (0.05) | +0.013 (0.04) | +0.009 (0.06) | +0.001 (0.91) |
| drop-trained | recall@2% pooled | −0.011 (p 0.37) | −0.014 (0.28) | −0.012 (0.24) | −0.014 (0.12) | +0.002 (0.82) |

**H1 verdict: not supported, same as round 2.** On within-window AUC the CfC is ahead at every drop rate, but the
gap is inside the seed spread (p ≥ 0.09). It is largest at light drop and almost gone at 90%. On within-window
recall at 2% FPR the drop-trained CfC has a small edge (+0.01, p ≈ 0.04–0.06) at 0–75% drop, and it vanishes at
90%. On pooled recall the GRU is slightly ahead. Honest labels lift both models equally. They do not create a
robustness gap.

What retraining on the new labels did buy:
- **Robustness under drop.** The drop-trained CfC at 90% drop: 0.624 vs 0.592 rescored.
- **Calibration.** At the validation threshold the model flags 12% of movers at 5% realised FPR, against 3% at
  0.4% before. The validation and eval score distributions now line up better. The ROC point did not improve:
  pooled recall@2% is 0.052 against 0.083 for the rescored r2 model, inside the seed noise.

## Task 4: the map with the new classifier

I picked the best new model **on validation**: drop-trained CfC, mean validation within-window AUC 0.709 against
0.689 for drop-trained GRU, 0.676 for CfC and 0.652 for GRU. It ran through `event_grid.py`'s v2 stage unchanged,
with only three settings changed: `V2_RUNS = results/phase1_now/runs`, `V2_ARM = cfc_drop` and `OUT = results/phase1_now/map`.
Everything else is the same: frames, grid, EMVS cache, 5 seeds, and the three threshold rules chosen per seed on
the validation sequence. That sequence's static set is the same under both label sets, so the thresholds mean the same thing.

| event map, macro over 3 moving-eval sequences | ghost ratio | unseen static recall | precision (±1 vox) | recall (±1 vox) |
|---|---|---|---|---|
| no decay | 0.212 | 0.611 | 0.345 | 0.729 |
| oracle-k3 (all GT movers) | **0.142** | 0.584 | 0.318 | 0.687 |
| old CfC-k3, round-2 cfc_drop, 2% val FPR (`results/event_grid`) | 0.212 ± 0.000 | 0.611 | 0.345 | 0.729 |
| old CfC-k3, best-IoU threshold | 0.209 ± 0.004 | 0.597 ± 0.025 | 0.342 | 0.728 |
| **new CfC-k3 (now-trained cfc_drop), 2% val FPR** | 0.212 ± 0.000 | 0.610 ± 0.000 | 0.345 | 0.729 |
| **new CfC-k3, best-IoU threshold** | 0.211 ± 0.002 | 0.595 ± 0.008 | 0.336 | 0.728 |
| **new CfC-k3, within-window rank, 2% val FPR** | 0.212 ± 0.000 | 0.611 ± 0.000 | 0.345 | 0.729 |

On the GT-depth map, every new-CfC row also equals no decay (0.129); oracle-k3 is 0.078. Per sequence and at the
reference frames (`map/table.md`):
- **Strict threshold:** patch TPR / FPR is 0.10 / 0.072 on scene13_05 and 0.02–0.04 / ≤ 0.006 in low light.
- **Best-IoU threshold:** it flags 35–67% of static patches.

**Verdict: no, the classifier still does not help the map.** At thresholds strict enough for k3 it catches too few
movers for k3 to trigger. At the IoU threshold it floods static patches. The 0.070 gap to oracle-k3 is untouched.

**k3 false-alarm tolerance under "moving now" labels** (`k3_tolerance.md`). This is A6's pixel-noise sweep
(`grid_noisy_oracle.run_sequence`, GT-depth grid, eval split with 8 sequences, 3 seeds). The clean oracle is now the
GT mover pixels of objects moving ≥ 2 px over the 50 ms centred on the frame, which is 31.6% of GT mover pixels.
Ghost and recall metrics still use every GT mover. Score = unseen static recall − ghost ratio; the best fixed rule is 0.759.

| oracle | rule | clean | FA 1% | FA 2% | FA 5% | FA tolerance |
|---|---|---|---|---|---|---|
| all GT movers (A6, reproduced) | base | 0.797 | 0.766 | 0.740 | 0.670 | 1.3% |
| all GT movers (A6, reproduced) | k3 | 0.792 (ghost 0.008) | 0.790 | 0.783 | 0.748 | **4.0%** |
| moving now | base | 0.786 | 0.756 | 0.730 | 0.661 | 0.9% |
| moving now | k3 | 0.780 (ghost 0.021) | 0.778 | 0.772 | 0.737 | **3.1%** |

A detector that only flags objects that are moving now loses a little. Objects that sit still and then leave keep
some unflagged voxels, so ghosts are 0.021 against 0.008. But it still clearly beats fixed decay, which gives 0.043
ghosts at 0.759. Under k3 it tolerates about **3% pixel false alarms**.

The new CfC is nowhere near that operating point:
- **What k3 needs:** roughly ≥ 50% mover recall with false alarms around 2–3%. Patch false alarms become
  pixel false alarms at a similar or higher rate, and A6 found that perfect 20 px patches already cost about
  2% pixel false alarms.
- **What the CfC gives:** about 12% recall at 5% realised patch FPR, and 5–11% at 2%.

## Caveats

- **Handheld speeds, 3 eval sequences** (two low-light). Patches in a window are not independent. The ± values are
  seed std only. The Welch test uses sample std (ddof 1); the tables show population std.
- **Training positives are dominated by one sequence.** After relabelling, 10,782 of the 12,204 train mover
  patches come from scene16_d_dyn_test_00. Balanced (sequence, class) sampling gives scene16_d_02's **17**
  positives the same mass as that sequence's 10,782. That is the round-2 recipe applied unchanged, as asked. It
  probably explains why validation AUC peaks at epoch 0–4 and is noisy. I did not tune anything to fix it, so as
  to keep the recipe fixed and the comparison clean.
- **IGNORE rows are excluded, not relabelled static.** The static set is identical under both protocols, so FPR
  numbers are comparable. The map still sees still movers. Its ghost metric and its oracle-k3 use all GT movers.
- **2 px is C1's untuned, frozen threshold.** Independent motion comes from Vicon object poses and nearest-frame
  GT depth. Below about 1 px it is at Vicon noise level, which 2 px stays clear of.
- In the map's per-sequence table, the "round-2 AUC" and "patch TPR / FPR" columns come from event_grid's own code,
  which uses the cache's **old** labels. Its heading also still says "Round-2 classifier (B1 cfc_drop)": that is
  the arm name, here meaning the now-trained `cfc_drop` from `results/phase1_now/runs`.
- The `now` oracle in the k3 sweep uses a ±25 ms window centred on each GT frame. The classifier uses fixed 50 ms
  windows. Both use the same 2 px rule.
- The GT residual rows reuse C1's cached privileged scores (GT poses and GT depth). They are an upper bound for
  those residuals, not a deployable method.
- GPU: torch 2.7 CUDA on the RTX 4060 for training only. Rescoring, map and k3 ran on CPU. No pip installs, no git
  commits.

## Files

- New: `src/liquidmap/moving_now.py`, `scripts/phase1_now.py`, `results/phase1_now/` (this README, `table.md`,
  `metrics.json`, `rescore_table.md`, `rescore_metrics.json`, `k3_tolerance.md|.json`, `map/`, `runs/`, `logs/`).
  Cache: `D:/datasets/liquidmap_cache/phase1_now/`.
- Edited (defaults unchanged):
  - `scripts/flow_residual.py` imports `distort_to_pix`, `object_indep_px`, `window_indep_px` and `NOW_PX` from
    the new module, in place of its own copies.
  - `scripts/grid_noisy_oracle.py`: `run_sequence` gets an optional `oracle=None` hook.
  - `scripts/event_grid.py`, `main_v2`:
    - starts from an empty dict if `OUT/metrics.json` is missing;
    - writes `V2_ARM` into its heading (was hard-coded `cfc_drop`);
    - records `V2_RUNS` in the metrics.
