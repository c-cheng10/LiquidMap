# Phase 1, round 3: mover recall at low false-alarm rates (workstream B1)

**Bottom line: no.** B2 found the k3 decay rule needs roughly ≥ 50% of mover patches flagged while
≤ 2% of static patches are flagged. No model or baseline gets anywhere near that. On moving-eval, the
best recall at 2% FPR is **3–6%** for every learned model, and about 11% for count relative to
the window median. That 11% comes from between-sequence effects; within windows it is 3.5%. I tried two
changes aimed at the low-FPR regime: a partial-AUC ranking loss, and temporal context from the previous
two windows. Neither moves recall at 2% FPR outside the seed noise. Both cost within-window AUC. The
false alarms are **not** boundary patches next to movers, so 10 px patches are unlikely to help.
Getting from 5% to 50% recall needs a different signal, not tuning of this one.

Handheld speeds, 3 eval sequences. This is patch-level, not pixel-level: see the caveats.

## Metrics

Recall@FPR x is the fraction of mover patches flagged when a fraction x of static patches is flagged,
on moving-eval at each drop rate. It comes in four variants:
- **roc**: the threshold is the (1−x) quantile of the eval static-patch scores, so the realised FPR is
  exactly x. This is a property of the score; the threshold is not usable at deployment.
- **val**: the threshold is the (1−x) quantile of the validation sequence's static scores, applied to
  eval. This is what B2's map uses. I report both the realised recall and the realised FPR.
- **pooled**: computed on the raw scores.
- **window**: computed on within-window percentile ranks, the same as B2's `window_rank` (v2rank).

## (1) Existing round-2 models and baselines

The full tables are in `existing_table.md` and `existing_metrics.json`. The drop-trained arms use all
10 seeds; the rest use 5.

| method | recall@2%, roc, pooled | recall@2%, roc, window | recall@5%, roc, pooled | recall@5%, roc, window | recall at val 2% thr | realised FPR |
|---|---|---|---|---|---|---|
| CfC | 0.036 ± 0.005 | 0.050 ± 0.004 | 0.080 ± 0.009 | 0.107 ± 0.007 | 0.012 ± 0.004 | 0.006 |
| GRU | 0.039 ± 0.014 | 0.049 ± 0.003 | 0.077 ± 0.019 | 0.109 ± 0.007 | 0.012 ± 0.009 | 0.004 |
| CfC, drop-trained (n = 10) | 0.048 ± 0.013 | 0.053 ± 0.005 | 0.097 ± 0.017 | 0.113 ± 0.006 | 0.018 ± 0.010 | 0.007 |
| GRU, drop-trained (n = 10) | 0.033 ± 0.014 | 0.050 ± 0.005 | 0.070 ± 0.019 | 0.112 ± 0.006 | 0.008 ± 0.005 | 0.004 |
| event count (+) | 0.041 | 0.035 | 0.059 | 0.087 | 0.035 | 0.013 |
| count / window median | 0.109 | 0.035 | 0.203 | 0.087 | 0.286 | 0.090 |
| logistic regression, ctx | 0.080 | 0.030 | 0.249 | 0.070 | 0.756 | 0.400 |

All values are at drop 0%. Every method drifts down with drop; the other drop rates are in the table
files. The no-context and single-feature baselines are lower still.

At B2's operating point, with the threshold set on validation at 2% FPR on raw scores, the round-2 models
flag only **1–2%** of movers. They are also too conservative: the realised eval FPR is 0.4–0.7%,
because the validation scores sit higher than eval's. This matches B2's observation of 0–6%.

## (2) What I tried (chosen on validation only)

- **(a) Low-FPR loss, `_rank`.** BCE plus λ × a partial-AUC surrogate: every positive in the batch against
  the hardest 5% of the batch's negatives, with a softplus margin. λ = 1 beat λ = 4 on validation recall
  at 2% FPR (seed 0: CfC 0.068 vs 0.058, GRU 0.069 vs 0.054). The λ = 4 runs are in `runs_selection/`.
- **(c) Temporal consistency, `_t`.** The same patch's 8 context features in the previous two windows,
  computed from that drop rate's seen events, are appended to the context. That gives 24 context
  features and 36 inputs per packet. They are computed from a new full per-window grid of every patch's
  context (`phase1_data_v2.build_grid`, cached in `D:/datasets/liquidmap_cache/phase1_v2/grid/`). The
  grid rows reproduce round 2's context exactly. On validation (seed 0), `_t_rank` beat `_t` with BCE
  only: CfC 0.084 vs 0.058, GRU 0.056 vs 0.053. So I kept `_t_rank`.
- **(b) 10 px patches: not tried.** It would need a full cache rebuild. It would also break the 24x32
  score format B2's map reads. And the diagnostic below says the mechanism it targets is not what limits
  recall.
- **Everything else is round 2's drop-trained setup:** balanced (sequence, class) sampling, lr 1e-3,
  100-step epochs, patience 8. Early stopping uses **validation recall at 2% FPR** instead of
  within-window AUC.
- **Sizes:** CfC 4,990 and GRU 4,993 params (20 inputs); CfC 5,004 (hidden 23) and GRU 5,046 (hidden 26)
  with temporal inputs, 0.8% apart. 5 seeds each.

Validation recall@2% FPR, mean over 5 seeds:

| arm | validation recall@2% |
|---|---|
| round-2 drop-trained CfC | 0.034 |
| round-2 drop-trained GRU | 0.032 |
| cfc_rank | 0.063 |
| gru_rank | 0.059 |
| cfc_t_rank | 0.071 |
| gru_t_rank | 0.058 |

The new arms roughly double validation recall, but from 3% to 6–7%.

## (3) Moving-eval, scored once (5 seeds, mean ± std)

![recall at 2% FPR](recall_at_2pct_fpr.png)

| method | params | recall@2%, roc, pooled, 0% / 90% drop | recall@2%, roc, window, 0% / 90% | recall@5%, roc, pooled, 0% / 90% | recall at val 2% thr (realised FPR), 0% | within-window AUC, 0% / 90% |
|---|---|---|---|---|---|---|
| cfc_rank | 4990 | 0.056 ± 0.015 / 0.036 | 0.045 ± 0.004 / 0.033 | 0.094 ± 0.018 / 0.065 | 0.052 (0.017) | 0.619 ± 0.012 / 0.560 |
| gru_rank | 4993 | 0.064 ± 0.019 / 0.039 | 0.050 ± 0.003 / 0.036 | 0.109 ± 0.027 / 0.065 | 0.055 (0.015) | 0.628 ± 0.011 / 0.556 |
| cfc_t_rank | 5004 | 0.057 ± 0.017 / 0.037 | 0.049 ± 0.003 / 0.036 | 0.103 ± 0.025 / 0.070 | **0.063 (0.024)** | 0.631 ± 0.009 / **0.588** |
| gru_t_rank | 5046 | 0.039 ± 0.006 / 0.035 | 0.046 ± 0.007 / 0.033 | 0.079 ± 0.013 / 0.062 | 0.028 (0.013) | 0.620 ± 0.025 / 0.557 |
| CfC, drop-trained (r2, seeds 0–4) | 4990 | 0.057 ± 0.007 / 0.035 | **0.056 ± 0.006** / 0.038 | 0.109 ± 0.007 / 0.070 | 0.016 (0.004) | **0.666 ± 0.007** / 0.561 |
| GRU, drop-trained (r2, seeds 0–4) | 4993 | 0.039 ± 0.012 / 0.034 | 0.052 ± 0.003 / 0.039 | 0.080 ± 0.013 / 0.055 | 0.009 (0.004) | 0.642 ± 0.037 / 0.562 |
| event count (+) | 0 | 0.041 / 0.040 | 0.035 / 0.036 | 0.059 / 0.058 | 0.035 (0.013) | 0.568 / 0.570 |
| count / window median | 0 | **0.109** / **0.080** | 0.035 / 0.036 | 0.203 / 0.124 | 0.286 (0.090) | 0.568 / 0.570 |
| logistic regression, ctx | 9 | 0.080 / 0.082 | 0.030 / 0.032 | **0.249** / **0.203** | 0.756 (0.400) | 0.533 / 0.563 |

All drop rates and every variant are in `table.md` and `metrics.json`.

What it shows:
- **Nothing reaches the k3 regime.** The best learned recall at 2% FPR is 0.056–0.064 pooled and
  0.045–0.056 within-window. The target is about 0.5, roughly ten times higher. The rank loss and the
  temporal features do not raise the ROC-point recall beyond seed noise compared with round 2's CfC.
  They lower within-window AUC by 0.03–0.05 at low drop. `cfc_t_rank` holds up best under heavy drop:
  within-window AUC 0.588 at 90%, against 0.561 for round 2 and 0.570 for count.
- **The one real gain is calibration, not separation.** Early-stopping on validation recall@2% makes
  the validation threshold transfer better. At B2's operating point (validation 2% threshold, raw score)
  `cfc_t_rank` flags 6.3% of eval movers at a realised 2.4% FPR. Round 2's CfC flags 1.6% at 0.4% FPR.
  That is the same ROC curve, with the operating point moved to where the target FPR actually is.
- **The baselines that "win" do so between sequences.** Count / median and the logistic regression
  reach 11–25% pooled recall because they score the mover-heavy low-light sequence (scene16_d_01, 52%
  movers) higher overall. At their validation thresholds their realised eval FPR is 9% and 40%, far over
  budget. Within windows both are at about 3%.

### Why: what the false alarms are

For round 2's drop-trained CfC and GRU (seeds 0–2, drop 0%), I took the static patches flagged at 2%
FPR. Only 2–6% of them are 8-neighbours of a mover patch, about the same as the 5% base rate among all
static patches. Removing every mover-adjacent static patch leaves recall@2% unchanged (0.03–0.065).
So the top false alarms are ordinary static patches that look as mover-like as the movers do: textured
patches whose IMU-compensated flow or density stands out. They are not mover patches spilling into their
neighbours. That is why smaller patches (b) were not worth the rebuild, and why the patch-level
classifier on these features has a ceiling of about AUC 0.67 within windows. At that AUC, the low-FPR
end of the ROC is nearly flat.

## Scores for B2's event map

Nothing met the bar, so I did not add a new arm to `scripts/event_grid.py` (B2's file). The round-3
runs are still saved in the same format as round 2's: `runs/<arm>_s<seed>.npz` with `val_score` and
`score/<drop>/<sequence>`, rows aligned with `D:/datasets/liquidmap_cache/phase1_v2/<...>__<drop>.npz`.
Pointing `V2_RUNS`/`V2_ARM` at `results/phase1_lowfpr/runs` and `cfc_t_rank` would rerun the map with
the best-calibrated arm. Given about 6% recall at 2.4% FPR, I expect no map improvement.

## Commands

```
PYTHONPATH=src .venv/Scripts/python scripts/phase1_lowfpr.py check
PYTHONPATH=src .venv/Scripts/python scripts/phase1_lowfpr.py existing             # (1), ~3 min
PYTHONPATH=src .venv/Scripts/python -m liquidmap.phase1_data_v2 grids             # per-window context grids, ~20 min, 10 workers
PYTHONPATH=src .venv/Scripts/python scripts/phase1_lowfpr.py train cfc_rank 0 1   # arm seed lambda; arms {cfc,gru}_rank, {cfc,gru}_t_rank, seeds 0-4
PYTHONPATH=src .venv/Scripts/python scripts/phase1_lowfpr.py report               # (3) metrics.json, table.md, recall_at_2pct_fpr.png
```

## Caveats

- **Only 3 eval sequences**, two of them low-light. Patches within a window are not independent, and
  the ± values are seed std only.
- **Handheld speeds** (0.2–0.37 m of travel), far below a drone's.
- **Patch level.** A 20x20 patch is "mover" if at least half its labelled events are movers. B2's k3
  tolerance (about 4% pixel false alarms) is in pixels; I used ≤ 2% of static patches as the proxy the
  coordinator gave. The two are not the same thing.
- **The ROC-point recall uses an eval-chosen threshold**, as a description of the score. The deployable
  number is the val-threshold column.
- **Model selection.** λ and `_t` vs `_t_rank` were chosen on validation seed 0. Seed 0 of each final
  arm is that selection run. No eval-driven changes were made.
- No pip installs, no GPU, no git commits. No file outside my own was edited:
  - `scripts/phase1_lowfpr.py` is new.
  - `phase1_data_v2.py` gains `build_grid` / `load_grid` / `build_grids` and a `grids` CLI mode.
