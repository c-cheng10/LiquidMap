# Privileged ego-flow residual: is the bottleneck the signal or the model? (workstream C1)

**Verdict: no.** A geometric residual computed from **GT camera poses plus GT depth** does not reach
≥ 50% mover recall at ≤ 2% static false alarms. On the protocol labels it gets **5–7%**
recall@2% (pooled), the same as the learned CfC/GRU (3–6%). The best case is the most generous one:
movers that are actually moving in the window, a 2-D plane-fit residual, and 2% FPR. That still
reaches only **21% pooled, 11% within-window**. It is 31% even for movers moving ≥ 20 px on their own.

The run found two separate reasons, and neither is "the model is too weak":

1. **Labels: most "movers" are not moving.** `Sequence.movers` marks an object as a mover for the
   whole sequence if it travels > 5 cm at any point. The GT object poses say that within a
   50 ms window the median mover moves **0.06–0.9 px on its own** (Vicon-noise level). Only **27–48%** of mover
   patches move ≥ 2 px (`independent_motion.json` and the end of `table.md`). No motion cue, learned or
   geometric, can flag a mover that is standing still. That puts a ceiling of roughly 30–50% recall on any
   motion-based detector under these labels, before any other error.
2. **Static false alarms are sensor noise, which has no flow.** The GT warp works: it triples IWE
   variance on static events, and the background collapses onto sharp edges (figure). But textureless
   regions are full of noise events, and every residual scores them as "doesn't fit ego-motion",
   the same as a mover. A background-activity filter (`dn_*`) raises within-window AUC (0.64 → 0.71
   for the ratio score) but leaves recall@2% unchanged.

**What this means for the plan.** Dense flow plus depth (EMVS, then VIO) is **not** shown to be the fix:
even its perfect, privileged version stays far below the k3 rule's ~50% at 2% FPR on this data. The first
problem is the dataset. Re-label "mover" as "moving now", using the GT object poses (this script's `now`
protocol), and re-measure what the k3 rule actually needs under those labels. Separately, test at
faster relative motion; the speed bins below show recall rising with the mover's own speed. Handheld
EVIMO2 IMO at 0.2–0.3 m/s cannot answer the drone question.

## Commands

```
PYTHONPATH=src .venv/Scripts/python scripts/flow_residual.py check    # self-checks (warp sharpens static events, plane fit, noise filter)
PYTHONPATH=src .venv/Scripts/python scripts/flow_residual.py motion   # independent_motion.json, ~1 min
PYTHONPATH=src .venv/Scripts/python scripts/flow_residual.py run      # ~30 min CPU, caches D:/datasets/liquidmap_cache/flow_residual/
PYTHONPATH=src .venv/Scripts/python scripts/flow_residual.py report   # metrics.json, table.md (~15 min, slow Python AUC loops)
PYTHONPATH=src .venv/Scripts/python scripts/flow_residual.py figure   # example_window.png
```

Data: moving-eval (scene13_dyn_test_05, scene16_d_dyn_test_01, scene16_d_dyn_test_04), every window.
Settings were chosen on moving-train scene13_dyn_test_01 (round 2/3's validation sequence), every 2nd
window, by patch recall@2% (pooled). That sequence also sets the "train thr" columns.

## Method

- **Ego-flow.** Per 50 ms window, the camera pose at the window start and end is interpolated from Vicon frames
  (lerp plus slerp). Depth is GT z-depth of the frame nearest the window centre, with holes filled from the nearest
  valid pixel (73–99% of events have depth). Per-pixel flow comes from projecting through the
  radtan-distorted camera. Check: the warp raises static-event IWE variance 3x, and the reversed warp lowers it.
- **(a) dens / ratio.** Each event is warped to the window centre with the ego-flow. `dens` = −log density of the
  other warped events at its warped location (Gaussian σ ∈ {0.5, 1, 2}; the event's own kernel weight is
  subtracted). `ratio` = dens minus the same quantity on the unwarped image, i.e. how much the warp failed to
  sharpen this event's neighbourhood.
- **(b) plane.** Weighted LSQ plane fit t = ax + by + c to the per-pixel mean event time, 5x5 or 7x7.
  A static edge moving with ego-flow f satisfies g·f = 1. Score = |1 − g·f|, clipped to 5.
- **(c) gain / gain_flow.** Per patch, the best residual translation on top of the ego-warp
  (9x9 over ±400 px/s, then 5x5 at 25 px/s). The score is the sharpness gain or the |residual flow|.
  This is A3's cmax_gain idea with GT ego-motion.
- **dn_\*.** The same scores on events that pass a background-activity filter (another event in the 3x3 neighbourhood
  within the same or an adjacent 5 ms slice). Rejected events and patches get the lowest score.
- **Patches.** Common unit (`patch_labels`: 20 px, 50 ms, ≥ 20 labelled events, ≥ 50% movers). Score = mean or
  90th percentile of event scores. **Events:** up to 5,000 labelled events per window.
- **Labels.** `all` = protocol label. `now` = positives only where the patch's mover object moves ≥ 2 px
  in the window, from GT object and camera poses with ego-motion subtracted. Momentarily still
  movers are dropped, and static patches are unchanged.

## Key table (moving-eval, patch level, setting chosen on train)

recall@x = mover recall when x of static patches are flagged (eval ROC point). "window" = within-window rank.
"train thr" = threshold at 2% FPR on the train sequence, applied to eval (realised FPR in brackets).

| score | labels | pooled AUC | within-window AUC | recall@2% pooled | recall@2% window | recall@5% pooled | recall at train thr (FPR) |
|---|---|---|---|---|---|---|---|
| event count | all | 0.359 | 0.568 | 0.041 | 0.035 | 0.059 | 0.036 (0.013) |
| best learned, round 3 (CfC drop r2 / gru_rank) | all | – | 0.666 | 0.057 / 0.064 | 0.056 | 0.109 | 0.063 (0.024), cfc_t_rank |
| dens_s0.5_mean (a) | all | 0.744 | 0.506 | 0.049 | 0.020 | 0.140 | 0.293 (0.098) |
| ratio_s2.0_mean (a) | all | 0.586 | 0.476 | 0.057 | 0.009 | 0.140 | 0.092 (0.028) |
| plane_r2_mean (b) | all | 0.648 | 0.500 | 0.074 | 0.048 | 0.123 | 0.159 (0.070) |
| gain_flow (c) | all | 0.649 | 0.534 | 0.059 | 0.034 | 0.129 | 0.172 (0.071) |
| dn_plane_r2_mean | all | 0.681 | 0.591 | 0.073 | 0.051 | 0.130 | 0.155 (0.064) |
| event count | now | 0.464 | 0.575 | 0.090 | 0.052 | 0.118 | 0.083 (0.013) |
| ratio_s2.0_mean (a) | now | 0.683 | 0.678 | 0.155 | 0.017 | 0.367 | 0.249 (0.028) |
| plane_r2_mean (b) | now | 0.846 | 0.639 | **0.211** | **0.115** | 0.339 | 0.419 (0.070) |
| gain_flow (c) | now | 0.835 | 0.654 | 0.139 | 0.056 | 0.296 | 0.380 (0.071) |
| dn_ratio_s0.5_mean | now | 0.758 | **0.713** | 0.174 | 0.042 | **0.448** | 0.430 (0.047) |
| dn_plane_r2_mean | now | **0.854** | 0.663 | 0.209 | 0.114 | 0.351 | 0.408 (0.064) |

Event level (best per family, `now` labels): recall@2% pooled is 0.04–0.08 and within-window 0.02–0.03,
lower than patch level. All settings, the event-level tables and the per-sequence numbers are in `table.md`
and `metrics.json`. The round-3 numbers come from `results/phase1_lowfpr/README.md`. Those were scored
on round 2's cached patches, which use the same unit and 42k patches, so the comparison holds. They
were not rescored on `now` labels.

**Recall at 2% static FPR by the mover's own motion in the window** (patch level, pooled / within-window):

| score | 0–2 px (n 3647) | 2–5 px (405) | 5–10 px (132) | 10–20 px (243) | ≥ 20 px (1164) |
|---|---|---|---|---|---|
| count | 0.007 / 0.026 | 0.005 / 0.012 | 0.000 / 0.015 | 0.074 / 0.053 | 0.133 / 0.068 |
| plane_r2_mean | 0.002 / 0.015 | 0.022 / 0.025 | 0.038 / 0.000 | 0.144 / 0.169 | 0.311 / 0.142 |
| dn_ratio_s0.5_mean | 0.014 / 0.019 | 0.062 / 0.022 | 0.083 / 0.023 | 0.177 / 0.086 | 0.223 / 0.041 |

65% of protocol mover patches (3647 / 5591) move < 2 px on their own in their window. That count includes the 1–4% whose object motion is unknown.

## Figure

`example_window.png`: scene13_dyn_test_05, window 9. This is the eval window with the most mover patches
moving ≥ 20 px (the two objects move 73 and 94 px in 50 ms). Panels: events, IWE after the GT ego-flow warp
(background sharp, movers smeared), the ratio and plane residual heatmaps, and the GT mover mask. In both
heatmaps the movers stand out, but so do the noise events in the textureless floor regions. Those are the false alarms.

## Caveats

- **Privileged:** GT poses (Vicon) and GT depth (nearest frame, holes filled). A real system has neither.
  This is meant as an upper bound for *these* residuals, not for every possible method. A better
  local-motion estimator, e.g. a dense learned flow network, could beat the plane fit. But the label ceiling
  (point 1) applies to any motion cue.
- **3 eval sequences**, two low-light; patches within a window are not independent. No seeds: everything
  is deterministic.
- **Handheld speeds** (0.2–0.3 m/s camera), far below a drone's.
- `now` uses a 2 px threshold that I picked without tuning, and it drops still movers rather than relabelling
  them as static. Under `now` the static set is unchanged, so FPR is comparable across protocols.
- Event-level `dens_s0.5` shows recall@2% = 0.000 because of ties: isolated events all share the maximum
  score, and the threshold lands on that tie.
- Patch level is a proxy for B2's pixel-level k3 tolerance, as in round 3.
- No git commits, no pip installs, no GPU. Only new files: `scripts/flow_residual.py`, `results/flow_residual/`,
  and the cache under `D:/datasets/liquidmap_cache/flow_residual/`.
- The run was paused overnight and resumed at 15:30. The three cached sequences from before the pause were
  produced by the final code and reused; only scene16_d_dyn_test_04 was run after the resume.
