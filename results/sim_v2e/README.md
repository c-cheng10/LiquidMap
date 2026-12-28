# Synthetic fast-drone data through v2e (workstream F1)

**Bottom line.** The same 7 Isaac Sim sequences as `results/sim`, re-rendered and converted with **v2e 1.8.5**
instead of the in-house ESIM-style simulator, then run through the identical pipeline. **The conclusions of
`results/sim` hold under v2e, and most get stronger in the same direction:**

- **Event rate:** v2e is 3–44% higher (fast 25–32 vs 19–27 Mev/s; slow 10.8 vs 7.5, the largest gap). The extra events are
  smeared edges: the photoreceptor low-pass makes dark pixels lag, and v2e delays refractory-capped events instead
  of dropping them. The mover event share is the same within ±1 point.
- **Sim-trained classifier is worse on v2e:** within-window AUC 0.81–0.83 (in-house 0.85), recall@2% FPR 15–22%
  (in-house 25–30%). It sits further below the ~50% recall that k3 needs.
- **Map:** sim-trained k3 removes 2% (eval_0) and 27% (eval_1) of the ghosts (in-house 5% / 29%). That is still no
  better than fixed decay (30–38%) and far from oracle-k3 (75–83%). The oracle rows are identical, as expected:
  the GT is the same.
- **H1 (CfC beats GRU under drop): still not supported as stated.** On v2e the CfC is ahead at every drop rate,
  +0.011 to +0.029 within-window AUC (4 of 6 tests p ≤ 0.05). But the gap is already there at 0% drop and does
  not grow with drop. That is a general CfC edge on this data, not drop robustness. Low-FPR recall at 90% drop is
  mixed (+0.043 plain, −0.004 drop-trained).
- **Zero-shot from EVIMO2: no, the more realistic noise does not help at speed. It is worse.** AUC is 0.56–0.63
  (in-house 0.63–0.67), recall@2% is 1–4% (in-house 4–8%), and all of it is below the plain event-count baseline
  (0.76). At slow speed transfer is better: AUC 0.95–0.96 against 0.91–0.93. As before, the speed gap is what breaks
  transfer, not the simulator gap.
- **New on v2e:** the v2e-trained models transfer well to the slow control (AUC 0.89–0.94; in-house 0.64–0.77),
  and on slow_0 the v2e CfC-k3 removes 23–38% of the ghosts (in-house 2–4%).

![in-house vs v2e](compare_events.png)

*eval_0 at t = 1.60 s, the frame `results/sim/figure.png` uses, with 10 ms of events from each simulator on the
same render. v2e gives 686 k events against 519 k. Its edges are wider (photoreceptor lag on dark texture, plus
refractory carry-over), and shot and leak noise speckle the sky. Bottom row: per-event mover labels, 11.7% v2e
against 13.2% in-house.*

`figure.png` is the `results/sim` figure regenerated on the v2e data. Its map panels use the v2e-picked CfC.

## Comparison (from `compare.md`, written by `scripts/sim/compare_v2e.py`)

Mean ± seed std over 5 seeds. Metric definitions are the same as in `results/sim/README.md`: "moving now"
labels with IGNORE removed; fast = eval_0 + eval_1; slow = slow_0.

**Events**

| sequence | speed (m/s) | Mev/s in-house | Mev/s v2e | mover events in-house | mover events v2e | moving-now patches in-house | v2e |
|---|---|---|---|---|---|---|---|
| train_0 | 4.0 | 27.1 | 28.0 | 4.9% | 4.3% | 2511 | 2223 |
| train_1 | 6.0 | 26.3 | 29.2 | 1.6% | 2.1% | 1113 | 1007 |
| train_2 | 8.0 | 22.3 | 26.0 | 1.6% | 1.8% | 1146 | 1068 |
| val_0 | 5.0 | 19.3 | 25.5 | 6.5% | 5.5% | 1587 | 1394 |
| eval_0 | 5.0 | 27.2 | 31.6 | 1.5% | 1.9% | 814 | 772 |
| eval_1 | 7.0 | 21.9 | 26.4 | 1.0% | 1.0% | 552 | 512 |
| slow_0 | 0.3 | 7.5 | 10.8 | 14.9% | 15.3% | 5373 | 5515 |

**Classifier, drop 0%, fast** (sim-trained = each simulator's own train_0–2, early stop on its own val_0)

| model | AUC in-house | AUC v2e | recall@2% in-house | recall@2% v2e | recall@5% in-house | recall@5% v2e |
|---|---|---|---|---|---|---|
| CfC | 0.852 ± 0.007 | 0.826 ± 0.006 | 0.267 ± 0.036 | 0.188 ± 0.046 | 0.396 | 0.298 |
| GRU | 0.851 ± 0.005 | 0.808 ± 0.012 | 0.295 ± 0.016 | 0.219 ± 0.019 | 0.428 | 0.333 |
| CfC drop-trained | 0.849 ± 0.004 | 0.832 ± 0.008 | 0.252 ± 0.022 | 0.168 ± 0.026 | 0.349 | 0.302 |
| GRU drop-trained | 0.846 ± 0.007 | 0.816 ± 0.007 | 0.251 ± 0.025 | 0.149 ± 0.035 | 0.362 | 0.242 |
| count / window median | 0.736 | 0.762 | 0.109 | 0.061 | 0.155 | 0.142 |
| zero-shot CfC (EVIMO2) | 0.666 ± 0.028 | 0.606 ± 0.048 | 0.044 | 0.010 | 0.125 | 0.045 |
| zero-shot GRU | 0.626 ± 0.045 | 0.562 ± 0.038 | 0.068 | 0.035 | 0.155 | 0.097 |
| zero-shot CfC drop-trained | 0.671 ± 0.030 | 0.629 ± 0.024 | 0.069 | 0.017 | 0.147 | 0.072 |
| zero-shot GRU drop-trained | 0.631 ± 0.047 | 0.574 ± 0.025 | 0.081 | 0.042 | 0.161 | 0.097 |

- **At the deployable threshold** (sim val 2%), the best v2e arm (GRU) flags 22% of moving-now patches at 2.1%
  realised FPR. In-house it was 26% at 1.5%.
- **Slow control:** zero-shot AUC is 0.94–0.96 on v2e against 0.91–0.93 in-house. Sim-trained AUC is 0.89–0.94
  against 0.64–0.77.

**H1 at speed: CfC − GRU within-window AUC (Welch p, n = 5 vs 5)**

| arms | drop 0% in-house | v2e | drop 50% in-house | v2e | drop 90% in-house | v2e |
|---|---|---|---|---|---|---|
| plain | +0.001 (0.83) | **+0.018 (0.04)** | +0.010 (0.06) | +0.011 (0.24) | +0.020 (0.34) | +0.029 (0.06) |
| drop-trained | +0.002 (0.57) | **+0.016 (0.02)** | +0.010 (0.04) | **+0.016 (0.02)** | +0.019 (0.08) | +0.012 (0.05) |

Pooled recall@2% at 90% drop, CfC − GRU: in-house −0.045 (p 0.07) / −0.033 (p 0.006). v2e +0.043 (p 0.09) /
−0.004 (p 0.89).

- **Fast AUC at 90% drop on v2e:** 0.767 CfC, 0.738 GRU, 0.824 CfC drop-trained, 0.812 GRU drop-trained.
- **Training dynamics on v2e:** the GRU early-stops sooner (best epoch 3–12) and validates lower (0.749 vs 0.776).
  The gap looks like the GRU fits v2e's noisier fast data less well. It is not a drop effect.

**Map: ghosts per current mover voxel (share removed vs no decay)**

The classifier is the arm picked on sim validation: GRU in-house, CfC on v2e.

| decay | eval_0 in-house | eval_0 v2e | eval_1 in-house | eval_1 v2e | slow_0 in-house | slow_0 v2e |
|---|---|---|---|---|---|---|
| none | 1.126 | 1.126 | 4.040 | 4.041 | 0.108 | 0.108 |
| fixed 2 s | 0.789 (30%) | 0.790 (30%) | 2.507 (38%) | 2.508 (38%) | 0.092 (14%) | 0.092 (14%) |
| oracle-k3 | 0.187 (83%) | 0.187 (83%) | 1.015 (75%) | 1.016 (75%) | 0.008 (92%) | 0.008 (92%) |
| sim-trained k3, 2% val thr | 1.068 (5%) | 1.100 (2%) | 2.882 (29%) | 2.966 (27%) | 0.106 (2%) | 0.083 (23%) |
| sim-trained k3, 5% val thr | 1.029 (9%) | 1.082 (4%) | 2.510 (38%) | 2.608 (35%) | 0.103 (4%) | 0.066 (38%) |
| zero-shot CfC-drop k3, EVIMO2 2% thr | 1.126 (0%) | 1.126 (0%) | 3.909 (3%) | 4.041 (0%) | 0.079 (26%) | 0.075 (30%) |

- **Pixel rates at the map's frames (v2e CfC, 2% thr):** TPR 0.10 / FPR 0.012 on eval_0, 0.27 / 0.023 on eval_1.
- **Patch-oracle and false-alarm rows** depend only on GT, so they equal `results/sim` to 3 decimals; see
  `map_table.md`.

## Verdict: do the `results/sim` conclusions hold under v2e?

| conclusion in results/sim | under v2e |
|---|---|
| Ghosts get 10–40× worse at speed; oracle-k3 removes 75–83%, fixed decay 30–38% | **Holds** (same GT, so identical by construction) |
| EVIMO2 models transfer at slow speed, collapse at drone speed | **Holds, stronger**: fast AUC 0.56–0.63, now clearly below event count |
| Sim-trained ≈ 0.85 AUC, 25–30% recall@2%, half the k3 target | **Holds, worse**: 0.81–0.83 AUC, 15–22% recall |
| Classifier-k3 map ≈ fixed decay, far from oracle | **Holds** (2% / 27% vs 30% / 38%) |
| At speed the bottleneck is recall, not false alarms | **Holds** (GT-only rows unchanged; classifier recall lower) |
| H1: weak support at speed, not decisive | **Still not decisive.** CfC is ahead on v2e at every drop rate (p 0.02–0.24), but the gap does not grow with drop, which is what H1 claims |
| Each speed regime needs its own training data | **Weakened**: v2e-trained fast models do transfer to slow (0.89–0.94 AUC). The in-house simulator's slow collapse looks partly simulator-specific |

The decisions that rest on `results/sim` (the classifier is not good enough for k3 at speed; recall is the
bottleneck; zero-shot EVIMO2 is useless at speed) do not change. The H1 row is the one to quote carefully: "CfC ≥
GRU on v2e at all drop rates" is fair. "CfC degrades less under drop" is not.

## What was installed

These went into a **separate venv**, `.venv-v2e` (Python 3.14.3, made with `uv venv`, gitignored, 4.0 GB). The
main `.venv` and the system Python are untouched.

- **torch and torchvision:** `torch 2.16.0+cu132` and `torchvision 0.29.2+cu132` from
  `https://download.pytorch.org/whl/cu132`. Torch ≥ 2.15 for cp314 on Windows exists only on the cu132 and cpu
  indexes; cu128–cu131 stop at 2.14. CUDA works (driver 610.74).
- **v2e:** `v2e 1.8.5` from `github.com/SensorsINI/v2e`, a shallow clone at `.venv-v2e/src-v2e`, installed from
  the clone. Its dependencies came with it: numpy 2.5.5, numba 0.68.1, opencv 5.1.0, dv-processing, h5py,
  scikit-image, scipy and others.
- **Verified with:**
  - `v2e --help` runs and reports "torch device is cuda";
  - `to_events_v2e.py check`, which drives `EventEmulator` on a synthetic moving bar;
  - the full conversion.

## How the v2e events were made (`scripts/sim/to_events_v2e.py`)

**Programmatic `v2ecore.emulator.EventEmulator`:** one `generate_events(frame, t)` call per rendered frame, at
the true 500 Hz timestamps, no SloMo. Everything else (GT depth, mask, grey, IMU, info, stats) is
`to_events.convert()`, with its event model swapped out, so the files are byte-compatible with `simdata.py`.

| parameter | value | note |
|---|---|---|
| input | sRGB-decoded linear luma × 255 (float) | the in-house model also uses log of *linear* intensity, so C means the same in both. v2e's `lin_log` is linear below 20 DN |
| `pos_thres` / `neg_thres` | 0.2 / 0.2 | same as in-house |
| `sigma_thres` | 0.03 | per-pixel mismatch, same as in-house (in-house also had 0.01 per-interval jitter; v2e has none) |
| `cutoff_hz` | 200 | intensity-dependent 1st-order IIR, tau = 0.8 ms / intensity. At a 2 ms step v2e clamps the update to 1, so pixels brighter than ~90 linear DN (sRGB ~165) are unfiltered and darker ones lag. True 200 Hz bandwidth on bright pixels would need upsampling, which was ruled out |
| `leak_rate_hz` | 0.1 | v2e default; `leak_jitter_fraction` 0.1, `noise_rate_cov_decades` 0.1 |
| `shot_noise_rate_hz` | 1.0 | Poisson; 1 Hz/px in the darkest pixels, 0.25 Hz/px in the brightest (v2e's intensity factor). In-house: 0.2 Hz/px |
| `refractory_period_s` | 3e-4 | same as in-house. v2e *delays* capped events into later frames (its reference only moves by emitted events); the in-house model dropped them |
| `photoreceptor_noise`, CSDVS, SCIDVS | off | shot noise stays a labelled Poisson process |
| seed | sum of the sequence-name bytes | same as in-house |
| timestamps | v2e's own | N events per pixel per 2 ms interval are stamped at t0 + k·dt/N (N = the most any pixel fired), not at interpolated crossings; shot noise gets the interval's last stamp |

- **Labels:** each event gets the GT instance id at its pixel in the **nearer of its two frames**, the in-house
  rule. Masks exist for every 2 ms frame, so labels are exact to one frame. I did not use "the frame at or before
  the event": v2e spreads a pixel's N events evenly over the interval, so that rule would label (N−1)/N of a
  mover's leading-edge events as background. On the self-check bar it labelled 10% of the ON edge as the bar;
  nearest-frame gives 43%.
- **Selecting the root:** `simdata.ROOT` reads `LIQUIDSIM_ROOT` (default unchanged, `D:/datasets/liquidsim`).
  `scripts/sim_eval.py` reads `LIQUIDSIM_CACHE` and `LIQUIDSIM_OUT` (defaults unchanged). The v2e run sets them to
  `D:/datasets/liquidsim_v2e`, `D:/datasets/liquidmap_cache/sim_v2e` and `results/sim_v2e`.

**Re-render check:** `to_events_v2e.py gtcheck`, log in `logs/gtcheck.log`.
- **Same configs:** the same `render_flight.py`, seeds and configs from `scene.py`, and `--subframes 2`.
- **Poses** are bit-identical on all 7 sequences.
- **Masks and depth** match up to RTX nondeterminism at silhouettes. Per sequence, on average 1–3 pixels in a
  million differ. The worst single frame is eval_1's: 624 px (0.2%) with > 1% depth difference, at 3–5 m.
- **A first gtcheck tolerance (0.1%/frame) tripped on that eval_1 frame.** I raised the tolerance to 0.5% and
  resumed the chain from gtcheck onwards (`logs/run_all_resume.log`).

## Caveats

- **v2e at 500 Hz input is not "v2e at its best".**
  - The 200 Hz cutoff acts only on darker pixels (see the table).
  - Timestamps are quantised per interval, at dt/N.
  - With a frame-rate-limited input, the photoreceptor model cannot be fully honoured without SloMo. That was
    ruled out here: the frames are already 500 Hz.
- **The noise is mild.** About 0.3–1 Hz/px in total, which is 0.1–0.3 Mev/s against 25–30 Mev/s of signal. It
  barely matters at speed. A "noisy" preset (30 Hz cutoff, 5 Hz shot noise) was not tried.
- **Same scene and GT.** Every limitation of `results/sim` (textured boxes, one arena family, perfect IMU, small
  eval set, 2 fast sequences) still applies.
- **The ± values are seed std only.**

## Files and disk

- **New code:**
  - `scripts/sim/to_events_v2e.py` (with `check` and `gtcheck`);
  - `scripts/sim/render_all_v2e.sh`, `scripts/sim/run_all_v2e.sh`;
  - `scripts/sim/compare_v2e.py`.
- **Edited:** all edits are minimal and keep the defaults.
  - `src/liquidmap/simdata.py`: `LIQUIDSIM_ROOT`.
  - `scripts/sim_eval.py`: `LIQUIDSIM_CACHE`, `LIQUIDSIM_OUT`.
  - `.gitignore`: `.venv-v2e/`.
- **Results** in `results/sim_v2e/`:
  - this README, `compare.md`, `compare_events.png`, `figure.png`;
  - `data_stats.*`, `zeroshot_*`, `trained_*`, `map_*`;
  - `runs/` (20 checkpoints and scores; `.pt`/`.npz` are gitignored) and `logs/`.
- **Disk:**
  - `D:/datasets/liquidsim_v2e`: 14 GB (0.9–2.5 GB per sequence).
  - `D:/datasets/liquidmap_cache/sim_v2e`: 3.2 GB.
  - `results/sim_v2e`: 71 MB.
  - `.venv-v2e`: 4.0 GB, on C:.
  - The 500 Hz render chunks (4.6 GB in total, 0.43–0.73 GB per sequence, `logs/render_disk.log`) were deleted
    after conversion and the GT check.
- **Isaac Sim** was closed after rendering. No git commits.

## Commands

```
sh scripts/sim/render_all_v2e.sh &            # Isaac Sim 6.2 re-render into D:/datasets/liquidsim_v2e (~8-11 min/seq)
sh scripts/sim/run_all_v2e.sh                 # v2e convert -> gtcheck -> delete frames -> build -> train x20 -> score
                                              #   -> zeroshot -> report -> map x3 -> maptable -> figure
PYTHONPATH=src .venv-v2e/Scripts/python scripts/sim/to_events_v2e.py check      # v2e wiring self-check
PYTHONPATH=src .venv/Scripts/python scripts/sim/compare_v2e.py                  # compare.md + compare_events.png
```
