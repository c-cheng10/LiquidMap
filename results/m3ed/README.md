# E1: M3ED falcon at drone speed: classifier false alarms and map ghosting

**Bottom line.**
- **Drone speed is real, but the image motion is not bigger.** fast_flight_1 flies at 1.9 m/s median, 5.7 m/s at
  the 90th percentile and 7.9 m/s at peak. That is 11–12× EVIMO2's linear speed. Angular speed is about the same
  as EVIMO2's handheld camera. The scene is 26× further away (median GT depth 15.8 m against 0.61 m), so in the
  classifier's pixels translational motion per 50 ms window is *smaller* than on EVIMO2: median 2.7 px against
  6.8 px, p90 9.5 px against 18.5 px.
- **False alarms do not blow up.** At the threshold set on EVIMO2 validation (2% FPR), the CfC (drop-trained,
  "moving now" labels) flags **3.5% ± 1.5%** of static M3ED patches on raw events. With rate matching it flags
  **4.6% ± 0.8%**. On EVIMO2's own eval sequences it flagged 5.2% at the same threshold. The rate *falls* with
  speed: 6.0% below 1 m/s, 3.2% above 3 m/s. The GRU behaves the same: 4.4% raw, 4.8% matched.
- **Raw event count breaks; the learned models don't.** The EVK4 at 1280×720, binned 2×, puts about 8× more
  events in a patch than EVIMO2 does: median 3,165 against 410. The raw count baseline then flags 71% of static
  patches. Thinning events to EVIMO2's per-patch rate needs no labels, and it brings count down to 8.5%. The CfC
  and GRU barely move. Their per-window relative context features and drop training already absorb most of the
  rate shift.
- **Not much to fix in the map, and k3 can't fix what there is.** With GT depth at 0.5 m voxels, ghosts (voxels
  last hit by a car or person pixel and not seen now) are 3.0–3.2% of occupied voxels at 3.7–4.2 m/s. Most are
  parked cars, so remembering them is correct. CfC-k3 gives the same ghost ratio as no decay, as on EVIMO2. It
  costs up to 1.3 points of unseen static recall in the slow segment. Even the candidate-oracle k3 barely acts
  (0.030 → 0.029): at 10 Hz depth and 4 m/s a voxel is rarely hit by a candidate 3 times in a row. Fixed decay
  short enough to clear ghosts wipes the static map: unseen recall goes 0.955 → 0.567 at a 0.5 s half-life.
- **There are no true mover labels.** The semantic candidates (car/person) are almost all static, and every model
  flags them *less* often than background (AUC 0.44–0.49). This run tests false alarms and map memory, not
  detection.

## What was downloaded

All from the official M3ED bucket (`https://m3ed-dist.s3.us-west-2.amazonaws.com/processed/<seq>/`) to `D:/datasets/m3ed/`.
Every size matches the HTTP `Content-Length`.

| file | bytes |
|---|---|
| falcon_outdoor_day_fast_flight_1_pose_gt.h5 | 250,000 |
| falcon_outdoor_day_fast_flight_2_pose_gt.h5 (speed check only) | 451,824 |
| falcon_outdoor_day_fast_flight_1_depth_gt.h5 | 169,776,666 |
| falcon_outdoor_day_fast_flight_1_semantics.h5 | 3,521,883,462 |
| falcon_outdoor_day_fast_flight_1_data.h5 | 30,543,110,737 |
| **total** | **34,235,472,689 (34.2 GB)** |

There were also a few MB of HTTP range reads while probing `_data.h5`.
- **Range reads work, but they are impractical.** The left events (4.0 G events, 40k-event lzf chunks) compress
  to about 5 KB per chunk. Each remote B-tree lookup, though, costs 12–18 sequential requests at about 0.3 s each.
  One 50 ms window took more than 3 minutes.
- **So the whole file came down instead.** I fell back to the approved full download, using 12 parallel
  connections in 32 MB range pieces (resumable via a `.done` log). It averaged 22 MB/s and took 23 min.
- **Package added:** `h5py` 3.16 (approved).

**Which sequence.** Both sequences have a median speed under 3 m/s: fast_flight_1 is at 1.91 and fast_flight_2
at 2.21. fast_flight_1 is clearly faster where it matters: p90 5.70 against 3.65 m/s, max 7.91 against 4.84. It
also has half the data (30.5 GB against 69.1 GB), so I chose fast_flight_1.

## Commands

```
PYTHONPATH=src .venv/Scripts/python -m liquidmap.m3ed              # loader self-check (asserts), prints ok
PYTHONPATH=src .venv/Scripts/python scripts/m3ed_eval.py download  # resumable parallel _data.h5 download
PYTHONPATH=src .venv/Scripts/python scripts/m3ed_eval.py speed     # -> speed.json            (~1 min)
PYTHONPATH=src .venv/Scripts/python scripts/m3ed_eval.py features  # patch samples, 10 workers (~18 min)
PYTHONPATH=src .venv/Scripts/python scripts/m3ed_eval.py fa        # -> fa.json, fa_table.md  (~3 min, CUDA)
PYTHONPATH=src .venv/Scripts/python scripts/m3ed_eval.py map       # -> map.json, map_table.md (~4 min)
PYTHONPATH=src .venv/Scripts/python scripts/m3ed_eval.py figure    # -> m3ed_events_and_map.png
```

The samples cache is in `D:/datasets/liquidmap_cache/m3ed/` (two 640 MB npz files). Logs are in `logs/`.

## Loader (`src/liquidmap/m3ed.py`)

`Sequence()` mirrors `evimo.Sequence`. I read the keys with h5py rather than trusting memory; the docstring lists
them. It provides:
- **Events:** `events(t0, t1)` returns `(t s, x, y, p ±1)` for the left EVK4 camera. The slice is bracketed by
  `ms_map_idx`, then found with searchsorted.
- **Calibration:** `K` and `D` (radtan) from `prophesee/left/calib`.
- **Poses:** `T_wc = inv(Cn_T_C0)` at 10 Hz. World = C0, which is a few cm off the first GT frame.
- **Depth:** `depth_m(i)` in metres, with inf mapped to 0. About 3% of pixels have depth.
- **IMU:** gyro and accel from `ovc/imu`, rotated into the camera frame with `T_to_prophesee_left`. 31 NaN samples
  and repeated timestamps are dropped.
- **Semantics:** `semantics_at(t)` and `candidate_mask(t)`. These are InternImage Cityscapes ids, already warped
  into prophesee-left, at 25 Hz. Candidates are ids 11–18 (person, rider, car, truck, bus, train, motorcycle,
  bicycle); 255 = outside the RGB view = ignore.

The self-check asserts:
- exact event-slice boundaries;
- agreement with the pose file's `ts_map_prophesee_left`;
- the depth range;
- gyro against GT angular velocity: **correlation 0.996 / 0.987 / 0.997** per axis, so the IMU→camera rotation is right.

## (c) Speed: M3ED against EVIMO2

Poses at 10 Hz for both. EVIMO2 covers the 10 moving-train + moving-eval sequences the classifier was built on,
subsampled to 10 Hz. Image motion is per 50 ms window, in the classifier's pixels: translation ≈ f·v/median
depth, rotation ≈ f·ω. The classifier's focal length is f = 517 px for M3ED binned 2× and 557 px for EVIMO2.

| data | v median | v p90 | v max (m/s) | ω median | ω p90 | ω max (deg/s) | median depth (m) | translation px/50 ms (median, p90) | rotation px/50 ms (median, p90) |
|---|---|---|---|---|---|---|---|---|---|
| **M3ED fast_flight_1** | **1.91** | **5.70** | **7.91** | 11.4 | 44.8 | 145.3 | 15.8 | 2.7, 9.5 | 5.1, 20.2 |
| M3ED fast_flight_2 | 2.21 | 3.65 | 4.84 | 15.3 | 37.1 | 85.5 | – (no depth downloaded) | – | 6.9, 16.7 |
| EVIMO2 moving (handheld) | 0.17 | 0.47 | 1.29 | 13.6 | 42.2 | 130.6 | 0.61 | 6.8, 18.5 | 6.6, 20.5 |

The drone is about 11× faster in m/s, while the handheld camera rotates about as fast. Because the outdoor scene
is far away, the classifier sees *less* translational image motion per window at drone speed, not more.
Near-field structure is the exception: the ground under a low pass and trees close by (figure, panel a) still
streak.

## (a) False alarms in the real world

**Protocol.** Samples follow Phase 1's unit:
- **Windows:** the 50 ms window ending at every 10 Hz GT frame, 885 windows over the flight.
- **Patches:** 20×20 patches on events binned 2× to 640×360. K is scaled with pixel centres kept, D is unchanged,
  and that gives 18×32 patches. A patch is scored if it has ≥ 20 events.
- **Labels:** a patch is a *candidate* if ≥ 50% of its semantically labelled events land on car/person pixels. It
  is *static* otherwise, and *ignored* if fewer than 20 of its events have semantics.

Features are built with `phase1_data.packetise` and `phase1_data_v2.window_context`, unchanged, with the M3ED gyro
in the camera frame. There is no IMU time lag: EVIMO2's −25 ms was not applied, because the 0.99 correlations
above were measured without it.

Models:
- `results/phase1_now/runs/{cfc,gru}_drop_s0-4`, the best recipe picked on validation;
- event count;
- count / window median.

Thresholds come from EVIMO2 validation, scene13_dyn_test_01 on "moving now" labels, at 2% FPR, per seed. That is
the "val thr" of `results/phase1_now`.

**Two input variants:**
- **raw**: every event.
- **matched**: each window is thinned uniformly so that its median scored-patch count equals EVIMO2 validation's
  (410). This keeps about 12% of events, and it is label-free and deployable. Labels always use every event, as in
  Phase 1.

**raw**: 885 windows; 350,932 static, 8,059 candidate and 41,973 ignored patches. Median events per scored patch:
3,165 here against 410 on EVIMO2 val.

| method | static patches flagged (FA) | FA < 1 m/s | FA 1–3 m/s | FA > 3 m/s | candidate patches flagged | AUC candidate vs static | EVIMO2 eval FPR at same thr |
|---|---|---|---|---|---|---|---|
| CfC drop-trained (now), 5 seeds | **0.035 ± 0.015** | 0.048 | 0.042 | 0.024 | 0.018 ± 0.009 | 0.437 ± 0.005 | 0.052 |
| GRU drop-trained (now), 5 seeds | 0.044 ± 0.022 | 0.057 | 0.051 | 0.033 | 0.029 ± 0.017 | 0.470 ± 0.010 | 0.042 |
| event count | **0.709** | 0.555 | 0.732 | 0.752 | 0.580 | 0.444 | 0.013 |
| count / window median | 0.060 | 0.079 | 0.065 | 0.048 | 0.071 | 0.448 | 0.090 |

**matched**: same patches. Median seen per patch: 393.

| method | static patches flagged (FA) | FA < 1 m/s | FA 1–3 m/s | FA > 3 m/s | candidate patches flagged | AUC candidate vs static | EVIMO2 eval FPR at same thr |
|---|---|---|---|---|---|---|---|
| CfC drop-trained (now), 5 seeds | **0.046 ± 0.008** | 0.060 | 0.058 | 0.032 | 0.028 ± 0.005 | 0.442 ± 0.010 | 0.052 |
| GRU drop-trained (now), 5 seeds | 0.048 ± 0.006 | 0.063 | 0.058 | 0.033 | 0.033 ± 0.003 | 0.491 ± 0.010 | 0.042 |
| event count | 0.085 | 0.070 | 0.097 | 0.081 | 0.113 | 0.467 | 0.013 |
| count / window median | 0.053 | 0.075 | 0.053 | 0.043 | 0.065 | 0.452 | 0.090 |

Static patches per speed bin: 63k (< 1 m/s), 132k (1–3 m/s), 156k (> 3 m/s). Mean ± population std over seeds.
- **Per-seed CfC FA:** 0.040, 0.013, 0.029, 0.034, 0.058 raw, and 0.046, 0.034, 0.043, 0.051, 0.058 matched.
- **FA against speed:** per-window correlation of CfC FA with speed is −0.09.

**Score distributions** (figure, panel b). For CfC seed 0, the M3ED static logits have about the same body as
EVIMO2 validation static: median −3.15 raw and −2.78 matched, against −2.94. The upper tail is heavier: p90 0.79
and 1.28 against −0.13. The 2% threshold (2.24) sits near M3ED's p98 (2.76 and 2.86), so the shift costs a few
points of FPR, not tens.

**False alarms come in bursts.** For CfC seed 0 (matched):
- 53% of windows have no static false alarm.
- 18% of windows have more than 10% of their static patches flagged.
- The worst 10% of windows hold 57% of all false alarms.

In panel (a) the flags sit on textured trees and on the near ground at the frame edges.

**Does it need resolution normalisation?** Only for anything that reads absolute counts. The feature gap on static
patches (`fa_table.md`) shows this:
- **Absolute count:** `log1p count` is outside EVIMO2's 1–99% range for **69%** of raw M3ED patches, and 13%
  after matching.
- **Packet features after 2× binning:** gap, ON fraction, spread and observed velocity are 0–8% outside.
- **Rotational flow:** 13–23% outside, below the range in hover.

So binning 2× (matching focal length, 517 against 557 px) plus label-free rate matching puts the inputs back
inside the training range. The learned models were already robust to the count shift. The count baseline was not.

## (b) Map ghosting at speed

**Setup.** `liquidmap.grid` with GT depth and GT poses, as in `results/grid` (A1). These settings differ:

| setting | A1 (EVIMO2) | here (M3ED) |
|---|---|---|
| voxel size | 3 cm | **0.5 m**, because depth is 11–50 m |
| depth / integration rate | 30 Hz | 10 Hz (M3ED's GT depth rate) |
| pixels integrated | every 4th | every valid pixel (depth is sparse) |
| GT mover pixels | Vicon-labelled movers | semantic **candidates** (car/person) |

Ghost ratio, unseen static recall and the k3 rule are A6's code (`grid_noisy_oracle.NoisyOracleGrid`: mover
half-life 0.02 s, 3 hits within 0.25 s). Classifier flags come from the matched variant at the EVIMO2 val 2%
threshold. Each flagged 20 px patch at 640×360 becomes a 40×40 px block at full resolution. I ran four 10 s
segments, each metric averaged over its last 9 s.

| decay | hover (0.02 m/s): ghost / unseen recall | slow (1.1 m/s) | median (3.7 m/s) | fast (4.2 m/s) |
|---|---|---|---|---|
| no decay | 0.000 / 0.900 | 0.001 / 0.718 | 0.032 / 0.958 | 0.030 / 0.955 |
| fixed 0.5 s | 0.000 / 0.685 | 0.001 / 0.462 | 0.017 / 0.562 | 0.008 / 0.567 |
| fixed 2 s (A1's pick) | 0.000 / 0.886 | 0.001 / 0.700 | 0.031 / 0.944 | 0.023 / 0.938 |
| candidate-oracle (k0) | 0.000 / 0.900 | 0.000 / 0.716 | **0.000** / 0.914 | **0.000** / 0.931 |
| candidate-oracle k3 | 0.000 / 0.900 | 0.001 / 0.718 | 0.030 / 0.955 | 0.029 / 0.954 |
| CfC-k3 (5 seeds) | 0.000 / 0.900 | 0.001 / 0.705 ± 0.009 | 0.032 / 0.957 | 0.030 / 0.953 ± 0.001 |
| GRU-k3 (seed 0) | 0.000 / 0.900 | 0.001 / 0.705 | 0.032 / 0.957 | 0.030 / 0.952 |
| count/median-k3 | 0.000 / 0.900 | 0.001 / 0.685 | 0.032 / 0.941 | 0.030 / 0.946 |

| segment | GT frames | speed mean / max (m/s) | ang. speed mean (deg/s) | travel | grid | candidate pixel share |
|---|---|---|---|---|---|---|
| hover (pre-takeoff) | 0–99 | 0.02 / 0.04 | 0.2 | 0 m | 101×35×107 | 0.01% |
| slow | 100–199 | 1.14 / 5.69 | 7.8 | 11 m | 83×37×104 | 0.03% |
| median | 200–299 | 3.73 / 6.69 | 28.8 | 37 m | 115×48×118 | 3.1% (parking lot) |
| fast | 300–399 | 4.22 / 7.83 | 26.2 | 42 m | 98×24×49 | 0.07% |

How to read it:
- **"Ghosts" here are mostly correct memory.** The candidates are parked cars, so "ghost" means car voxels that are
  currently out of view. The 3% ghost ratio is an upper bound on real ghosting.
- **Speed does not make ghosts worse by itself.** The two fast segments have similar ghost ratios despite a 40×
  difference in candidate pixel share. Ghosts appear wherever candidates are seen and then left behind, which at
  speed happens within a second.
- **k3 is too slow for a fast drone at 10 Hz.** The oracle with no persistence (k0) removes every ghost, at a cost
  of 2.4–4.4 points of unseen recall: the coarse voxels mix car and ground. The same oracle with k3 removes almost
  none, because at 4 m/s a candidate voxel rarely collects 3 consecutive hits 0.1 s apart. On EVIMO2 at 30 Hz and
  0.3 m/s, k3 was the rule that made noisy detectors usable.
- **The classifier's false alarms barely touch the map.** CfC-k3 costs 0–1.3 points of unseen recall (the slow
  segment loses the most) and clears no ghosts. That is the same "equals no decay" result as `results/phase1_now`.
- **Fixed decay is the wrong tool at speed.** A half-life short enough to clear ghosts (0.5 s) loses 39 points of
  unseen recall, because at 4 m/s the static scene behind the drone leaves the view before it is re-observed.
- **The slow segment is weak in every mode.** Its unseen recall is low everywhere (0.72 with no decay). It includes
  take-off and peaks of 5.7 m/s with low depth density. I did not dig further.

## Figure

`m3ed_events_and_map.png`:
- **(a)** 50 ms of events at the fastest frame (7.8 m/s, 2.7 M events), with semantic candidates and CfC seed 0
  flags.
- **(b)** CfC static-patch score distributions, M3ED raw and matched against EVIMO2 validation, with the 2%
  threshold.
- **(c)** Speed over the flight and CfC false alarms per window. The four map segments are shaded.
- **(d–f)** Top-down views (x–z in the C0 frame, colour = height) of the fast segment's final map for no decay,
  candidate-oracle k3 and CfC-k3. Red = ghost.

![M3ED events and map](m3ed_events_and_map.png)

## Verdict: what drone speed does

- **To false alarms: little, once the input is normalised.**
  - The validation-threshold CfC flags 3.5–4.6% of static patches on a real outdoor drone flight, against 5.2% on
    EVIMO2's eval. Its false alarms go *down* at higher speed.
  - The reason is geometric. A drone at 2–8 m/s sees a scene 16 m away, so per-window image motion is at or below
    handheld-EVIMO2 levels.
  - What does change is the event *rate*: about 8× more events per patch. That breaks anything that reads absolute
    counts, unless events are rate-matched (label-free).
  - The ~4% false-alarm floor is still above the ~3% pixel false-alarm rate that k3 tolerates
    (`results/phase1_now/k3_tolerance.md`), and it comes in bursts.
- **To the map: speed makes k3 unable to act.**
  - At 10 Hz depth and 4 m/s, a voxel is rarely hit three times in a row. The persistence rule that rescued noisy
    detectors indoors removes almost nothing here, even with oracle candidate flags.
  - Fixed decay is far worse at speed, because the scene leaves the view before it is re-observed.
  - The useful lever at drone speed is a *single-hit* mover flag (k0) with high precision, and that needs a much
    better detector than the current CfC. Its "candidate vs static" ranking is below chance here, which is
    expected when almost every candidate is a parked car.

## Caveats

- **There are no true mover labels.** Semantic car/person masks are *candidates*, and almost all of them are
  parked. The "AUC candidate vs static" column says nothing about detecting real movers, and "ghost" voxels are
  mostly correct memory of parked cars. Patches outside the warped RGB view are ignored. The semantic network's
  own errors are counted as ground truth: frame 1800, for example, labels a fence or tree area as a truck.
- **Domain gap.**
  - **Camera:** EVK4 HD at 1280×720, binned 2× to 640×360. EVIMO2 is a Gen3 at 640×480, so the patch grid is
    18×32 rather than 24×32.
  - **Scene:** outdoor daylight with large textured vegetation, against an indoor lab.
  - **Events:** about 8× the event rate per patch.
  - **IMU:** the OVC IMU, not the Prophesee one.
  - Calibration (focal length) was matched and the rate-matched variant was tested. Nothing was retrained or tuned
    on M3ED.
- **One sequence, one flight, about 89 s.** Speed bins and segments are not independent. The ± values are seed
  std only.
- **The map is not comparable with A1's in absolute terms.** It uses 0.5 m voxels against 3 cm and 10 Hz against
  30 Hz, and the GT depth is aggregated LiDAR. That depth is semi-dense (about 3% of pixels) and smears or drops
  movers. Unseen recall of 0.95 here does not mean "better than EVIMO2's 0.80".
- **I did not run EMVS (event-built depth).** The task asked for GT depth; the event map at 1280×720 outdoors is
  its own job.
- **k3's failure partly reflects the 10 Hz depth rate.** A1/A6 ran at 30 Hz. I did not sweep k or K_WINDOW, to
  keep the rule as A6 froze it.
- The hover segment (pre-takeoff) is in the "< 1 m/s" FA bin. Those windows have few events and few patches.

## Files

- New: `src/liquidmap/m3ed.py`, `scripts/m3ed_eval.py`, and in `results/m3ed/` this README plus `speed.json`,
  `fa.json`, `fa_table.md`, `map.json`, `map_table.md`, `m3ed_events_and_map.png` and `logs/`.
- Data: `D:/datasets/m3ed/` (files above). Cache: `D:/datasets/liquidmap_cache/m3ed/`.
- No other files edited. No git commits. One approved pip install (`h5py`).
