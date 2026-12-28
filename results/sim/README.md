# Synthetic fast-drone event data (workstream E2)

**Bottom line.**
- **What was built:** Isaac Sim rendered 7 synthetic sequences at 500 Hz. An ESIM-style simulator I wrote turned
  them into events with exact per-event mover labels. The fast sequences fly at 4–8 m/s with up to about 170°/s of
  yaw; a control sequence flies at 0.3 m/s. A loader mirrors `evimo.Sequence`, so the existing classifier and map
  run on the data unchanged.
- **Ghosts get much worse at speed.** Measured as ghost voxels per current mover voxel, no decay leaves 1.1 and 4.0
  on the two fast eval sequences, against 0.11 on the slow control. That is 10–40× worse.
- **Oracle-k3 still works at speed.** It removes 75–83% of those ghosts; fixed decay removes 30–38%.
- **The EVIMO2-trained classifiers transfer to slow sim but collapse at speed.** At slow speed, zero-shot, they
  reach within-window AUC 0.91–0.93 and ~0.47 recall at 2% FPR. At drone speed they fall to AUC 0.63–0.67 and
  ~5–8% recall.
- **Training on sim fast data helps but does not reach the target.** Within-window AUC rises to 0.85, and recall is
  25–30% at 2% FPR (21–26% at the validation threshold, 1.5% realised FPR). **It does not reach the ~50% recall at
  ≤ 3% false alarms that k3 needs.**
- **The map improves only a little.** Sim-trained GRU-k3 removes 5% (eval_0) and 29% (eval_1) of the ghosts.
  That is no better than fixed decay, and far from oracle-k3.
- **New finding: at speed, ~50% patch recall would not be enough anyway.** A synthetic classifier with exactly 50%
  patch recall and 2% FPR removes only 16% of the ghosts. Even 100% patch recall stops at 61–66% (20 px patches are
  coarser than the movers). False alarms are nearly free here up to 10% (see caveats on why). The bottleneck at speed
  is **recall**, not false alarms.
- **H1 (CfC beats GRU under drop): weak support at speed, not decisive.** The within-window AUC gap grows with drop:
  +0.001 at 0%, +0.010 at 50% (p 0.04–0.06), +0.019–0.020 at 90% (p 0.08–0.34). The GRU is ahead on pooled recall
  at 90% drop. The pattern matches EVIMO2's, with a slightly larger gap at heavy drop.

All of this is simulation, with a simple event model and box-shaped movers; see the caveats.

![figure](figure.png)

*Top row: eval_0 at the frame with the most mover pixels: the render, 10 ms of events, the exact instance mask and GT
depth. Bottom row: final GT-depth map, top-down slab z 0.3–2.5 m. Red = ghost voxels; black = camera path.*

## Data

| sequence | speed (m/s) | events (M) | Mev/s | mover events | 50 ms windows | labelled patches | mover patches | moving now | ignored |
|---|---|---|---|---|---|---|---|---|---|
| train_0 | 4.0 | 216.8 | 27.1 | 4.9% | 159 | 86,295 | 2,762 (3.2%) | 2,511 | 251 |
| train_1 | 6.0 | 210.6 | 26.3 | 1.6% | 159 | 89,974 | 1,126 (1.3%) | 1,113 | 13 |
| train_2 | 8.0 | 178.1 | 22.3 | 1.6% | 159 | 88,905 | 1,148 (1.3%) | 1,146 | 2 |
| val_0 | 5.0 | 96.6 | 19.3 | 6.5% | 99 | 54,184 | 1,990 (3.7%) | 1,587 | 403 |
| eval_0 | 5.0 | 217.9 | 27.2 | 1.5% | 159 | 91,807 | 844 (0.9%) | 814 | 30 |
| eval_1 | 7.0 | 175.4 | 21.9 | 1.0% | 159 | 89,786 | 554 (0.6%) | 552 | 2 |
| slow_0 | 0.3 | 60.3 | 7.5 | 14.9% | 159 | 75,511 | 6,041 (8.0%) | 5,373 | 668 |

For comparison, EVIMO2 is about 5 Mev/s and moving-eval has 1,944 "moving now" mover patches; sim fast-eval has 1,366.

**Disk:**
- `D:/datasets/liquidsim`: 12 GB in total, 1.8–2.2 GB per fast sequence. Events take 11 B each: t float32, xy
  uint16×2, p, obj. Depth (100 Hz, mm) and masks are compressed npz, and there is a 10 Hz grey preview.
- The 500 Hz render chunks (≈0.75 GB per sequence) were deleted after conversion.
- `D:/datasets/liquidmap_cache/sim`: 3.0 GB, mostly patch caches at drop 0/50/90, plus "moving now" rows and the figure's map pickle.
- `results/sim`: ~65 MB of run checkpoints. `.npz`/`.pt` are gitignored.

## (b) Classifier

Metrics are computed on "moving now" labels with IGNORE rows removed:
- **fast** = eval_0 + eval_1, pooled; **slow** = slow_0.
- **recall@x** is the ROC point on eval; **window** means within-window rank.
- **val thr** is the threshold that gives 2% static FPR on the validation sequence: EVIMO2's for zero-shot, sim
  val_0 for sim-trained.

Mean ± std over 5 seeds. Full tables at drop 0/50/90 are in `zeroshot_table.md` and `trained_table.md`.

**Zero-shot (saved `results/phase1_now/runs` checkpoints, EVIMO2-trained), drop 0%:**

| model | speed | within-window AUC | recall@2% pooled | recall@2% window | recall@5% pooled | recall at val 2% thr (realised FPR) |
|---|---|---|---|---|---|---|
| CfC | fast | 0.666 ± 0.028 | 0.044 | 0.057 | 0.125 | 0.014 (0.008) |
| CfC | slow | **0.914 ± 0.006** | **0.496** | 0.476 | 0.677 | **0.536 (0.027)** |
| GRU | fast | 0.626 ± 0.045 | 0.068 | 0.060 | 0.155 | 0.035 (0.010) |
| GRU | slow | 0.920 ± 0.009 | 0.479 | 0.464 | 0.649 | 0.497 (0.024) |
| CfC drop-trained | fast | 0.671 ± 0.030 | 0.069 | 0.073 | 0.147 | 0.044 (0.012) |
| CfC drop-trained | slow | 0.926 ± 0.004 | 0.471 | 0.462 | 0.654 | 0.458 (0.022) |
| GRU drop-trained | fast | 0.631 ± 0.047 | 0.081 | 0.066 | 0.161 | 0.052 (0.012) |
| GRU drop-trained | slow | 0.924 ± 0.016 | 0.460 | 0.459 | 0.605 | 0.485 (0.024) |
| count / window median | fast | 0.736 | 0.109 | 0.069 | 0.155 | 0.066 (0.005) |
| count / window median | slow | 0.777 | 0.229 | 0.240 | 0.382 | 0.064 (0.005) |

The EVIMO2 models generalise to a new renderer and event model *at the speed they were trained on*. On slow sim
they score better than on EVIMO2 itself (0.70 AUC there), because sim movers are textured and clean. At drone speed
they fall below plain event count. The speed gap, not the sim gap, is what breaks them.

**Trained on sim (train_0–2, 4–8 m/s; early stopping on val_0; phase1_now recipe, CUDA):**

| model | speed | drop 0%: AUC | recall@2% pooled | recall@2% window | recall@5% pooled | recall at val 2% thr (FPR) | drop 50%: AUC | drop 90%: AUC |
|---|---|---|---|---|---|---|---|---|
| CfC | fast | 0.852 ± 0.007 | 0.267 ± 0.036 | 0.151 | 0.396 | 0.230 (0.015) | 0.843 | 0.778 ± 0.016 |
| GRU | fast | 0.851 ± 0.005 | **0.295 ± 0.016** | 0.165 | 0.428 | **0.258 (0.015)** | 0.834 | 0.758 ± 0.034 |
| CfC drop-trained | fast | 0.849 ± 0.004 | 0.252 ± 0.022 | 0.139 | 0.349 | 0.212 (0.013) | 0.846 | **0.816 ± 0.009** |
| GRU drop-trained | fast | 0.846 ± 0.007 | 0.251 ± 0.025 | 0.146 | 0.362 | 0.211 (0.013) | 0.836 | 0.798 ± 0.016 |
| CfC | slow | 0.640 ± 0.123 | 0.142 | 0.090 | 0.214 | 0.051 (0.004) | 0.635 | – |
| CfC drop-trained | slow | 0.766 ± 0.072 | 0.153 | 0.107 | 0.243 | 0.057 (0.004) | – | – |

- **Fast vs slow:** training on fast sim more than triples fast recall (5–8% → 25–30% at 2% FPR). It transfers
  *badly* to slow (AUC 0.64–0.77): each speed regime needs its own training data.
- **Against the k3 target:** at the deployable threshold (sim val 2%), the best arm flags 26% of moving-now
  patches at 1.5% realised FPR. That is half the ~50% recall k3 needs.

**H1 at speed (CfC − GRU, within-window AUC, Welch, n = 5 vs 5):**

| arms | drop 0% | drop 50% | drop 90% |
|---|---|---|---|
| plain | +0.001 (p 0.83) | +0.010 (p 0.06) [+0.003, +0.017] | +0.020 (p 0.34) |
| drop-trained | +0.002 (p 0.57) | +0.010 (p 0.04) [+0.003, +0.016] | +0.019 (p 0.08) [+0.003, +0.034] |

On pooled recall at 2% the GRU is *ahead* at 90% drop: −0.045 plain, −0.033 drop-trained (p 0.006). Same shape as
EVIMO2: the CfC holds ranking a bit better under heavy thinning, but the gap is small, only marginally significant,
and does not show up in low-FPR recall. **Not enough to call H1 supported.**

## (a) and (c) The map at speed

The map is A1's `VoxelGrid` with A6's k3 rule:
- **Inputs:** GT depth and GT poses.
- **Grid:** 0.10 m voxels over the whole arena, 330×250×48. EVIMO2 used 0.03 m in a small room.
- **Integration:** every 3rd GT frame (33 Hz, the EVIMO2 runs used 30 Hz), stride-4 pixel lattice, depth clipped at 20 m.
- **Metrics:** taken every 2nd integration.

The arena is big and the movers small, so A1's ghost ratio (ghosts / all occupied voxels) is ~0.005 by
construction. The column to read is **ghosts per current mover voxel**, which is roughly independent of scene size.

| decay | eval_0 (5 m/s): ghost ratio / ghosts per mover voxel / unseen static recall | eval_1 (7 m/s) | slow_0 (0.3 m/s) |
|---|---|---|---|
| none | 0.0045 / **1.126** / 0.842 | 0.0047 / **4.040** / 0.851 | 0.0051 / **0.108** / 0.680 |
| fixed 2 s (A1's pick) | 0.0036 / 0.789 / 0.832 | 0.0034 / 2.507 / 0.839 | 0.0045 / 0.092 / 0.672 |
| oracle, 0.02 s half-life | 0.0000 / 0.001 / 0.842 | 0.0000 / 0.003 / 0.851 | 0.0000 / 0.000 / 0.679 |
| **oracle-k3** (GT pixel mask) | 0.0011 / **0.187** / 0.842 | 0.0013 / **1.015** / 0.851 | 0.0004 / 0.008 / 0.679 |
| oracle-k3, "moving now" mask | 0.0013 / 0.231 / 0.842 | 0.0013 / 1.015 / 0.851 | 0.0008 / 0.016 / 0.679 |
| oracle-k3 + 10% pixel false alarms | 0.0011 / 0.187 / 0.832 | 0.0013 / 1.007 / 0.840 | 0.0004 / 0.008 / 0.678 |
| oracle-k3 + 25% pixel false alarms | 0.0011 / 0.187 / 0.775 | 0.0014 / 0.989 / 0.774 | 0.0004 / 0.007 / 0.661 |
| patch oracle-k3, recall 1.0, FPR 2% | 0.0018 / 0.383 / 0.842 | 0.0020 / 1.590 / 0.851 | 0.0011 / 0.023 / 0.679 |
| patch oracle-k3, recall 1.0, FPR 10% | 0.0018 / 0.369 / 0.840 | 0.0019 / 1.554 / 0.849 | 0.0010 / 0.021 / 0.676 |
| **patch oracle-k3, recall 0.5, FPR 2%** | 0.0038 / **0.946** / 0.842 | 0.0040 / **3.397** / 0.851 | 0.0037 / 0.078 / 0.679 |
| patch oracle-k3, recall 0.25, FPR 2% | 0.0042 / 1.062 / 0.842 | 0.0045 / 3.857 / 0.851 | 0.0048 / 0.102 / 0.679 |
| **sim-trained GRU k3, sim-val 2% thr** (5 seeds) | 0.0043 / 1.068 ± 0.025 / 0.841 | 0.0034 / 2.882 ± 0.302 / 0.848 | 0.0050 / 0.106 / 0.679 |
| sim-trained GRU k3, sim-val 5% thr | 0.0042 / 1.029 ± 0.024 / 0.839 | 0.0030 / 2.510 ± 0.320 / 0.844 | 0.0049 / 0.103 / 0.679 |
| zero-shot EVIMO2 CfC-drop k3, EVIMO2-val 2% thr | 0.0045 / 1.126 / 0.842 | 0.0046 / 3.909 / 0.850 | 0.0038 / **0.079** / 0.678 |

Two details behind these rows:
- **Patch oracle:** one random draw per 50 ms window per 20×20 patch. GT patch = ≥ 50% of valid-depth pixels are
  mover (A6's rule).
- **Classifier rows:** at the map's reference frames, the GRU's pixels give TPR 0.14 / FPR 0.013 on eval_0 and
  0.35 / 0.016 on eval_1 (`map_table.md`). GRU was the arm picked on sim validation (0.788 vs 0.786 for CfC).

**(a) Do ghosts get worse at speed?** Yes, by an order of magnitude per mover voxel: 1.1 and 4.0 against 0.11.
- **Why:** each frame a fast camera sees a mover from a new place, so the mover leaves a trail of occupied cells
  that the camera does not return to carve. The faster sequence (eval_1, 7 m/s) is the worst.
- **Comparison with EVIMO2's GT-depth map** (moving-eval, `results/phase1_now/map`): ghost ratio 0.129 with no
  decay, 0.121 fixed, 0.078 oracle-k3. Absolute ratios do not transfer across scenes and voxel sizes. The *share
  removed* does:

  | data | fixed decay | oracle-k3 |
  |---|---|---|
  | EVIMO2 | 6% | 40% |
  | slow sim | 15% | 93% |
  | fast sim | 30–38% | 75–83% |

  Decay matters more at speed.

**(c) Does the classifier reach the k3 operating point at speed, and does the map improve?** No on both, and the
operating point itself moves:
- **The classifier:** the best sim-trained arm gets 25–30% recall at 2% FPR. With exact labels and in-domain
  training it is still about half of the target.
- **The map:** GRU-k3 cuts ghosts by 5% (eval_0) and 29% (eval_1) at no recall cost. That is about what fixed
  decay does (30–38%, at a 0.01 recall cost), and far from oracle-k3 (75–83%).
- **The operating point at speed:** 50% patch recall would itself only buy 16% fewer ghosts. Even perfect patch
  recall stops at 61–66%. In this setting the map needs **near-complete recall, ideally finer than 20 px
  patches**, and it tolerates false alarms well: ≤ 10% pixel or patch FA costs ≤ 0.01 recall.
- **Zero-shot:** the EVIMO2 model does nothing at speed. On the slow control it cuts ghosts 27% with no recall cost,
  consistent with its ~0.47 recall there.

## Caveats

- **Sim-to-real gap.**
  - Movers are textured boxes with a dense 0.25–0.5 m texture, so they produce rich, high-contrast events. Real
    people and drones are less textured. This makes the slow-sim zero-shot numbers optimistic.
  - Walls and floor are procedural noise textures with sharp rectangles. There is no sky texture, no flicker, and
    no specular or transparent surfaces.
  - The IMU is perfect (no bias, no noise, exact R_CI and 25 ms alignment).
  - The scene is one indoor arena layout family.
- **Event-simulator realism.** The ESIM-style model has:
  - linear log-intensity interpolation between 2 ms frames (fine at ≤ 3 px/frame, which these trajectories respect
    at the reported rates);
  - per-pixel threshold mismatch and jitter;
  - a bucketed 0.3 ms refractory period (an approximation, see the code comment);
  - 0.2 Hz/px background noise.

  It does **not** model the photoreceptor low-pass and bandwidth, leak events, hot pixels, or bus saturation. At
  ~25 Mev/s a real sensor would drop or delay events. sRGB uint8 input limits log resolution in dark areas (the
  0.01 offset damps it). Treat absolute event rates and densities as approximate.
- **Map scale.** 10 cm voxels and a 32×24 m arena, against 3 cm voxels in EVIMO2's room. A voxel here is hit by
  several distant lattice pixels, so "any pixel flagged" dominates and random pixel false alarms rarely chain into
  3 consecutive flagged hits. That is why the false-alarm tolerance here (> 10%) is far looser than A6's 3–4% on
  EVIMO2. Do not carry it over to real data without rechecking.
- **Small eval set.** 2 fast sequences with 1,366 positives, plus 1 slow. Patches in a window are not independent.
  The ± values are seed std only, over a single scene family.
- **Slow-sim mover patches are biased.** The slow control's movers were placed close (3–6 m) to give it enough
  positives (5,373 moving-now patches), so its mover share (8%) is higher than the fast sequences' (0.6–3.7%).
- **Drop rates.** Drop-trained arms here draw from {0, 50, 90}% (EVIMO2 used {0, 25, 50, 75, 90}), to keep the
  cache builds to 3 per sequence.
- **A first pass had a scene bug and was discarded.** The camera flew through the chaser drone: it shared the
  camera's loop at the camera's altitude, minimum distance 5–26 cm. That inflated mover patches. It was fixed (1.5 m
  lateral offset, camera above walker height, an assert that keeps the camera ≥ 1 m from every mover) and
  everything was re-rendered. The old tables are kept in `v1_collision/` for reference only.
  - Same direction of results there: zero-shot collapses at speed, sim-trained ~0.80 AUC, the classifier ≈ fixed decay.
- **No git commits.** Isaac Sim was closed after rendering; the GPU is idle.

## Files

- **New code:**
  - `scripts/sim/scene.py`: scene and trajectories, with a self-check.
  - `scripts/sim/render_flight.py`: the Isaac Sim renderer.
  - `scripts/sim/to_events.py`: event simulator and writer, with a self-check.
  - `scripts/sim/{render_all,convert_all,build_all,train_all,run_all}.sh`.
  - `src/liquidmap/simdata.py`: the loader, with a self-check.
  - `scripts/sim_eval.py`.
- **Results:** in `results/sim/`:
  - this README and `figure.png`;
  - `data_stats.md|json`, `zeroshot_table.md` + `zeroshot_metrics.json`, `trained_table.md` + `trained_metrics.json`;
  - `map_table.md`, `map_metrics.json`, `map_<seq>.json`;
  - `runs/` (20 sim-trained checkpoints and scores), `logs/`, `v1_collision/`.
- **Data:**
  - `D:/datasets/liquidsim/<seq>/`: events, depth, masks, grey preview, info, stats, plus `textures/`.
  - `D:/datasets/liquidmap_cache/sim/`.
- **Other repo files:** none edited. `phase1_data_v2`, `moving_now`, `phase1_now`, `phase1_train_v2`,
  `phase1_lowfpr`, `grid` and `grid_noisy_oracle` are imported, not changed.
- **Installs:** none. `pip install v2e` has no wheel for Python 3.12; the dry run failed and nothing was installed.

## What was built

**Renderer: Isaac Sim 6.2 (RTX), not the fallback.** `scripts/sim/render_flight.py` runs in
`D:\isaacsim\isaac-sim-6.2.0\python.bat` (the 6.2 standalone; `digital_twin/render_view.py` notes that 5.1 crashes
on this driver). It renders headless at 640×480, **500 Hz sim time**, 2 RT subframes per frame, at about 7 fps
wall-clock, so roughly 9 minutes per 8 s sequence. No assets are downloaded. Box meshes get UVs in metres, and the
textures are procedural PNGs written to `D:/datasets/liquidsim/textures`. Lighting is a dome light plus a sun, so
movers cast shadows; shadow events are labelled static, as in EVIMO2. TAA/DLSS and motion blur are off.
- **Smear check:** a 1-subframe render right after a 10 ms pose jump differs from a converged render by
  1.1–1.7 DN mean (p99 10–16 DN). Re-rendering the same pose matches to p99 2 DN. So there is a small one-frame
  lag in the lighting. At the real 2 ms step it is about 5× smaller, comparable to a little motion blur.
- **Geometry check:** GT depth of frame i, reprojected with the poses and K into frame i+3, matches that frame's
  depth to a median 0.04–0.07% relative error (`simdata.self_check`).

**Scene** (`scripts/sim/scene.py`, pure numpy, shared by the renderer and the converter):
- **Arena:** 32 × 24 m, with 4 m textured walls, a tiled textured floor, and 26 static boxes and pillars. Boxes
  are 0.6–2.5 m; pillars are 0.5 × 0.5 × 4 m. Everything static is kept ≥ 1.6 m from the flight corridor.
- **Camera:** K = [[556, 0, 319.5], [0, 556, 239.5]], no distortion. That is EVIMO2's focal length (60° hfov), so
  zero-shot models see the same optics.
- **Trajectory:** the camera flies a closed, wobbly ~55 m loop at 2.0–2.6 m altitude and constant speed. Yaw
  follows the path heading plus a sinusoidal wiggle, the camera banks into turns, and the nose tilts slightly down.
  Peak angular rate is 143–171°/s on the fast sequences and 22°/s on the slow one.
- **Movers (4 per sequence):**
  - two walkers, 0.5 × 0.4 × 1.75 m boxes, crossing the loop back and forth at 1–2 m/s; one of them pauses 1 s at
    each end, so "moving now" labels matter;
  - a chaser drone (0.5 × 0.5 × 0.18 m) flying the same loop 1.5 m to the side, slower than the camera, so the
    camera overtakes it;
  - a crossing drone (0.45 × 0.45 × 0.15 m) circling at 3–5 m/s.

  The script asserts that the camera never comes within 1 m of a mover.

| sequence | seed | camera speed | yaw wiggle | duration | use |
|---|---|---|---|---|---|
| train_0 / train_1 / train_2 | 10 / 11 / 12 | 4 / 6 / 8 m/s | 18° @1 Hz / 14° @1.1 Hz / 10° @1 Hz | 8 s | training |
| val_0 | 13 | 5 m/s | 15° @1 Hz | 5 s | early stopping, thresholds |
| eval_0 / eval_1 | 20 / 21 | 5 / 7 m/s | 15° @1.1 Hz / 12° @1 Hz | 8 s | fast test |
| slow_0 | 30 | 0.3 m/s | 8° @0.4 Hz | 8 s | EVIMO2-like slow control |

Every sequence has its own layout, loop shape and mover paths, all set by the seed.

**Events: own ESIM-style simulator, not v2e.** `pip install v2e` is impossible here: PyPI only has v2e wheels for
Python ≥ 3.14, and the venv is 3.12. The dry run failed, so nothing was installed and the venv is untouched.
`scripts/sim/to_events.py` works like this:
- **Log intensity:** L = log(lin + 0.01), where lin is the sRGB-decoded luma.
- **Crossings:** L is linear in time between consecutive 500 Hz frames. Every crossing of the pixel's reference
  level by its threshold fires one event at the interpolated time.
- **Thresholds:** C_on and C_off ~ N(0.2, 0.03) per pixel (fixed mismatch), plus N(0, 0.01) jitter per frame interval.
- **Refractory period:** 0.3 ms.
- **Background noise:** 0.2 Hz per pixel.
- **Labels:** each event takes the instance id of the nearer of its two frames, so labels are exact per event.

No frame interpolation was needed, because the render itself ran at 500 Hz. Its self-check is a moving bar: events
only at the leading and trailing edges with the right polarity, and the refractory cap holds.

**Loader:** `src/liquidmap/simdata.py`, class `Sequence(evimo.Sequence)`. It uses the same file layout, keys,
units and conventions as EVIMO2: events `t/xy/p`, `index`, `discretization`, `K`, `D`, frames with `T_wc` and
`T_co`, `depth_m`, `mask` (= id·1000 on disk), `mover_mask` and `movers`. GT frames are every 5th render frame
(100 Hz).
- **IMU:** from finite differences of the 500 Hz poses. It is stored in EVIMO2's IMU frame with its 25 ms lead, so
  the pipeline's own `gyro_at(t + IMU_DT) @ R_CI.T` returns the exact camera-frame rate.
- **Exact labels:** `event_labels` returns the generating id when called on a contiguous `events()` slice, as every
  pipeline call does, and falls back to the nearest mask otherwise. `event_ids` gives raw ids.
- **Self-check:** `python src/liquidmap/simdata.py <seq>` asserts shapes, label agreement, depth reprojection and
  IMU-vs-pose rates. It passes on all 7 sequences.

**Pipeline reuse, unchanged code paths.** `scripts/sim_eval.py` monkeypatches `phase1_data_v2`'s
`Sequence/DATA/CACHE` and calls its `build()`, which produces the same packets, context features, 50 ms × 20 px
patches and label rule as round 2.
- **"Moving now" labels** use `moving_now.object_indep_px` with the 2 px rule. The per-patch median is taken over
  *exact per-event ids*, not the window-centre mask, which misses fast movers.
- **Training** uses phase1_now's recipe and models exactly (`RECIPE`, `MODELS`, balanced sampling, early stopping
  on validation within-window AUC, IGNORE removed): CfC 4,990 params, GRU 4,993.
- **The map** is A1's `VoxelGrid` with A6's `NoisyOracleGrid` k3 rule.

## Commands

```
D:\isaacsim\isaac-sim-6.2.0\python.bat scripts\sim\render_flight.py eval_0 --subframes 2   # one sequence (~9 min)
sh scripts/sim/run_all.sh          # everything: render_all + convert_all + build_all (x3) -> train_all -> score
                                   #   -> zeroshot -> report -> map (3 processes) -> maptable -> figure
PYTHONPATH=src .venv/Scripts/python scripts/sim/scene.py              # self-check: speeds, rates, no collisions
PYTHONPATH=src .venv/Scripts/python scripts/sim/to_events.py check    # event-model self-check
PYTHONPATH=src .venv/Scripts/python src/liquidmap/simdata.py eval_0   # loader self-check
PYTHONPATH=src .venv/Scripts/python scripts/sim_eval.py check|build|stats|train cfc 0 [--drop]|score|zeroshot|report|map [seq]|maptable|figure
```
