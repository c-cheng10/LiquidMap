# A1: voxel grid from EVIMO2 ground truth, ghost walls and decay

Phase 2 baseline. A local occupancy grid is built from EVIMO2 ground-truth depth and camera pose
(no events, no learning). Moving objects leave "ghost walls" in the map. This run measures how big
they are and how well three decay strategies remove them without forgetting the static scene.

## Commands

```
PYTHONPATH=src .venv/Scripts/python -m pytest -q tests/test_grid.py      # 2 synthetic tests, pass
PYTHONPATH=src .venv/Scripts/python scripts/gt_grid.py                   # full run, about 9 min on CPU
```

Code: `src/liquidmap/grid.py` (grid, ray carving, decay, metrics), `scripts/gt_grid.py` (driver).
Outputs here: `metrics.json` (settings, per-sequence summaries and time series), `table.md`,
`run.log`, `final_map.png`, `ghost_ratio_over_time.png`, `tradeoff.png`, and a gitignored
`final_map_scene14_dyn_test_04_000000_none.ply` (no-decay final map, red = ghost) for MeshLab/CloudCompare.

## Method

- **Grid.** Dense numpy array, 3 cm voxels, bounds per sequence from the 0.5–99.5 percentile of
  back-projected depth points plus the camera path, padded by 15 cm. Log-odds: hit +0.85,
  miss -0.4, clamped to [-2, 3.5]. A voxel counts as occupied when L > 0.4. The threshold has to sit
  above 0 because decay only approaches 0.
- **Integration.** Every 2nd GT frame (30 Hz), every 4th pixel in u and v. Pixels are undistorted
  (radtan, OpenCV) to rays, scaled by GT depth and moved to world with `T_wc`. The endpoint voxel gets a hit.
  Free space is carved by sampling each ray every 1.5 cm from 0.1 m to one voxel short of the surface.
  Voxels hit in the same frame are not carved. Each hit voxel stores whether a mover pixel hit it
  (mover wins ties within a frame). A later static hit clears the flag.
- **Decay** (toward L = 0, unknown), applied before each integration:
  - `none`: no decay.
  - `fixed_h`: every cell gets L *= 0.5^(dt/h).
  - `oracle_h`: cells whose last hit came from a GT mover pixel decay with half-life h. Static cells
    don't decay. This is the upper bound a perfect Phase 1 mover classifier could give.
- **Tuning.** Train split only. Objective = macro mean of (static recall − ghost ratio). Sweeps:
  fixed h ∈ {0.25, 0.5, 1, 2, 4, 8} s, oracle h ∈ {0.02, 0.05, 0.1, 0.25, 0.5} s.
  Picked: `fixed_2s`, `oracle_0.02s`. All configs are also reported on eval for the trade-off.

## Metrics (computed every 3rd integrated frame, 10 Hz, after integrating that frame)

- **Ghost voxels**: occupied voxels flagged mover that no mover pixel of the current frame hits.
  "Current mover voxels" use all mover pixels at full resolution, dilated by 1 voxel
  (26-neighbourhood) to tolerate depth noise. **Ghost ratio** = ghost voxels / occupied voxels.
- **Static recall**: of voxels hit by a static (non-mover) point in the last 3 s, the fraction
  still occupied. **Static recall (unseen)**: the same, restricted to voxels not hit in the current
  frame. This is the memory part, and it is where decay costs you.
- **Free conflict**: occupied voxels (before integrating the frame) that the frame's rays carve,
  divided by occupied voxels. It checks pose/depth consistency and doesn't depend much on the mode.

Each sequence is averaged over its eval frames. Tables give the macro mean over sequences.

## Results

Eval split (8 sequences), macro mean:

| mode | ghost ratio | ghost voxels | static recall | static recall (unseen) | free conflict | occupied |
|---|---|---|---|---|---|---|
| none | 0.043 | 96 | 0.926 | 0.802 | 0.043 | 1686 |
| fixed_0.25s | 0.018 | 38 | 0.813 | 0.542 | 0.040 | 1407 |
| fixed_0.5s | 0.030 | 65 | 0.875 | 0.688 | 0.041 | 1551 |
| fixed_1s | 0.038 | 85 | 0.919 | 0.783 | 0.041 | 1653 |
| **fixed_2s (picked on train)** | 0.041 | 93 | 0.924 | 0.798 | 0.043 | 1678 |
| **oracle_0.02s (picked on train)** | 0.000 | 0 | 0.924 | 0.797 | 0.034 | 1508 |
| oracle_0.1s | 0.004 | 8 | 0.925 | 0.799 | 0.038 | 1554 |
| oracle_0.5s | 0.029 | 64 | 0.926 | 0.802 | 0.042 | 1646 |

Full sweep on train and eval, plus per-sequence numbers, are in `table.md`. Per-sequence ghost
ratio with no decay ranges from 0.002 (scene15_dyn_test_05) to 0.126 (scene15_dyn_test_02).

What the numbers say:

1. **Ghosts are real but small in these scenes.** With no decay, about 4% of occupied voxels are
   ghosts on average (up to 12.6% on one sequence). Free-space carving clears most of what the
   mover leaves behind. What survives sits where rays never pass afterwards. In the figure it looks like the layer just
   above the support surface along the object's path (see `final_map.png`: a red trail along
   the mover's track).
2. **Fixed decay is a bad trade.** The half-life picked on train (2 s) removes almost nothing
   (0.043 → 0.041). Cutting ghosts by more than half needs h = 0.25 s, and then unseen static
   recall drops from 0.80 to 0.54. The map forgets the static scene as fast as the ghosts.
3. **Knowing which cells are movers removes the ghosts at no cost to static recall.**
   The oracle reaches ghost ratio 0.000 with static recall 0.924 / 0.797, the same as no decay.
   That gap (0.043 → 0.000 at equal recall) is the most a Phase 1 classifier can buy in the
   Phase 2 map. Phase 1 has to deliver it with predicted labels instead of GT masks.

Figures:
- `final_map.png`: final map of eval scene14_dyn_test_04 (camera travel 0.45 m) per picked mode,
  3D and top-down. Red = ghost, blue = current mover, black line = camera path.
- `ghost_ratio_over_time.png`: ghost ratio over time on the same sequence.
- `tradeoff.png`: eval ghost ratio vs unseen static recall for every config.

## Caveats

- **evimo.py bug (worked around, not edited).** In eval `scene13_dyn_test_05` the depth/mask npz keys
  start at 0 while frame ids start at 134, so `Sequence.depth_m(i)` / `mask(i)` raise `KeyError` for
  most frames (only 10 of 144 ids happen to match a key). `gt_frames()` in `scripts/gt_grid.py` maps key =
  id − (first meta frame id − first key). The offset is 0 in every other sequence. The same
  bug will hit `event_labels` (A3/A4) on that sequence.
- **Oracle is trivially perfect on its own metric.** The ghost flag and the oracle decay both come from
  the same GT mover masks. Its value is the upper bound, not evidence that anything works.
- The oracle's best half-life (0.02 s) is at the edge of the sweep, which amounts to "delete mover
  cells at once". Shorter values wouldn't change the result.
- **Small camera motion.** Eval camera travel is 0.04–0.55 m, so most of the static scene stays in view
  and "static recall" changes little with decay. The unseen variant is the informative one. Faster,
  longer flights would make fixed decay look worse.
- Ghost definition: a mover-flagged voxel whose object is still there but currently occluded or
  out of view also counts as a ghost. The 1-voxel dilation is a tolerance choice.
- Carving stops one voxel short of each surface. That keeps thin surfaces, but it also means the
  voxel layer at a support surface is never cleared. The figure suggests that is where most surviving ghosts are (not quantified).
  A finer grid or carving to the surface would shrink the no-decay ghost count.
- Train `scene6_dyn_train_03` has depth only on objects that `evimo.py` flags as movers (13 ids),
  so its static recall is NaN. The macro means skip it (nanmean).
- Single deterministic run (no learned model, so no seeds). Lens distortion is handled by
  undistorting rays. This assumes the GT depth is in the distorted (raw sensor) image, which was not
  independently verified. Free conflict around 4% suggests the geometry is consistent.
- No pip installs. CPU only, single process.
