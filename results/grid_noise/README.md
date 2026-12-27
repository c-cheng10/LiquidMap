# A6: how good must the mover classifier be? (noisy-oracle decay)

A1 (`results/grid/`) showed that oracle decay, where cells hit by GT mover pixels decay with a 0.02 s
half-life, removes all ghost walls with no loss of static recall, while fixed decay can't. That
oracle uses perfect GT masks. This run degrades the mask that drives the decay and asks when
classifier-driven decay stops beating fixed decay.

## Commands

```
PYTHONPATH=src .venv/Scripts/python scripts/grid_noisy_oracle.py --quick   # 2 eval sequences, ~35 s
PYTHONPATH=src .venv/Scripts/python scripts/grid_noisy_oracle.py           # full eval split, ~3.5 min on CPU
PYTHONPATH=src .venv/Scripts/python scripts/grid_noisy_oracle.py --variants  # decay variants, ~4.5 min
PYTHONPATH=src .venv/Scripts/python scripts/grid_noisy_oracle.py --replot    # redraw variants.png only
```

Outputs: `table.md` (every setting), `metrics.json` (settings, rows, per-sequence summaries),
`iou_sweep.png`, `run.log`. The variants follow-up adds `variants.json`, `variants.png`,
`run_variants.log`, and a second section in `table.md`. Code: `scripts/grid_noisy_oracle.py` only. It imports A1's
`grid.py` and `gt_grid.py` (`gt_frames`, `load`, `bounds`, constants) and edits neither.

## Method

- **Same pipeline as A1, eval split (8 sequences), no subsampling:** 3 cm voxels, every 2nd GT frame
  (30 Hz), every 4th pixel, metrics at 10 Hz, same log-odds and carving. Mover half-life 0.02 s
  (A1's train pick); static cells don't decay.
- **Only the decay sees the degraded mask.** A subclass of A1's `VoxelGrid` keeps a second flag
  `pred` (the voxel's last hit came from a pixel the degraded mask calls mover) and decays on that.
  The GT flag and `last_static_hit` are untouched, so A1's `metrics()` still scores ghosts and
  static recall against ground truth. The A1 rule carries over: a voxel is flagged if *any* lattice pixel hitting it in that frame is labelled mover.
- **Pixel noise** (independent per lattice pixel, redrawn every frame): miss rate m (GT mover →
  static) and false-alarm rate a (GT static → mover), both from {0, 0.1, 0.25, 0.5}, a 4x4 grid. The coarse
  grid jumps straight past the threshold, so I added a finer false-alarm sweep, a ∈ {0.002, 0.005,
  0.01, 0.02, 0.05}, at m = 0 and m = 0.25.
- **Patch coarsening:** 20x20 px patches over 50 ms windows (PLAN.md's Phase 1 unit). Pixels are
  pooled over all 60 Hz GT frames in the window. A patch counts as mover if ≥ 50% of its valid-depth pixels are
  movers, and then every pixel in the patch is labelled mover. Optional flip noise p ∈ {0, 0.1, 0.25}:
  each patch with any depth flips with probability p, one draw per 50 ms window.
- **Seeds:** 0, 1, 2 for every noisy setting (mean ± std). Noise-free settings run once.
- **Implied IoU:** pixel IoU of degraded vs GT mask over valid-depth lattice pixels, with
  intersection and union summed over all integrated frames and sequences.
- **Baselines** in the same run: none, fixed h ∈ {0.05, 0.1, 0.25, 0.5, 1, 2} s, clean oracle.
  The clean oracle reproduces A1 exactly (0.000 / 0.924 / 0.797), and a self-check asserts that zero noise equals the clean oracle.
- **"Beats fixed decay"**, two criteria:
  1. **Objective** (main one): unseen static recall − ghost ratio is higher than the best fixed
     setting's. The best fixed setting is actually *no decay*, at 0.759. fixed_2s scores 0.757.
  2. **Frontier**: unseen recall is above the fixed-decay curve (linear interpolation over
     the swept half-lives) at the same ghost ratio. This test is weak, because fixed decay at
     ghost ≈ 0 needs h = 0.05 s, and then recall is 0.18. Almost everything passes it.

## Results (eval, macro mean over 8 sequences; std over 3 seeds is ≤ 0.005 everywhere)

| setting | mask IoU | ghost ratio | static recall (unseen) | recall_unseen − ghost | beats best fixed? |
|---|---|---|---|---|---|
| none (best fixed) | – | 0.043 | 0.802 | **0.759** | – |
| fixed_2s | – | 0.041 | 0.798 | 0.757 | no |
| fixed_0.25s | – | 0.018 | 0.542 | 0.524 | no |
| oracle, clean | 1.000 | 0.000 | 0.797 | 0.797 | yes |
| miss 0, FA 0.005 | 0.968 | 0.000 | 0.781 | 0.781 | yes |
| miss 0, FA 0.01 | 0.938 | 0.000 | 0.765 | 0.765 | yes |
| miss 0, FA 0.02 | 0.884 | 0.000 | 0.739 | 0.739 | **no** |
| miss 0, FA 0.1 | 0.604 | 0.000 | 0.587 | 0.587 | no |
| miss 0.1, FA 0 | 0.900 | 0.002 | 0.797 | 0.795 | yes |
| miss 0.25, FA 0 | 0.750 | 0.005 | 0.797 | 0.792 | yes |
| miss 0.5, FA 0 | 0.500 | 0.012 | 0.798 | 0.787 | yes |
| miss 0.25, FA 0.01 | 0.704 | 0.005 | 0.767 | 0.761 | yes (barely) |
| miss 0.25, FA 0.02 | 0.663 | 0.006 | 0.738 | 0.733 | no |
| 20 px patch, no flips | 0.907 | 0.002 | 0.747 | 0.745 | **no** |
| 20 px patch, flip 0.1 | 0.508 | 0.005 | 0.660 | 0.655 | no |
| 20 px patch, flip 0.25 | 0.272 | 0.012 | 0.543 | 0.531 | no |

The full table, including every grid cell and the frontier column, is in `table.md`.

![iou sweep](iou_sweep.png)

`iou_sweep.png` has three panels. Left: ghost ratio against implied IoU. Middle: unseen static
recall against implied IoU. Both carry none / fixed_2s / fixed_0.25s reference lines. Marker =
miss rate, colour = false-alarm rate, red star = patch. Right: the objective against pixel
false-alarm rate, with the best-fixed line and the perfect-patch line.

## What it means

1. **There is no single IoU threshold. The threshold is a false-alarm rate.** At equal IoU the
   outcome depends on the error type. Miss 0.5 / FA 0 (IoU 0.50) beats fixed decay comfortably
   (0.787 vs 0.759). Miss 0 / FA 0.02 (IoU 0.88) loses (0.739). The break-even is
   **about 1.2% pixel false alarms** (linear interpolation between FA 0.01 and 0.02). With no misses that corresponds to an IoU of about 0.93,
   but only because movers cover a few percent of pixels, so a 1% false-alarm rate already pulls IoU down.
2. **False alarms hurt far more than misses, by roughly 100x per unit rate.** Each 1% of pixel false alarms
   costs about 3 points of unseen static recall (0.797 → 0.765). A static voxel that is out of
   view keeps its last flag. If that flag was a false alarm, the voxel is deleted within about 0.1 s and
   stays gone until it is seen again. In-view voxels get re-hit and recover, so the loss is concentrated
   in exactly the memory the map exists to keep. A 50% miss rate costs only +0.012 ghost ratio
   and still removes ~72% of the no-decay ghosts. Misses are diluted twice: a mover voxel is hit by several pixels
   (any one labelled mover flags it), and the object is seen over many frames.
3. **A perfect 20 px patch classifier does not beat fixed decay** (0.745 vs 0.759). Coarsening
   alone labels the static pixels around every mover as movers. That acts like ~2% pixel false alarms
   (unseen recall 0.747 sits between the FA 0.01 and 0.02 rows) and gives back more recall than the ghost
   removal gains. With patch flips it gets worse quickly.
4. **The stakes are small in these scenes.** The total available gain over no decay is 0.038 on
   this objective, because ghosts are only 4.3% of occupied voxels (A1). A modest recall loss
   wipes it out. That is why the threshold is so strict.

**Implication for Phase 1.** A patch-level classifier at 20 px with a 0.02 s mover half-life is
not enough on its own to drive decay. A useful one needs pixel- or event-level resolution with
false alarms under about 1% of static pixels. Misses are cheap, so tune the operating point
for precision, not recall. The follow-up below changes the decay rule instead: requiring 3 consecutive mover hits (k3) raises
the tolerance to about 4% and makes perfect patches viable. Untested: refining patch decisions to the
pixels that carry the mover's events or depth edge.

## Follow-up: decay rules that tolerate false alarms (`--variants`)

The question: can a change to the decay rule make classifier-driven decay survive false alarms,
so that a patch-level classifier becomes viable? Same pipeline, eval split, same score (unseen
static recall − ghost ratio, best fixed = 0.759). Each variant sees exactly the same degraded labels
(the noise depends only on mask and seed), so the comparisons are paired.

Variants (static cells never decay in any of them):
- **base**: A1's rule. Last hit labelled mover → 0.02 s half-life.
- **hl0.1 / hl0.25 / hl0.5**: the same rule with a longer mover half-life.
- **inview**: fast decay only while the cell centre projects into the current image with valid
  depth and lies at most one voxel behind the measured depth (the current view can confirm the cell
  is empty). Otherwise no decay. Pinhole projection, distortion ignored.
- **k2 / k3**: fast decay only after k mover hits in a row, each within 0.25 s of the previous,
  with no static hit in between (a static hit resets the count).
- **ema0.3**: soft mover probability p ← 0.7 p + 0.3 · label on every hit; decay rate = p / 0.02 s.
- **inview+k2**: both conditions (not requested; added as the obvious combination).

Masks: clean oracle, perfect 20 px patches (deterministic, 1 run), patches with 0.1 flips, and pixel
false alarms (miss 0) at 1/2/5/10/25%. 3 seeds for all noisy masks; std ≤ 0.003 everywhere.

| variant | clean | perfect patch | patch flip 0.1 | FA 0.02 | FA 0.05 | FA tolerance | ghost (perfect patch) |
|---|---|---|---|---|---|---|---|
| base | **0.797** | 0.745 | 0.656 | 0.740 | 0.672 | 1.2% | 0.002 |
| hl0.1 | **0.795** | **0.763** | 0.709 | 0.758 | 0.715 | 1.9% | 0.007 |
| hl0.25 | **0.783** | **0.765** | 0.733 | **0.760** | 0.734 | 2.1% | 0.019 |
| hl0.5 | **0.773** | **0.766** | 0.751 | **0.763** | 0.752 | 2.9% | 0.031 |
| inview | **0.765** | **0.760** | 0.743 | 0.758 | 0.749 | 1.7% | 0.036 |
| k2 | **0.795** | **0.765** | 0.729 | **0.777** | 0.735 | 3.2% | 0.006 |
| **k3** | **0.792** | **0.771** | 0.756 | **0.782** | 0.749 | 4.0% | 0.011 |
| ema0.3 | **0.785** | 0.710 | 0.496 | 0.591 | 0.489 | 0.2% | 0.000 |
| inview+k2 | **0.766** | **0.763** | 0.756 | **0.765** | **0.763** | 8.0% | 0.035 |

Bold = beats best fixed (0.759). FA tolerance = pixel false-alarm rate where the score crosses
0.759, by linear interpolation between swept rates. Every cell and its ghost / recall split is in `table.md`.

![variants](variants.png)

Left: score against pixel false-alarm rate per variant. Right: score − best fixed for the clean,
perfect-patch and patch-flip-0.1 masks.

What it shows:

1. **Evidence accumulation (k3) is the best fix.** It makes a perfect 20 px patch classifier viable
   (0.771 vs 0.759, the largest margin of any variant) while still removing ~75% of ghosts
   (ghost 0.011 vs 0.043). Pixel false-alarm tolerance goes from 1.2% to 4.0%, and the clean-oracle
   ceiling is almost unchanged (0.792 vs 0.797). k2 is the same idea with less margin (tolerance 3.2%).
   It works because static voxels in view are re-hit every frame and the static hit resets the count,
   so one-off false alarms almost never reach k in a row before the cell leaves view.
2. **In-view gating buys tolerance by giving up ghost removal.** inview+k2 reaches the highest
   tolerance (8%) but leaves ghost ratio at 0.035, only ~19% below no decay. inview alone leaves 0.036.
   Most of A1's surviving ghosts sit where the current view cannot confirm them (out of frustum, or
   behind the measured surface: occluded, or the object is still there but hidden). So in-view gating
   is safe but nearly a no-op on this metric. Its scores sit just above 0.759 because it barely
   changes the map, not because it cleans it.
3. **Longer half-lives trade along the same axis.** hl0.5 tolerates 2.9% false alarms, but ghosts climb
   to 0.031 (A1 already showed this: oracle_0.5s is close to fixed decay). hl0.1 is the only one that
   keeps ghosts low (0.007), and it tolerates just 1.9%.
4. **The soft EMA is worse than the baseline** (tolerance 0.2%). A single false alarm sets p = 0.3.
   That is a 0.067 s effective half-life, which still wipes an out-of-view cell within the 3 s recall
   window, and p only decays on later hits. Continuous rate scaling doesn't help unless the rate is
   thresholded (which is what k does).
5. **No variant rescues a noisy patch classifier.** With 10% patch flips the best scores are 0.756
   (k3, inview+k2), just below 0.759. Patch flips over static patches score like ~5% pixel false
   alarms (base: 0.656 vs 0.672 at FA 0.05), concentrated in 400-pixel blocks, which beats every rule tried.

Answer to the question: **a patch-level classifier is viable with k3 evidence accumulation, if
its patch error rate is well under 10%.** Perfect patches clear the bar under k3, k2, hl0.1–0.5,
inview and inview+k2, but only k2/k3/hl0.1 do it while still removing most ghosts. The margins are
small in absolute terms (≤ 0.012 for patches) because the whole available gain on these scenes is 0.038.

## Caveats

- **Independent pixel noise is optimistic for misses and pessimistic for false alarms compared with
  real classifier errors.** Real errors are spatially and temporally correlated: a whole missed
  object, or a static edge that is wrongly flagged every frame. A whole missed object would leave
  its full ghost trail. Correlated false alarms would hit the same voxels again and again instead of spreading thinly. The
  patch setting is the more realistic model of structure here.
- The main sweep uses the train-picked 0.02 s mover half-life. The follow-up sweeps longer ones.
  The variant parameters (k window 0.25 s, EMA α 0.3, one-voxel in-view slack) were picked a priori,
  not tuned on train, and were scored on eval only, so "k3 is best" is itself an eval-split observation. Confirm it on train before
  relying on it.
- The objective weights ghost ratio and unseen recall equally. A user who values ghost removal more
  (e.g. a planner that must not fly around phantom walls) would move the threshold up. The
  frontier criterion, which most settings pass, is the extreme version of that view.
- Patch flips are symmetric over patches that have depth. Static patches far outnumber mover patches, so
  a flip rate p is mostly false alarms. The pixel-level threshold applies to those false alarms.
- IoU and the noise are measured on the stride-4 integration lattice, not on full-resolution pixels.
- Per-seed std is tiny (≤ 0.005) because the noise averages over ~10^4 pixels per frame. It says
  nothing about variance across classifiers or scenes. Eval only: there was nothing to tune, and the
  mover half-life came from A1's train sweep.
- Eval camera travel is small (0.04–0.55 m), as in A1. Faster flight puts more of the map out of view,
  which makes false alarms costlier still.
- CPU, single process, no pip installs, no edits to other workstreams' files.
