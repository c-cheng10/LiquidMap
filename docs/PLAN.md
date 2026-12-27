# Overnight build plan (2026-12-27)

Data: EVIMO2 v2 NPZ, left Prophesee camera (640x480), IMO category, at
`D:/datasets/evimo2/npz/left_camera/imo/{train,eval}` (11 train, 8 eval sequences). Licence CC BY-SA 4.0.
Read-only. Caches go in `D:/datasets/liquidmap_cache/<workstream>/`.

Shared loader: `src/liquidmap/evimo.py` (`Sequence`, `list_sequences`). Do not edit it; if it has a
bug, write the fix into your own module and note it in your results README.

Run things with `PYTHONPATH=src .venv/Scripts/python ...` from the repo root. The venv reuses the
system torch 2.7. **The NVIDIA GPU is unavailable tonight (driver reports it as Unknown): CPU only.**
Limit torch to 4 threads per process (`torch.set_num_threads(4)`) because several jobs share the CPU.

## Ground rules for every workstream
- Own only your files (listed below). Never edit another workstream's files.
- No git commits, no pushes. No new pip installs unless essential; if so, install into `.venv` only
  and record it in your results README.
- No single-seed claims for learned models: at least 3 seeds (5 if time allows), report mean ± std.
- The eval split is for final scoring. Tune on train (hold out one train sequence for validation).
- Every workstream finishes with `results/<ws>/README.md`: what was run, the exact commands, the
  numbers, figures, and honest caveats.

## Common evaluation unit for Phase 1 (A3 and A4 must both report this)
- Window: 50 ms, non-overlapping, over each sequence's duration.
- Patch: 20x20 pixel cells (32 x 24 grid over 640x480).
- Patch label (from `Sequence.event_labels`): drop events labelled -1; keep patches with at least 20
  labelled events; label = 1 (mover) if at least 50% of the labelled events are movers, else 0.
- Metric: ROC AUC of the patch score on the eval split (all eval sequences pooled), plus per-sequence
  AUC, plus AUC on the camera-moving subset (sequences whose camera travels > 0.4 m).

## Workstreams
| ID | Goal | Owns |
|---|---|---|
| A1 | Local voxel grid from GT depth + pose; ghost walls measured; fixed vs oracle decay | `src/liquidmap/grid.py`, `scripts/gt_grid.py`, `tests/test_grid.py`, `results/grid/` |
| A2 | EMVS-style event depth (space-sweep ray voting) using GT poses, scored against GT depth | `src/liquidmap/emvs.py`, `scripts/emvs_eval.py`, `tests/test_emvs.py`, `results/emvs/` |
| A3 | Phase 1 non-learned baselines: event count, IMU-rotation contrast maximization | `src/liquidmap/phase1_baselines.py`, `scripts/phase1_baselines.py`, `results/phase1_baselines/` |
| A4 | Phase 1 learned: CfC vs GRU packet classifiers, matched params, drop-rate test | `src/liquidmap/phase1_models.py`, `src/liquidmap/phase1_data.py`, `scripts/phase1_train.py`, `results/phase1_learned/` |
| A5 | Novelty check (Phase 1.0): literature search on the gap | `docs/NOVELTY.md` |

## Round 2 (added 03:30): moving-camera protocol

Round 1 finding: the IMO eval cameras barely move (max travel 0.37–0.55 m, median speed ≤ 0.1 m/s on most), so event count beat every motion-based method. Round 2 adds the low-light IMO set (`D:/datasets/evimo2/npz/left_camera/imo_ll`, 195 MB) and defines a protocol on sequences where the camera actually moves (mean speed ≥ 0.14 m/s or median rotation ≥ 0.14 rad/s):

- **Moving-train:** imo/train scene13_dyn_test_01, scene13_dyn_test_02, scene14_dyn_test_00, scene14_dyn_test_01, scene15_dyn_test_03; imo_ll/train scene16_d_dyn_test_00, scene16_d_dyn_test_02. Use one of these as validation.
- **Moving-eval:** imo/eval scene13_dyn_test_05; imo_ll/eval scene16_d_dyn_test_01_000001, scene16_d_dyn_test_04_000000.
- The static train sequences may be added to training, but scoring uses moving-eval only.
- Report the round-1 metrics (pooled AUC, per-sequence AUC, patch IoU, drop-rate curve). Also report the **within-window AUC**: the mean over windows of the AUC among patches in the same window, for windows that contain both classes. This removes the between-sequence and between-window effects that let models "win" pooled AUC without finding movers.

Even moving-camera speeds here (0.2–0.3 m/s handheld) are far below drone speeds. State that in every results README.
