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
