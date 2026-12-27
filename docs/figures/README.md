# Figures

Explainer visuals for the repo README. All three come from one script, `scripts/make_demo.py`, run from the repo root:

```
PYTHONPATH=src .venv/Scripts/python scripts/make_demo.py                   # all three, ~2.5 min on CPU
PYTHONPATH=src .venv/Scripts/python scripts/make_demo.py --only gif        # or summary / pipeline
```

| file | what it shows | regenerate |
|---|---|---|
| `demo.gif` | 6.5 s of EVIMO2 `imo/train/scene13_dyn_test_01` in real time (10 fps, handheld camera, 1.8 m of travel). Left: the event camera's output in a 30 ms window, ON events orange and OFF events violet. Middle: the same events coloured by the ground-truth label, static scene vs independent mover. Right: the 3D voxel map (A1's grid, 3 cm, no decay) built up from GT depth and pose, with ghost cells (left behind by movers) in red. | `--only gif` (~1.5 min) |
| `summary.png` | The four headline results, eval split. **a** Forgetting only mover cells (oracle decay) removes ghosts and keeps out-of-view static cells; forgetting everything at one rate can't do both (`results/grid`). **b** A classifier only helps the map if its pixel false-alarm rate stays under 1.2%, or 4.0% with 3-in-a-row evidence (`results/grid_noise`, variants). **c** EMVS depth from events vs GT depth on all 16 eval windows, static pixels, known pose (`results/emvs` cache). **d** CfC vs GRU per-sequence AUC as events are dropped, against the event-count baseline (`results/phase1_learned`). | `--only summary` (~20 s) |
| `pipeline.png` | The planned system, events + IMU → ego/mover classifier → static events to depth and map, movers to tracks → local map → forecast. Each box is marked built and measured, built but not good enough yet, or planned. | `--only pipeline` (~2 s) |

Notes:
- The GIF uses a **train** sequence because the eval sequences are short (2.4 to 3.9 s). It's a demo; nothing is scored on it.
- The GIF's right panel uses GT depth and GT mover masks, not anything predicted from events yet.
- Panel d uses the per-sequence mean AUC, the fairer view (see `results/phase1_learned/README.md`). The pooled AUC would put the learned models above count, and that lead comes from between-sequence calibration.
- `summary.png` and `pipeline.png` read numbers from the results folders when you run them. If a workstream reruns, regenerate. The pipeline box notes (0.63 AUC, 5.7% error) are typed in by hand.
- Colours follow the dataviz reference palette. Nothing here edits another workstream's files. It imports `liquidmap.grid`, `scripts/gt_grid.py` and `scripts/emvs_eval.py`.
