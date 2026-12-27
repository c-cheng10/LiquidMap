# LiquidMap

An event-camera world model for fast drones. LiquidMap tells the drone's own motion apart from things that move, maps both in one local grid, and predicts where the movers go next.

> Status: early research prototype, built on the public EVIMO2 dataset. Nothing here flies yet.

## The problem

Event cameras report per-pixel brightness changes with microsecond timing. That makes them well suited to fast flight, low light and motion blur. Two things go wrong when the camera itself moves:

1. **Ego-motion floods the sensor.** Every edge in the scene fires events while the drone moves, so a single moving object is buried in events caused by the drone's own motion.
2. **Fixed-decay maps smear movers.** A map that forgets every cell at the same rate leaves "ghost walls" behind anything that moves through it.

## The approach

```
events + IMU ──► ego vs mover classifier (CfC)
                    │
          ┌─────────┴──────────┐
       static                mover
          │                     │
   ray-vote into grid     dynamic cells, fast decay
   (EMVS-style depth)     clustered into tracks
   slow decay
          │                     │
          └─────────┬───────────┘
                    ▼
     local grid: static geometry + movers
                    ▼
     short-horizon forecast (0.5–2 s) → planner
```

The classifier is a small closed-form continuous-time network (CfC, Hasani et al. 2022), compared against a GRU of matched size. CfCs are built for irregularly timed inputs, which suits event data.

## Roadmap

| Phase | Goal | Status |
|---|---|---|
| 1.0 | Novelty check | `docs/NOVELTY.md` |
| 1 | Ego vs mover classifier on EVIMO2, against count and contrast-maximization baselines | `results/phase1_baselines/`, `results/phase1_learned/` |
| 2 (baseline) | Local voxel grid from ground-truth depth and pose; ghost walls measured under different decay rules | `results/grid/` |
| 2 (depth) | EMVS-style event depth, scored against ground truth | `results/emvs/` |
| 2 | Grid driven by event depth and classifier labels | next |
| 3 | Short-horizon forecasting with uncertainty | later |
| 4 | Long-term map (Hydra-style scene graph) | later |

## Layout

```
src/liquidmap/
  evimo.py              EVIMO2 v2 NPZ loader: events, depth, masks, poses, IMU, per-event mover labels
  grid.py               local voxel occupancy grid with per-cell decay
  emvs.py               event-based multi-view stereo (space-sweep depth)
  phase1_baselines.py   common Phase 1 evaluation unit + non-learned baselines
  phase1_data.py        packet features for the learned classifiers
  phase1_models.py      CfC and GRU packet classifiers
scripts/                runnable experiments (one per results folder)
results/<workstream>/   metrics, figures and a README per experiment
docs/PLAN.md            evaluation protocol and workstream split
docs/NOVELTY.md         literature check
```

## Setup

Python 3.12. The virtual environment reuses a system PyTorch install:

```
python -m venv --system-site-packages .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

Data: EVIMO2 v2, NPZ format, left Prophesee camera, IMO category (`npz_left_camera_imo.tar.gz`, 1.8 GB) from the [EVIMO2 downloads page](https://better-flow.github.io/evimo/download_evimo_2.html), extracted to `D:/datasets/evimo2/npz/` (change `ROOT` in `src/liquidmap/evimo.py` for another location).

Run an experiment from the repo root, for example:

```
PYTHONPATH=src .venv/Scripts/python scripts/gt_grid.py
```

## Data and credits

- **EVIMO2** (Burner et al., 2022), CC BY-SA 4.0: [better-flow.github.io/evimo](https://better-flow.github.io/evimo/)
- **EMVS** (Rebecq et al., 2018), event-based multi-view stereo
- **Contrast maximization** (Gallego et al., 2018)
- **CfC / liquid time-constant networks** (Hasani et al., 2022)
