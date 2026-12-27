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

![demo](docs/figures/demo.gif)

*Left: events from a handheld EVIMO2 camera. Middle: the same events labelled static (grey) or independent mover (blue). Right: the voxel map built from ground-truth depth, with the "ghost" cells a moving object leaves behind shown in red.*

## Results so far

![summary](docs/figures/summary.png)

All numbers are on EVIMO2 (left Prophesee camera, IMO sets), tuned on train and scored on held-out sequences. Each `results/<name>/README.md` gives the full protocol and caveats.

| Piece | Result |
|---|---|
| Voxel grid from GT depth (`results/grid`) | Ghost walls are 4% of the map. Decaying only cells that movers touched (oracle) removes them all and keeps the static map. Fixed decay only removes ghosts by also forgetting the room. |
| Classifier noise (`results/grid_noise`) | What decides whether classifier-driven decay helps is the **false-alarm rate on static pixels**, not IoU. The break-even is 1.2%, raised to 4.0% by requiring 3 mover hits in a row before a cell decays fast. |
| Event depth, EMVS (`results/emvs`) | AbsRel 0.057 and median error 1.5 cm with GT poses, but only about 2% pixel density (0.2% in low light). |
| Phase 1, original split (`results/phase1_baselines`, `results/phase1_learned`) | The eval cameras barely move. Plain event count beats every motion-compensation baseline and both learned models within a sequence. |
| Phase 1, moving-camera protocol (`results/phase1_v2`) | With per-window context features, CfC and GRU (about 5k parameters) beat event count within a window: 0.67 vs 0.57 AUC. With 10 seeds, the CfC beats the GRU by about 0.02–0.03 at 0–50% event drop (bootstrap 95% CI excludes zero). The gap shrinks to zero at 90% drop, so this is a small accuracy edge, **not the drop robustness H1 predicted**. |
| Event-only map (`results/event_grid`) | EMVS depth feeds the grid end to end. The map is edge-only. The current classifiers can't reach mover recall at about 2% false alarms, so classifier-driven decay doesn't yet improve the map. |

What it means: the pipeline exists and every stage has a measured baseline. The bottleneck is clear and specific: a mover classifier with high recall at low false-alarm rates, tested on faster camera motion than handheld EVIMO2 provides. `docs/NOVELTY.md` explains which parts of the idea are already published.

## Roadmap

| Phase | Goal | Status |
|---|---|---|
| 1.0 | Novelty check | Done (`docs/NOVELTY.md`) |
| 1 | Ego vs mover classifier on EVIMO2 | Baselines and CfC vs GRU done. Next: recall at a low false-alarm rate, faster camera motion |
| 2 (baseline) | Voxel grid with decay rules, ghost walls measured | Done |
| 2 (depth) | EMVS event depth | Done |
| 2 | Grid from event depth and classifier labels | Pipeline done. Classifier not yet good enough |
| 3 | Short-horizon forecasting with uncertainty | Later |
| 4 | Long-term map (Hydra-style scene graph) | Later |

## Layout

```
src/liquidmap/
  evimo.py              EVIMO2 v2 NPZ loader: events, depth, masks, poses, IMU, per-event mover labels
  grid.py               local voxel occupancy grid with per-cell decay
  emvs.py               event-based multi-view stereo (space-sweep depth)
  phase1_baselines.py   common Phase 1 evaluation unit + non-learned baselines
  phase1_data.py        packet features for the learned classifiers (round 1)
  phase1_data_v2.py     packet features with per-window context (round 2)
  phase1_models.py      CfC and GRU packet classifiers
scripts/                runnable experiments (one per results folder)
results/<workstream>/   metrics, figures and a README per experiment
docs/PLAN.md            evaluation protocol and workstream split
docs/NOVELTY.md         literature check
docs/figures/           demo GIF, summary figure, pipeline diagram (scripts/make_demo.py)
```

## Setup

Python 3.12. The virtual environment reuses a system PyTorch install:

```
python -m venv --system-site-packages .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

Data: EVIMO2 v2, NPZ format, left Prophesee camera, IMO and IMO low-light categories (`npz_left_camera_imo.tar.gz`, 1.8 GB; `npz_left_camera_imo_ll.tar.gz`, 195 MB) from the [EVIMO2 downloads page](https://better-flow.github.io/evimo/download_evimo_2.html), extracted to `D:/datasets/evimo2/npz/` (change `ROOT` in `src/liquidmap/evimo.py` for another location).

Run an experiment from the repo root, for example:

```
PYTHONPATH=src .venv/Scripts/python scripts/gt_grid.py
```

## Data and credits

- **EVIMO2** (Burner et al., 2022), CC BY-SA 4.0: [better-flow.github.io/evimo](https://better-flow.github.io/evimo/)
- **EMVS** (Rebecq et al., 2018), event-based multi-view stereo
- **Contrast maximization** (Gallego et al., 2018)
- **CfC / liquid time-constant networks** (Hasani et al., 2022)
