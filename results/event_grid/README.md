# B2: the first event-built map (EMVS depth → voxel grid → classifier-driven decay)

Phase 2 demo. The map is built from events only, except for camera poses, which are GT Vicon.
A2's EMVS gives semi-dense depth. A1's voxel grid integrates it in place of GT depth. A mover
classifier picks which cells decay fast, using A6's k3 rule.

**Bottom line.** The pipeline runs end to end and produces a recognisable map. It is edge-only and noisy:
- With A1's no-decay settings and a 1-voxel tolerance, map precision is 0.35 and recall is 0.73 against the ghost-free GT-depth map. Strict (same voxel) it is 0.12 / 0.28.
- Ghosts are worse than in the GT-depth map (ghost ratio 0.21 vs 0.13), because EMVS smears depth on moving objects.
- **The round-1 CfC does nothing here.** On these sequences its patch AUC is 0.52–0.57. At the train-picked threshold it flags only 4–14% of mover patches, so CfC-k3 decay gives the same map as no decay.
- Oracle-k3 decay works: ghost ratio drops from 0.212 to 0.142, at a cost of 0.03 unseen static recall.
- Fixed decay removes nothing (0.216) and loses 0.07 recall. A1's and A6's pattern holds on the event map.
- **B1's round-2 CfC (drop-trained, 5 seeds) does not close the gap either** (see "Round-2 classifier" below). At a train-picked threshold strict enough for k3, it flags 0–6% of mover patches, and the ghost ratio stays at 0.212. At B1's best-IoU threshold it flags 23–41% of movers, but also 18–24% of static patches. Ghost ratio is then 0.209 ± 0.004, about 4% of the way to oracle-k3, at a cost of 0.014 ± 0.025 unseen recall.

## Commands

```
PYTHONPATH=src .venv/Scripts/python scripts/event_grid.py check     # synthetic self-check (sparse points on a plane), prints ok
PYTHONPATH=src .venv/Scripts/python scripts/event_grid.py emvs      # moving-eval EMVS depth, ~15 min, cache D:/datasets/liquidmap_cache/event_grid/
PYTHONPATH=src .venv/Scripts/python scripts/event_grid.py emvs --seqs scene16_d_dyn_test_00 scene15_dyn_test_03   # train, for tune
PYTHONPATH=src .venv/Scripts/python scripts/event_grid.py tune      # hit-weight sensitivity on train -> tune.json (reported, not adopted)
PYTHONPATH=src .venv/Scripts/python scripts/event_grid.py map       # maps, metrics.json, table.md, figures, GIF (~3 min)
PYTHONPATH=src .venv/Scripts/python scripts/event_grid.py v2        # round-2 classifier rows, appended to table.md and metrics.json["round2"] (~2 min); run after map
```

Code: `scripts/event_grid.py` only. It imports A1's (`grid.py`, `gt_grid.py`), A2's (`emvs.py`), A4's
(`phase1_data.py`, `phase1_models.py`, `phase1_train.tensors`) and A6's (`NoisyOracleGrid`, `lattice_hits`,
`hit_flags`) code and edits none of it. CPU only, 3 torch threads, one process. No pip installs.

## Method

- **Sequences.** The PLAN.md round-2 moving-eval list:
  - `imo/eval/scene13_dyn_test_05`
  - `imo_ll/eval/scene16_d_dyn_test_01_000001`
  - `imo_ll/eval/scene16_d_dyn_test_04_000000`
- **EMVS (A2's code, A2's tuned extraction C=30, kernel 21, median 5).**
  - One reference view at every 2nd GT frame (30 Hz, A1's rate).
  - Each view uses a **trailing** event window, so the map is causal. The window is the smallest of 0.25 / 0.5 s that gives 5 cm of baseline.
  - A reference is skipped if its baseline is under 2 cm, the window starts before the first pose, or there is a pose gap over 50 ms.
  - 100 inverse-depth planes over 0.2–3 m. Events are capped at 300k per window by uniform subsampling (A2 used 1M). One window takes 1–9 s.
  - Map updates per sequence: 56, 79 and 66. The rest were skipped, mostly while the camera was slow.
- **Grid.** A1's grid and parameters: 3 cm voxels, hit +0.85, miss −0.4, occupied when L > 0.4. Bounds come from GT depth, and the event map and GT map share the same bounds.
  - Every EMVS pixel with depth becomes a ray and a point.
  - Free space is carved only along rays to EMVS points.
  - The GT-depth comparison map is A1's pipeline (stride-4 GT depth) on **the same reference frames**.
- **Mover flag (for the ghost metric) and oracle labels.** GT mover mask at the reference frame, dilated 7 px (A2's margin), because EMVS puts mover edges just outside the mask. The GT-depth map uses the undilated mask, as A1 does.
- **Decay modes** (static cells never decay, except under fixed):
  - `none`
  - `fixed_2s`: A1's train pick.
  - `oracle`: A1's rule, last hit by a mover → 0.02 s half-life.
  - `oracle_k3`, `cfc_k3`, `cfc_iou_k3`, `count_k3`: A6's k3 rule. Fast decay starts only after 3 mover hits in a row, each within 0.25 s of the previous, with no static hit in between.
- **Classifier.** Round-1 CfC checkpoint `results/phase1_learned/runs/cfc_s0.pt`. It scores the 20×20 patches of the last full 50 ms window that ends before each reference time (causal). The patch label is copied to every pixel in the patch.
  - Thresholds were picked on A4's held-out train sequence scene15_dyn_test_03 (`val_score` in `cfc_s0.npz`).
  - `cfc` = 2% static-patch false alarms on val (val TPR 0.30). This is motivated by A6: patches turn into pixel false alarms, and k3 tolerates about 4%.
  - `cfc_iou` = A4's best-IoU threshold (val FPR 1.6%, TPR 0.28).
  - `count` = log event count at 2% val false alarms.
  - Only patches that pass the Phase 1 rule (≥ 20 labelled events) get a score. All others count as static. So which patches are scored depends on GT labels, a small leak that favours the classifiers.
- **Metrics,** every map update, averaged per sequence, then macro mean over the 3 sequences:
  - **precision / recall:** of event-map occupied voxels, the fraction within 1 voxel (26-neighbourhood) of an occupied voxel in the reference map, and the reverse for recall. The reference is the ghost-free GT-depth map (GT depth, `oracle` decay) at the same time. `_strict` means the same voxel, with no tolerance.
  - **ghost ratio:** A1's metric. "Current mover" voxels are the union of GT-depth and EMVS mover hits in the current frame, dilated by 1 voxel.
  - **static recall (unseen):** A1's memory metric. Of voxels hit by a static point in the last 3 s and not hit this frame, the fraction still occupied. For the event map it is measured on the event map's own static hits.

## Results (macro mean, 3 moving-eval sequences; `table.md`, `metrics.json`)

| map | decay | precision (±1 vox) | recall (±1 vox) | precision strict | recall strict | ghost ratio | static recall unseen | occupied |
|---|---|---|---|---|---|---|---|---|
| GT depth | none | – | – | – | – | 0.129 | 0.940 | 1648 |
| GT depth | fixed_2s | – | – | – | – | 0.121 | 0.933 | 1621 |
| GT depth | oracle | – | – | – | – | 0.000 | 0.750 | 1181 |
| GT depth | oracle_k3 | – | – | – | – | 0.078 | 0.879 | 1398 |
| GT depth | cfc_k3 | – | – | – | – | 0.129 | 0.938 | 1646 |
| **events** | none | 0.345 | 0.729 | 0.119 | 0.283 | 0.212 | 0.611 | 2552 |
| **events** | fixed_2s | 0.360 | 0.700 | 0.123 | 0.269 | 0.216 | 0.541 | 2278 |
| **events** | oracle | 0.321 | 0.615 | 0.123 | 0.248 | 0.001 | 0.540 | 1985 |
| **events** | oracle_k3 | 0.318 | 0.687 | 0.114 | 0.257 | 0.142 | 0.584 | 2239 |
| **events** | cfc_k3 | 0.345 | 0.729 | 0.119 | 0.283 | 0.212 | 0.610 | 2549 |
| **events** | cfc_iou_k3 | 0.345 | 0.729 | 0.119 | 0.283 | 0.212 | 0.610 | 2549 |
| **events** | count_k3 | 0.345 | 0.729 | 0.119 | 0.283 | 0.212 | 0.611 | 2550 |

Per sequence, event map (precision / recall / ghost ratio / unseen static recall):

| sequence | updates | travel (m) | EMVS density | none | fixed_2s | oracle_k3 | cfc_k3 |
|---|---|---|---|---|---|---|---|
| scene13_dyn_test_05 | 56 | 0.39 | **1.9%** | 0.48 / 0.97 / 0.027 / 0.680 | 0.50 / 0.97 / 0.025 / 0.623 | 0.48 / 0.97 / 0.023 / 0.676 | 0.48 / 0.97 / 0.027 / 0.678 |
| scene16_d_dyn_test_01 (low light) | 79 | 0.60 | **0.2%** | 0.19 / 0.55 / 0.253 / 0.492 | 0.20 / 0.51 / 0.248 / 0.413 | 0.11 / 0.44 / 0.145 / 0.487 | 0.19 / 0.55 / 0.253 / 0.491 |
| scene16_d_dyn_test_04 (low light) | 66 | 0.49 | **0.2%** | 0.37 / 0.66 / 0.356 / 0.661 | 0.38 / 0.62 / 0.375 / 0.588 | 0.36 / 0.65 / 0.256 / 0.589 | 0.37 / 0.66 / 0.356 / 0.661 |

Classifiers on these sequences (patch level):

| sequence | CfC AUC | count AUC | CfC TPR / FPR at threshold | count TPR / FPR |
|---|---|---|---|---|
| scene13_dyn_test_05 | 0.569 | 0.579 | 0.14 / 0.051 | 0.06 / 0.036 |
| scene16_d_dyn_test_01 | 0.519 | 0.488 | 0.04 / 0.023 | 0.00 / 0.000 |
| scene16_d_dyn_test_04 | 0.519 | 0.599 | 0.04 / 0.010 | 0.00 / 0.003 |

What it says:

1. **The event map is edge-only and noisy.** EMVS gives depth on **1.9%** of GT-valid pixels in normal light and only **0.2%** in the two low-light sequences. With 1-voxel tolerance the map finds most of the GT structure on the bright sequence (recall 0.97) and half to two thirds of it in low light.
   - Precision is low (0.19–0.48): EMVS outliers scatter single-hit voxels through the volume. On scene13_05 the event map has 3× as many occupied voxels as the GT map (4014 vs 1349 on average).
   - Strict precision and recall (0.12 / 0.28) show how much of the agreement depends on the tolerance.
2. **Ghosts are worse from events than from GT depth** (0.212 vs 0.129). EMVS assumes a static scene, so its depth on movers lands in the wrong place. Those points are mover-flagged, and the current mover hits never revisit them.
3. **Decay ranks the same way as on GT depth.** Fixed decay costs memory and removes nothing. Oracle with no k deletes every ghost (0.001) but loses 0.07 unseen recall, the same as fixed. On the event map the dilated mover mask also flags static edges next to movers. Oracle-k3 is the useful compromise: ghosts drop by a third (0.212 → 0.142) for 0.03 recall. It works best where movers are large (scene16_01: 0.253 → 0.145).
4. **The round-1 CfC is not a usable classifier on these sequences.** AUC is 0.52 on both low-light sequences, which it never saw in training, and 0.57 on scene13_05. At a threshold strict enough for k3 it fires on 4–14% of mover patches, and k3 then almost never triggers. CfC-k3 equals no decay to three decimals. Event count transfers even worse: its train threshold never fires in low light, where event rates are 20–50× lower (0.4–0.9M events over 4 s vs 12M over 2.4 s on scene13_05).
   - The gap between oracle-k3 (0.142) and CfC-k3 (0.212) is the part of Phase 2 that Phase 1 currently does not deliver.

### Hit-weight sensitivity (train, `tune.json`, not adopted)

One hit (+0.85) is enough to make a voxel occupied, so single EMVS outliers pollute the map. On the two moving-train sequences (scene15_dyn_test_03, scene16_d_dyn_test_00), the no-decay event map scores:

| hit weight (hits to occupy) | F1 (±1 vox) | precision | recall | unseen static recall |
|---|---|---|---|---|
| 0.85 (1, A1) | 0.432 | 0.36 / 0.25 | 0.97 / 0.54 | 0.54 / 0.46 |
| 0.4 (2) | 0.495 | 0.47 / 0.36 | 0.92 / 0.39 | 0.25 / 0.15 |
| 0.25 (3) | 0.500 | 0.50 / 0.41 | 0.90 / 0.32 | 0.19 / 0.09 |

(Pairs are scene15_03 / scene16_00.) Lower weights raise precision, but memory collapses: one carve (−0.4) then wipes a voxel that sparse EMVS rarely re-hits. F1 alone would pick 0.25, but that is not a map anyone wants. So the main run keeps A1's 0.85. A better fix is asymmetric (weaker carving for sparse sensors) and is untested.

## Round-2 classifier (B1, `results/phase1_v2/`)

Follow-up run (`event_grid.py v2`). Same maps, same frames and same grid as above. Only the classifier driving k3 changes.

- **Model.** B1's drop-trained CfC with per-window context features, `results/phase1_v2/runs/cfc_drop_s{0..4}.pt`, all 5 seeds. B1 reports within-window AUC 0.666 ± 0.007 on moving-eval.
  - I used the drop-0% patch scores that B1's train script saved next to each frozen checkpoint (`cfc_drop_s*.npz`, `score/00/<seq>`, `val_score`). They line up row for row with B1's feature cache `D:/datasets/liquidmap_cache/phase1_v2/*__00.npz`, which holds `phase1_data_v2.py`'s features, window and patch for every row.
  - These are the frozen checkpoints' own outputs. I did not re-run the models myself.
  - The patch AUCs I recompute (0.680 / 0.555 / 0.670 per sequence) match B1's table.
- **Threshold.** Picked per seed on B1's validation sequence, train scene13_dyn_test_01, which is held out from B1's training. Three rules:
  1. **2% val static-patch false alarms**, as in round 1. Val TPR is 2–4%.
  2. **B1's best-IoU threshold**. Val TPR is 0.24–0.78 and val FPR 0.15–0.66. It varies a lot between seeds.
  3. **Within-window rank at 2% val false alarms**: scores are replaced by their percentile within the 50 ms window. I added this because the model is trained for within-window ranking. Val TPR is 4–8%.
- Patches are causal, and the label is copied to every pixel of the patch, as in round 1. Mean ± std is over the 5 seeds, after the macro mean over the 3 sequences.

| map | decay | precision (±1 vox) | recall (±1 vox) | ghost ratio | static recall unseen |
|---|---|---|---|---|---|
| events | none | 0.345 | 0.729 | 0.212 | 0.611 |
| events | oracle_k3 | 0.318 | 0.687 | **0.142** | 0.584 |
| events | round-1 CfC k3 | 0.345 | 0.729 | 0.212 | 0.610 |
| events | **round-2 CfC k3, 2% val FPR** | 0.345 ± 0.000 | 0.729 ± 0.000 | 0.212 ± 0.000 | 0.611 ± 0.000 |
| events | **round-2 CfC k3, best-IoU threshold** | 0.342 ± 0.006 | 0.728 ± 0.002 | 0.209 ± 0.004 | 0.597 ± 0.025 |
| events | **round-2 CfC k3, within-window rank** | 0.345 ± 0.000 | 0.729 ± 0.000 | 0.212 ± 0.000 | 0.611 ± 0.000 |
| GT depth | round-2 CfC k3, best-IoU threshold | – | – | 0.127 ± 0.003 (none: 0.129, oracle_k3: 0.078) | 0.909 ± 0.049 (none: 0.940) |

Patch TPR / FPR of the round-2 model at the map's reference frames, mean over seeds:

| sequence | 2% val FPR | best-IoU | within-window rank |
|---|---|---|---|
| scene13_dyn_test_05 | 0.02 / 0.005 | 0.34 / 0.217 | 0.06 / 0.020 |
| scene16_d_dyn_test_01 | 0.00 / 0.000 | 0.23 / 0.176 | 0.03 / 0.027 |
| scene16_d_dyn_test_04 | 0.01 / 0.001 | 0.41 / 0.244 | 0.06 / 0.017 |

**Answer: no.** CfC-k3 with the round-2 model does not move the ghost ratio toward oracle-k3 (0.142).
- **Strict thresholds** (rules 1 and 3) keep patch false alarms near the 2% that A6 says k3 tolerates. There the model catches only 0–6% of mover patches, and k3 never triggers. The map is identical to no decay.
- **Best-IoU threshold.** About a third of movers are caught, but about a fifth of static patches are flagged too. That is well past the 10% patch-flip rate at which A6 found every decay rule fails. The result is a 0.003 ghost reduction (4% of the 0.070 gap to oracle-k3) for 0.014 unseen recall, with a seed spread larger than the effect.
- **Why.** A within-window AUC of 0.67 is a real ranking improvement, but it is far from the operating point k3 needs: high precision at about 2% patch false alarms. The mover-recall-vs-false-alarm curve is nearly flat in that corner.
- **What would change this.** Phase 1 needs much higher precision at low false-alarm rates, or a decay rule that tolerates far more false alarms, before classifier-driven decay can pay off on these maps.

## Figures

- `final_map_scene13_dyn_test_05.png`, `final_map_scene16_d_dyn_test_01.png`, `final_map_scene16_d_dyn_test_04.png`: the final map per sequence. Columns: GT depth with no decay, GT depth with oracle-k3, then the event map under none / fixed_2s / oracle_k3 / cfc_k3 / count_k3. Top row is 3D, bottom row is top-down x-y. Red = ghost, blue = current mover, grey = static, black = camera path.
- `build_scene13_dyn_test_05.gif`: top-down build-up over time (56 frames at 5 fps). Panels: GT depth with no decay, events with no decay, events with CfC-k3.

## Caveats

- **GT poses.** Every map uses Vicon poses, both for EMVS and for integration. This is an upper bound. Real use needs VIO or IMU poses, and EMVS is sensitive to pose error.
- **Three short sequences** (2.4–3.5 s each, 56–79 map updates). The pipeline is deterministic, so there are no seeds. One CfC seed (s0) was used. The other seeds have the same round-1 AUC spread (±0.013), and the CfC fires so rarely that seed choice will not change the conclusion.
- **The CfC was trained on the round-1 split** (imo train, normal light). The low-light sequences are out of distribution for it, and for the count threshold.
- **Moving-camera speeds here are handheld (travel 0.4–0.6 m per sequence, peaks around 0.7 m/s), far below drone speeds.**
- EMVS events are capped at 300k per window (A2 used 1M). This trades some accuracy for speed. Density matches A2 (1.9% on scene13_05).
- The ghost flag and the oracle use the same dilated GT mask, so the oracle is trivially good on that metric (A1's caveat). The ghost metric also counts mover voxels that are occluded or out of view.
- The event map's unseen static recall is measured on its own static hits, not on the GT scene. It is not comparable in absolute terms with the GT-map number.
- The classifier is scored only on patches with ≥ 20 GT-labelled events. All other patches count as static. This favours the classifiers, and they still do nothing.
- The tune stage and the per-sequence counts were run once. The emvs log `emvs.log` covers the 30 Hz run only. An earlier 10 Hz pass gave the same ranking (oracle-k3 barely triggered at 10 Hz, which is why the rate was raised to 30 Hz).
