# G1: per-pixel mover segmentation with a temporal memory layer, plugged into the map

A small recurrent U-Net labels every half-res event pixel as "moving right now" or static. Its output drives voxel decay in the map from `results/sim`. Everything below is test-set (eval) numbers, with every choice made on val. Full tables are in `tables.md`. Run-level numbers are in `metrics.json`, `runs/*.json` and `map/*.json`.

## Verdicts

1. **Per-pixel vs the patch cap and fixed decay in the map: it beats the old patch classifier and removes more ghosts than fixed decay, but it costs more static map, and it does not reach the perfect-patch cap.**
   - On eval, the learned net (w5/w10, val-picked rule) removes 39–46% of ghosts on eval_0 and 37–48% on eval_1. Fixed 2 s decay removes 29% / 38%, and the old 20 px CfC patch classifier removes 10% / 40%.
   - The price is 1.7–3.4 points of unseen static recall, against 1.1–1.2 for fixed decay. That is above the 2-point budget the rule was picked under on val. On the equal-weight score (static recall minus ghost ratio), fixed decay (−0.010) still beats every learned arm (−0.018 to −0.025).
   - Perfect 20 px patches reach 78% / 60% with k3. Oracle event pixels at w5 reach 97% / 97%. So the representation lifts the patch cap a lot, but the learned net captures about half of the oracle's gain.
   - On the slow control (slow_0) the old patch classifier wins: 62% vs 23–44%.
2. **Best window: 10 ms (val pick), with 5 ms tied.**
   - Mean val ghost removal: w10 0.350, w5 0.343, w20 0.275, count variant 0.178, w50 0.159.
   - On eval, w5 is a hair ahead (GRU 46% / 48%).
   - For segmentation, fast movers favour w5–w10 (v2e-fast recall@2% FA 0.24–0.30, falling to 0.18–0.19 at w50). Slow movers favour w20.
   - The fixed-count variant (median Δt ≈ 10 ms) is clearly worse on fast movers (recall@2% 0.09–0.13).
3. **k3 comes back at short windows: yes, for the learned net.**
   - The val pick is k3 at P ≥ 0.05–0.07 in 22 of 24 w5/w10 runs (two CfC w10 runs pick looks@0.03).
   - Single-hit decay with the learned net removes only 6–29% on eval, because no single-hit threshold meets the static budget, so many runs pick "none".
   - With perfect flags, single-hit is best and k3 costs 10–25 points (event oracle w5: 97% → 87% / 73%). k3 is a noise filter: it pays off exactly when the per-pixel flags are noisy, which they are.
   - "looks" (k = 3 separate prediction windows) sits between single and k3.
4. **H1 (CfC vs ConvGRU vs no recurrence at fine timing): no difference.**
   - At every window and on the count variant, all Welch p > 0.1 on AP, recall@2% FA and IoU (5 seeds at w10, 3 elsewhere).
   - Seed-bootstrap CIs straddle zero except two small ones:
     - ConvGRU − FF AP at w5: +0.021, CI [+0.003, +0.036], Welch p = 0.16;
     - CfC below GRU in recall@2% on the count variant: −0.019, CI [−0.037, −0.002], p = 0.16.
   - Under 50% and 90% test-time event drop at w10, the three arms degrade identically. At 90% drop: AUC ~0.76, recall@2% 0.06–0.07.
   - The feed-forward control is level with or ahead of both memory cells at w10. The temporal memory layer is not earning its keep on this data. Its inputs already carry timing through the latest-timestamp and mean-timestamp surfaces, which is the most likely reason.
5. **Transfer to real data: fails.**
   - EVIMO2 moving-eval (moving-now labels): event-pixel AUC 0.59, IoU 0.10 at the sim-val threshold. The literature reports 0.6–0.85, but those methods train on EVIMO2 and score masks differently (see caveats), so this is not a like-for-like gap; it is still far off.
   - M3ED fast_flight_1: at the threshold that gives 2% FA on sim val, 54–57% of static event pixels are flagged even after matching event rate (68–69% raw). The car/person candidate pixels score lower than static (AUC 0.36–0.41).
   - The sim-trained net is not usable on real cameras without real-data training or fine-tuning.

## Design

- **Input** per window, at half res 320×240 (bin 2): log1p positive counts, log1p negative counts, the latest-timestamp surface and the mean-timestamp surface, both normalised to the window. Four global channels are broadcast at the bottleneck: IMU rotational flow terms (fx·ωy·Δt, fy·ωx·Δt, ωz·Δt) and Δt itself.
- **Network** (`src/liquidmap/pixelnet.py`): a 3-level U-Net with 16/32/48 channels, conv3x3+ReLU blocks and no normalisation (GroupNorm cost 55% more time for nothing). The bottleneck cell is one of:
  - ConvGRU, 280,481 params;
  - closed-form ConvCfC, with gate σ(−a·Δt + b) and Δt the true window length in 10 ms units, 279,782 params;
  - a feed-forward block, 280,529 params.
  The three are matched within 0.3%. The self-check runs with `PYTHONPATH=src .venv/Scripts/python src/liquidmap/pixelnet.py`.
- **Labels: "moving right now".** An event is a mover if its object moved ≥ 2 px (object-independent image motion) over the 50 ms centred on the nearest 100 Hz GT frame. Parked or paused objects are static. A pixel is a mover if ≥ 50% of its labelled events are movers. Pixels with no events are ignored.
- **Loss**: BCE + Dice on event pixels only.
- **Training**:
  - clips of 16 windows, with the first 4 as burn-in excluded from the loss; batch 4 clips; AdamW with OneCycle, lr 2e-3, 800 steps; AMP fp16 on CUDA;
  - 4 val evaluations per run, keeping the checkpoint with the best val AP;
  - inference is causal: chunked clips with stride 12 and a carried state.
- **Data**:
  - train on v2e sim train, because v2e is the more realistic simulator (pixel noise, bandwidth);
  - use v2e val for checkpoint selection, segmentation thresholds and the map rule;
  - score once on eval for both simulators: v2e eval_0/eval_1/slow_0 and in-house eval_0/eval_1/slow_0, split fast (eval_*) vs slow (slow_0).
  - The event-count variant uses n = 267,472 events per window, the median count at Δt = 10 ms on train.
- **Seeds**: 3 per arm per window, 5 per arm at the best window (w10). That is 51 runs.
- **Compute** (laptop GPU, data preloaded to the GPU):
  - per run, 235 s of training (data wait 2.1 s = 0.9%, GPU compute 228.7 s = 97.3%, val 4.3 s = 1.8%) plus ~12 s of prediction;
  - GPU utilisation 70–100% while training (`logs/gpu_speedtest.csv`);
  - the cache is 67 GB on `D:/datasets/liquidmap_cache/pixel/`, and checkpoints (*.pt) are gitignored.

## Map protocol

This is the same setup as `results/sim`: GT depth and poses, 0.1 m voxels, A1 metrics. The headline is ghosts per current-mover voxel, and the cost is unseen static recall. A voxel is flagged when:

- learned P ≥ thr and there is an event within 1 half-res px, at lattice points; or
- for the event oracle, the per-pixel label Y = 1.

Rules:

- single-hit: one flag clears the voxel.
- k3: 3 flags within 0.25 s.
- looks (kN): 3 flags from 3 different prediction windows within 0.25 s.

Comparators:

- no decay;
- fixed decay at 0.25–8 s;
- oracle pixel (GT mask);
- perfect 20 px patches, computed on the same lattice;
- the old sim_v2e CfC patch classifier (20 px / 50 ms), 5 seeds;
- event oracles per window.

**Selection (val_0 only, per run):** take the rule and threshold with maximum ghost removal subject to unseen static recall ≥ no-decay − 2 points. Fixed decay was picked the same way (it picks 2 s, the same as results/sim). Equal-weight Δ is reported alongside.

## Key tables (eval)

Segmentation, v2e fast movers, event pixels. Columns: AP; AUC; recall at 2% FA; recall at 5% FA; IoU at the val-F1 threshold. Each cell is mean ± seed std.

| arm | w5 (3 seeds) | w10 (5 seeds) | w20 (3) | w50 (3) | count n (3) |
|---|---|---|---|---|---|
| ConvGRU | .097/.878/.297/.474/.068 | .076/.876/.258/.447/.040 | .092/.874/.269/.441/.030 | .045/.818/.192/.308/.024 | .048/.833/.107/.287/.035 |
| ConvCfC | .076/.851/.238/.412/.058 | .071/.865/.239/.426/.043 | .069/.867/.241/.398/.029 | .048/.832/.183/.308/.019 | .044/.827/.088/.264/.033 |
| no recurrence | .076/.862/.236/.427/.061 | .095/.875/.281/.464/.045 | .076/.867/.262/.415/.028 | .053/.833/.194/.321/.020 | .053/.824/.131/.291/.036 |

Movers are 1–3% of event pixels in the fast sequences, so AP and IoU are low even at AUC 0.87. IoU falls with window length partly because longer windows fire more static pixels per window. For fast movers, all-pixel IoU is within 0.003 of event-pixel IoU (`tables.md`).

Map, eval. Columns: ghosts removed vs no decay / static drop (points) / ghosts per mover. Learned rows are mean ± seed std with the val-picked rule.

| decay | eval_0 | eval_1 | slow_0 | equal-wt Δ (eval) |
|---|---|---|---|---|
| no decay | 0% / 0 / 1.108 | 0% / 0 / 4.055 | 0% / 0 / 0.129 | 0 |
| fixed 2 s (val pick) | 29% / +1.1 / 0.785 | 38% / +1.2 / 2.517 | 15% / +0.8 | −0.010 |
| oracle pixel single / k3 | 100% / 95% | 100% / 75% | 100% / 91% | +0.004 / +0.003 |
| perfect 20 px patches single / k3 | 95% / 78% | 84% / 60% | 86% / 80% | +0.002 / +0.003 |
| event oracle w5 single / k3 | 97% / 87% | 97% / 73% | 97% / 88% | −0.001 / +0.002 |
| old patch classifier (5 seeds) | 10% ± 4 / +1.2 | 40% ± 17 / +3.3 | 62% ± 10 / +1.2 | −0.022 |
| ConvGRU w5 | 46% ± 2 / +1.7 | 48% ± 2 / +2.4 | 39% ± 10 / +0.3 | −0.019 |
| no recurrence w5 | 46% ± 5 / +1.6 | 44% ± 2 / +2.3 | — | −0.018 |
| ConvGRU w10 | 41% ± 2 / +1.8 | 38% ± 4 / +3.4 | 23% ± 10 / +0.1 | −0.025 |
| ConvCfC w10 | 39% ± 4 / +1.8 | 37% ± 5 / +3.1 | 24% ± 15 / +0.1 | −0.023 |
| no recurrence w10 | 44% ± 5 / +1.9 | 41% ± 9 / +3.2 | 35% ± 14 / +0.2 | −0.024 |
| ConvGRU w50 | 14% ± 8 / +1.5 | 32% ± 1 / +2.1 | 42% ± 6 / +0.6 | −0.017 |

Event drop at w10 (v2e fast, recall@2% FA): 0% drop 0.24–0.28, 50% drop 0.21–0.23, 90% drop 0.06–0.07, the same for all three arms. The count variant at 90% drop falls to AUC 0.52.

Transfer (w10, 5 seeds per arm, no retraining):

| | ConvGRU | ConvCfC | no recurrence |
|---|---|---|---|
| EVIMO2 event-pixel AUC | 0.597 ± 0.014 | 0.587 ± 0.021 | 0.586 ± 0.012 |
| EVIMO2 IoU at sim-val thr | 0.100 | 0.096 | 0.096 |
| EVIMO2 patch within-window AUC | 0.626 | 0.635 | 0.633 |
| M3ED static FA at sim-val 2% thr, rate-matched (raw) | 0.535 (0.679) | 0.549 (0.662) | 0.571 (0.688) |

## Figure

![figure](figure.png)

The figure is eval_0 at t = 1.6 s:

- Top row: the w10 event counts, the GT per-pixel label, and ff_w10_s1 at its val threshold (green = hit, orange = false alarm, red = miss).
- Bottom row: map slices for no decay (1.11 ghosts per mover voxel), oracle pixel k3 (0.06) and the learned k3 rule (0.56), with unseen static recall 0.840 / 0.839 / 0.822.

## Commands

```sh
export PYTHONPATH=src; PY=.venv/Scripts/python
$PY src/liquidmap/pixelnet.py                          # self-check
$PY scripts/pixel_train.py build                       # window caches (all tags, both sims)
sh scripts/pixel_sweep.sh "0 1 2" "w10 w5 w20 w50 n" "gru cfc ff"
sh scripts/pixel_sweep.sh "3 4" "w10" "gru cfc ff"     # (scripts/pixel_chain.sh runs both)
$PY scripts/pixel_train.py predict <run> --drop 0.5 --seqs v2e:eval_0,v2e:eval_1   # also 0.9
$PY scripts/pixel_eval.py seg --drops 0,50,90
$PY scripts/pixel_eval.py geom
$PY scripts/pixel_eval.py mapval --workers 3
$PY scripts/pixel_eval.py mapeval --workers 3          # add --names slow_0 for the control
$PY scripts/pixel_eval.py buildtransfer
$PY scripts/pixel_eval.py transfer --tag w10
$PY scripts/pixel_eval.py figure
$PY scripts/pixel_eval.py report                       # writes tables.md, metrics.json
```

`scripts/pixel_post.sh` loops seg → mapval → mapeval while training runs, until `results/pixel/STOP_POST` exists.

## Caveats

- **The static budget does not hold on eval.** Rules were picked for ≤ 2 points of static loss on val_0. On eval_1 the learned picks lose 2.3–3.4 points. The val scene has fewer and slower movers, so the threshold is optimistic there.
- **Pixel counts differ across windows.** A 50 ms window has more event pixels (more static ones) than a 5 ms window. Event-pixel IoU/F1 are therefore not on an identical denominator across windows. Recall at fixed FA and the map numbers are comparable.
- **kN definition.** "looks" here means 3 flags from 3 distinct prediction windows within 0.25 s, not N camera views of a voxel.
- **The count variant under drop is approximated.** For drop d it takes n/(1−d) raw events, then thins them. The window keeps its undropped time span, unlike a deployed count trigger.
- **The perfect-patch row is computed on the flag lattice**, not with the original patch pipeline. The old classifier row does use the original pipeline (`sim_eval`).
- **EVIMO2 protocol differs from the literature.** Our numbers are zero-shot from sim, use moving-now labels (paused objects are static), and score per event pixel at half res. Published 0.6–0.85 IoUs come from methods trained on EVIMO2 with their own mask conventions.
- **M3ED has no mover GT.** Car/person pixels are treated as "candidates", not as movers, and everything else as static. The static FA rate is the trustworthy number.
- **Selection.** Checkpoints were picked on val AP, segmentation thresholds on val F1 / val FA, and the map rule on val_0 from a fixed grid (P ∈ {0.01 … 0.2}). Eval was scored once.
- **Training budget.** 800 steps per run (~4 min) is short. Longer training might separate the arms; this was not tested.
