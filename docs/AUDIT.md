# Design-choice audit (2026-12-28)

Written by Claude from a read-only pass over README, docs/, every `results/*/README.md`, `src/liquidmap/*.py`,
`scripts/*.py` and `scripts/sim/*`. Nothing was rerun. The G1 files (`pixelnet.py`, `scripts/pixel_*`,
`results/pixel/`) were not read or touched.

**Origin codes:** **INH** inherited (prior work or a library default) · **TR** chosen on train/validation ·
**EVAL** chosen on, or after looking at, the eval split (flagged) · **ARB** arbitrary, fixed a priori.
**Risk** = how much the headline conclusions could move if the choice is wrong.

Headline conclusions at stake:
- (H-map) Classifier-driven decay does not beat no/fixed decay.
- (H-cls) No classifier gets near ~50% mover recall at ≤ 2% FPR.
- (H1) CfC ≥ GRU, but no drop robustness.
- (H-speed) At speed the bottleneck is recall, and EVIMO2 models collapse.

## 1. Inventory, sorted by risk

### High

| # | Choice | Value, where | Origin | Evidence | Why it matters | Cheap test |
|---|---|---|---|---|---|---|
| 1 | **k3 decay rule** (k = 3 consecutive mover hits, each ≤ 0.25 s apart) | `scripts/grid_noisy_oracle.py:43` (`K_WINDOW`), `:73`, `:99`; reused in event_grid, phase1_now, sim_eval, m3ed_eval | **EVAL**. The variants were swept on eval only (`main_variants`, `:320`). The README admits it | Wins on eval (FA tolerance 4.0%). It fails at 10 Hz/4 m/s on M3ED (oracle-k3 removes ~0 ghosts) | Every "classifier doesn't help the map" result runs through k3. The "≥ 50% recall at ≤ 2% FPR" target also comes from it | Rerun `--variants` on the **train** split (add a `--split` flag) with k ∈ {1,2,3,4} × K_WINDOW ∈ {0.1,0.25,0.5} s. CPU, ~15 min |
| 2 | **"≥ 50% patch recall at ≤ 2% patch FPR" target** | Coordinator rule, stated in `results/phase1_lowfpr`, `phase1_now`, `sim` | **ARB** (proxy from #1; patch vs pixel mismatch acknowledged) | Contradicted by sim: 50% patch recall removes only 16% of ghosts | Round 3, D1, E2 and F1 were all scored against it | Map-in-the-loop: sweep a synthetic patch classifier (recall × FPR grid) on the EVIMO2 GT map, as `sim_eval.py` PATCH_SWEEP does. Read off the real iso-objective curve. CPU, ~10 min |
| 3 | **Map objective** = unseen static recall − ghost ratio, equal weight; ghost ratio divided by **all** occupied voxels | `scripts/grid_noisy_oracle.py:500`; `gt_grid.py:118` | **ARB** | The whole available gain is 0.038, so 0.01 shifts flip verdicts. Sim notes the ratio is scene-size dependent | Decides "beats fixed decay" everywhere | Recompute every stored row with (a) ghosts per current-mover voxel and (b) weights 0.5/2/5 on ghost. Zero compute, from the metrics.json files. CPU, < 30 min of scripting |
| 4 | **Binary thresholded patch flags into the map** (no probabilities) | `event_grid.py:187–199`, `sim_eval.py patch_flags`, `m3ed_eval.py:415` | **ARB** | Untested. ema0.3 used binary labels, not probabilities | A calibrated per-voxel dynamic log-odds could use a 0.67-AUC score where a 2%-FPR threshold cannot | Feed saved `score/00/*` probabilities (Platt-calibrated on val) into a per-voxel log-odds "dynamic" state with hysteresis. Rerun `event_grid.py v2` and `phase1_now.py map`. CPU, ~1 h incl. code |
| 5 | **Balanced (sequence, class) sampling** | `phase1_train_v2.py:99–101` (also `phase1_lowfpr`, `phase1_now`, `sim_eval`) | **TR** (beat uniform+pos_weight on val, 2 seeds) | phase1_now: 17 positives of scene16_d_02 get the same mass as 10,782; best epoch 0–4 | Learned-model AUCs and recall@2% could all be undertrained or overfit | Class-only balance vs (seq,class) vs (seq,class) with weight cap 10×. GPU, ~25 min per arm × 2 |
| 6 | **Early stopping on one validation sequence**, patience 8 | `phase1_train_v2.py:29`, `:126`; `phase1_now.py:234` | **TR** | Best epoch 0–4 (CfC), 0–13 (GRU). Round 1 val AUC didn't track eval | Checkpoint choice ≈ noise. H1 gaps (0.01–0.03) are the same size | Leave-one-sequence-out over moving-train (6 folds), or fixed epoch count. GPU, ~1 h |
| 7 | **Statistical unit = seed** (Welch t, seed bootstrap) | `phase1_train_v2.py:274–298`, `phase1_now.py welch` | **ARB** | 3 eval sequences, 191 mixed windows; READMEs say sequence variance is likely larger | H1 "CI excludes zero" (README headline) may not survive | Cluster bootstrap over windows (and over sequences) on saved scores. CPU, ~20 min |
| 8 | **Patch eligibility uses GT labels** (≥ 20 *labelled* events), unscored patches count as static in the map | `phase1_baselines.py:88`, `phase1_data.py:141`, `event_grid.py:117–143`, sim and m3ed maps | **INH** (PLAN unit) | Acknowledged leak "that favours the classifiers" | A deployed classifier scores every patch, so more false alarms. H-map gets worse, H-cls FPR is understated | Score every patch with ≥ 20 *seen* events (model inference only), recount FPR. CPU, ~30 min |
| 9 | **Sim geometry and movers**: textured boxes, 1.6 m clearance corridor, 4–8 m/s | `scripts/sim/scene.py:21–30` | **ARB** | M3ED: at drone speed the median translational image motion is 2.7 px/50 ms, *below* EVIMO2's 6.8, because the scene is far away | "Speed breaks transfer" (H-speed) may be a near-field artefact of the sim arena | Compute px/50 ms (trans, rot) for the sim sequences with `m3ed_eval.speed`'s formula. Compare with M3ED/EVIMO2. CPU, ~10 min |
| 10 | **Mover definition**: object travels > 5 cm over the whole sequence | `src/liquidmap/evimo.py:96` | **INH**-ish (loader author) | flow_residual: 65% of protocol movers move < 2 px in their window | Already reframed by "moving now". All round 1–3 numbers sit on the old labels | Done (D1). Remaining: report both in README, retire old-label numbers |

### Medium

| # | Choice | Value, where | Origin | Evidence | Why it matters | Cheap test |
|---|---|---|---|---|---|---|
| 11 | "Moving now" threshold | 2 px per window, `moving_now.py:17` | **ARB** (frozen) | Survival 7–86% per sequence; Vicon noise ≈ 1 px | A pixel threshold is a depth-dependent speed threshold. It sets the positive set | `now_labels` at 1/2/4/8 px from cached `indep_px`; rerun `phase1_now.py rescore`. CPU, ~10 min |
| 12 | Within-window AUC = unweighted mean over windows with both classes | `phase1_train_v2.py:83–90` | **EVAL-informed** (added in round 2 after the pooled-AUC confound appeared on eval) | Removes between-sequence effects | Never sees false alarms in mover-free windows, which is exactly what deletes map memory. Unweighted, so a 1-mover window counts like a 50-mover one | Recompute patch-weighted, plus a "pooled with per-window FPR" metric. Zero training. CPU, ~10 min |
| 13 | Moving-eval split: 3 sequences (2 low-light) by speed ≥ 0.14 m/s or rot ≥ 0.14 rad/s | `phase1_data_v2.py:31–36`, PLAN round 2 | **EVAL** (protocol redesigned after round-1 eval results; selection used eval GT poses) | One sequence (scene16_d_01) has 52% movers | All round 2–3 claims rest on 42k patches from 3 sequences | Cross-validate across all 10 moving sequences (train+eval) as a robustness check, not a headline. GPU, ~2 h |
| 14 | 20 px patch, 50 ms window (Phase 1 unit) | `phase1_baselines.py:29`, `phase1_data.py:27` | **ARB** (PLAN) | A6: perfect 20 px patches already cost ≈ 2% pixel FA. Sim: perfect patch recall caps ghost removal at 61–66% | Caps both classifier and map | G1 (per-pixel) covers this. Also test 25/100 ms windows on the patch model. Cache build CPU ~20 min per setting, train GPU ~25 min |
| 15 | IMU-only (rotation) ego-motion input | `phase1_data.py:5–9` features 5–9, ctx 2–4,7 | **ARB** | No-context ablation −0.05 AUC, but `imu_resid` alone flips sign between splits | Translation ego-flow needs depth; at drone speed near-field translation dominates | Ablate gyro features (zero them) and add GT 6-DoF ego-flow as a privileged input. GPU, ~30 min per arm |
| 16 | Drop-training: one drop rate per sample, **fixed per seed** | `phase1_train_v2.py:39–48`, `phase1_lowfpr.py:203` | **ARB** | — | Each sample only ever seen at one rate (weak augmentation). H1 drop curves depend on it | Resample the rate each epoch (needs all-rate caches, which exist). GPU, ~25 min per arm pair |
| 17 | Model size ~5k params, CfC hidden 26 + backbone 32, GRU hidden 31; matched-parameter rule | `phase1_train_v2.py:32`, `phase1_models.py:44,60` | **INH** (cfc_dronetracking) | Never swept | A capacity-limited pair can tie for the wrong reason (H1) | 5k / 20k / 80k, both families. GPU, ~1 h |
| 18 | LR 1e-3, batch 256, 100 steps × ≤ 40 epochs, grad clip 1.0 | `phase1_now.py:234`, `phase1_train_v2.py:118` | **TR** (4 configs, 2 seeds) | Best epoch 0–4 suggests LR or sampling problems | Undertrained models understate H-cls | LR {3e-4, 1e-3, 3e-3} × fixed 20 epochs. GPU, ~45 min |
| 19 | Model selection metric: val within-window AUC (rounds 2, D1) vs val recall@2% (round 3) | `phase1_train_v2.py:126`, `phase1_lowfpr.py:224` | **TR** | Round 3: switching it fixed calibration, not separation | Changes the operating point the map sees | Already partly tested; repeat on now-labels. GPU, ~25 min |
| 20 | Threshold = 2% static-patch FPR on the val sequence | `event_grid.py:58`, `:426`; `sim_eval.py:357`; `m3ed_eval.py:32` | **ARB** (from #1/#2) | Val→eval FPR transfer off 0.4%→5% | k3 never triggers at the strict point; that drives H-map | Sweep the threshold 1–20% through the map (event_grid v2 extra arms). CPU, ~15 min |
| 21 | Voxel size: 3 cm EVIMO2, 10 cm sim, 0.5 m M3ED | `gt_grid.py:19`, `sim_eval.py:356`, `m3ed_eval.py:398` | **ARB** | Sim README: 10 cm makes FA tolerance > 10% vs 3–4% at 3 cm. M3ED: 0.5 m mixes car and ground | FA tolerance and ghost ratio are not comparable across datasets | EVIMO2 at 2/3/5 cm; sim at 5/10/20 cm; FA sweep at each. CPU, ~30 min |
| 22 | Carving stops one voxel short of the surface; near 0.1 m; step voxel/2 | `grid.py:97`, `:118` | **ARB** | A1: most surviving ghosts sit at the support surface, never carved (not quantified) | The no-decay ghost count, and so the size of the prize, may be an artefact | Carve to surface − 0.5 voxel, and to surface. `gt_grid.py` configs. CPU, ~10 min |
| 23 | Ghost metric: 1-voxel dilation; occluded or out-of-view movers count as ghosts | `grid.py:140–150`, `gt_grid.py:79` | **ARB** | Acknowledged | Remembering a parked or occluded object is penalised (M3ED: "ghosts are mostly correct memory") | Dilation 0/1/2, plus a "visible-and-carvable" ghost variant using `in_view`. CPU, ~10 min |
| 24 | Static recall window 3 s | `grid.py:140` | **ARB** | — | At speed, 3 s spans the whole local map | 1/3/10 s. CPU, ~10 min |
| 25 | Fixed-decay pick `fixed_2s` used as the "fixed" baseline downstream | `gt_grid.py:181`, objective `:118` uses **static_recall**, not unseen | **TR**, but under a different objective than everything after A1 | Under unseen − ghost, the best fixed setting is *none* (A6) | The "fixed decay" rows in event_grid, sim and m3ed use a pick made under another objective | Re-pick from `results/grid/metrics.json` with the unseen objective. Zero compute |
| 26 | Oracle mover half-life 0.02 s (= delete) | `grid_noisy_oracle.py:24` | **TR**, at the edge of the sweep | — | Hard deletion is why false alarms are so costly | Covered by #1's sweep (hl ∈ {0.02, 0.1, 0.25} × k) on train |
| 27 | Map update rate: 30 Hz EVIMO2, 33 Hz sim, 10 Hz M3ED; metrics at 10 Hz | `gt_grid.py:21–22`, `sim_eval.py:356`, M3ED GT rate | **INH** (data rate) / ARB | k3 needs ≥ 3 hits within 0.75 s; M3ED shows it breaks at 10 Hz | k3 numbers don't transfer across rates | Frame step 1/2/4 on EVIMO2 × k. CPU, ~15 min |
| 28 | Log-odds +0.85 / −0.4, clamp [−2, 3.5], occupied L > 0.4 | `grid.py:22` | **INH**: OctoMap defaults (p_hit 0.7, p_miss 0.4, clamps 0.12/0.97). l_occ 0.4 ARB | event_grid tune: weight 0.25 raises F1 but wipes memory | Sparse EMVS needs asymmetric carving, which is untested | l_miss {−0.4, −0.2, −0.1} on the event map; l_occ {0.2, 0.4, 0.85}. `event_grid.py tune`. CPU, ~10 min |
| 29 | Depth source: GT (A1, A6, sim, M3ED) vs EMVS (event_grid only), GT poses everywhere | — | **ARB** (staging) | Event map ghost ratio 0.21 vs 0.13 on GT depth | All FA-tolerance numbers are GT-depth numbers | Rerun A6's FA sweep on the EMVS map (event_grid + NoisyOracleGrid). CPU, ~20 min |
| 30 | Patch-oracle label = ≥ 50% of *valid-depth pixels* pooled over the window | `grid_noisy_oracle.py:364–374`, `sim_eval.py` plab | **ARB** | Differs from the classifier's event-weighted patch label | "Perfect patch classifier" rows model a different classifier | Recompute the patch oracle from per-event labels. CPU, ~10 min |
| 31 | Sim event noise 0.2 Hz/px (in-house), 1 Hz shot + 0.1 Hz leak (v2e) | `to_events.py:34`, `to_events_v2e.py:41` | **ARB** / v2e default | flow_residual: EVIMO2 static false alarms are noise events | Low noise makes sim FPR optimistic | v2e "noisy" preset (5 Hz shot, 30 Hz cutoff) on eval_0/1 only, score the saved models. CPU convert ~20 min (GPU optional) + scoring |
| 32 | EMVS extraction C=30, k=21, median 5; density floor 2% | `event_grid.py:56`, `emvs_eval.py:41–42` | **TR**, after a mild **EVAL** peek (floor lowered 5%→2% after looking at eval) | Documented | Sets event-map density 1.9% / 0.2% | C ∈ {10, 20, 30} on the event map. `event_grid.py emvs` + map. CPU, ~20 min |
| 33 | Context feature constants: +30 px/s regulariser, REF_MIN 3, CAP 300, flow grid ±600 px/s step 150 | `phase1_data_v2.py:46–49`, `:99–100` | **ARB** / INH (A3) | — | Context features are what lift AUC from 0.61 to 0.67 | Feature importance by permutation on saved models (CPU, ~15 min). Rebuilding with new constants needs a cache rebuild + GPU |

### Low

| # | Choice | Value, where | Origin | Evidence | Note / test |
|---|---|---|---|---|---|
| 34 | R_CI (≈ 180° about z) | `phase1_baselines.py:34` | **TR** (Procrustes on 1,211 train pairs) | Residual 0.07 vs 1.31 rad/s; an independent Kabsch fit agrees | Fitted on imo only. Refit on imo_ll train; CPU, 5 min |
| 35 | IMU_DT −25 ms | `phase1_baselines.py:39` | **TR** (two independent methods) | Both peak at −25 ms | M3ED applies no lag (`m3ed_eval.py`, justified by correlation without a lag check). Cross-correlate M3ED gyro vs GT; CPU, 5 min |
| 36 | Label match window 25 ms (nearest GT frame) | `evimo.py:138` | **ARB** | Masks at 60 Hz, so ≤ 8 ms except at Vicon dropouts | Fast movers' edge events can mislabel by a few px. Count labels > 8.4 ms away; CPU, 5 min |
| 37 | Nearest-frame labelling in sim and v2e | `to_events.py:103`, `to_events_v2e.py:24` | **ARB** | 500 Hz render, so ≤ 1 ms | v2e spreads timestamps evenly (dt/N), so label/time mismatch ≤ 1 frame |
| 38 | Patch label rule ≥ 50% movers, ≥ 20 labelled events | `phase1_baselines.py:29`, `:89` | **INH** (PLAN) | — | 30/70% thresholds as a sensitivity check from cached per-event counts. CPU, 10 min |
| 39 | Contrast threshold 0.2, σ 0.03, jitter 0.01, min 0.08 | `to_events.py:33` | **ARB** (typical ESIM/v2e values) | v2e rerun gave the same conclusions | — |
| 40 | Refractory 0.3 ms (bucketed) | `to_events.py:34` | **ARB** | Bucket approximation documented | — |
| 41 | v2e cutoff 200 Hz | `to_events_v2e.py:41` | **INH** (v2e) | Only acts on dark pixels at 500 Hz input | — |
| 42 | 500 Hz rendering | `scene.py:30` | **ARB** | ≤ 3 px/frame checked | — |
| 43 | Packet 8 events, ≤ 64 packets (512 events), even subsample above | `phase1_data.py:28`, `:73` | **INH** | — | Subsampling changes the gaps the CfC gate sees (M3ED patches hold 3,165 events). Matters for H1 on dense data |
| 44 | Velocity feature clip ±5 px/ms | `phase1_data.py:100–101` | **ARB** | — | — |
| 45 | Loss BCE (+ rank λ = 1, top 5% negatives) | `phase1_train_v2.py:108`, `phase1_lowfpr.py:215` | **TR** (λ on val seed 0) | Rank loss did not move recall | — |
| 46 | Train negatives capped at 12,000 per sequence (round 1) | `phase1_data.py:34` | **ARB** | Round 1 only | — |
| 47 | EMVS 100 planes, 0.2–3.0 m inverse depth, 2 ms pose slices | `emvs_eval.py:32`, `emvs.py:50` | **ARB**, range set from GT (0.24–2.2 m) | Synthetic test passes | Not used outside EVIMO2 |
| 48 | EMVS keyframes: every 0.5 s centred (A2) vs every 2nd GT frame trailing (B2); window 0.25/0.5(/1) s to reach a 5 cm baseline; skip < 2 cm or pose gap > 50 ms; cap 1M/300k events | `emvs_eval.py:33–38`, `event_grid.py:51–54` | **ARB** | Extraction was tuned on centred windows, then used on trailing ones | Overlapping trailing windows re-integrate the same events ~8–15×, which inflates hit counts |
| 49 | M3ED rate matching to 410 events per patch | `m3ed_eval.py:215–216` | **TR** (EVIMO2 val median) | Puts count back in range | — |

## 2. Architectural assumptions worth challenging

1. **Classify-then-map with a patch classifier.** The map only ever sees thresholded patch flags. A
   map-consistency test was never tried as a baseline: Dynablox-style "ever-free", or a free-space conflict where
   a voxel carved before is now hit. It needs no classifier, and A1 already computes `free_conflict`. **Test
   (Batch A):** a voxel hit inside space carved within the last N s gets flagged as a mover. Compare it with
   oracle-k3 on the GT and EMVS maps.
2. **Binary flags vs per-pixel probabilities.** k3 is a hand-built evidence accumulator for binary inputs. A
   per-voxel dynamic log-odds fed by calibrated probabilities is the principled version, and it can use a
   0.67-AUC ranker. ema0.3 failed because it decayed at rate p from a single false alarm, not because
   probabilities fail. See #4.
3. **Log-odds × 0.5^(dt/h) decay on wall-clock time.** At speed, what matters is whether a cell *should have been
   re-observed* and wasn't, not how many seconds passed. M3ED shows fixed decay deleting the static map behind the
   drone. Visibility-gated decay ("inview") was tried only as a gate on fast mover decay. **Test:** decay driven
   by missed expected observations (cell in frustum, in front of measured depth, not hit) instead of time.
4. **IMU-only ego-motion as an input to every model.** It compensates rotation only. The translational ego-flow
   needs depth, and that is what dominates the near field. flow_residual shows that even GT 6-DoF + GT depth
   residuals reach only 21% recall@2%, so the bigger missing piece may be **full-frame spatial context** (MAS and
   MBO are full-frame conv-recurrent nets), not better ego-motion. **Tests:** gyro-ablated arm; GT-ego-flow-input
   arm (privileged upper bound); a small full-frame conv baseline (G1 may answer part of this).
5. **Depth as an input.** Not used by the classifier. EMVS gives only 2% density (0.2% in low light), so depth
   would be sparse. Worth one privileged GT-depth arm to see whether depth is worth chasing at all.
6. **Absolute log count in the readout** (`phase1_models.py:40`). It breaks across sensors (M3ED needed rate
   matching). Replace it with window-relative count only.
7. **The ghost metric punishes correct memory.** Occluded or out-of-view movers count as ghosts, and on M3ED most
   "ghosts" were parked cars. A planner wants "occupied now" separated from "was occupied". The metric should
   score that split, not just deletion.
8. **CfC vs GRU as the organising question (H1).** Four rounds give a small, label- and simulator-dependent CfC
   edge with no drop-robustness pattern. Spend the GPU budget on recall at low FPR instead.

## 3. Bugs and inconsistencies

1. **event_grid uses old labels for now-trained models.** `event_grid.py:141` and `:198`: TPR/FPR at the
   reference frames use round-1 cache labels (`a[2]`). `:444` takes the "round-2 AUC" from the phase1_v2 cache's
   old labels. The thresholds at `:426` use old val labels too; the static set is identical, so they are OK.
   `results/phase1_now/map` shows these old-label columns for the now-trained arm. The heading at `:470` says
   "B1 {V2_ARM}" even when the runs come from phase1_now.
2. **Two definitions of "camera travel".** `phase1_data.py camera_travel_m` uses the max distance from the start;
   `gt_grid.py:88` and `event_grid.py:242` use path length. So the same eval sequences are listed as 0.22–0.37 m
   (phase1_v2) and 0.39–0.60 m (event_grid). PLAN's "travel > 0.4 m" subset is defined on the first.
3. **The A1 objective differs from everything downstream.** `gt_grid.py:118` uses static recall (including
   in-view); A6 onwards uses unseen recall. `fixed_2s` is still used as "fixed decay" downstream.
4. **Training defaults ≠ the recipe used.** The defaults in `phase1_train_v2.py:31` are lr 3e-3, 20 × 250 steps,
   patience 4. The results used `--balance --steps 100 --patience 8 --epochs 40 --lr 1e-3`. Running `train`
   without flags does not reproduce round 2. (`phase1_now.py:234` has a RECIPE dict; v2 does not.)
5. **The GT-label eligibility leak** (#8) is in every map that uses a classifier: event_grid, sim, m3ed.
6. **The README is stale.** The headline "CfC beats GRU, CI excludes zero" is round-2 old-label data;
   phase1_now's retrain is not significant. `docs/figures/summary.png` and the pipeline diagram
   (`make_demo.py:316`, "0.63 AUC, below event count 0.65") show round-1 numbers. The results table and the
   layout section omit phase1_now, flow_residual, sim, sim_v2e, m3ed, `moving_now.py`, `simdata.py` and `m3ed.py`.
7. **Stale docstring.** `phase1_baselines.py:12` says "use this, NOT seq.events (loader bug)", but
   `evimo.py:116–126` now does a plain searchsorted and is correct.
8. **`emvs.semi_dense` median-filters before masking** (`emvs.py:106`). Low-confidence depths leak into kept
   pixels. EMVS filters the masked map.
9. **NoisyOracleGrid's mcount never expires.** Once a cell reaches k (`grid_noisy_oracle.py:73`, `:99`) it decays
   until a static hit, however long ago the hits were. That may be intended, but it is undocumented.
10. **The now-oracle and the classifier use different windows.** The now-oracle in the k3 sweep uses ±25 ms
    centred windows; the classifier uses causal 50 ms windows (documented, but it biases the "perfect detector"
    row).
11. **M3ED applies no IMU lag** (`m3ed_eval.py`). It is justified by a correlation computed without a lag search.
12. **Possible label hole (hypothesis, unverified).** Hands or arms that move EVIMO2 objects are not
    Vicon-tracked, so their events would be labelled static. That would show up as "static" false alarms. Check
    by overlaying the top-2% false-alarm patches on the frames.

## 4. Prioritised test plan

### Batch A: CPU only, can run now (map and labels; no file of G1 touched)

In order:
1. **Zero-compute recomputes** from the stored metrics.json files (30 min of scripting): #3 objective
   weightings and ghosts per mover voxel; #25 fixed re-pick under the unseen objective; #12 patch-weighted
   within-window AUC and FPR in mover-free windows.
2. **Re-pick k3 on train** (#1, #26): `grid_noisy_oracle.py --variants` with a `--split train` flag;
   k ∈ {1,2,3,4} × K_WINDOW ∈ {0.1, 0.25, 0.5} × hl ∈ {0.02, 0.1}. ~15–25 min. **This is the protocol violation;
   fix it first.**
3. **Map-in-the-loop operating point** (#2): synthetic patch recall × FPR grid on the EVIMO2 GT map, at the
   train-picked rule. ~10 min.
4. **Cluster bootstrap for H1** (#7) on the saved scores of phase1_v2, phase1_now, sim and sim_v2e. ~20 min.
5. **Probability-driven dynamic log-odds** (#4, assumption 2) with saved scores, through `event_grid.py v2` and
   `phase1_now.py map`. ~1 h incl. code.
6. **Free-space-conflict (Dynablox-style) baseline** (assumption 1) on the GT and EMVS maps. ~1 h incl. code.
7. **Grid geometry sweeps:** carving (#22), voxel size (#21), dilation and recall window (#23, #24),
   update rate (#27), log-odds and l_occ (#28). `gt_grid.py` configs, ~10 min each.
8. **Labels:** moving-now 1/2/4/8 px rescore (#11), ~10 min. Score all ≥ 20-seen-event patches to remove the
   leak (#8), CPU inference, ~30 min. Patch oracle from event labels (#30), ~10 min. Label-hole overlay (bug 12),
   ~15 min.
9. **Sim vs real image motion** (#9): px/50 ms for the sim sequences against M3ED and EVIMO2. ~10 min.
10. **Small checks:** R_CI on imo_ll (#34), M3ED IMU lag (#35), label distance > 8 ms (#36), FA sweep on the
    EMVS map (#29), M3ED k sweep at 10 Hz (k ∈ {1,2}, K_WINDOW 0.3 s), ~4 min.
11. **Fix bugs 1–4 and 6–8** (labels in event_grid, one travel definition, recipe defaults, README). Ask the user
    before editing other workstreams' files.

Total ≈ one working day on CPU.

### Batch B: GPU, after G1 finishes (detector and training)

1. **Sampling** (#5): class-only vs (seq,class) vs capped. **LR and schedule** (#18): fixed-epoch training. **CV
   early stopping** (#6). Run these together on the now-labels CfC/GRU: 3 × 3 configs × 5 seeds ≈ 2–3 h.
2. **Capacity** (#17): 5k / 20k / 80k per family, 5 seeds, ~1 h.
3. **Inputs** (#15, assumptions 4–6): gyro-ablated, GT-ego-flow privileged, GT-depth privileged, no absolute
   count. ~2 h.
4. **Drop-training resampled per epoch** (#16), ~30 min.
5. **Window 25/100 ms** (#14): CPU cache rebuild, then GPU, ~1.5 h.
6. **Threshold sweep through the map** (#20) for every new arm. CPU after training.
7. **Compare with G1's per-pixel detector** on the same now-labels, the train-picked map rule and cluster
   bootstrap. Only then decide whether the patch model is retired.

### Batch C: needs new data or a decision from the user

1. **Decide what "mover" means for the map.** "Moving now" (D1), "can move" (class), or "inconsistent with the
   map". Parked cars and paused walkers make these disagree, and the ghost metric (assumption 7) depends on it.
2. **Decide the map objective weighting** (#3). What does the planner pay for a phantom wall vs a forgotten real
   one? This sets every break-even.
3. **Decide whether H1 (CfC vs GRU) stays a headline.** The evidence says demote it (assumption 8).
4. **Real fast data with mover labels:** E-MOTION drone sequences (drones as movers), SPECTRA or DSEC-MOS (cars),
   or an M3ED subset hand-labelled for actually moving cars and people. Several GB each; needs download approval.
5. **More realistic sim:** low-texture movers (people- and drone-like), more scene families, a noisy v2e preset.
   Needs Isaac Sim time (GPU).
6. **Non-GT poses** (VIO) for EMVS and the map. Every map result so far uses Vicon or LiDAR-inertial poses.
7. **A larger eval set:** accept cross-validation across all EVIMO2 moving sequences as a secondary protocol, or
   add EVIMO1.

## Related

- `docs/PLAN.md`: the protocol and common unit audited here.
- `results/grid_noise/README.md`: the source of k3 and of the eval-only variant sweep.
- `results/phase1_now/README.md`, `results/sim/README.md`, `results/m3ed/README.md`: where the operating-point
  target and k3 break down.
- `docs/NOVELTY.md`: C3 (classifier-driven decay) is the novel claim. Items #1–#4 decide whether it can be
  defended.
