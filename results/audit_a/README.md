# Audit batch A (CPU): map, labels and statistics re-checked

Workstream H2, 2026-12-28. Source: `docs/AUDIT.md` section 4, Batch A. Everything here ran on CPU
(`CUDA_VISIBLE_DEVICES=-1`), with no G1 file touched and at most 3 audit processes at a time. The one exception
lasted about a minute: a launch briefly ran 5 processes and was restarted with 1 worker.

**Protocol.** Every setting was chosen on train, or on the validation sequence for classifier thresholds. Eval
was scored once per final choice (`final_eval` for the rules, thresholds and baselines; `final_eval_lo` for the
log-odds pick). The old k3 rule had been chosen on eval. It is
re-picked here on train, and both rules are reported.

**Map objective** (the coordinator's decision). A mover is something **moving right now**: its current GT pose
has carried the voxel more than 2 voxels away. Parked or occluded objects stay in the map as obstacles and are
not ghosts. The decay rule's mover labels come from the "moving now" oracle (≥ 2 px of independent image motion
within ±25 ms) or from noisy versions of it. A setting is scored by its **ghost removal**, the share of no-decay "moved" ghosts it deletes,
`1 − ghost_moved_ratio / ghost_moved_ratio(no decay)`, using macro means over sequences. Selection is
**conservative**: take the most ghost removal subject to unseen-static recall (3 s window) dropping at most
2 pp below no decay. The static ×3 and equal-weight picks are reported alongside.

Code: `scripts/audit_a.py` (the map engine; `selfcheck` reproduces A1's and A6's eval numbers to the 4th decimal),
`scripts/audit_tasks.py` (one function per test), `scripts/audit_saved.py` (recomputes from saved metrics) and
`scripts/audit_report.py` (tables). Run any task with
`CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=src .venv/Scripts/python scripts/audit_a.py <task> [args]`. Caches are
in `D:/datasets/liquidmap_cache/audit/`.

---

## Optimised map setup

Each setting was chosen on train (classifier settings on the validation sequence) under the conservative
objective. Eval was scored once.

| setting | old setup | chosen on train | eval verdict |
|---|---|---|---|
| mover definition | GT object flagged as a mover | **moving now** (current pose has moved the voxel > 2 voxels) | coordinator's decision |
| decay rule, given mover labels | k3, 0.25 s window, hl 0.02 s (chosen on eval) | **k3, hl 0.25 s** (window inert) on EVIMO2; k2, hl 0.02 s on sim | kept |
| decay without mover labels | fixed 2 s | fixed 2 s | kept, but removes only 4% of moved ghosts on eval |
| mover source on real data | CfC at val 2% FPR | none of the classifier settings pass on EVIMO2 eval; **conflict2** (free-space conflict, n 10, park 0.5 s, k1/hl 0.02) is the best real source | conflict2 kept |
| carving / update rate / voxel | A1 / 30 Hz / 3 cm | A1 / 30 Hz / 3 cm (voxel size: sensitivity only) | kept |
| log-odds hit / miss / l_occ | 0.85 / −0.4 / 0.4 | 0.85 / −0.2 / 0.85 | **failed on eval** (no-decay map −1.8 pp, −8.6 pp on moving-eval): defaults stay |

Eval, scored once (moved-ghost removal / unseen-recall drop in pp; bold = over the 2 pp budget):

| | 8 EVIMO2 eval sequences | 3 moving-eval sequences | sim (eval_0, eval_1, slow_0) |
|---|---|---|---|
| fixed 2 s | 4% / 0.4 | 11% / 0.8 | 21% / 1.0 |
| old rule, "now" labels at 2% FA | 52% / 1.3 | 34% / **3.1** | – |
| **new rule, "now" labels at 2% FA** | 38% / 0.6 | 29% / 1.5 | – |
| old rule, "now" labels at 5% FA | 53% / **4.7** | 37% / **9.8** | 76% / 0.2 |
| new rule, "now" labels at 5% FA | 39% / **2.3** | 32% / **4.7** | 63% / 0.1 (sim-train rule k2/hl 0.02: 83% / 0.8) |
| old real pipeline: classifier at 2% FPR + old rule | – | 2% / 0.5 | 12% / 0.1 (sim GRU) |
| **new real pipeline: conflict2, no classifier** | 27% / 1.5 | 20% / 0.2 | 49% / 0.4 |

---

## Conclusions that changed

1. **The k3 decay rule was picked on eval. Re-picked on train, the half-life changes: k3 with hl 0.25 s, not
   0.02 s.** The old rule loses 3.3 pp of unseen recall on train at 5% FA, and 3.1 pp on moving-eval at 2% FA.
   The new one stays inside the 2 pp budget at 2% FA on both. On sim the train pick is k2/hl 0.02, so the rule
   depends on the dataset (section 2).
2. **"50% recall @ 2% FPR" was the wrong target.** On EVIMO2 train, a 50%/2% patch classifier removes at most
   10–13% of moved ghosts within budget, less than fixed 2 s decay (21%). It takes ≥ 25% recall at ≤ 1% patch
   FPR, or ≥ 90% recall at ≤ 10%, to beat fixed decay (section 3).
3. **A classifier-free free-space-conflict detector beats the learned classifier on the map, on eval.**
   EVIMO2 moving-eval: 20% removal at 0.2 pp, against ≤ 9% for every classifier setting, all of which either
   remove almost nothing or break the budget. Sim: 49% vs 39%. On EVIMO2 train it was worse than fixed decay,
   so the ranking is split-dependent (section 6).
4. **Probabilities do not rescue the EVIMO2 classifier.** The probabilistic map beats binary flags on the val
   sequence but loses 6.8 pp on eval, consistent with a calibration shift between val and eval. It does help on sim: 39% vs 27% for binary
   (section 5).
5. **The CfC > GRU edge on EVIMO2 is not robust.** No sequence-bootstrap CI excludes 0. Pair-weighting the
   within-window AUC flips phase1_now's drop-arm gap from +0.030 to −0.028 (sections 1, 4).
6. **The within-window AUC hides false alarms.** On EVIMO2 "now" labels, FPR in mover-free windows is about
   2.5× FPR in mixed windows, and the protocol metric never scores those windows (section 1).
7. **Fixed 2 s decay is nearly a no-op on EVIMO2 eval.** It removes 4% of moved ghosts (21% on train). The
   "fixed decay" baseline every later comparison used was close to "no decay" on eval (section 2).
8. **Sim speed is mostly rotation.** Sim fast has 5× M3ED's image motion, and rotation alone accounts for almost all of it (31.2 of 31.5 px). Also, sim movers
   move about 25× more per window than EVIMO2 movers (section 9).
9. **The −25 ms gyro lag is wrong for imo_ll.** It is 0 ms there, and imo_ll is 2 of the 3 moving-eval
   sequences (section 10).

Unchanged: fixed_2s is still the train pick under the conservative objective. The hands hypothesis (bug 12) is
not supported. The eligibility leak is immaterial on eval. M3ED's zero IMU lag is right.

---

## 1. Recomputations from saved metrics (item 1)

Command: `scripts/audit_saved.py objectives`, `wauc`. Full tables: [objectives.md](objectives.md), [wauc.md](wauc.md).

**#25: A1's fixed-decay pick, redone on train under other objectives.**

| objective | train pick | eval ghosts removed vs none | eval unseen recall |
|---|---|---|---|
| original (static recall incl. in-view − ghost) | fixed_2s | 3% | 0.798 |
| equal weight, unseen recall | fixed_4s | 1% | 0.801 |
| static ×3 | none | 0% | 0.802 |
| ghost ×5 | fixed_1s | 11% | 0.783 |
| conservative (≤ 2 pp loss) | fixed_2s | 3% | 0.798 |

Verdict: under the conservative objective, fixed_2s survives as "the fixed decay". Under every other weighting
the pick moves, and on eval no fixed setting removes more than 11% of ghosts.

**#3: A6's noisy-oracle verdicts per objective (eval, saved metrics).** Under ghost ×2 or ×5, the perfect patch
detector with the base rule beats fixed decay at FA 2%. Under equal weight, static ×3 and conservative it does not.
Under the conservative objective, the old k3 rule's false-alarm tolerance is 2.0% (4.0% under equal weight).
On the event_grid and phase1_now maps, no learned-classifier row beats none or fixed under any objective.
oracle_k3 costs 6 pp of unseen recall on the GT map (event_grid's 7 px dilated oracle), so it fails the
conservative objective too. On sim GT maps, the perfect detector (patch r1 f0.02) passes every objective; the
real sim GRU (k3 at 2%) passes none.

**#12: within-window AUC, unweighted vs pair-weighted.** CfC − GRU at drop 0, phase1_now drop arms:
**+0.030 unweighted, −0.028 pair-weighted**. Round 2 drop arms: +0.026 vs +0.001. The protocol's equal-window
weighting is what produces the CfC edge on EVIMO2. Weighting each window by its number of mover/static pairs
removes it. False alarms are not spread evenly either: on EVIMO2 "now" labels, FPR in **mover-free windows is
0.056–0.070 against 0.021–0.027 in mixed windows**, about 2.5× more, in exactly the windows the within-window
metric never scores. On sim it runs the other way (0.009 vs 0.03).

## 2. Re-picking k3 on train (item 2)

Command: `audit_a.py ksweep evimo train` and `ksweep sim train`, over k ∈ {1..5} × K_WINDOW ∈ {0.1, 0.25, 0.5}
(sim: 0.25 only) × half-life ∈ {0.02, 0.1, 0.25} s. The label panel holds clean, pixel-FA and patch-level
synthetic labels from the GT and the "moving now" oracle. The conservative pick must keep the loss ≤ 2 pp on
every "now" panel member (clean, FA 2%, FA 5%, perfect patch, patch r0.5 f0.02).
Output: [ksweep_evimo_train.json](ksweep_evimo_train.json), [ksweep_sim_train.json](ksweep_sim_train.json).

**EVIMO2 train** (ghosts removed / unseen-recall drop in pp; 11 imo train sequences):

| rule | gt clean | gt FA 2% | gt FA 5% | gt patch | now clean | now FA 2% | now FA 5% | now patch | now patch r0.5 f0.02 | FA tolerance (A6 criterion) |
|---|---|---|---|---|---|---|---|---|---|---|
| fixed 1 s | 38% / 2.5 | | | | | | | | | – |
| fixed 2 s | 21% / 0.5 | | | | | | | | | – |
| fixed 4 s | 11% / 0.1 | | | | | | | | | – |
| old k3 (k3, 0.25 s, hl 0.02; picked on eval) | 54% / 0.2 | 54% / 1.0 | 54% / 3.3 | 50% / 1.1 | 35% / 0.1 | 36% / 0.9 | 35% / 3.3 | 33% / 0.4 | 10% / 0.1 | 3.6% |
| **conservative pick: k3, hl 0.25** | 38% / 0.1 | 38% / 0.5 | 38% / 1.7 | 35% / 0.5 | 29% / 0.1 | 29% / 0.5 | 29% / 1.7 | 26% / 0.3 | 7% / 0.1 | 4.6% |
| equal-weight pick: k2, hl 0.25 | 54% / 0.2 | 54% / 0.8 | 54% / 2.3 | 51% / 0.8 | 45% / 0.1 | 44% / 0.8 | 44% / 2.3 | 42% / 0.5 | 16% / 0.3 | 4.2% |
| static ×3 pick: k5, hl 0.25 | 20% / 0.0 | 20% / 0.3 | 20% / 1.1 | 18% / 0.2 | 11% / 0.0 | 12% / 0.3 | 12% / 1.1 | 10% / 0.1 | 2% / 0.0 | 4.3% |
| A6 criterion re-picked on train: k5, 0.5 s, hl 0.25 | 22% / 0.0 | 22% / 0.3 | 22% / 1.2 | 19% / 0.3 | 12% / 0.0 | 12% / 0.3 | 12% / 1.1 | 11% / 0.1 | 2% / 0.0 | 4.7% |
| delete at once (k1, hl 0.02) | 100% / 0.5 | 100% / 5.1 | 100% / 10.6 | 96% / 2.5 | 80% / 0.3 | 80% / 5.1 | 82% / 10.7 | 77% / 1.4 | 47% / 2.5 | 1.3% |

- K_WINDOW is inert: 0.25 and 0.5 s give identical numbers, and 0.1 s differs by < 1 pp. Only k and the
  half-life matter.
- The old k3 fails the conservative objective on train: 3.3 pp loss at FA 5%. Its half-life (0.02 s) is the
  problem, not k. Raising it to 0.25 s keeps every panel member under 1.7 pp.
- The k-rule halves removal even with perfect labels (GT clean: k3 54%, k1 100%). With perfect labels, k1
  (delete at once) is best.
- A6's own criterion (equal-weight FA tolerance, GT labels), re-run on train, picks k5/hl 0.25, not k3/hl 0.02.

**Sim train** (3 sequences, K_WINDOW 0.25 s):

| rule | now clean | now FA 5% | now patch | now patch r0.5 f0.02 |
|---|---|---|---|---|
| fixed 1 s | 34% / 3.8 | | | |
| fixed 2 s | 18% / 1.1 | | | |
| k1, hl 0.02 | 98% / 0.0 | 98% / 7.0 | 88% / 0.3 | 50% / 1.9 |
| **conservative pick: k2, hl 0.02** | 90% / 0.0 | 90% / 0.9 | 78% / 0.1 | 39% / 0.1 |
| old k3 (= equal-weight pick) | 80% / 0.0 | 80% / 0.2 | 67% / 0.0 | 26% / 0.0 |
| k3, hl 0.25 (EVIMO2 pick) | 68% / 0.0 | 68% / 0.1 | 55% / 0.0 | 20% / 0.0 |

Sim tolerates a shorter half-life because sim movers move about 25× more per window than EVIMO2 movers
(section 9). The best rule depends on the data: k3/hl 0.25 on EVIMO2, k2/hl 0.02 on sim.

**Eval, scored once** (8 EVIMO2 eval sequences; the 3 moving-eval sequences in brackets):

| rule | now clean | now FA 2% | now FA 5% | now patch | now patch r0.5 f0.02 |
|---|---|---|---|---|---|
| fixed 2 s (train pick) | 4% / 0.4 [11% / 0.8] | | | | |
| old k3 | 51% / 0.2 [31% / 0.4] | 52% / 1.3 [34% / **3.1**] | 53% / **4.7** [37% / **9.8**] | 47% / 0.7 [30% / 1.3] | 22% / 0.2 [12% / 0.5] |
| **new k3, hl 0.25** | 38% / 0.1 [28% / 0.3] | 38% / 0.6 [29% / 1.5] | 39% / **2.3** [32% / **4.7**] | 33% / 0.3 [26% / 0.9] | 14% / 0.1 [9% / 0.3] |
| A6 criterion re-pick (k5, hl 0.25) | 25% / 0.0 | 25% / 0.3 | 25% / 1.5 | 20% / 0.0 | 7% / 0.0 |
| delete at once (k1) | 74% / 0.4 [91% / **3.1**] | 75% / **6.2** [91% / **14.8**] | 76% / **12.8** | 72% / **3.7** [88% / **9.0**] | 43% / **3.5** [50% / **8.4**] |

Bold = over the 2 pp budget. Full table: `scripts/audit_report.py evimo` / `moving`.

Verdict: the new rule gives up 13 pp of removal on the 8-sequence eval (with clean labels) to cut the loss at FA
5% by half. At FA 2%, the realistic case, it stays within budget on the moving-eval sequences where old k3 does
not (1.5 pp against 3.1 pp), and removes 29% of moved ghosts against fixed 2 s's 11%. Of the other train picks
on moving-eval at FA 2%, k2/hl 0.25 (equal weight) removes 43% at **2.9** pp, and k5/hl 0.25 (static ×3 and the
A6 re-pick) removes 6–7% at 0.4 pp. At FA 5% neither k3 rule stays within budget on eval, so a train margin of
1.7 pp was not enough.

## 3. Synthetic-classifier iso-curves (item 3)

Command: `audit_a.py isocurve evimo train`, then `iso_figure` and `iso_envelope`. Synthetic "moving now"
classifiers at recall r ∈ {0.1 … 1} × false-alarm rate f ∈ {0 … 20%}, in three styles:
- 20 px patches with independent false alarms per window;
- 20 px patches with persistent false alarms: the same static patches keep firing (0.9 carry-over), which
  mimics a textured patch fooling the classifier;
- pixels with independent errors.

Each style runs under three decay rules. Output: [iso_evimo_train.json](iso_evimo_train.json),
[iso_evimo_envelope.json](iso_evimo_envelope.json).

![best conservative ghost removal over recall × FPR](iso_evimo_envelope.png)

Per-rule contour plots: [k1](iso_evimo_k1_hl0.02.png), [k3 hl 0.02](iso_evimo_k3_hl0.02.png),
[k3 hl 0.25](iso_evimo_k3_hl0.25.png).

**The replacement for "50% recall @ 2% FPR".** On EVIMO2 train, a classifier must beat fixed 2 s decay (21%
removal at 0.5 pp) at a ≤ 2 pp loss. With the rules tested, that takes one of the following:

| false alarms | enough to beat fixed decay |
|---|---|
| patches, independent | recall ≥ 0.25 at FPR ≤ 1% (delete at once), or recall ≥ 0.9 at FPR ≤ 20% (k3) |
| patches, persistent | recall ≥ 0.25 at FPR ≤ 2%, or recall ≥ 0.9 at FPR ≤ 10% |
| pixels, independent | recall ≥ 0.1 at FPR ≤ 0.5%, or recall ≥ 0.5 at FPR ≤ 2% |

**50% @ 2% on patches does not beat fixed decay**: the best feasible rule removes 10–13%. At 2% FPR, delete
at once costs 2.2–2.5 pp, just over budget, and the k-rules cut recall. Two operating points do beat it: about
**25% recall at ≤ 1% patch FPR**, or **≥ 90% recall at ≤ 10%**. The measured classifier
([nowpx.md](nowpx.md)) has pooled recall 4–6% at 2% FPR on moving-eval, far below either.

**Sim train** (`isocurve sim train`; k3/hl 0.25 only, patches, for memory):
[iso_sim_envelope.png](iso_sim_envelope.png). Beating fixed 2 s (18%) takes recall ≥ 0.5 at any FPR up to 20%.
On sim, false alarms barely cost static recall (≤ 0.7 pp at 20% FPR). Recall is what matters there, and the
k3 rule makes removal superlinear in recall (4% at r 0.25, 55% at r 1).

## 4. Bootstrap of CfC − GRU (item 4)

Command: `audit_saved.py bootstrap`. 4,000 resamples. Full table: [bootstrap.md](bootstrap.md).

| data | pair | diff | seed CI | window CI | sequence CI |
|---|---|---|---|---|---|
| round 2 (old labels), drop 0% | cfc_drop − gru_drop | +0.026 | **[+0.005, +0.049]** | **[+0.012, +0.039]** | [−0.022, +0.084] |
| phase1_now (now labels), drop 0% | cfc_drop − gru_drop | +0.030 | [−0.002, +0.057] | **[+0.002, +0.059]** | [−0.033, +0.076] |
| phase1_now, drop 0% | cfc − gru | +0.016 | [−0.008, +0.040] | [−0.001, +0.035] | [−0.038, +0.053] |
| sim, drop 50% | cfc_drop − gru_drop | +0.010 | **[+0.003, +0.016]** | **[+0.003, +0.017]** | [−0.005, +0.026] |
| sim_v2e, drop 0% | cfc_drop − gru_drop | +0.016 | **[+0.007, +0.026]** | **[+0.008, +0.024]** | **[+0.006, +0.029]** |

Verdict: on EVIMO2 the CfC edge does not survive resampling sequences; every sequence CI spans 0. The seed CI
from the README ([+0.005, +0.048]) is reproduced. Only sim_v2e's drop arms exclude 0 under every scheme, and
sim_v2e has just 2 eval sequences. Per the coordinator's decision, the CfC stays one fairly tested arm.

## 5. Probabilistic map vs the binary k-rule (item 5)

Command: `audit_a.py prep_cls evimo` (Platt calibration on the validation sequence, from phase1_now cfc_drop's
saved scores, 5 seeds), then `probtune evimo`. Settings are tuned on the val sequence (scene13_dyn_test_01).
The map is a per-voxel dynamic log-odds relative to a prior p0, clipped to ±4. It is updated by the mean
calibrated probability of the patch each hit lands in, and a voxel decays at half-life hl while its posterior is
above thr. Grid: p0 ∈ {0.005, 0.01, 0.02, 0.05} × thr ∈ {0.1 … 0.7} × hl ∈ {0.02, 0.1, 0.25}.

Val (one sequence) conservative picks: prob p0 0.02, thr 0.1, hl 0.1 (24% removal, 1.4 pp); binary FA 20% /
k3 / hl 0.25 (18%, 2.0 pp). Probabilities do beat binary flags on val.

**Eval, scored once (3 moving-eval sequences, 5 seeds):**

| setting | ghosts removed | unseen drop (pp) |
|---|---|---|
| fixed 2 s | 11% | 0.8 |
| binary, threshold at val 2% FPR, old k3 | 2% ± 0% | 0.5 ± 0.1 |
| binary, threshold at val 2% FPR, new k3/hl 0.25 | 1% ± 0% | 0.2 ± 0.1 |
| binary, val-picked (FA 20%, k3, hl 0.25) | 5% ± 0% | **3.0 ± 0.3** |
| **probabilistic, val-picked** | 9% ± 1% | **6.8 ± 2.0** |
| conflict2 (no classifier, section 6) | 20% | 0.2 |
| "now" oracle, new rule | 28% | 0.3 |

Verdict: **the probabilistic map does not rescue the classifier.** Its val-picked setting overshoots the budget
on eval by 4.8 pp. The calibrated probabilities shift between val and eval (99th percentile 0.11 on val, 0.17
on scene13_05), which is the likely cause. The binary map at the val-chosen threshold also fails, and at 2% FPR it removes ≤ 2%.
No classifier row beats fixed decay on EVIMO2 eval.

**Sim and sim_v2e, scored once** (eval_0, eval_1, slow_0; 5 seeds). Calibration, thresholds and map settings were
picked on each dataset's val_0. Sim used the sim-val-picked GRU and sim_v2e its CfC, the arms the earlier sim
maps used. Val picks: binary FA 20%/k3/hl 0.25 on both; probabilistic p0 0.05, thr 0.1, hl 0.25 (sim) and p0
0.05, thr 0.1, hl 0.02 (sim_v2e).

| setting | sim | sim_v2e |
|---|---|---|
| fixed 2 s | 21% / 1.0 | 21% / 1.0 |
| binary at val 2% FPR, old k3 | 12% ± 2 / 0.1 | 18% ± 5 / 0.2 |
| binary, val-picked | 27% ± 2 / 1.1 | 37% ± 8 / 1.8 |
| **probabilistic, val-picked** | **39% ± 3 / 1.2** | 39% ± 11 / 1.5 |
| conflict2 (EVIMO2-train pick, no classifier) | 49% / 0.4 | 49% / 0.4 |
| "now" oracle, sim-train rule (k2/hl 0.02), FA 5% | 83% / 0.8 | 83% / 0.8 |

On sim the classifier map does help, and the probabilistic version beats binary flags (39% vs 27%, both inside
budget). On sim_v2e the two are tied. The k3/2% setting the earlier sim maps used removes only 12–18%. Per
sequence the classifier map is strong on eval_1 (79% for seed 0), the fast sequence, and weak on eval_0 and
slow_0 (30%, 17%).

## 6. Classifier-free free-space-conflict baseline (item 6)

Command: `audit_a.py conflict evimo train 1`, `conflict evimo train 2`, `conflict_diag`. Two Dynablox-like
detectors flag a voxel hit as a mover using only the map:
- v1: the hit lands in space carved free within the last h s, seen free at least n times.
- v2: ever-free entry. A voxel carved free n times since its last hit opens a "dynamic episode", and hits
  within `park` s of that episode are flagged.

Both feed the same k-rule decay. Output: [conflict1_evimo_train.json](conflict1_evimo_train.json),
[conflict2_evimo_train.json](conflict2_evimo_train.json), [conflict_diag.json](conflict_diag.json).

- Train: the best feasible settings remove 1% (v1: h 0.25 s, n 10, k3/hl 0.25) and 5% (v2: n 10, park 0.5 s,
  k1/hl 0.02) at 1.8 and 1.4 pp. Fixed 2 s removes 21%. Voxel-level, v2 flags 48–61% of GT mover hits at 5–24%
  FPR. Carving to the surface does not help. The "now" oracle flags only 20% of GT mover voxel hits, most
  likely because most EVIMO2 mover hits come from slow movers (59% of mover patches move < 2 px per window).
  A free-space detector, which needs no motion threshold, flags more of them.
- **Eval, scored once:** v2 removes **27% at 1.5 pp** (8 sequences) and **20% at 0.2 pp** (moving-eval). Fixed
  2 s removes 4% / 0.4 and 11% / 0.8. Per sequence, v2's eval removal ranges from 3% to 97%. It removes
  almost every ghost on scene14_dyn_test_03/04 and few elsewhere. Presumably movers there cross space the map
  had already carved free (not checked).

Verdict, stated plainly: **on eval the classifier-free baseline beats the learned classifier on the map** (20%
vs ≤ 9% removal on moving-eval, inside the budget where the classifier is not). It also beats fixed decay on eval.
On train it was worse than fixed decay, so this ranking is not stable across splits. It stays below the
"moving now" oracle with the new rule (38% on the 8 eval sequences, 28% on moving-eval).

**Sim (scored once, EVIMO2-train pick transferred):** conflict2 removes **49% at 0.4 pp**, against fixed 2 s
(21% / 1.0) and the best classifier row (39% / 1.2, probabilistic). Per sequence it gets 58% / 8% / 81% on
eval_0 / eval_1 / slow_0. It fails on eval_1 (fast camera, 4 ghosts per mover voxel), which is exactly where
the classifier does best. The two are complementary, not substitutes.

On sim train (`conflict sim train 2`), the conservative pick is the same setting (n 10, park 0.5 s, k1/hl 0.02: 51% / 0.7 pp on train), so the sim eval row above is also the sim-train pick.

## 7. Grid geometry sweeps (item 7)

Command: `audit_a.py gridsweep evimo train`, then `gridsweep_report`. One map run per setting on the 11 EVIMO2
train sequences. Rows: no decay, fixed 2 s, the new rule with "now" labels at 2% pixel FA, and delete-at-once
with clean "now" labels. Map settings are compared on absolute numbers against the **default** no-decay map,
because a knob that changes the static map changes both axes. Voxel size changes the metric's units, and
dilation / recall window are metric choices: those are sensitivity only. Full table:
[gridsweep_evimo.md](gridsweep_evimo.md).

| setting (EVIMO2 train) | no decay: moved-ghost ratio / unseen recall | k3/hl 0.25 at FA 2%, vs default no-decay map: fewer moved ghosts / recall drop |
|---|---|---|
| default (A1 carving, 30 Hz, 3 cm, hit 0.85 / miss −0.4 / l_occ 0.4) | 0.0242 / 0.796 | 29% / 0.5 |
| carve to half a voxel short | 0.0242 / 0.787 | 29% / 1.4 |
| carve to the surface | 0.0242 / 0.781 | 29% / 2.0 |
| no carving | 0.0664 / 1.000 | −100% / −19.7 |
| 60 Hz updates | 0.0243 / 0.776 | 44% / 2.3 |
| 15 Hz updates | 0.0229 / 0.815 | 18% / −1.1 |
| **log-odds miss −0.2, l_occ 0.85, hit 0.85 (conservative pick)** | 0.0212 / 0.794 | **49% / 0.8** |
| log-odds miss −0.1, l_occ 0.85, hit 0.85 | 0.0249 / 0.841 | 40% / −3.8 |
| log-odds miss −0.1, l_occ 0.2, hit 0.85 | 0.0327 / 0.911 | 4% / −10.9 |
| log-odds miss −0.4, l_occ 0.85, hit 0.4 | 0.0130 / 0.653 | 71% / 14.9 |
| 2 cm voxels | 0.0294 / 0.759 | (own none: 23% / 0.2) |
| 5 cm voxels | 0.0178 / 0.825 | (own none: 41% / 0.9) |

- **Carving:** A1's "one voxel short" is right. Carving closer to the surface costs 0.9–1.5 pp of static
  recall and removes nothing more. With no carving, the map keeps everything (2.7× the ghosts).
- **Update rate:** the k-rule counts hits per update, so 60 Hz lets it reach k sooner (44% removal). But the
  static map itself loses 2.0 pp at 60 Hz, because more misses carve more, so the setting is infeasible.
  15 Hz halves the rule's removal. 30 Hz stays. If the rate ever changes, k must be re-picked with it.
- **Log-odds constants are the most sensitive knob.** Across the 18 settings, no-decay unseen recall spans
  0.653–0.911 and the moved-ghost ratio 0.013–0.033: a wider range than any decay rule moves. The conservative
  pick (miss −0.2, l_occ 0.85, hit 0.85) removes 49% of moved ghosts at 0.8 pp on train, against 29% / 0.5
  with the defaults.
- **Dilation and recall window (metric sensitivity):** ghost dilation 0 / 1 / 2 voxels gives k3 at FA 2%
  28 / 29 / 31% removal and fixed 2 s 17 / 21 / 26%. A 1 / 3 / 10 s recall window gives fixed 2 s a loss of
  0.2 / 0.5 / 1.9 pp and the k-rule 0.1 / 0.5 / 0.6 pp. The k3-beats-fixed verdict holds under every
  variant.

**Eval, scored once with the log-odds pick** (`final_eval_lo`, against the default no-decay map in the same run):

| row | 8 eval sequences | moving-eval (3) |
|---|---|---|
| default map, no decay | 0% / 0.0 | 0% / 0.0 |
| default map, new rule, now FA 2% | 38% / 0.6 | 29% / 1.5 |
| picked log-odds, no decay | −8% / **1.8** | 2% / **8.6** |
| picked log-odds, new rule, now FA 2% | 41% / **2.6** | 39% / **10.5** |
| picked log-odds, conflict2 | 20% / **4.7** | 22% / **8.9** |
| picked log-odds, CfC at 2% FPR | – | 3% / **9.0** |

**The train-picked log-odds constants fail on eval.** The no-decay map alone loses 1.8 pp of unseen recall on
the 8 eval sequences and 8.6 pp on moving-eval, where 2 of 3 sequences are low-light (imo_ll). Requiring l_occ
0.85 with misses at −0.2 erases a voxel seen once after a single miss. That works on train and probably breaks where
hits are sparser (likely mechanism, not tested). The default constants stay. This choice is informed by the eval score, which the protocol
can't avoid once the train pick has failed.

**Sim train** (`gridsweep sim train`: carving, voxel size, metric variants; [gridsweep_sim.md](gridsweep_sim.md)).
Carving to the surface changes removal by 1 pp (69% vs 68%), which is within the margin used for "beats"
elsewhere (> 1 pp), at 0.5 pp of static recall. So A1 carving stays on sim too. Voxel size moves the no-decay
map itself a lot: unseen recall is 0.73 / 0.84 / 0.95 at 5 / 10 / 20 cm. The k3 rule's removal over its own
no-decay map is 62 / 68 / 82%. The recall window matters for fixed decay (1.1 pp loss at 3 s, 4.3 pp at 10 s)
and not for the k-rule (0.0 pp at every window). The sim verdicts hold under every metric variant.

## 8. Labels (item 8)

Commands: `audit_saved.py nowpx`, `handcheck`; `audit_a.py motion` (label distance); the leak count is in
`label_distance.json`.

**Moving-now threshold** ([nowpx.md](nowpx.md)). Share of protocol mover patches that count as moving:

| split | 1 px | 2 px | 4 px | 8 px |
|---|---|---|---|---|
| train | 49% | 45% | 34% | 10% |
| eval | 43% | 34% | 29% | 25% |

CfC ranks above GRU at every threshold (within-window AUC). Recall at 2% FPR stays below 9% at every threshold.
The 2 px choice is not what holds recall down.

**Eligibility leak (#8).** Events more than 25 ms from a GT frame carry no label. They are 0.8%, 0% and 0% of
the events on the 3 moving-eval sequences, so the leak is immaterial on eval. On train, scene16_d_dyn_test_00
has 16%. Not re-inferred: that needs the classifier on GPU (Batch B).

**Bug 12, hands** ([bug12.md](bug12.md), [bug12_false_alarms.png](bug12_false_alarms.png)). The top-2% false
alarms are not concentrated near movers: 7.9% lie within 20 px of a GT mover pixel, the same as the 7.9% of all static
patches. The montage shows textured static scene during fast camera motion (scene13_05, windows 32–45), with
no hands visible. Hypothesis not supported. `dataset_classical.npz` is empty, so the montage uses event images.

## 9. Image motion: sim vs real (item 9)

Command: `audit_a.py motion`. Full table: [motion.md](motion.md).

| data | camera travel per 50 ms | median flow px / 50 ms | of which rotation-only | mover independent motion (median / p90) |
|---|---|---|---|---|
| EVIMO2 moving | 0.008 m | 9.3 | 5.1 | 0.3 / 10.8 px (41% ≥ 2 px) |
| sim fast | 0.30 m | 31.5 | 31.2 | 7.8 / 21.3 px (92% ≥ 2 px) |
| sim slow | 0.015 m | 7.7 | 7.8 | – |
| M3ED fast_flight_1 | 0.12 m | 5.8 | 4.7 | – |

Verdict: sim fast has about 5× M3ED's image motion, almost all of it from rotation. It is not representative
of real drone footage, even though the camera translates fast. sim_v2e shares the same render, so the same
motion. Sim movers move about 25× more than EVIMO2's in the median, which is why "moving now" is easy on sim
and hard on EVIMO2.

## 10. Small checks (item 10)

| check | result |
|---|---|
| #34 R_CI on imo_ll (`r_ci_check`) | R_CI holds: the imo_ll refit is 2.3° from R_CI and lowers rms by 1%. **But the gyro lag is wrong on imo_ll**: rms is 0.044 rad/s at lag 0 against 0.115 at the IMU_DT −25 ms used everywhere (signal 0.49 rad/s). On imo, −20/−25 ms is right (0.069/0.072). imo_ll is 2 of the 3 moving-eval sequences. The gyro features (imu_resid) there are computed 25 ms off. Impact on the classifier not measured (needs retraining). |
| #35 M3ED IMU lag (`m3ed_lag`) | Best lag 0 ms (corr 0.906; 0.871 at −25 ms). M3ED's no-lag choice is right. |
| #36 label distance | Events 8.4–25 ms from the nearest GT frame are ≤ 1.6% of labelled events. |
| #29 FA sweep on the EMVS map; M3ED k sweep at 10 Hz | Not run (time; needs the EMVS/M3ED map pipelines in the engine). |

## 11. Reporting-bug fixes (item 11)

- **Bug 1 (event_grid old-label column).** The old-label numbers in `results/phase1_now/map/table.md` were
  recomputed and match exactly. A section "Correction (audit batch A, AUDIT bug 1)" was appended beside them,
  with "moving now"-label TPR/FPR and AUC. Moving-eval now-label patch TPR / FPR: 0.11 / 0.072, 0.06 / 0.006,
  0.02 / 0.003 ([eg_labels.md](eg_labels.md)). Old values kept.
- **Bug 2 (camera travel).** Docstrings in `src/liquidmap/phase1_data.py camera_travel_m` and
  `scripts/phase1_baselines.py camera_travel` now say they compute the max displacement from the start, not the
  path length, and that PLAN's 0.4 m subset uses that. No numbers were changed. This audit uses path length.

**Defaults unchanged.** No existing script's behaviour was edited, only docstrings. Proof re-runs:
`pytest tests` (3 passed) and `scripts/event_grid.py check` (ok).

## Not done

- Item 6 on the EMVS map (GT map only).
- Item 8: the patch oracle from event labels (#30), and re-inference of the classifier without the leak (needs
  the GPU).
- #29 (FA sweep on the EMVS map). The M3ED k sweep at 10 Hz was skipped because M3ED has no mover labels:
  its "ghosts" are mostly parked cars, and under the "moving now" definition those are obstacles, not ghosts.
- A rule re-pick at 60 Hz: started, then stopped, because the 60 Hz static map alone already breaks the 2 pp
  budget.
- Joint tuning: the knobs were tuned one at a time with the rule held at k3/hl 0.25. A joint search might pick
  a different combination.
- Bugs 3, 4 and 6–8 (other workstreams' files; AUDIT says to ask first).
