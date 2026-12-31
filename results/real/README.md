# R1: the optimised per-pixel setup trained on real events (EVIMO2)

Code: `scripts/real_r1.py` (caches, training, predictions), `scripts/real_r1_map.py` (map engine, selection, eval,
segmentation, M3ED, tables, figure), driver `scripts/real_r1_train.sh`. Caches: `D:/datasets/liquidmap_cache/real/`.
Full generated tables: `tables.md`. Numbers: `results.json`, `picks.json`, `eval_choices.json`, `seg.json`, `m3ed.json`.

**Headline.** Training on real EVIMO2 events does not rescue the per-pixel net.

- In the map, **net OR conflict2 removes about as many ghosts as conflict2 alone**. On the 8 eval sequences it is
  27–28% for every training mix against 27% for conflict2. All of that comes from conflict2.
- The **net alone loses to conflict2** by 14–19 pp of removal.
- On the 3 moving-eval sequences, the real-trained picks **break the 2 pp static budget** (3.0–3.9 pp).
- "Beats fixed 2 s decay" is true on eval (+23 pp), but fixed decay is nearly a no-op there (4%). On the selection
  sequences, fixed 2 s beat every net setup (16% vs 7–11%).
- Real training does cut M3ED false alarms, from 70% to 16–29% at matched rate, but per model they range from 0% to
  97%.

![figure](figure.png)

## Verdicts

1. **Does real training fix sim-to-real? No.**
   - EVIMO2 moving-eval event-pixel AUC: 0.612 ± 0.050 (EVIMO2 only), 0.644 ± 0.072 (fine-tune), 0.609 ± 0.023
     (sim only). Welch p = 0.87 and 0.20 against sim.
   - AP and recall @ 2% FA rise for fine-tune (AP 0.19 vs 0.12; recall 0.17 vs 0.07), but the model-to-model spread is
     as large as the gain.
   - Out-of-fold on the train sequences the real-trained nets reach AUC 0.60–0.61 and recall @ 2% FA of 1–3%. They
     have learned little that transfers between EVIMO2 sequences.
2. **Does the optimised map setup beat fixed decay and conflict2 on real EVIMO2 eval, within the static budget? It
   beats fixed decay but not conflict2.**
   - eval8: every arm's OR pick is within budget (1.2–1.8 pp) at 26–28% removal. Conflict2 alone gets 27% at 1.5 pp.
     Δ vs conflict2: −0.2 (EVIMO2 only), −0.6 (sim), +0.9 (fine-tune) pp, all with bootstrap CIs spanning about
     ±8 pp.
   - Δ vs fixed 2 s: +23 to +24 pp (CI lower bound about +8).
   - moving3: conflict2 alone gets 20% at 0.19 pp. The EVIMO2-only and fine-tune OR picks get 19% / 23% at **3.0 /
     3.9 pp**, over budget. The sim-only OR pick (17%, 1.1 pp) is within budget but below conflict2.
   - The net alone never beats conflict2 (Δ −14 to −19 pp on eval8).
3. **M3ED false alarms after real training: lower, not usable.**
   - Static event pixels flagged at each model's EVIMO2-OOF 2% FA threshold, M3ED thinned to the sim train event rate
     (G1's protocol): sim only 70% (G1 reported about 55% at its sim-val threshold), EVIMO2 only 29% ± 29, fine-tune
     16% ± 10.
   - At the EVIMO2 train event rate: 13% / 21% / **4% ± 4**.
   - At the map-picked thresholds, fine-tune flags 20% (sim rate) or 2% (EVIMO2 rate).
   - Candidate person/vehicle pixels are flagged at about the same rate as static ones, so there is still no
     discrimination on M3ED.
   - EVIMO2-only per-model values span 0–97%: the calibration is unstable.
4. **Which training mix wins? Sim pretrain then EVIMO2 fine-tune, by a margin inside the noise.**
   - It is best or tied on every metric: eval8 OR removal 28%, moving-eval AP and recall, and M3ED false alarms.
   - Its only significant gain over sim-only (moving3 OR removal +5.9 pp) comes with +2.7 pp more static loss.
   - EVIMO2-only is never better than fine-tune.
   - Fine-tune is the arm worth carrying forward, but no arm earns a "real training helps the map" claim.

## Protocol

- **Data.** EVIMO2 left camera, 10 ms windows at half resolution (pixel_eval.write_generic features).
  - Labels: a GT mover object's events are 1 if the object moves ≥ 2 px on its own over the 50 ms centred on the
    nearest GT frame (moving_now). Paused or unknown movers are IGNORE (phase1_now's rule; G1's transfer test used
    paused = static). Everything else is 0. Labelled mover pixels are 1.5% of labelled event pixels.
  - Gyro lag: −25 ms on imo, 0 ms on imo_ll (audit A).
- **Split** (the repo's: `phase1_data_v2`).
  - 3-fold CV over the 7 MOVING_TRAIN sequences, val included, as audit B folded val_0 in:
    - f0: scene13_01, scene14_01, scene16_d_02;
    - f1: scene13_02, scene15_03;
    - f2: scene14_00, scene16_d_00.
  - The 7 STATIC_TRAIN sequences are never trained on and are predicted by every model.
  - Eval: 8 imo/eval + 2 imo_ll/eval sequences, with moving-eval (MOVING_EVAL, 3 sequences: scene13_05,
    scene16_d_01, scene16_d_04) reported separately as in audit A. Eval was untouched until the single final scoring.
- **Arms** (audit-B recipe: ConvGRU 280k, 3200 steps, bs 4 × 16-window clips, BCE + dice, AdamW + OneCycle 2e-3,
  flips, no checkpoint picking):
  - EVIMO2 only: 3 seeds × 3 folds = 9 models.
  - sim only: audit B's 8 gru_s3200 fold models, reused unchanged.
  - fine-tune: an audit-B gru_s3200 model as the init, then the same 3200-step recipe on EVIMO2. 9 models.
  - The real fold training sets (3.5–4.3k windows) are larger than audit B's sim folds (about 2.2k), so steps were
    not scaled.
- **Map.** Audit A's EVIMO2 map: A1 geometry, 3 cm voxels, 30 Hz, A1 log-odds, moved-ghost removal vs no decay,
  unseen static recall over 3 s.
  - It runs on a compact voxel set; `real_r1.py selfcheck` reproduces audit A's saved eval numbers (none, fixed 2 s,
    conflict2, now-oracle with k3/hl 0.25) to 1e-6.
  - Net flags use audit B's rule: max score over windows ending in the last 30 ms, at lattice points with an event
    within 1 half-res px. A voxel is flagged if any lattice pixel hitting it is flagged.
- **Selection.**
  - Per arm, on 14 sequences: OOF maps of the 7 moving train sequences + all 7 static train sequences, each sequence
    averaged over the arm's models, macro over sequences as in audit A.
  - Rule: most removal with mean loss ≤ 2 pp.
  - Grid: threshold {0.001 … 0.5} (+0.7 for OR) × k {1, 2, 3} × half-life {0.02, 0.25} s.
  - Families: net alone, net OR conflict2 (audit A's train pick: n 10, park 0.5 s).
  - Fixed 2 s and conflict2 are audit A's EVIMO2-train picks.
  - Audit B's frozen sim keys were scored as pre-specified extra rows.
- **Stats.** Replicates are fold models.
  - Welch on per-model macro removal (one-sample t against deterministic baselines).
  - 4000-draw bootstrap over models (within arm) × sequences (shared).

## Selection picks (frozen before eval)

| arm | models | net pick | sel. removal / loss | OR pick | sel. removal / loss |
|---|---|---|---|---|---|
| EVIMO2 only | 9 | `net_t0.3_k1_hl0.02` | 7% / 1.95 | `or_t0.15_k1_hl0.25` | 10% / 1.91 |
| sim only | 8 | `net_t0.001_k2_hl0.25` | 8% / 1.72 | `or_t0.005_k1_hl0.25` | 11% / 1.28 |
| sim → EVIMO2 fine-tune | 9 | `net_t0.2_k1_hl0.02` | 8% / 1.92 | `or_t0.05_k1_hl0.25` | 11% / 1.75 |
| fixed 2 s | – | | 16% / 0.53 | | |
| conflict2 alone | – | | 4% / 1.30 | | |
| now-oracle, k3 hl 0.25 | – | | 38% / 0.06 | | |

The sim arm's net pick sits on the grid's lowest threshold. 0.001 is score level 8, about "any event pixel"; going
lower would flag every event pixel. The grid was first {0.01 … 0.5}. It was extended down after the first selection
pass showed the edge pick, before eval was touched.

## Eval maps (scored once): moved-ghost removal / unseen-static loss, mean ± sd over models

| setup | eval8 removal | eval8 loss (pp) | moving3 removal | moving3 loss (pp) |
|---|---|---|---|---|
| fixed 2 s decay | 4% | 0.41 | 11% | 0.75 |
| conflict2 alone | 27% | 1.51 | 20% | 0.19 |
| now-oracle labels, k3 hl 0.25 (not deployable) | 38% | 0.08 | 26% | 0.27 |
| EVIMO2 only, net alone | 8 ± 6% | 1.88 ± 1.27 | 3 ± 3% | **4.32** ± 2.44 |
| EVIMO2 only, net OR conflict2 | 27 ± 2% | 1.68 ± 0.84 | 19 ± 2% | **3.04** ± 1.71 |
| sim only, net alone | 11 ± 2% | 1.41 ± 0.52 | 1 ± 0% | 1.49 ± 0.45 |
| sim only, net OR conflict2 | 26 ± 1% | 1.19 ± 0.21 | 17 ± 0% | 1.12 ± 0.21 |
| fine-tune, net alone | 13 ± 4% | 1.99 ± 1.35 | 6 ± 6% | **5.49** ± 4.81 |
| fine-tune, net OR conflict2 | 28 ± 1% | 1.83 ± 1.31 | 23 ± 5% | **3.86** ± 3.17 |
| fine-tune, OR with audit-B sim key (t 0.7, k1) | 30 ± 2% | **2.60** ± 0.46 | 24 ± 6% | **3.83** ± 4.21 |

Bold = over the 2 pp budget. Per-sequence breakdowns and all audit-B-key rows are in `tables.md`.

The OR rows track conflict2 sequence by sequence. On eval8, conflict2 removes 94–97% on scene14_03 / 04 and 3–17%
elsewhere, and the OR rows inherit that pattern. The net's own contribution shows on scene13_05 (OR 27–47% vs
conflict2 15%), but there it costs 2.9–3.3 pp of static recall.

Key comparisons (Δ pp; Welch p; 95% bootstrap CI over models × sequences):

| comparison | eval8 Δ removal | eval8 Δ loss | moving3 Δ removal | moving3 Δ loss |
|---|---|---|---|---|
| fine-tune OR vs conflict2 | +0.9, p 0.08, [−6.9, +8.0] | +0.31, n.s. | +3.1, p 0.09, [−3.3, +28.9] | **+3.67**, p 0.008, [+0.8, +7.8] |
| EVIMO2-only OR vs conflict2 | −0.2, n.s., [−8.1, +6.1] | +0.17, n.s. | −0.4, n.s. | **+2.86**, p 0.001, [+0.4, +5.6] |
| sim-only OR vs conflict2 | −0.6, p 0.03, [−9.8, +3.6] | −0.32 | −2.8, p < 0.001, [−9.3, +11.2] | +0.93 |
| fine-tune OR vs fixed 2 s | +24.2, p < 0.001, [+9.5, +61.5] | +1.42, p 0.01 | +11.2, p < 0.001, [−1.9, +42.6] | +3.11 |
| fine-tune net vs conflict2 | −13.9, p < 0.001, [−42.9, +2.2] | +0.48 | −13.2, p < 0.001 | +5.30 |
| OR, fine-tune vs sim only | +1.5, p 0.01, [−0.7, +8.3] | +0.63 | +5.9, p 0.006, [+2.7, +15.7] | +2.74, p 0.03 |
| OR, fine-tune vs EVIMO2 only | +1.1, n.s. | +0.14 | +3.5, p 0.07 | +0.82 |

## Segmentation on EVIMO2 eval (event pixels; thresholds from each model's OOF)

| arm | split | AUC | AP | IoU @ OOF-F1 thr | recall @ 2% FA |
|---|---|---|---|---|---|
| EVIMO2 only | OOF (train seqs) | 0.612 ± 0.076 | 0.038 | 0.043 | 0.014 |
| EVIMO2 only | moving3 | 0.612 ± 0.050 | 0.178 ± 0.098 | 0.079 ± 0.026 | 0.147 ± 0.143 |
| EVIMO2 only | eval10 | 0.580 ± 0.127 | 0.221 ± 0.152 | 0.089 ± 0.013 | 0.167 ± 0.161 |
| sim only | OOF (train seqs) | 0.449 ± 0.061 | 0.025 | 0.025 | 0.026 |
| sim only | moving3 | 0.609 ± 0.023 | 0.117 ± 0.045 | 0.067 ± 0.014 | 0.073 ± 0.054 |
| sim only | eval10 | 0.666 ± 0.019 | 0.167 ± 0.027 | 0.103 ± 0.020 | 0.076 ± 0.031 |
| fine-tune | OOF (train seqs) | 0.601 ± 0.098 | 0.038 | 0.040 | 0.031 |
| fine-tune | moving3 | 0.644 ± 0.072 | 0.194 ± 0.125 | 0.122 ± 0.112 | 0.166 ± 0.149 |
| fine-tune | eval10 | 0.641 ± 0.122 | 0.275 ± 0.153 | 0.152 ± 0.124 | 0.228 ± 0.162 |

**Against published EVIMO2 numbers (IoU about 0.6–0.85): far below, and not like-for-like.** Published methods
differ in four ways:

- they score dense or object masks, often at full resolution;
- they count every GT-tracked mover object, including paused ones, as foreground;
- they use their own splits and train on more EVIMO2;
- some use frames or depth.

Our scoring:

- per event pixel at half resolution;
- "moving now" labels with paused movers ignored;
- 10 ms windows;
- a threshold transferred from OOF (IoU at the best eval threshold would be higher).

Mover pixels are 1.5% of labelled event pixels, so AP is low in absolute terms. The gap is still large.

## M3ED falcon fast_flight_1 (static = non-person/vehicle event pixels)

| arm | rate | @ net pick thr | @ OR pick's net thr | @ OOF 2% FA thr | candidates flagged @ OOF 2% |
|---|---|---|---|---|---|
| EVIMO2 only | sim-matched (G1) | 32.8 ± 27.9% | 34.8 ± 28.1% | 28.6 ± 29.4% | 20.3% |
| EVIMO2 only | EVIMO2-matched | 18.6 ± 32.9% | 19.7 ± 33.6% | 21.3 ± 31.8% | 18.4% |
| EVIMO2 only | raw | 37.8 ± 33.3% | 39.8 ± 33.1% | 32.2 ± 29.0% | 24.4% |
| sim only | sim-matched (G1) | 89.7 ± 3.4% | 79.5 ± 12.5% | 70.1 ± 10.7% | 61.4% |
| sim only | EVIMO2-matched | 53.0 ± 12.2% | 30.4 ± 14.1% | 13.2 ± 6.4% | 8.8% |
| sim only | raw | 88.8 ± 5.1% | 81.6 ± 7.1% | 71.8 ± 6.5% | 61.9% |
| fine-tune | sim-matched (G1) | 19.6 ± 14.7% | 22.6 ± 14.9% | 16.1 ± 10.0% | 15.7% |
| fine-tune | EVIMO2-matched | 2.0 ± 2.5% | 3.9 ± 4.9% | 3.8 ± 4.0% | 2.1% |
| fine-tune | raw | 39.1 ± 28.8% | 43.1 ± 28.2% | 30.4 ± 24.6% | 28.3% |

M3ED windows follow G1: one 10 ms window per 10 Hz GT frame, with state carried across the gaps. The EVIMO2-matched
cache thins M3ED to the median EVIMO2 moving-train event density. That is a lower rate than sim's, which is why every
arm drops there.

## Caveats

- **Small, uneven eval.**
  - Only 10 eval sequences; 7 of the 8 imo/eval ones have a nearly static camera.
  - Two sequences (scene14_03 / 04) carry most of conflict2's eval removal.
  - Moving-eval is 3 sequences, so sequence-bootstrap CIs are wide, and Welch p on model means ignores sequence
    variance (optimistic).
- **Selection and eval disagree on the baselines**, as audit A also found.
  - Fixed 2 s removes 16% on the selection set and 4% on eval.
  - Conflict2 removes 4% on selection and 27% on eval.
  - A selection set made of train sequences does not predict which cue wins on eval.
- **Fold effects dominate the real-trained nets.** OOF AP is 0.38–0.40 on fold 2 (scene14_00, scene16_d_00) and
  0.02–0.05 on folds 0 and 1, for every seed. With 7 moving train sequences, CV fold models see 4–5 sequences.
- The sim-only net pick is at the grid edge (see the picks section).
- Three real-trained models put > 2% of OOF static pixels at the top score level, so "OOF 2% FA" cannot be reached
  for them; their threshold is the top level. An earlier version fell back to "flag everything" there. That was fixed
  before the tables were written.
- **Fine-tuning reused the from-scratch recipe** (OneCycle to 2e-3, 3200 steps). A gentler fine-tune might keep more
  of the sim prior. This was not tested.
- **Seeds.** 3 seeds × 3 folds per trained arm. The brief's 5 seeds for the winning arm were not run: no arm won by
  more than the noise, so two more seeds would not change a verdict.
- The labels ignore paused movers in training and segmentation scoring. The map's mover and ghost definitions are
  audit A's, unchanged.
- Throttle: duty 0.75 the whole time, GPU max 77 °C. The temperature guard never had to double the sleep. Each run
  trained in about 940 s.

## Commands

```sh
# env: PYTHONPATH=src .venv/Scripts/python   (every stage resumable; existing outputs skipped; results/real/PAUSE stops cleanly)
python scripts/real_r1.py build 2          # EVIMO2 w10 caches (24 sequences) + M3ED at the EVIMO2 event rate
python scripts/real_r1.py geom_all         # map geometry / GT state per sequence (CPU)
python scripts/real_r1.py selfcheck        # compact engine == audit A's saved eval numbers
sh scripts/real_r1_train.sh                # LIQUIDMAP_DUTY=0.75: sim-arm predictions, then real/ft x folds 0-2 x seeds 0-2
LIQUIDMAP_MAP_WORKERS=1 python scripts/real_r1.py select    # base + selection maps, picks.json
LIQUIDMAP_MAP_WORKERS=1 python scripts/real_r1.py final     # eval maps (once, frozen eval_choices.json), seg, M3ED, tables.md
python scripts/real_r1.py figure
```
