# Audit batch B (GPU): the per-pixel detector under a multi-sequence protocol

Source: `docs/AUDIT.md` Batch B. Code: `scripts/audit_b.py` (training, CV, map engine, eval), `scripts/audit_b_report.py`
(picks, tables, figure), `scripts/audit_b_lag.py` (gyro lag), shell drivers `scripts/audit_b_{queue,chain,chain2,post}.sh`.
`src/liquidmap/pixelnet.py` gained an optional `chans=` / `cell=` (defaults unchanged, self-check asserts it).
Caches: `D:/datasets/liquidmap_cache/audit_b/`. 104 training runs, all finished.

**Headline.** Under 4-fold cross-validation, G1's recipe barely beats a fixed 2 s decay and loses to the classifier-free
conflict2 rule. Two changes turn it into a clear win, both picked on CV and scored once on eval:

1. **Train 4× longer** (3200 steps instead of 800). Eval ghost removal for the net alone goes from 44% to **60% ± 3%**
   at 1.7 pp static loss (8 models).
2. **OR the net's flags with conflict2.** Eval removal is **77% ± 3% at 1.9 pp**, against 45% / 0.8 pp for conflict2
   alone and 34% / 1.1 pp for fixed decay.

Nothing else we tried mattered for the map once noise is accounted for:

- arm (GRU / FF / CfC);
- static-loss weighting, class-balanced sampling, LR;
- capacity from 20k to 280k;
- gyro, event count or GT ego-flow inputs;
- event-drop training;
- the gyro-lag fix.

Three settings did hurt: 25 ms or 100 ms windows, a 5k-parameter net, and static weight 10×. GT depth as an input
lifts out-of-fold AP from 0.08 to 0.47, which says the net's main missing information is depth (parallax). It is an
oracle input, so it is not part of the optimised setup.

![figure](figure.png)

## Protocol

- **Selection uses 4-fold leave-one-sequence-out CV** over the four non-eval v2e sequences (train_0, train_1, train_2,
  val_0).
  - Each fold model trains on three of them for a fixed number of steps, with no checkpoint picking, so no early
    stopping on any single sequence. It then predicts the fourth.
  - Every map setting is picked on the pooled out-of-fold (OOF) maps: the most ghost removal with mean
    unseen-static-recall loss ≤ 2 points. G1 picked on val_0 alone.
  - Seed-0 fold models froze every choice.
- **Eval** is v2e eval_0 + eval_1, with slow_0 as a control. It was scored **once per frozen choice**
  (`eval_choices.json`; `run_eval` asserts a frozen choice never changes). The second seed of gru_s3200 was scored
  only at the seed-0 frozen keys.
- **Map**: G1's map exactly (GT depth and poses, 0.1 m voxels, ghosts per current-mover voxel, unseen static recall,
  3 s). `audit_b.py selfcheck` reproduces G1's none, fixed 2 s, oracle k3 and a G1 run's picked config to 1e-9. The
  engine only touches voxels a sequence ever hits and shares GT state across settings: about 3× faster, with
  identical numbers.
- **Stats**: replicates are fold models.
  - OOF Δ uses a paired bootstrap over held-out sequences and seeds.
  - Eval Δ uses Welch on model means, plus a two-level bootstrap over models × sequences.
  - The bootstrap over only 2 eval sequences gives wide CIs (see caveats).
- Mover = moving now (G1 labels). Objective: losing a real wall is worse than keeping a ghost, hence the 2 pp budget.

## Optimised setup

| setting | old (G1) | new | eval effect (scored once) | held on eval? |
|---|---|---|---|---|
| selection data | val_0 alone, FA-rate threshold | 4-fold CV, max removal at ≤ 2 pp mean static loss | G1's val_0 picks broke the budget on eval (w5 2.06 pp, w10 2.61 pp). Every CV pick of the G1 recipe stayed ≤ 2 pp (1.59–1.97) | yes |
| training steps | 800 | **3200** | net alone 44% → **60% ± 3%** removal (Δ +15.2 [+6.7, +24.0]), loss 1.59 → 1.68 pp | yes |
| decay rule (net alone) | k3 within 0.25 s, half-life 0.02 s, threshold from val FA | re-picked: thr 0.02, k2, hl 0.02 (`net_t0.02_k2_hl0.02`) | at 800 steps, re-picking alone gave 39% → 44% at a lower loss (1.97 → 1.59) | yes |
| fusion | none | **net OR conflict2** (conflict2 n10, park 0.5 s; net thr 0.7, k1, hl 0.02) | **77% ± 3% / 1.92 pp** vs 60% / 1.68 for net alone, 45% / 0.76 for conflict2 | yes |
| AND fusion | – | not chosen | near-zero static loss (−0.05 pp) but 42% removal, below conflict2 alone | – |
| soft (probabilistic) flags | – | not chosen | at ≤ 2 pp the soft family's best point was a no-op (0% removal) on OOF | – |
| arm | ConvGRU | ConvGRU (kept) | FF −0.4, CfC +2.3 pp eval removal, both n.s. CfC's OOF +6.0 net-alone edge did not hold | yes (no change) |
| static-loss weight | 1 | 1 (kept) | 3×: +1.9 n.s.; 10×: −1.3 net / **−13.3 OR** | yes |
| sampling | uniform clips | uniform (kept) | mover-free clips ×2: −7.2 n.s. (OOF −5.8, significant) | yes |
| LR | 2e-3 | 2e-3 (kept) | 1e-3: +2.5 n.s.; 4e-3: −1.7 n.s. | yes |
| capacity | 280k | 280k (kept) | 80k: −2.7 n.s.; 20k: −8.8 n.s.; 5k: never fires (0%) | yes |
| inputs | events + count + gyro | unchanged | no gyro +2.0, no count +0.9, GT flow +1.0 (all n.s.). GT depth +14.1 [−1.1, +30.5] (oracle) | yes |
| event-drop training | none | none (kept) | fixed 50% draws −2.4, resampled +2.2, n.s. Robustness on 50%-drop test data is unchanged (below) | yes |
| window | 10 ms | 10 ms (kept) | 25 ms **−12.3** [−24.7, −1.7]; 100 ms **−27.4** [−41.3, −12.2] | yes |
| gyro lag on imo_ll | −25 ms | 0 ms is correct, but immaterial | patch classifier: all metrics p > 0.1 (`lag0/lag0.md`) | – |

Δ = eval removal (percentage points) vs the 800-step GRU at its own frozen pick, 4 models per arm (8 for gru_s3200).
Full per-config table: `config_eval.md`.

## Which choices mattered most for the map (ranked)

1. **Fusion with conflict2 (OR).** It adds +17 pp eval removal over the net alone at both 800 and 3200 steps. The
   two detectors fail on different sequences:
   - conflict2 alone removes 80% on eval_0 but **10%** on eval_1;
   - the 3200-step net removes 53% / 67%;
   - OR removes 86% / 67%.
2. **Training length.**
   - 800 → 1600 steps: +14 pp eval;
   - 1600 → 3200 steps: +1 pp removal, but the static loss drops from 2.64 to 1.68 pp. At 1600 steps the frozen pick
     broke the budget on eval; at 3200 it did not;
   - OOF AP goes 0.078 → 0.126 → 0.205. The FF arm gains about the same at 1600 steps (+12 pp).
3. **Window length.** 10 ms beats 25 ms by 12 pp and 100 ms by 27 pp.
4. **Re-picking the decay rule on CV rather than val_0.** About +5 pp at a lower loss, and it keeps the static loss
   inside the budget on eval.
5. **A floor on capacity.** 5k parameters collapse to a constant output; 20k–280k are within noise.
6. **Everything else is within noise:** arm, static weight 3×, sampling, LR, gyro / count / flow inputs, drop
   training and gyro lag. Static weighting 10× and mover-free oversampling hurt slightly.

The GT-depth input (OOF net-alone 67%, eval 58%) is a diagnostic, not a choice: monocular events lack depth, and
supplying it is the largest single segmentation gain we saw (OOF AP 0.47 vs 0.08).

## What flipped

- **G1's conclusion that the net beats fixed decay at its operating point came from a val_0-only pick.**
  - Under CV with G1's rule family, the 800-step GRU removes 39% on eval at 1.97 pp, about the same as G1 reported
    for w10 (39%). Its static loss, though, reached 2.61 pp there.
  - It **loses to classifier-free conflict2** (45% / 0.76 pp).
  - Longer training flips this: the 3200-step net alone beats conflict2 by +14.7 pp. The bootstrap over sequences is
    wide, [−29, +57], because conflict2 is 80% / 10% on the two sequences.
- **CfC's OOF edge** (+6.0 pp net alone, CI [+0.1, +11.9]) did not hold on eval (+2.3, n.s.), and it is behind on OR
  fusion. The CfC is no better than the GRU here.
- **Static-loss weighting** was expected to trade removal for wall safety. At 3× it changed nothing measurable; at 10×
  it made the net timid enough that OR fusion fell back to conflict2's numbers (45% / 0.76).
- **gru_depth**'s big OOF lead (+38 pp) shrank to +14 pp on eval. Treat it as an upper-bound signal, not a number.

## Head-to-head (eval, scored once)

| setup | fold models | eval: removal / static loss (pp) | slow_0 control: removal / loss |
|---|---|---|---|
| fixed 2 s decay (OOF pick) | 1 | 34% / 1.12 | 15% / 0.75 |
| conflict2, no classifier (OOF pick) | 1 | 45% / 0.76 | 82% / 0.02 |
| G1 best as reported: ConvGRU w5, val_0 pick | 3 | 47% ± 1% / 2.06 ± 0.27 | 39% ± 10% / 0.26 ± 0.12 |
| G1 ConvGRU w10 as reported | 5 | 39% ± 2% / 2.61 ± 0.41 | 23% ± 10% / 0.07 ± 0.04 |
| G1 recipe under CV, G1 rule family (k3, hl 0.02) | 4 | 39% ± 7% / 1.97 ± 1.12 | 31% ± 9% / 0.11 ± 0.04 |
| G1 recipe under CV, re-picked rule | 4 | 44% ± 8% / 1.59 ± 0.82 | 23% ± 8% / 0.09 ± 0.03 |
| G1 recipe under CV, OR conflict2 | 4 | 58% ± 9% / 1.80 ± 0.95 | 84% ± 1% / −0.10 ± 0.09 |
| **optimised: gru_s3200, net alone** | 8 | **60% ± 3% / 1.68 ± 0.63** | 48% ± 13% / 0.58 ± 0.21 |
| **optimised: gru_s3200, net OR conflict2** | 8 | **77% ± 3% / 1.92 ± 0.30** | 87% ± 2% / 0.36 ± 0.25 |

Key comparisons (Welch p on model means; 95% CI from the models × sequences bootstrap; full list in `headline.md`):

| comparison | Δ removal (pp) | Δ static loss (pp) |
|---|---|---|
| optimised OR vs conflict2 alone | +31.6, p < 0.001, [+6.1, +59.5] | **+1.2**, p < 0.001, [+0.7, +1.6] |
| optimised OR vs fixed 2 s | +43.0, p < 0.001, [+26.5, +57.3] | +0.8, p < 0.001 |
| optimised OR vs G1 best as reported (w5) | +29.3, p < 0.001, [+15.7, +41.1] | −0.1, n.s. |
| optimised net alone vs G1 best as reported | +12.4, p < 0.001, [+3.9, +20.1] | −0.4, n.s. |
| optimised net alone vs fixed 2 s | +26.1, p < 0.001, [+21.1, +29.6] | +0.6, p = 0.05 |

The price is real. The OR setup loses 1.2 pp more unseen-static recall than conflict2 alone. It stays inside the 2 pp
budget the user set, but only just (1.92). If walls matter more than that, conflict2 alone (0.76 pp) or AND fusion
(≈ 0 pp, 42%) are the safe ends of the frontier.

## Item tables

**Item 1, map operating point (OOF picks and eval at each family's frozen pick, 800-step arms).** From
`item1_table.md`:

| arm | G1 rule (k3 hl 0.02) | binary re-pick | soft | AND conflict2 | OR conflict2 |
|---|---|---|---|---|---|
| gru OOF → eval | 24% / 1.88 → 39% / 1.97 | 29% / 1.57 → 44% / 1.59 | no-op | 49% / 0.00 → 42% / −0.05 | 67% / 1.80 → 58% / 1.80 |
| ff OOF → eval | 14% / 0.92 → 26% / 1.08 | 31% / 1.75 → 44% / 1.91 | no-op | 49% / 0.04 → 42% / 0.02 | 64% / 1.77 → 59% / 1.85 |
| cfc OOF → eval | 26% / 1.68 → 36% / 1.89 | 35% / 1.92 → 47% / 2.01 | no-op | 47% / 0.02 → 40% / −0.08 | 65% / 1.31 → 56% / 1.27 |

Two picks went just over budget on eval: cfc binary at 2.01 pp and ff at 1.91 pp, which is close. Thresholds swept:
0.01–0.5; k1–4 × half-life {0.02, 0.1, 0.25} s.

**Items 2–5, all configs.** `oof_table.md` (OOF segmentation and map picks, Δ vs gru) and `config_eval.md` (eval at
frozen picks). Segmentation, OOF (held-out sequence):

| config | params | AUC | AP | recall @ 2% FA | IoU | OOF net removal / loss |
|---|---|---|---|---|---|---|
| gru (G1 recipe) | 280k | 0.795 | 0.078 | 0.135 | 0.082 | 29% / 1.57 |
| gru_s1600 | 280k | 0.795 | 0.126 | 0.201 | 0.113 | 42% / 1.80 |
| **gru_s3200** | 280k | **0.837** | **0.205** | **0.309** | **0.164** | 43% / 1.82 |
| ff / cfc | 280k | 0.784 / 0.794 | 0.068 / 0.086 | 0.113 / 0.141 | 0.072 / 0.079 | 31% / 35% |
| gru_c5k / c20k / c80k | 4.6k / 22k / 82k | 0.619 / 0.769 / 0.796 | 0.036 / 0.060 / 0.080 | 0.04 / 0.09 / 0.13 | 0.038 / 0.063 / 0.081 | 0% / 29% / 31% |
| ff_c5k / c20k / c80k | 4.6k / 22k / 83k | 0.618 / 0.760 / 0.790 | 0.036 / 0.056 / 0.077 | 0.04 / 0.08 / 0.13 | 0.038 / 0.057 / 0.080 | 0% / 14% / 36% |
| gru_nogyro / nocount / flow | 280k | 0.792 / 0.794 / 0.792 | 0.075 / 0.080 / 0.072 | 0.14 / 0.14 / 0.12 | 0.078 / 0.083 / 0.074 | 32% / 32% / 30% |
| gru_depth (GT inverse depth) | 280k | **0.941** | **0.470** | **0.652** | **0.371** | 67% / 1.94 |
| gru_w25 / w100 | 280k | 0.782 / 0.766 | 0.060 / 0.075 | 0.10 / 0.13 | 0.061 / 0.072 | 28% / 13% |

**Item 5, event drop (`drop_table.md`).** Segmentation on 50%-event-drop test data:

| config | clean OOF AP | drop50 OOF AUC | drop50 OOF AP | drop50 eval AP | Δ drop50 OOF AP vs gru |
|---|---|---|---|---|---|
| gru (no drop training) | 0.078 | 0.775 | 0.076 | 0.100 | – |
| gru_dropfix (3 fixed draws) | 0.068 | 0.764 | 0.067 | 0.084 | −0.009 [−0.022, +0.004] |
| gru_dropres (draws resampled each epoch) | 0.080 | 0.773 | 0.075 | 0.099 | −0.001 [−0.017, +0.015] |

The base model already loses almost nothing at 50% drop. Drop training buys nothing, and fixed draws trend worse.

**Item 6, gyro lag.** Lag 0 vs −25 ms on imo_ll, phase1_now recipe, 5 seeds per arm. No metric moves (all Welch
p > 0.1; e.g. GRU within-window AUC 0.687 → 0.709, p = 0.26; CfC 0.704 → 0.705). See `lag0/lag0.md`.

## Caveats

- **Only 2 eval sequences.**
  - Bootstrap CIs that resample sequences are wide, and conflict2's 80% / 10% split dominates any comparison with it.
  - Model-level Welch p-values ignore sequence variance and are optimistic.
  - Treat a single-digit pp difference as noise.
- **4 folds, 1 seed for most ablations** (4 models each). Only the headline arm has 2 seeds (8 models). The brief
  asked for ≥ 3 seeds per arm (5 for headline claims). This is under that: GPU time went to breadth across items 3–5
  after the thermal throttling. A third seed of gru_s3200 and of the conflict2-OR pick would firm up the headline.
- Each ablation was scored once on eval at its own frozen pick. That makes 25 configs scored on the same 2 sequences,
  so some "held" verdicts will be lucky. The ranking above leans on OOF and eval agreeing.
- The OR pick's eval static loss (1.92) is close to the budget. On slow_0 it is 0.36 pp.
- Soft-flag picks: for exact ties the `pick` tie-break depends on hash-randomised set order. This only affects soft
  no-op picks at 0% removal.
- The 3200-step OOF AP learning curve is not monotone in every fold (e.g. f2 seed 1: 0.138 at 1600 steps, 0.125 at
  2400). With no checkpoint picking this is fine, but more steps is not a free lunch.
- Thermal throttling: some runs ran at a 75% or 50% GPU duty cycle. Throttling only inserts sleeps between steps and
  does not change the computation. Wall-clock times in the run JSONs are therefore not comparable.
- GT depth and GT flow inputs are oracles (from simulation GT) and are not deployable as-is.

## Commands

```sh
# env: PYTHONPATH=src .venv/Scripts/python   (all commands resumable; existing outputs are skipped)
python scripts/audit_b.py selfcheck                        # map engine == G1 numbers
python scripts/audit_b.py build_aux                        # GT ego-flow + inverse depth channels (w10)
python scripts/audit_b.py build_win                        # 25 / 100 ms window caches
python scripts/audit_b.py build_drop                       # 50%-drop training draws + held-out drop sets
python scripts/audit_b.py mapbase                          # none / fixed / conflict2 / oracle baselines on the CV folds
python scripts/audit_b.py queue gru,ff,cfc,...  [seeds]    # fold models (4 per config per seed)
python scripts/audit_b.py preddrop gru                     # 50%-drop predictions for existing runs
python scripts/audit_b.py post                             # OOF map sweeps + freeze choices + score frozen choices on eval
python scripts/audit_b.py run_eval gru,ff,cfc              # (report) freeze + score named configs once
python scripts/audit_b.py headline | oof_overview | full_table | figure    # tables / figure (report functions)
python scripts/audit_b_lag.py build && python scripts/audit_b_lag.py train && python scripts/audit_b_lag.py report
sh scripts/audit_b_chain2.sh ; sh scripts/audit_b_post.sh   # the drivers actually used
```

Opt-in throttling (the default is unchanged):

- `LIQUIDMAP_DUTY=0.5` sleeps (1/duty − 1) × each step's measured time.
- Every 30 s the GPU temperature is read. Above `LIQUIDMAP_TMAX` (80 °C) the sleep doubles until the temperature is
  below `LIQUIDMAP_TOK` (75 °C).
- A file `results/audit_b/DUTY` overrides the duty mid-run.
- `LIQUIDMAP_MAP_WORKERS=1` sets the map pool size.
- The log is `logs/throttle.log`.

## Files

- `runs/*.json`: one per fold model (config, learning curve, histograms for held-out / eval / slow / drop50).
- `map/*_oof{,_or,_full}.json`: OOF sweeps.
- `map/eval/*.json`: eval scores per (run, sequence, choice set).
- `eval_choices.json`: frozen picks.
- `oof.json`, `oof_table.md`, `item1_table.md`, `config_eval.md`, `drop_table.md`, `headline.{md,json}`,
  `figure.png`: tables and figure.
- `lag0/`: gyro-lag retrain.
- `logs/`: queue, post, throttle and GPU-sample logs.
