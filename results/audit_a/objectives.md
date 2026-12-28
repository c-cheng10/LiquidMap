# Item 1: verdicts under other map objectives (saved metrics only)

## A1 fixed-decay pick on train (#25)

Original pick (static recall incl. in-view − ghost, fixed family only): **fixed_2s**.

| objective | train pick (none allowed) | eval ghost ratio | eval unseen recall | eval ghosts removed vs none |
|---|---|---|---|---|
| equal | fixed_4s | 0.043 | 0.801 | 1% |
| ghost x0.5 | none | 0.043 | 0.802 | 0% |
| ghost x2 | fixed_2s | 0.041 | 0.798 | 3% |
| ghost x5 | fixed_1s | 0.038 | 0.783 | 11% |
| static x3 | none | 0.043 | 0.802 | 0% |
| conservative | fixed_2s | 0.041 | 0.798 | 3% |
| (original) | fixed_2s | 0.041 | 0.798 | 3% |

Fixed family on train (ghost ratio / unseen recall): none 0.035/0.796, fixed_0.25s 0.010/0.503, fixed_0.5s 0.017/0.644, fixed_1s 0.025/0.771, fixed_2s 0.030/0.791, fixed_4s 0.033/0.795, fixed_8s 0.034/0.795

## A6 noisy-oracle rows, base rule (eval; the split A6 used)

Yes = beats the best of none/fixed under that objective by > 0.001. conservative = removes > 1 pp more of no-decay's ghosts than the best fixed setting while losing ≤ 2 pp unseen recall.

| row | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|
| oracle_clean | yes | yes | yes | yes | yes | yes |
| px_miss0_fa0.005 | yes | no | yes | yes | no | no |
| px_miss0_fa0.01 | yes | no | yes | yes | no | no |
| px_miss0_fa0.02 | no | no | yes | yes | no | no |
| px_miss0.5_fa0 | yes | yes | yes | yes | yes | yes |
| px_miss0.25_fa0.01 | yes | no | yes | yes | no | no |
| patch_flip0 | no | no | yes | yes | no | no |
| patch_flip0.1 | no | no | no | yes | no | no |
| *best fixed* | none | none | none | fixed_1s | none | fixed_1s |

### Decay variants (A6 --variants, eval): FA tolerance and perfect-patch verdict per objective

| variant | equal: tol / patch | ghost x0.5: tol / patch | ghost x2: tol / patch | ghost x5: tol / patch | static x3: tol / patch | conservative: tol / patch |
|---|---|---|---|---|---|---|
| base | 0.012 / no | 0.005 / no | 0.030 / yes | 0.102 / yes | 0.003 / no | 0.000 / no |
| hl0.1 | 0.019 / yes | 0.008 / no | 0.046 / yes | 0.191 / yes | 0.005 / no | 0.000 / no |
| hl0.25 | 0.021 / yes | 0.008 / no | 0.050 / yes | 0.213 / yes | 0.005 / no | 0.010 / yes |
| hl0.5 | 0.029 / yes | 0.012 / no | 0.074 / yes | >0.25 / yes | 0.007 / no | 0.020 / yes |
| inview | 0.017 / no | 0.006 / no | 0.041 / yes | 0.109 / yes | 0.003 / no | 0.050 / yes |
| k2 | 0.032 / yes | 0.018 / no | 0.063 / yes | 0.185 / yes | 0.012 / no | 0.010 / no |
| k3 | 0.040 / yes | 0.024 / no | 0.074 / yes | 0.203 / yes | 0.019 / no | 0.020 / no |
| ema0.3 | 0.002 / no | 0.000 / no | 0.005 / no | 0.020 / yes | 0.000 / no | 0.000 / no |
| inview+k2 | 0.080 / yes | 0.039 / no | 0.143 / yes | >0.25 / yes | 0.023 / no | 0.100 / yes |
| *best fixed* | none | none | none | fixed_1s | none | fixed_1s |

### phase1_now map (now-trained cfc_drop), gt map (3 moving-eval sequences)

| row | ghost / unseen | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|---|
| none | 0.129 / 0.940 | no | no | no | no | no | no |
| fixed_2s | 0.121 / 0.933 | no | no | no | no | no | no |
| oracle_k3 | 0.078 / 0.879 | no | no | yes | yes | no | no |
| v2 | 0.129 / 0.939 | no | no | no | no | no | no |
| v2iou | 0.129 / 0.921 | no | no | no | no | no | no |
| v2rank | 0.129 / 0.938 | no | no | no | no | no | no |

### phase1_now map (now-trained cfc_drop), event map (3 moving-eval sequences)

| row | ghost / unseen | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|---|
| none | 0.212 / 0.611 | no | no | no | no | no | no |
| fixed_2s | 0.216 / 0.541 | no | no | no | no | no | no |
| oracle_k3 | 0.142 / 0.584 | yes | yes | yes | yes | no | no |
| v2 | 0.212 / 0.610 | no | no | no | no | no | no |
| v2iou | 0.211 / 0.595 | no | no | no | no | no | no |
| v2rank | 0.212 / 0.611 | no | no | no | no | no | no |

### event_grid round 2 (r2 cfc_drop), gt map (3 moving-eval sequences)

| row | ghost / unseen | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|---|
| none | 0.129 / 0.940 | no | no | no | no | no | no |
| fixed_2s | 0.121 / 0.933 | no | no | no | no | no | no |
| oracle_k3 | 0.078 / 0.879 | no | no | yes | yes | no | no |
| v2 | 0.129 / 0.940 | no | no | no | no | no | no |
| v2iou | 0.127 / 0.909 | no | no | no | no | no | no |
| v2rank | 0.129 / 0.940 | no | no | no | no | no | no |

### event_grid round 2 (r2 cfc_drop), event map (3 moving-eval sequences)

| row | ghost / unseen | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|---|
| none | 0.212 / 0.611 | no | no | no | no | no | no |
| fixed_2s | 0.216 / 0.541 | no | no | no | no | no | no |
| oracle_k3 | 0.142 / 0.584 | yes | yes | yes | yes | no | no |
| v2 | 0.212 / 0.611 | no | no | no | no | no | no |
| v2iou | 0.209 / 0.597 | no | no | no | no | no | yes |
| v2rank | 0.212 / 0.611 | no | no | no | no | no | no |

### sim eval_0 (GT depth)

| row | ghost ratio / ghosts per mover voxel / unseen | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|---|
| none | 0.0045 / 1.126 / 0.842 | no | no | no | no | no | no |
| fixed_2s | 0.0036 / 0.789 / 0.832 | no | no | no | no | no | no |
| oracle_k3 | 0.0011 / 0.187 / 0.842 | yes | yes | yes | yes | yes | yes |
| now_oracle_k3 | 0.0013 / 0.231 / 0.842 | yes | yes | yes | yes | yes | yes |
| patch_r1_fa0.02_k3 | 0.0018 / 0.383 / 0.842 | yes | yes | yes | yes | yes | yes |
| patch_r0.5_fa0.02_k3 | 0.0038 / 0.946 / 0.842 | no | no | yes | yes | no | no |
| gru k3 (2%) | 0.0043 / 1.068 / 0.841 | no | no | no | no | no | no |

### sim eval_1 (GT depth)

| row | ghost ratio / ghosts per mover voxel / unseen | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|---|
| none | 0.0047 / 4.040 / 0.851 | no | no | no | no | no | no |
| fixed_2s | 0.0034 / 2.507 / 0.839 | no | no | no | no | no | no |
| oracle_k3 | 0.0013 / 1.015 / 0.851 | yes | yes | yes | yes | yes | yes |
| now_oracle_k3 | 0.0013 / 1.015 / 0.851 | yes | yes | yes | yes | yes | yes |
| patch_r1_fa0.02_k3 | 0.0020 / 1.590 / 0.851 | yes | yes | yes | yes | yes | yes |
| patch_r0.5_fa0.02_k3 | 0.0040 / 3.397 / 0.851 | no | no | yes | yes | no | no |
| gru k3 (2%) | 0.0034 / 2.882 / 0.848 | no | no | no | yes | no | no |

### sim slow_0 (GT depth)

| row | ghost ratio / ghosts per mover voxel / unseen | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|---|
| none | 0.0051 / 0.108 / 0.680 | no | no | no | no | no | no |
| fixed_2s | 0.0045 / 0.092 / 0.672 | no | no | no | no | no | no |
| oracle_k3 | 0.0004 / 0.008 / 0.679 | yes | yes | yes | yes | yes | yes |
| now_oracle_k3 | 0.0008 / 0.016 / 0.679 | yes | yes | yes | yes | yes | yes |
| patch_r1_fa0.02_k3 | 0.0011 / 0.023 / 0.679 | yes | yes | yes | yes | yes | yes |
| patch_r0.5_fa0.02_k3 | 0.0037 / 0.078 / 0.679 | yes | no | yes | yes | no | yes |
| gru k3 (2%) | 0.0050 / 0.106 / 0.679 | no | no | no | no | no | no |

### sim_v2e eval_0 (GT depth)

| row | ghost ratio / ghosts per mover voxel / unseen | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|---|
| none | 0.0045 / 1.126 / 0.842 | no | no | no | no | no | no |
| fixed_2s | 0.0036 / 0.790 / 0.832 | no | no | no | no | no | no |
| oracle_k3 | 0.0011 / 0.187 / 0.842 | yes | yes | yes | yes | yes | yes |
| now_oracle_k3 | 0.0013 / 0.231 / 0.842 | yes | yes | yes | yes | yes | yes |
| patch_r1_fa0.02_k3 | 0.0018 / 0.383 / 0.842 | yes | yes | yes | yes | yes | yes |
| patch_r0.5_fa0.02_k3 | 0.0038 / 0.946 / 0.842 | no | no | yes | yes | no | no |
| cfc k3 (2%) | 0.0044 / 1.100 / 0.842 | no | no | no | no | no | no |

### sim_v2e eval_1 (GT depth)

| row | ghost ratio / ghosts per mover voxel / unseen | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|---|
| none | 0.0047 / 4.041 / 0.851 | no | no | no | no | no | no |
| fixed_2s | 0.0034 / 2.508 / 0.839 | no | no | no | no | no | no |
| oracle_k3 | 0.0013 / 1.016 / 0.851 | yes | yes | yes | yes | yes | yes |
| now_oracle_k3 | 0.0013 / 1.016 / 0.851 | yes | yes | yes | yes | yes | yes |
| patch_r1_fa0.02_k3 | 0.0020 / 1.591 / 0.851 | yes | yes | yes | yes | yes | yes |
| patch_r0.5_fa0.02_k3 | 0.0040 / 3.398 / 0.851 | no | no | yes | yes | no | no |
| cfc k3 (2%) | 0.0035 / 2.966 / 0.845 | no | no | no | no | no | no |

### sim_v2e slow_0 (GT depth)

| row | ghost ratio / ghosts per mover voxel / unseen | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|---|
| none | 0.0051 / 0.108 / 0.680 | no | no | no | no | no | no |
| fixed_2s | 0.0045 / 0.092 / 0.672 | no | no | no | no | no | no |
| oracle_k3 | 0.0004 / 0.008 / 0.679 | yes | yes | yes | yes | yes | yes |
| now_oracle_k3 | 0.0008 / 0.016 / 0.679 | yes | yes | yes | yes | yes | yes |
| patch_r1_fa0.02_k3 | 0.0011 / 0.023 / 0.679 | yes | yes | yes | yes | yes | yes |
| patch_r0.5_fa0.02_k3 | 0.0037 / 0.078 / 0.679 | yes | no | yes | yes | no | yes |
| cfc k3 (2%) | 0.0040 / 0.083 / 0.678 | no | no | no | yes | no | yes |

### M3ED hover

| row | ghost / unseen | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|---|
| none | 0.000 / 0.900 | no | no | no | no | no | no |
| fixed_0.5s | 0.000 / 0.685 | no | no | no | no | no | no |
| fixed_2s | 0.000 / 0.886 | no | no | no | no | no | no |
| candidate | 0.000 / 0.900 | no | no | no | no | no | no |
| candidate_k3 | 0.000 / 0.900 | no | no | no | no | no | no |
| cfc_drop_s0_k3 | 0.000 / 0.900 | no | no | no | no | no | no |
| gru_drop_s0_k3 | 0.000 / 0.900 | no | no | no | no | no | no |
| count / window median_k3 | 0.000 / 0.900 | no | no | no | no | no | no |

### M3ED slow

| row | ghost / unseen | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|---|
| none | 0.001 / 0.718 | no | no | no | no | no | no |
| fixed_0.5s | 0.001 / 0.462 | no | no | no | no | no | no |
| fixed_2s | 0.001 / 0.700 | no | no | no | no | no | no |
| candidate | 0.000 / 0.716 | no | no | no | yes | no | yes |
| candidate_k3 | 0.001 / 0.718 | no | no | no | no | no | no |
| cfc_drop_s0_k3 | 0.001 / 0.699 | no | no | no | no | no | no |
| gru_drop_s0_k3 | 0.001 / 0.705 | no | no | no | no | no | no |
| count / window median_k3 | 0.001 / 0.685 | no | no | no | no | no | no |

### M3ED median

| row | ghost / unseen | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|---|
| none | 0.032 / 0.958 | no | no | no | no | no | no |
| fixed_0.5s | 0.017 / 0.562 | no | no | no | no | no | no |
| fixed_2s | 0.031 / 0.944 | no | no | no | no | no | no |
| candidate | 0.000 / 0.914 | no | no | yes | yes | no | no |
| candidate_k3 | 0.030 / 0.955 | no | no | yes | yes | no | yes |
| cfc_drop_s0_k3 | 0.032 / 0.957 | no | no | no | no | no | no |
| gru_drop_s0_k3 | 0.032 / 0.957 | no | no | no | no | no | no |
| count / window median_k3 | 0.032 / 0.941 | no | no | no | no | no | no |

### M3ED fast

| row | ghost / unseen | equal | ghost x0.5 | ghost x2 | ghost x5 | static x3 | conservative |
|---|---|---|---|---|---|---|---|
| none | 0.030 / 0.955 | no | no | no | no | no | no |
| fixed_0.5s | 0.008 / 0.567 | no | no | no | no | no | no |
| fixed_2s | 0.023 / 0.938 | no | no | no | no | no | no |
| candidate | 0.000 / 0.931 | yes | no | yes | yes | no | no |
| candidate_k3 | 0.029 / 0.954 | no | no | no | no | no | no |
| cfc_drop_s0_k3 | 0.030 / 0.953 | no | no | no | no | no | no |
| gru_drop_s0_k3 | 0.030 / 0.952 | no | no | no | no | no | no |
| count / window median_k3 | 0.030 / 0.946 | no | no | no | no | no | no |

