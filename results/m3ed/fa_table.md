**raw** (885 windows, 350932 static / 8059 candidate / 41973 ignored patches; median events per scored patch: raw 3165, seen 3165, EVIMO2 val 410)

| method | static patches flagged (FA) | FA < 1 m/s | FA 1-3 m/s | FA > 3 m/s | candidate patches flagged | AUC candidate vs static | EVIMO2 eval FPR at same thr |
|---|---|---|---|---|---|---|---|
| CfC drop-trained (now) | 0.035 ± 0.015 | 0.048 | 0.042 | 0.024 | 0.018 ± 0.009 | 0.437 ± 0.005 | 0.052 |
| GRU drop-trained (now) | 0.044 ± 0.022 | 0.057 | 0.051 | 0.033 | 0.029 ± 0.017 | 0.470 ± 0.010 | 0.042 |
| event count | 0.709 | 0.555 | 0.732 | 0.752 | 0.580 | 0.444 | 0.013 |
| count / window median | 0.060 | 0.079 | 0.065 | 0.048 | 0.071 | 0.448 | 0.090 |

**matched** (885 windows, 350932 static / 8059 candidate / 41973 ignored patches; median events per scored patch: raw 3165, seen 393, EVIMO2 val 410)

| method | static patches flagged (FA) | FA < 1 m/s | FA 1-3 m/s | FA > 3 m/s | candidate patches flagged | AUC candidate vs static | EVIMO2 eval FPR at same thr |
|---|---|---|---|---|---|---|---|
| CfC drop-trained (now) | 0.046 ± 0.008 | 0.060 | 0.058 | 0.032 | 0.028 ± 0.005 | 0.442 ± 0.010 | 0.052 |
| GRU drop-trained (now) | 0.048 ± 0.006 | 0.063 | 0.058 | 0.033 | 0.033 ± 0.003 | 0.491 ± 0.010 | 0.042 |
| event count | 0.085 | 0.070 | 0.097 | 0.081 | 0.113 | 0.467 | 0.013 |
| count / window median | 0.053 | 0.075 | 0.053 | 0.043 | 0.065 | 0.452 | 0.090 |

Static patches per speed bin: [63052, 131733, 156147].

**Feature gap, static patches** (median; share of M3ED samples outside EVIMO2 val's 1-99% range)

| feature | EVIMO2 val median [p1, p99] | M3ED raw median (outside) | M3ED matched median (outside) |
|---|---|---|---|
| pk gap log1p ms | 0.634 [0.49, 2.52] | 0.555 (3%) | 0.641 (8%) |
| pk ON frac | 0.605 [0, 1] | 0.535 (0%) | 0.535 (0%) |
| pk spread | 0.308 [0.105, 0.414] | 0.366 (1%) | 0.361 (2%) |
| pk |rot flow| px/ms | 0.162 [0.0336, 0.505] | 0.106 (23%) | 0.109 (22%) |
| pk |obs vel| px/ms | 0.158 [0.0161, 0.543] | 0.174 (3%) | 0.174 (6%) |
| n packets | 52 [3, 64] | 64 (0%) | 51 (5%) |
| log1p count | 6.02 [3.18, 7.3] | 8.1 (69%) | 6 (13%) |
| ctx count_rel_median | 0.147 [-2.7, 1.53] | 0.053 (11%) | 0.0278 (11%) |
| ctx count_rel_mean | 0.00336 [-2.9, 1.28] | -0.197 (11%) | -0.218 (11%) |
| ctx imu_resid_rel | 0.0261 [-1.24, 0.733] | 0 (0%) | 0 (0%) |
| ctx flow_gain_rel | 0 [-0.31, 0.836] | 0 (0%) | 0 (0%) |
| ctx flow_dev_rel | 0.833 [0, 7.07] | 0.833 (1%) | 0.833 (2%) |
| ctx flow_mag_rel | 0.833 [0, 7.07] | 0.833 (1%) | 0.833 (1%) |
| ctx log_count | 6.02 [3.18, 7.3] | 8.1 (69%) | 6 (13%) |
| ctx rot_flow_mag | 0.163 [0.033, 0.511] | 0.159 (13%) | 0.159 (13%) |
