| decay | hover: ghost ratio / unseen static recall | slow: ghost ratio / unseen static recall | median: ghost ratio / unseen static recall | fast: ghost ratio / unseen static recall |
|---|---|---|---|---|
| no decay | 0.000 / 0.900 | 0.001 / 0.718 | 0.032 / 0.958 | 0.030 / 0.955 |
| fixed 0.5 s | 0.000 / 0.685 | 0.001 / 0.462 | 0.017 / 0.562 | 0.008 / 0.567 |
| fixed 2 s (A1 pick) | 0.000 / 0.886 | 0.001 / 0.700 | 0.031 / 0.944 | 0.023 / 0.938 |
| candidate-oracle (semantics car/person, k0) | 0.000 / 0.900 | 0.000 / 0.716 | 0.000 / 0.914 | 0.000 / 0.931 |
| candidate-oracle k3 | 0.000 / 0.900 | 0.001 / 0.718 | 0.030 / 0.955 | 0.029 / 0.954 |
| CfC-k3 (cfc_drop now, 5 seeds) | 0.000 ± 0.000 / 0.900 ± 0.000 | 0.001 ± 0.000 / 0.705 ± 0.009 | 0.032 ± 0.000 / 0.957 ± 0.000 | 0.030 ± 0.000 / 0.953 ± 0.001 |
| GRU-k3 (gru_drop now, seed 0) | 0.000 / 0.900 | 0.001 / 0.705 | 0.032 / 0.957 | 0.030 / 0.952 |
| count/median-k3 | 0.000 / 0.900 | 0.001 / 0.685 | 0.032 / 0.941 | 0.030 / 0.946 |

| segment | frames | speed mean / max (m/s) | ang. speed mean (deg/s) | travel (m) | grid | candidate pixel share |
|---|---|---|---|---|---|---|
| hover | 0-99 | 0.02 / 0.04 | 0.2 | 0 | 101x35x107 @ 0.5 m | 0.0001 |
| slow | 100-199 | 1.14 / 5.69 | 7.8 | 11 | 83x37x104 @ 0.5 m | 0.0003 |
| median | 200-299 | 3.73 / 6.69 | 28.8 | 37 | 115x48x118 @ 0.5 m | 0.0310 |
| fast | 300-399 | 4.22 / 7.83 | 26.2 | 42 | 98x24x49 @ 0.5 m | 0.0007 |
