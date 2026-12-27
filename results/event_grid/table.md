| map | decay | precision | recall | precision_strict | recall_strict | ghost_ratio | ghost | static_recall_unseen | occupied |
|---|---|---|---|---|---|---|---|---|---|
| gt | none | – | – | – | – | 0.129 | 241 | 0.940 | 1648 |
| gt | fixed_2s | – | – | – | – | 0.121 | 222 | 0.933 | 1621 |
| gt | oracle | – | – | – | – | 0.000 | 0 | 0.750 | 1181 |
| gt | oracle_k3 | – | – | – | – | 0.078 | 113 | 0.879 | 1398 |
| gt | cfc_k3 | – | – | – | – | 0.129 | 241 | 0.938 | 1646 |
| gt | cfc_iou_k3 | – | – | – | – | 0.129 | 241 | 0.938 | 1647 |
| gt | count_k3 | – | – | – | – | 0.129 | 241 | 0.938 | 1647 |
| event | none | 0.345 | 0.729 | 0.119 | 0.283 | 0.212 | 424 | 0.611 | 2552 |
| event | fixed_2s | 0.360 | 0.700 | 0.123 | 0.269 | 0.216 | 369 | 0.541 | 2278 |
| event | oracle | 0.321 | 0.615 | 0.123 | 0.248 | 0.001 | 1 | 0.540 | 1985 |
| event | oracle_k3 | 0.318 | 0.687 | 0.114 | 0.257 | 0.142 | 220 | 0.584 | 2239 |
| event | cfc_k3 | 0.345 | 0.729 | 0.119 | 0.283 | 0.212 | 424 | 0.610 | 2549 |
| event | cfc_iou_k3 | 0.345 | 0.729 | 0.119 | 0.283 | 0.212 | 424 | 0.610 | 2549 |
| event | count_k3 | 0.345 | 0.729 | 0.119 | 0.283 | 0.212 | 424 | 0.611 | 2550 |

Per sequence (event map): precision / recall / ghost ratio / unseen static recall

| sequence | frames | travel (m) | EMVS density | none | fixed_2s | oracle | oracle_k3 | cfc_k3 | cfc_iou_k3 | count_k3 |
|---|---|---|---|---|---|---|---|---|---|---|
| scene13_dyn_test_05 | 56 | 0.39 | 1.9% | 0.48 / 0.97 / 0.027 / 0.680 | 0.50 / 0.97 / 0.025 / 0.623 | 0.49 / 0.97 / 0.000 / 0.667 | 0.48 / 0.97 / 0.023 / 0.676 | 0.48 / 0.97 / 0.027 / 0.678 | 0.48 / 0.97 / 0.027 / 0.679 | 0.48 / 0.97 / 0.027 / 0.679 |
| scene16_d_dyn_test_01 | 79 | 0.60 | 0.2% | 0.19 / 0.55 / 0.253 / 0.492 | 0.20 / 0.51 / 0.248 / 0.413 | 0.09 / 0.29 / 0.000 / 0.488 | 0.11 / 0.44 / 0.145 / 0.487 | 0.19 / 0.55 / 0.253 / 0.491 | 0.19 / 0.55 / 0.253 / 0.492 | 0.19 / 0.55 / 0.253 / 0.492 |
| scene16_d_dyn_test_04 | 66 | 0.49 | 0.2% | 0.37 / 0.66 / 0.356 / 0.661 | 0.38 / 0.62 / 0.375 / 0.588 | 0.38 / 0.58 / 0.002 / 0.464 | 0.36 / 0.65 / 0.256 / 0.589 | 0.37 / 0.66 / 0.356 / 0.661 | 0.37 / 0.66 / 0.356 / 0.661 | 0.37 / 0.66 / 0.356 / 0.661 |

Per sequence (GT-depth map): ghost ratio / unseen static recall

| sequence | none | fixed_2s | oracle | oracle_k3 | cfc_k3 | cfc_iou_k3 | count_k3 |
|---|---|---|---|---|---|---|---|
| scene13_dyn_test_05 | 0.029 / 0.967 | 0.028 / 0.957 | 0.000 / 0.896 | 0.026 / 0.950 | 0.029 / 0.963 | 0.029 / 0.964 | 0.029 / 0.961 |
| scene16_d_dyn_test_01 | 0.189 / 0.908 | 0.176 / 0.902 | 0.000 / 0.747 | 0.115 / 0.830 | 0.189 / 0.908 | 0.189 / 0.908 | 0.189 / 0.908 |
| scene16_d_dyn_test_04 | 0.169 / 0.945 | 0.161 / 0.941 | 0.000 / 0.608 | 0.092 / 0.857 | 0.169 / 0.942 | 0.169 / 0.942 | 0.169 / 0.945 |

Classifiers on these sequences (all scored patches; at reference frames: patch TPR / FPR)

| sequence | CfC AUC | count AUC | cfc | cfc_iou | count |
|---|---|---|---|---|---|
| scene13_dyn_test_05 | 0.569 | 0.579 | 0.14 / 0.051 | 0.13 / 0.043 | 0.06 / 0.036 |
| scene16_d_dyn_test_01 | 0.519 | 0.488 | 0.04 / 0.023 | 0.03 / 0.021 | 0.00 / 0.000 |
| scene16_d_dyn_test_04 | 0.519 | 0.599 | 0.04 / 0.010 | 0.03 / 0.009 | 0.00 / 0.003 |

## Round-2 classifier (B1 cfc_drop, 5 seeds, mean ± std over seeds; macro over the 3 sequences)

| map | decay | precision | recall | ghost_ratio | static_recall_unseen | occupied |
|---|---|---|---|---|---|---|
| gt | none | – | – | 0.129 | 0.940 | 1648 |
| gt | fixed_2s | – | – | 0.121 | 0.933 | 1621 |
| gt | oracle_k3 | – | – | 0.078 | 0.879 | 1398 |
| gt | cfc_k3 | – | – | 0.129 | 0.938 | 1646 |
| gt | round-2 CfC k3 (2% val FPR) | – | – | 0.129 ± 0.000 | 0.940 ± 0.000 | 1648 |
| gt | round-2 CfC k3 (best-IoU thr) | – | – | 0.127 ± 0.003 | 0.909 ± 0.049 | 1621 |
| gt | round-2 CfC k3 (within-window rank, 2% val FPR) | – | – | 0.129 ± 0.000 | 0.940 ± 0.000 | 1648 |
| event | none | 0.345 | 0.729 | 0.212 | 0.611 | 2552 |
| event | fixed_2s | 0.360 | 0.700 | 0.216 | 0.541 | 2278 |
| event | oracle_k3 | 0.318 | 0.687 | 0.142 | 0.584 | 2239 |
| event | cfc_k3 | 0.345 | 0.729 | 0.212 | 0.610 | 2549 |
| event | round-2 CfC k3 (2% val FPR) | 0.345 ± 0.000 | 0.729 ± 0.000 | 0.212 ± 0.000 | 0.611 ± 0.000 | 2552 |
| event | round-2 CfC k3 (best-IoU thr) | 0.342 ± 0.006 | 0.728 ± 0.002 | 0.209 ± 0.004 | 0.597 ± 0.025 | 2497 |
| event | round-2 CfC k3 (within-window rank, 2% val FPR) | 0.345 ± 0.000 | 0.729 ± 0.000 | 0.212 ± 0.000 | 0.611 ± 0.000 | 2551 |

Per sequence, event map, ghost ratio / unseen static recall (round-2 = mean over 5 seeds):

| sequence | none | oracle_k3 | round-1 cfc_k3 | round-2 k3 (2% FPR) | round-2 k3 (IoU thr) | round-2 k3 (rank) | round-2 AUC | round-2 patch TPR / FPR at ref frames (2% ; IoU ; rank) |
|---|---|---|---|---|---|---|---|---|
| scene13_dyn_test_05 | 0.027 / 0.680 | 0.023 / 0.676 | 0.027 / 0.678 | 0.027 / 0.680 | 0.027 / 0.664 | 0.027 / 0.680 | 0.680 | 0.02 / 0.005 ; 0.34 / 0.217 ; 0.06 / 0.020 |
| scene16_d_dyn_test_01 | 0.253 / 0.492 | 0.145 / 0.487 | 0.253 / 0.491 | 0.253 / 0.492 | 0.249 / 0.490 | 0.253 / 0.491 | 0.555 | 0.00 / 0.000 ; 0.23 / 0.176 ; 0.03 / 0.027 |
| scene16_d_dyn_test_04 | 0.356 / 0.661 | 0.256 / 0.589 | 0.356 / 0.661 | 0.356 / 0.661 | 0.351 / 0.636 | 0.356 / 0.661 | 0.670 | 0.01 / 0.001 ; 0.41 / 0.244 ; 0.06 / 0.017 |
