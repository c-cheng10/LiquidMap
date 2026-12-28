
## Round-2 classifier (B1 cfc_drop, 5 seeds, mean ± std over seeds; macro over the 3 sequences)

| map | decay | precision | recall | ghost_ratio | static_recall_unseen | occupied |
|---|---|---|---|---|---|---|
| gt | none | – | – | 0.129 | 0.940 | 1648 |
| gt | fixed_2s | – | – | 0.121 | 0.933 | 1621 |
| gt | oracle_k3 | – | – | 0.078 | 0.879 | 1398 |
| gt | cfc_k3 | – | – | 0.129 | 0.938 | 1646 |
| gt | round-2 CfC k3 (2% val FPR) | – | – | 0.129 ± 0.000 | 0.939 ± 0.000 | 1648 |
| gt | round-2 CfC k3 (best-IoU thr) | – | – | 0.129 ± 0.000 | 0.921 ± 0.010 | 1629 |
| gt | round-2 CfC k3 (within-window rank, 2% val FPR) | – | – | 0.129 ± 0.000 | 0.938 ± 0.000 | 1647 |
| event | none | 0.345 | 0.729 | 0.212 | 0.611 | 2552 |
| event | fixed_2s | 0.360 | 0.700 | 0.216 | 0.541 | 2278 |
| event | oracle_k3 | 0.318 | 0.687 | 0.142 | 0.584 | 2239 |
| event | cfc_k3 | 0.345 | 0.729 | 0.212 | 0.610 | 2549 |
| event | round-2 CfC k3 (2% val FPR) | 0.345 ± 0.000 | 0.729 ± 0.000 | 0.212 ± 0.000 | 0.610 ± 0.000 | 2549 |
| event | round-2 CfC k3 (best-IoU thr) | 0.336 ± 0.005 | 0.728 ± 0.001 | 0.211 ± 0.002 | 0.595 ± 0.008 | 2455 |
| event | round-2 CfC k3 (within-window rank, 2% val FPR) | 0.345 ± 0.000 | 0.729 ± 0.000 | 0.212 ± 0.000 | 0.611 ± 0.000 | 2551 |

Per sequence, event map, ghost ratio / unseen static recall (round-2 = mean over 5 seeds):

| sequence | none | oracle_k3 | round-1 cfc_k3 | round-2 k3 (2% FPR) | round-2 k3 (IoU thr) | round-2 k3 (rank) | round-2 AUC | round-2 patch TPR / FPR at ref frames (2% ; IoU ; rank) |
|---|---|---|---|---|---|---|---|---|
| scene13_dyn_test_05 | 0.027 / 0.680 | 0.023 / 0.676 | 0.027 / 0.678 | 0.027 / 0.679 | 0.028 / 0.659 | 0.027 / 0.680 | 0.654 | 0.10 / 0.072 ; 0.48 / 0.354 ; 0.07 / 0.019 |
| scene16_d_dyn_test_01 | 0.253 / 0.492 | 0.145 / 0.487 | 0.253 / 0.491 | 0.253 / 0.492 | 0.243 / 0.485 | 0.253 / 0.491 | 0.531 | 0.02 / 0.006 ; 0.72 / 0.674 ; 0.03 / 0.025 |
| scene16_d_dyn_test_04 | 0.356 / 0.661 | 0.256 / 0.589 | 0.356 / 0.661 | 0.356 / 0.661 | 0.360 / 0.642 | 0.356 / 0.661 | 0.592 | 0.04 / 0.003 ; 0.63 / 0.509 ; 0.06 / 0.016 |

## Correction (audit batch A, AUDIT bug 1)

The "round-2 AUC" and "patch TPR / FPR at ref frames" columns above use the cache's **old** (protocol-mover) labels, although the
model here was trained on "moving now" labels. Corrected values beside the old ones (2% val-FPR threshold; mean over 5 seeds;
computed by `scripts/audit_a.py eg_labels`, which reproduces the old columns exactly). The map columns are unaffected.

| sequence | AUC, old labels (table) | AUC, moving-now labels | patch TPR / FPR, old labels (table) | patch TPR / FPR, moving-now labels |
|---|---|---|---|---|
| scene13_dyn_test_05 | 0.654 | 0.632 | 0.10 / 0.072 | 0.11 / 0.072 |
| scene16_d_dyn_test_01 | 0.531 | 0.574 | 0.02 / 0.006 | 0.06 / 0.006 |
| scene16_d_dyn_test_04 | 0.592 | 0.323 | 0.04 / 0.003 | 0.02 / 0.003 |
