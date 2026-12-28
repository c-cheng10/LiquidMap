# Item 8: 'moving now' threshold 1 / 2 / 4 / 8 px

Survival = share of protocol mover patches kept as movers.

| split | 1 px | 2 px | 4 px | 8 px |
|---|---|---|---|---|
| train | 49% (14663) | 45% (13450) | 34% (10073) | 10% (3050) |
| eval | 43% (2451) | 34% (1944) | 29% (1650) | 25% (1430) |

Classifier ranking on moving-eval at each threshold (drop 0; mean over seeds): within-window AUC / pooled recall@2% FPR

| arm | 1 px | 2 px | 4 px | 8 px |
|---|---|---|---|---|
| r2 cfc | 0.696 / 0.040 | 0.707 / 0.048 | 0.719 / 0.056 | 0.728 / 0.062 |
| r2 gru | 0.680 / 0.053 | 0.692 / 0.064 | 0.711 / 0.075 | 0.720 / 0.084 |
| r2 cfc_drop | 0.693 / 0.054 | 0.708 / 0.064 | 0.728 / 0.072 | 0.734 / 0.081 |
| r2 gru_drop | 0.656 / 0.048 | 0.665 / 0.059 | 0.677 / 0.070 | 0.686 / 0.079 |
| now cfc | 0.694 / 0.034 | 0.704 / 0.037 | 0.729 / 0.044 | 0.734 / 0.038 |
| now gru | 0.678 / 0.053 | 0.687 / 0.061 | 0.716 / 0.072 | 0.725 / 0.071 |
| now cfc_drop | 0.695 / 0.047 | 0.704 / 0.052 | 0.736 / 0.062 | 0.746 / 0.056 |
| now gru_drop | 0.665 / 0.055 | 0.674 / 0.063 | 0.695 / 0.075 | 0.706 / 0.074 |

- 1 px, ranking by within-window AUC: r2 cfc > now cfc_drop > now cfc > r2 cfc_drop > r2 gru > now gru > now gru_drop > r2 gru_drop
- 2 px, ranking by within-window AUC: r2 cfc_drop > r2 cfc > now cfc > now cfc_drop > r2 gru > now gru > now gru_drop > r2 gru_drop
- 4 px, ranking by within-window AUC: now cfc_drop > now cfc > r2 cfc_drop > r2 cfc > now gru > r2 gru > now gru_drop > r2 gru_drop
- 8 px, ranking by within-window AUC: now cfc_drop > r2 cfc_drop > now cfc > r2 cfc > now gru > r2 gru > now gru_drop > r2 gru_drop
