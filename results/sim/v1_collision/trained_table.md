**Sim-trained (sim train x3, early stop on sim val), 'moving now' labels, drop 00%**

| method | speed | within-window AUC | recall@2% pooled | recall@2% window | recall@5% pooled | recall at val 2% thr | realised FPR |
|---|---|---|---|---|---|---|---|
| cfc | fast | 0.802 ± 0.021 | 0.211 ± 0.059 | 0.095 ± 0.009 | 0.385 ± 0.050 | 0.313 ± 0.052 | 0.035 ± 0.001 |
| cfc | slow | 0.824 ± 0.058 | 0.262 ± 0.078 | 0.359 ± 0.103 | 0.419 ± 0.082 | 0.145 ± 0.089 | 0.012 ± 0.010 |
| gru | fast | 0.814 ± 0.017 | 0.292 ± 0.080 | 0.110 ± 0.011 | 0.492 ± 0.053 | 0.458 ± 0.057 | 0.043 ± 0.011 |
| gru | slow | 0.820 ± 0.074 | 0.328 ± 0.091 | 0.327 ± 0.097 | 0.452 ± 0.140 | 0.137 ± 0.113 | 0.003 ± 0.002 |
| cfc_drop | fast | 0.796 ± 0.017 | 0.136 ± 0.070 | 0.088 ± 0.010 | 0.300 ± 0.043 | 0.227 ± 0.038 | 0.034 ± 0.010 |
| cfc_drop | slow | 0.921 ± 0.029 | 0.463 ± 0.125 | 0.452 ± 0.078 | 0.600 ± 0.109 | 0.245 ± 0.219 | 0.008 ± 0.012 |
| gru_drop | fast | 0.801 ± 0.013 | 0.205 ± 0.060 | 0.095 ± 0.014 | 0.365 ± 0.040 | 0.284 ± 0.034 | 0.032 ± 0.009 |
| gru_drop | slow | 0.889 ± 0.059 | 0.367 ± 0.071 | 0.385 ± 0.080 | 0.518 ± 0.098 | 0.126 ± 0.069 | 0.005 ± 0.008 |
| count_plus | fast | 0.713 | 0.006 | 0.032 | 0.048 | 0.010 | 0.023 |
| count_plus | slow | 0.878 | 0.308 | 0.423 | 0.409 | 0.000 | 0.000 |
| count_rel_median | fast | 0.713 | 0.037 | 0.032 | 0.075 | 0.015 | 0.005 |
| count_rel_median | slow | 0.878 | 0.322 | 0.423 | 0.505 | 0.120 | 0.007 |

**Sim-trained (sim train x3, early stop on sim val), 'moving now' labels, drop 50%**

| method | speed | within-window AUC | recall@2% pooled | recall@2% window | recall@5% pooled | recall at val 2% thr | realised FPR |
|---|---|---|---|---|---|---|---|
| cfc | fast | 0.797 ± 0.014 | 0.219 ± 0.042 | 0.091 ± 0.010 | 0.360 ± 0.043 | 0.183 ± 0.042 | 0.015 ± 0.001 |
| cfc | slow | 0.817 ± 0.036 | 0.190 ± 0.077 | 0.299 ± 0.082 | 0.356 ± 0.108 | 0.098 ± 0.055 | 0.008 ± 0.006 |
| gru | fast | 0.792 ± 0.019 | 0.262 ± 0.058 | 0.106 ± 0.010 | 0.428 ± 0.035 | 0.228 ± 0.041 | 0.015 ± 0.004 |
| gru | slow | 0.793 ± 0.060 | 0.266 ± 0.075 | 0.282 ± 0.071 | 0.382 ± 0.102 | 0.096 ± 0.113 | 0.001 ± 0.001 |
| cfc_drop | fast | 0.801 ± 0.015 | 0.157 ± 0.063 | 0.093 ± 0.011 | 0.322 ± 0.033 | 0.248 ± 0.041 | 0.034 ± 0.010 |
| cfc_drop | slow | 0.906 ± 0.025 | 0.426 ± 0.128 | 0.410 ± 0.084 | 0.554 ± 0.088 | 0.218 ± 0.211 | 0.008 ± 0.013 |
| gru_drop | fast | 0.799 ± 0.014 | 0.220 ± 0.052 | 0.099 ± 0.011 | 0.380 ± 0.034 | 0.301 ± 0.038 | 0.033 ± 0.010 |
| gru_drop | slow | 0.891 ± 0.037 | 0.356 ± 0.102 | 0.364 ± 0.088 | 0.512 ± 0.106 | 0.099 ± 0.058 | 0.003 ± 0.005 |
| count_plus | fast | 0.712 | 0.007 | 0.032 | 0.048 | 0.000 | 0.000 |
| count_plus | slow | 0.876 | 0.312 | 0.423 | 0.409 | 0.000 | 0.000 |
| count_rel_median | fast | 0.712 | 0.039 | 0.032 | 0.085 | 0.010 | 0.003 |
| count_rel_median | slow | 0.876 | 0.351 | 0.423 | 0.548 | 0.029 | 0.003 |

**Sim-trained (sim train x3, early stop on sim val), 'moving now' labels, drop 90%**

| method | speed | within-window AUC | recall@2% pooled | recall@2% window | recall@5% pooled | recall at val 2% thr | realised FPR |
|---|---|---|---|---|---|---|---|
| cfc | fast | 0.692 ± 0.035 | 0.044 ± 0.024 | 0.052 ± 0.007 | 0.105 ± 0.046 | 0.058 ± 0.024 | 0.034 ± 0.020 |
| cfc | slow | 0.653 ± 0.057 | 0.054 ± 0.041 | 0.106 ± 0.099 | 0.096 ± 0.049 | 0.046 ± 0.040 | 0.023 ± 0.026 |
| gru | fast | 0.629 ± 0.038 | 0.060 ± 0.034 | 0.053 ± 0.013 | 0.098 ± 0.043 | 0.031 ± 0.024 | 0.007 ± 0.003 |
| gru | slow | 0.480 ± 0.049 | 0.123 ± 0.095 | 0.106 ± 0.095 | 0.163 ± 0.102 | 0.052 ± 0.077 | 0.000 ± 0.001 |
| cfc_drop | fast | 0.783 ± 0.018 | 0.194 ± 0.038 | 0.092 ± 0.008 | 0.328 ± 0.015 | 0.233 ± 0.055 | 0.028 ± 0.012 |
| cfc_drop | slow | 0.826 ± 0.027 | 0.305 ± 0.092 | 0.341 ± 0.070 | 0.406 ± 0.086 | 0.162 ± 0.181 | 0.011 ± 0.018 |
| gru_drop | fast | 0.776 ± 0.015 | 0.234 ± 0.045 | 0.100 ± 0.012 | 0.372 ± 0.031 | 0.263 ± 0.032 | 0.025 ± 0.008 |
| gru_drop | slow | 0.808 ± 0.041 | 0.321 ± 0.079 | 0.334 ± 0.055 | 0.444 ± 0.077 | 0.062 ± 0.042 | 0.001 ± 0.001 |
| count_plus | fast | 0.712 | 0.007 | 0.033 | 0.047 | 0.000 | 0.000 |
| count_plus | slow | 0.879 | 0.308 | 0.409 | 0.423 | 0.000 | 0.000 |
| count_rel_median | fast | 0.712 | 0.038 | 0.033 | 0.083 | 0.005 | 0.002 |
| count_rel_median | slow | 0.879 | 0.332 | 0.409 | 0.505 | 0.000 | 0.000 |

**CfC − GRU (Welch t, seed-bootstrap 95% CI, n = 5 vs 5)**

| pair | metric | drop | speed | diff | p | 95% CI |
|---|---|---|---|---|---|---|
| cfc-gru | within_window_auc | 00% | fast | -0.011 | 0.434 | [-0.035, +0.012] |
| cfc-gru | within_window_auc | 00% | slow | +0.005 | 0.925 | [-0.079, +0.088] |
| cfc-gru | within_window_auc | 50% | fast | +0.004 | 0.724 | [-0.015, +0.026] |
| cfc-gru | within_window_auc | 50% | slow | +0.024 | 0.520 | [-0.034, +0.088] |
| cfc-gru | within_window_auc | 90% | fast | +0.063 | 0.040 | [+0.017, +0.107] |
| cfc-gru | within_window_auc | 90% | slow | +0.173 | 0.002 | [+0.108, +0.241] |
| cfc-gru | roc_pooled_2 | 00% | fast | -0.081 | 0.144 | [-0.166, +0.006] |
| cfc-gru | roc_pooled_2 | 00% | slow | -0.066 | 0.301 | [-0.172, +0.040] |
| cfc-gru | roc_pooled_2 | 50% | fast | -0.042 | 0.274 | [-0.104, +0.020] |
| cfc-gru | roc_pooled_2 | 50% | slow | -0.076 | 0.196 | [-0.170, +0.018] |
| cfc-gru | roc_pooled_2 | 90% | fast | -0.016 | 0.464 | [-0.054, +0.019] |
| cfc-gru | roc_pooled_2 | 90% | slow | -0.069 | 0.234 | [-0.172, +0.006] |
| cfc-gru | roc_window_2 | 00% | fast | -0.015 | 0.075 | [-0.027, -0.002] |
| cfc-gru | roc_window_2 | 00% | slow | +0.032 | 0.666 | [-0.093, +0.155] |
| cfc-gru | roc_window_2 | 50% | fast | -0.015 | 0.068 | [-0.028, -0.002] |
| cfc-gru | roc_window_2 | 50% | slow | +0.017 | 0.758 | [-0.074, +0.112] |
| cfc-gru | roc_window_2 | 90% | fast | -0.001 | 0.904 | [-0.013, +0.013] |
| cfc-gru | roc_window_2 | 90% | slow | +0.000 | 1.000 | [-0.116, +0.121] |
| cfc_drop-gru_drop | within_window_auc | 00% | fast | -0.005 | 0.653 | [-0.023, +0.015] |
| cfc_drop-gru_drop | within_window_auc | 00% | slow | +0.033 | 0.359 | [-0.018, +0.095] |
| cfc_drop-gru_drop | within_window_auc | 50% | fast | +0.001 | 0.907 | [-0.016, +0.020] |
| cfc_drop-gru_drop | within_window_auc | 50% | slow | +0.015 | 0.514 | [-0.022, +0.057] |
| cfc_drop-gru_drop | within_window_auc | 90% | fast | +0.006 | 0.602 | [-0.013, +0.028] |
| cfc_drop-gru_drop | within_window_auc | 90% | slow | +0.019 | 0.473 | [-0.020, +0.066] |
| cfc_drop-gru_drop | roc_pooled_2 | 00% | fast | -0.070 | 0.169 | [-0.148, +0.012] |
| cfc_drop-gru_drop | roc_pooled_2 | 00% | slow | +0.095 | 0.231 | [-0.029, +0.223] |
| cfc_drop-gru_drop | roc_pooled_2 | 50% | fast | -0.062 | 0.167 | [-0.133, +0.011] |
| cfc_drop-gru_drop | roc_pooled_2 | 50% | slow | +0.070 | 0.417 | [-0.078, +0.213] |
| cfc_drop-gru_drop | roc_pooled_2 | 90% | fast | -0.040 | 0.210 | [-0.093, +0.009] |
| cfc_drop-gru_drop | roc_pooled_2 | 90% | slow | -0.016 | 0.795 | [-0.128, +0.084] |
| cfc_drop-gru_drop | roc_window_2 | 00% | fast | -0.007 | 0.427 | [-0.022, +0.008] |
| cfc_drop-gru_drop | roc_window_2 | 00% | slow | +0.067 | 0.261 | [-0.028, +0.165] |
| cfc_drop-gru_drop | roc_window_2 | 50% | fast | -0.006 | 0.489 | [-0.019, +0.008] |
| cfc_drop-gru_drop | roc_window_2 | 50% | slow | +0.045 | 0.479 | [-0.066, +0.150] |
| cfc_drop-gru_drop | roc_window_2 | 90% | fast | -0.008 | 0.319 | [-0.021, +0.006] |
| cfc_drop-gru_drop | roc_window_2 | 90% | slow | +0.008 | 0.868 | [-0.070, +0.086] |

Per arm: params, val within-window AUC per seed, best epoch per seed: cfc 4990 / 0.773, 0.773, 0.766, 0.780, 0.767 / [7, 8, 4, 14, 6]; gru 4993 / 0.768, 0.770, 0.782, 0.780, 0.781 / [5, 12, 3, 24, 14]; cfc_drop 4990 / 0.762, 0.775, 0.758, 0.766, 0.766 / [3, 14, 3, 10, 6]; gru_drop 4993 / 0.756, 0.764, 0.781, 0.761, 0.772 / [5, 6, 11, 18, 7]
