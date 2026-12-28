**Sim-trained (sim train x3, early stop on sim val), 'moving now' labels, drop 00%**

| method | speed | within-window AUC | recall@2% pooled | recall@2% window | recall@5% pooled | recall at val 2% thr | realised FPR |
|---|---|---|---|---|---|---|---|
| cfc | fast | 0.852 ± 0.007 | 0.267 ± 0.036 | 0.151 ± 0.025 | 0.396 ± 0.044 | 0.230 ± 0.044 | 0.015 ± 0.004 |
| cfc | slow | 0.640 ± 0.123 | 0.142 ± 0.072 | 0.090 ± 0.078 | 0.214 ± 0.109 | 0.051 ± 0.026 | 0.004 ± 0.002 |
| gru | fast | 0.851 ± 0.005 | 0.295 ± 0.016 | 0.165 ± 0.010 | 0.428 ± 0.026 | 0.258 ± 0.014 | 0.015 ± 0.003 |
| gru | slow | 0.661 ± 0.100 | 0.155 ± 0.024 | 0.101 ± 0.051 | 0.226 ± 0.046 | 0.048 ± 0.021 | 0.002 ± 0.002 |
| cfc_drop | fast | 0.849 ± 0.004 | 0.252 ± 0.022 | 0.139 ± 0.011 | 0.349 ± 0.028 | 0.212 ± 0.018 | 0.013 ± 0.002 |
| cfc_drop | slow | 0.766 ± 0.072 | 0.153 ± 0.055 | 0.107 ± 0.064 | 0.243 ± 0.088 | 0.057 ± 0.016 | 0.004 ± 0.001 |
| gru_drop | fast | 0.846 ± 0.007 | 0.251 ± 0.025 | 0.146 ± 0.011 | 0.362 ± 0.024 | 0.211 ± 0.030 | 0.013 ± 0.002 |
| gru_drop | slow | 0.768 ± 0.048 | 0.126 ± 0.032 | 0.074 ± 0.027 | 0.203 ± 0.047 | 0.044 ± 0.020 | 0.003 ± 0.001 |
| count_plus | fast | 0.736 | 0.018 | 0.069 | 0.088 | 0.024 | 0.024 |
| count_plus | slow | 0.777 | 0.190 | 0.240 | 0.287 | 0.000 | 0.000 |
| count_rel_median | fast | 0.736 | 0.109 | 0.069 | 0.155 | 0.066 | 0.005 |
| count_rel_median | slow | 0.777 | 0.229 | 0.240 | 0.382 | 0.064 | 0.005 |

**Sim-trained (sim train x3, early stop on sim val), 'moving now' labels, drop 50%**

| method | speed | within-window AUC | recall@2% pooled | recall@2% window | recall@5% pooled | recall at val 2% thr | realised FPR |
|---|---|---|---|---|---|---|---|
| cfc | fast | 0.843 ± 0.004 | 0.249 ± 0.024 | 0.156 ± 0.026 | 0.378 ± 0.038 | 0.211 ± 0.040 | 0.013 ± 0.004 |
| cfc | slow | 0.615 ± 0.126 | 0.153 ± 0.068 | 0.097 ± 0.085 | 0.214 ± 0.102 | 0.041 ± 0.026 | 0.002 ± 0.001 |
| gru | fast | 0.834 ± 0.007 | 0.287 ± 0.015 | 0.163 ± 0.012 | 0.412 ± 0.032 | 0.206 ± 0.022 | 0.009 ± 0.003 |
| gru | slow | 0.603 ± 0.113 | 0.155 ± 0.026 | 0.093 ± 0.038 | 0.219 ± 0.043 | 0.035 ± 0.019 | 0.001 ± 0.001 |
| cfc_drop | fast | 0.846 ± 0.004 | 0.255 ± 0.023 | 0.151 ± 0.011 | 0.350 ± 0.025 | 0.216 ± 0.023 | 0.013 ± 0.002 |
| cfc_drop | slow | 0.780 ± 0.061 | 0.156 ± 0.052 | 0.112 ± 0.068 | 0.258 ± 0.096 | 0.042 ± 0.013 | 0.003 ± 0.001 |
| gru_drop | fast | 0.836 ± 0.006 | 0.250 ± 0.020 | 0.148 ± 0.007 | 0.361 ± 0.020 | 0.210 ± 0.029 | 0.013 ± 0.002 |
| gru_drop | slow | 0.780 ± 0.046 | 0.131 ± 0.030 | 0.074 ± 0.026 | 0.220 ± 0.048 | 0.032 ± 0.017 | 0.002 ± 0.001 |
| count_plus | fast | 0.736 | 0.018 | 0.071 | 0.086 | 0.000 | 0.000 |
| count_plus | slow | 0.777 | 0.188 | 0.238 | 0.285 | 0.000 | 0.000 |
| count_rel_median | fast | 0.736 | 0.113 | 0.071 | 0.165 | 0.053 | 0.002 |
| count_rel_median | slow | 0.777 | 0.257 | 0.238 | 0.393 | 0.034 | 0.003 |

**Sim-trained (sim train x3, early stop on sim val), 'moving now' labels, drop 90%**

| method | speed | within-window AUC | recall@2% pooled | recall@2% window | recall@5% pooled | recall at val 2% thr | realised FPR |
|---|---|---|---|---|---|---|---|
| cfc | fast | 0.778 ± 0.016 | 0.199 ± 0.033 | 0.118 ± 0.007 | 0.317 ± 0.034 | 0.197 ± 0.104 | 0.023 ± 0.020 |
| cfc | slow | 0.504 ± 0.051 | 0.142 ± 0.039 | 0.085 ± 0.028 | 0.192 ± 0.042 | 0.050 ± 0.036 | 0.004 ± 0.005 |
| gru | fast | 0.758 ± 0.034 | 0.244 ± 0.026 | 0.119 ± 0.006 | 0.360 ± 0.050 | 0.127 ± 0.065 | 0.006 ± 0.004 |
| gru | slow | 0.458 ± 0.060 | 0.148 ± 0.034 | 0.096 ± 0.041 | 0.207 ± 0.048 | 0.018 ± 0.018 | 0.000 ± 0.000 |
| cfc_drop | fast | 0.816 ± 0.009 | 0.202 ± 0.010 | 0.135 ± 0.008 | 0.313 ± 0.008 | 0.169 ± 0.020 | 0.014 ± 0.003 |
| cfc_drop | slow | 0.707 ± 0.054 | 0.161 ± 0.012 | 0.123 ± 0.043 | 0.250 ± 0.033 | 0.068 ± 0.011 | 0.004 ± 0.001 |
| gru_drop | fast | 0.798 ± 0.016 | 0.236 ± 0.014 | 0.150 ± 0.007 | 0.347 ± 0.010 | 0.187 ± 0.035 | 0.012 ± 0.003 |
| gru_drop | slow | 0.685 ± 0.036 | 0.170 ± 0.016 | 0.100 ± 0.012 | 0.250 ± 0.023 | 0.046 ± 0.012 | 0.002 ± 0.001 |
| count_plus | fast | 0.733 | 0.018 | 0.067 | 0.086 | 0.000 | 0.000 |
| count_plus | slow | 0.775 | 0.188 | 0.239 | 0.284 | 0.000 | 0.000 |
| count_rel_median | fast | 0.733 | 0.110 | 0.067 | 0.170 | 0.021 | 0.001 |
| count_rel_median | slow | 0.775 | 0.268 | 0.239 | 0.388 | 0.009 | 0.001 |

**CfC − GRU (Welch t, seed-bootstrap 95% CI, n = 5 vs 5)**

| pair | metric | drop | speed | diff | p | 95% CI |
|---|---|---|---|---|---|---|
| cfc-gru | within_window_auc | 00% | fast | +0.001 | 0.827 | [-0.006, +0.009] |
| cfc-gru | within_window_auc | 00% | slow | -0.021 | 0.800 | [-0.152, +0.122] |
| cfc-gru | within_window_auc | 50% | fast | +0.010 | 0.056 | [+0.003, +0.017] |
| cfc-gru | within_window_auc | 50% | slow | +0.012 | 0.887 | [-0.126, +0.168] |
| cfc-gru | within_window_auc | 90% | fast | +0.020 | 0.341 | [-0.013, +0.052] |
| cfc-gru | within_window_auc | 90% | slow | +0.046 | 0.272 | [-0.019, +0.117] |
| cfc-gru | roc_pooled_2 | 00% | fast | -0.028 | 0.206 | [-0.063, +0.007] |
| cfc-gru | roc_pooled_2 | 00% | slow | -0.013 | 0.742 | [-0.074, +0.058] |
| cfc-gru | roc_pooled_2 | 50% | fast | -0.038 | 0.031 | [-0.062, -0.013] |
| cfc-gru | roc_pooled_2 | 50% | slow | -0.002 | 0.951 | [-0.064, +0.064] |
| cfc-gru | roc_pooled_2 | 90% | fast | -0.045 | 0.066 | [-0.082, -0.009] |
| cfc-gru | roc_pooled_2 | 90% | slow | -0.006 | 0.827 | [-0.051, +0.041] |
| cfc-gru | roc_window_2 | 00% | fast | -0.015 | 0.327 | [-0.039, +0.008] |
| cfc-gru | roc_window_2 | 00% | slow | -0.011 | 0.826 | [-0.087, +0.075] |
| cfc-gru | roc_window_2 | 50% | fast | -0.008 | 0.610 | [-0.033, +0.016] |
| cfc-gru | roc_window_2 | 50% | slow | +0.003 | 0.948 | [-0.071, +0.089] |
| cfc-gru | roc_window_2 | 90% | fast | -0.001 | 0.804 | [-0.009, +0.007] |
| cfc-gru | roc_window_2 | 90% | slow | -0.010 | 0.689 | [-0.056, +0.032] |
| cfc_drop-gru_drop | within_window_auc | 00% | fast | +0.002 | 0.574 | [-0.005, +0.009] |
| cfc_drop-gru_drop | within_window_auc | 00% | slow | -0.001 | 0.976 | [-0.076, +0.076] |
| cfc_drop-gru_drop | within_window_auc | 50% | fast | +0.010 | 0.036 | [+0.003, +0.016] |
| cfc_drop-gru_drop | within_window_auc | 50% | slow | -0.000 | 0.995 | [-0.065, +0.068] |
| cfc_drop-gru_drop | within_window_auc | 90% | fast | +0.019 | 0.082 | [+0.003, +0.034] |
| cfc_drop-gru_drop | within_window_auc | 90% | slow | +0.022 | 0.518 | [-0.034, +0.081] |
| cfc_drop-gru_drop | roc_pooled_2 | 00% | fast | +0.001 | 0.966 | [-0.029, +0.031] |
| cfc_drop-gru_drop | roc_pooled_2 | 00% | slow | +0.027 | 0.429 | [-0.024, +0.086] |
| cfc_drop-gru_drop | roc_pooled_2 | 50% | fast | +0.005 | 0.745 | [-0.021, +0.032] |
| cfc_drop-gru_drop | roc_pooled_2 | 50% | slow | +0.025 | 0.438 | [-0.023, +0.082] |
| cfc_drop-gru_drop | roc_pooled_2 | 90% | fast | -0.033 | 0.006 | [-0.048, -0.018] |
| cfc_drop-gru_drop | roc_pooled_2 | 90% | slow | -0.009 | 0.423 | [-0.025, +0.010] |
| cfc_drop-gru_drop | roc_window_2 | 00% | fast | -0.006 | 0.431 | [-0.019, +0.008] |
| cfc_drop-gru_drop | roc_window_2 | 00% | slow | +0.033 | 0.389 | [-0.024, +0.097] |
| cfc_drop-gru_drop | roc_window_2 | 50% | fast | +0.003 | 0.696 | [-0.009, +0.013] |
| cfc_drop-gru_drop | roc_window_2 | 50% | slow | +0.038 | 0.339 | [-0.020, +0.108] |
| cfc_drop-gru_drop | roc_window_2 | 90% | fast | -0.015 | 0.017 | [-0.024, -0.007] |
| cfc_drop-gru_drop | roc_window_2 | 90% | slow | +0.023 | 0.367 | [-0.016, +0.062] |

Per arm: params, val within-window AUC per seed, best epoch per seed: cfc 4990 / 0.804, 0.774, 0.787, 0.803, 0.762 / [33, 7, 17, 36, 4]; gru 4993 / 0.781, 0.789, 0.794, 0.789, 0.786 / [9, 17, 29, 15, 11]; cfc_drop 4990 / 0.785, 0.766, 0.787, 0.771, 0.770 / [27, 7, 22, 14, 22]; gru_drop 4993 / 0.776, 0.766, 0.770, 0.779, 0.757 / [11, 25, 8, 17, 18]
