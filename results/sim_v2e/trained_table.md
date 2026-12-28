**Sim-trained (sim train x3, early stop on sim val), 'moving now' labels, drop 00%**

| method | speed | within-window AUC | recall@2% pooled | recall@2% window | recall@5% pooled | recall at val 2% thr | realised FPR |
|---|---|---|---|---|---|---|---|
| cfc | fast | 0.826 ± 0.006 | 0.188 ± 0.046 | 0.117 ± 0.012 | 0.298 ± 0.049 | 0.179 ± 0.060 | 0.017 ± 0.004 |
| cfc | slow | 0.926 ± 0.020 | 0.329 ± 0.095 | 0.341 ± 0.076 | 0.539 ± 0.068 | 0.291 ± 0.136 | 0.016 ± 0.006 |
| gru | fast | 0.808 ± 0.012 | 0.219 ± 0.019 | 0.099 ± 0.014 | 0.333 ± 0.025 | 0.222 ± 0.033 | 0.021 ± 0.003 |
| gru | slow | 0.913 ± 0.015 | 0.204 ± 0.064 | 0.243 ± 0.049 | 0.418 ± 0.085 | 0.155 ± 0.105 | 0.015 ± 0.007 |
| cfc_drop | fast | 0.832 ± 0.008 | 0.168 ± 0.026 | 0.117 ± 0.006 | 0.302 ± 0.043 | 0.169 ± 0.059 | 0.020 ± 0.006 |
| cfc_drop | slow | 0.935 ± 0.017 | 0.297 ± 0.166 | 0.360 ± 0.097 | 0.568 ± 0.108 | 0.402 ± 0.195 | 0.032 ± 0.008 |
| gru_drop | fast | 0.816 ± 0.007 | 0.149 ± 0.035 | 0.107 ± 0.006 | 0.242 ± 0.046 | 0.159 ± 0.051 | 0.022 ± 0.004 |
| gru_drop | slow | 0.887 ± 0.018 | 0.140 ± 0.115 | 0.216 ± 0.074 | 0.331 ± 0.131 | 0.163 ± 0.129 | 0.025 ± 0.008 |
| count_plus | fast | 0.762 | 0.051 | 0.074 | 0.188 | 0.071 | 0.026 |
| count_plus | slow | 0.806 | 0.173 | 0.244 | 0.299 | 0.001 | 0.000 |
| count_rel_median | fast | 0.762 | 0.061 | 0.074 | 0.142 | 0.005 | 0.004 |
| count_rel_median | slow | 0.806 | 0.229 | 0.244 | 0.342 | 0.163 | 0.010 |

**Sim-trained (sim train x3, early stop on sim val), 'moving now' labels, drop 50%**

| method | speed | within-window AUC | recall@2% pooled | recall@2% window | recall@5% pooled | recall at val 2% thr | realised FPR |
|---|---|---|---|---|---|---|---|
| cfc | fast | 0.819 ± 0.007 | 0.109 ± 0.043 | 0.112 ± 0.008 | 0.209 ± 0.041 | 0.075 ± 0.011 | 0.013 ± 0.006 |
| cfc | slow | 0.920 ± 0.017 | 0.336 ± 0.060 | 0.329 ± 0.049 | 0.538 ± 0.009 | 0.181 ± 0.082 | 0.008 ± 0.005 |
| gru | fast | 0.808 ± 0.015 | 0.182 ± 0.038 | 0.093 ± 0.012 | 0.288 ± 0.039 | 0.107 ± 0.043 | 0.008 ± 0.002 |
| gru | slow | 0.911 ± 0.022 | 0.285 ± 0.111 | 0.274 ± 0.096 | 0.452 ± 0.140 | 0.097 ± 0.112 | 0.004 ± 0.003 |
| cfc_drop | fast | 0.834 ± 0.009 | 0.180 ± 0.033 | 0.120 ± 0.005 | 0.305 ± 0.038 | 0.189 ± 0.058 | 0.022 ± 0.005 |
| cfc_drop | slow | 0.933 ± 0.016 | 0.312 ± 0.156 | 0.370 ± 0.093 | 0.580 ± 0.092 | 0.391 ± 0.187 | 0.029 ± 0.008 |
| gru_drop | fast | 0.818 ± 0.005 | 0.167 ± 0.038 | 0.107 ± 0.012 | 0.265 ± 0.039 | 0.186 ± 0.049 | 0.024 ± 0.004 |
| gru_drop | slow | 0.881 ± 0.023 | 0.139 ± 0.110 | 0.220 ± 0.071 | 0.359 ± 0.116 | 0.163 ± 0.135 | 0.023 ± 0.006 |
| count_plus | fast | 0.762 | 0.050 | 0.075 | 0.183 | 0.000 | 0.000 |
| count_plus | slow | 0.806 | 0.174 | 0.243 | 0.299 | 0.000 | 0.000 |
| count_rel_median | fast | 0.762 | 0.061 | 0.075 | 0.139 | 0.004 | 0.004 |
| count_rel_median | slow | 0.806 | 0.234 | 0.243 | 0.345 | 0.131 | 0.006 |

**Sim-trained (sim train x3, early stop on sim val), 'moving now' labels, drop 90%**

| method | speed | within-window AUC | recall@2% pooled | recall@2% window | recall@5% pooled | recall at val 2% thr | realised FPR |
|---|---|---|---|---|---|---|---|
| cfc | fast | 0.767 ± 0.019 | 0.120 ± 0.039 | 0.094 ± 0.010 | 0.248 ± 0.036 | 0.042 ± 0.039 | 0.007 ± 0.009 |
| cfc | slow | 0.845 ± 0.031 | 0.304 ± 0.036 | 0.309 ± 0.030 | 0.409 ± 0.029 | 0.005 ± 0.003 | 0.000 ± 0.000 |
| gru | fast | 0.738 ± 0.018 | 0.078 ± 0.012 | 0.072 ± 0.005 | 0.201 ± 0.012 | 0.005 ± 0.004 | 0.000 ± 0.000 |
| gru | slow | 0.807 ± 0.025 | 0.150 ± 0.088 | 0.180 ± 0.086 | 0.206 ± 0.095 | 0.014 ± 0.025 | 0.000 ± 0.000 |
| cfc_drop | fast | 0.824 ± 0.006 | 0.184 ± 0.038 | 0.111 ± 0.011 | 0.307 ± 0.033 | 0.163 ± 0.050 | 0.016 ± 0.003 |
| cfc_drop | slow | 0.875 ± 0.015 | 0.301 ± 0.063 | 0.324 ± 0.048 | 0.461 ± 0.037 | 0.187 ± 0.088 | 0.010 ± 0.002 |
| gru_drop | fast | 0.812 ± 0.008 | 0.188 ± 0.038 | 0.106 ± 0.010 | 0.284 ± 0.035 | 0.177 ± 0.036 | 0.018 ± 0.003 |
| gru_drop | slow | 0.811 ± 0.040 | 0.203 ± 0.061 | 0.219 ± 0.063 | 0.341 ± 0.096 | 0.087 ± 0.072 | 0.008 ± 0.004 |
| count_plus | fast | 0.762 | 0.052 | 0.072 | 0.184 | 0.000 | 0.000 |
| count_plus | slow | 0.806 | 0.174 | 0.242 | 0.294 | 0.000 | 0.000 |
| count_rel_median | fast | 0.762 | 0.061 | 0.072 | 0.128 | 0.000 | 0.001 |
| count_rel_median | slow | 0.806 | 0.275 | 0.242 | 0.368 | 0.022 | 0.000 |

**CfC − GRU (Welch t, seed-bootstrap 95% CI, n = 5 vs 5)**

| pair | metric | drop | speed | diff | p | 95% CI |
|---|---|---|---|---|---|---|
| cfc-gru | within_window_auc | 00% | fast | +0.018 | 0.041 | [+0.005, +0.030] |
| cfc-gru | within_window_auc | 00% | slow | +0.013 | 0.347 | [-0.010, +0.033] |
| cfc-gru | within_window_auc | 50% | fast | +0.011 | 0.235 | [-0.004, +0.024] |
| cfc-gru | within_window_auc | 50% | slow | +0.009 | 0.536 | [-0.017, +0.032] |
| cfc-gru | within_window_auc | 90% | fast | +0.029 | 0.057 | [+0.005, +0.050] |
| cfc-gru | within_window_auc | 90% | slow | +0.038 | 0.092 | [+0.002, +0.071] |
| cfc-gru | roc_pooled_2 | 00% | fast | -0.030 | 0.278 | [-0.075, +0.012] |
| cfc-gru | roc_pooled_2 | 00% | slow | +0.125 | 0.065 | [+0.025, +0.223] |
| cfc-gru | roc_pooled_2 | 50% | fast | -0.073 | 0.034 | [-0.121, -0.019] |
| cfc-gru | roc_pooled_2 | 50% | slow | +0.051 | 0.449 | [-0.060, +0.158] |
| cfc-gru | roc_pooled_2 | 90% | fast | +0.043 | 0.092 | [+0.009, +0.080] |
| cfc-gru | roc_pooled_2 | 90% | slow | +0.154 | 0.021 | [+0.073, +0.241] |
| cfc-gru | roc_window_2 | 00% | fast | +0.018 | 0.095 | [+0.002, +0.034] |
| cfc-gru | roc_window_2 | 00% | slow | +0.098 | 0.067 | [+0.018, +0.176] |
| cfc-gru | roc_window_2 | 50% | fast | +0.019 | 0.033 | [+0.007, +0.032] |
| cfc-gru | roc_window_2 | 50% | slow | +0.056 | 0.338 | [-0.037, +0.151] |
| cfc-gru | roc_window_2 | 90% | fast | +0.022 | 0.008 | [+0.012, +0.032] |
| cfc-gru | roc_window_2 | 90% | slow | +0.129 | 0.037 | [+0.051, +0.209] |
| cfc_drop-gru_drop | within_window_auc | 00% | fast | +0.016 | 0.017 | [+0.007, +0.025] |
| cfc_drop-gru_drop | within_window_auc | 00% | slow | +0.048 | 0.005 | [+0.027, +0.070] |
| cfc_drop-gru_drop | within_window_auc | 50% | fast | +0.016 | 0.021 | [+0.007, +0.025] |
| cfc_drop-gru_drop | within_window_auc | 50% | slow | +0.052 | 0.008 | [+0.027, +0.076] |
| cfc_drop-gru_drop | within_window_auc | 90% | fast | +0.012 | 0.050 | [+0.003, +0.021] |
| cfc_drop-gru_drop | within_window_auc | 90% | slow | +0.065 | 0.027 | [+0.027, +0.100] |
| cfc_drop-gru_drop | roc_pooled_2 | 00% | fast | +0.019 | 0.418 | [-0.020, +0.056] |
| cfc_drop-gru_drop | roc_pooled_2 | 00% | slow | +0.157 | 0.162 | [-0.014, +0.339] |
| cfc_drop-gru_drop | roc_pooled_2 | 50% | fast | +0.012 | 0.641 | [-0.032, +0.056] |
| cfc_drop-gru_drop | roc_pooled_2 | 50% | slow | +0.173 | 0.112 | [+0.007, +0.340] |
| cfc_drop-gru_drop | roc_pooled_2 | 90% | fast | -0.004 | 0.888 | [-0.048, +0.045] |
| cfc_drop-gru_drop | roc_pooled_2 | 90% | slow | +0.098 | 0.055 | [+0.022, +0.175] |
| cfc_drop-gru_drop | roc_window_2 | 00% | fast | +0.010 | 0.046 | [+0.002, +0.018] |
| cfc_drop-gru_drop | roc_window_2 | 00% | slow | +0.144 | 0.048 | [+0.038, +0.253] |
| cfc_drop-gru_drop | roc_window_2 | 50% | fast | +0.013 | 0.095 | [+0.000, +0.023] |
| cfc_drop-gru_drop | roc_window_2 | 50% | slow | +0.150 | 0.035 | [+0.048, +0.253] |
| cfc_drop-gru_drop | roc_window_2 | 90% | fast | +0.005 | 0.530 | [-0.008, +0.018] |
| cfc_drop-gru_drop | roc_window_2 | 90% | slow | +0.105 | 0.031 | [+0.035, +0.173] |

Per arm: params, val within-window AUC per seed, best epoch per seed: cfc 4990 / 0.783, 0.754, 0.783, 0.785, 0.773 / [9, 11, 16, 16, 24]; gru 4993 / 0.745, 0.761, 0.747, 0.746, 0.747 / [8, 9, 3, 12, 5]; cfc_drop 4990 / 0.789, 0.781, 0.758, 0.766, 0.765 / [10, 14, 9, 8, 22]; gru_drop 4993 / 0.753, 0.763, 0.737, 0.759, 0.764 / [9, 17, 8, 8, 16]
