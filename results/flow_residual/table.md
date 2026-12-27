**Chosen on train, patch level**, labels = **all** (object moves at some point in the sequence (protocol label)); eval patches n = 42010, mover share 0.136

| score | train recall@2% | pooled_auc | within_window_auc | recall2_pooled | recall2_window | recall5_pooled | recall5_window | recall2_trainthr | fpr2_trainthr |
|---|---|---|---|---|---|---|---|---|---|
| patch/count | 0.037 | 0.359 | 0.568 | 0.041 | 0.035 | 0.059 | 0.087 | 0.036 | 0.013 |
| patch/dens_s0.5_mean | 0.048 | 0.744 | 0.506 | 0.049 | 0.020 | 0.140 | 0.061 | 0.293 | 0.098 |
| patch/ratio_s2.0_mean | 0.027 | 0.586 | 0.476 | 0.057 | 0.009 | 0.140 | 0.061 | 0.092 | 0.028 |
| patch/plane_r2_mean | 0.087 | 0.648 | 0.500 | 0.074 | 0.048 | 0.123 | 0.115 | 0.159 | 0.070 |
| patch/gain_flow | 0.066 | 0.649 | 0.534 | 0.059 | 0.034 | 0.129 | 0.079 | 0.172 | 0.071 |
| patch/dn_dens_s1.0_q90 | 0.056 | 0.739 | 0.539 | 0.033 | 0.020 | 0.124 | 0.049 | 0.216 | 0.082 |
| patch/dn_ratio_s0.5_mean | 0.062 | 0.628 | 0.591 | 0.070 | 0.027 | 0.193 | 0.103 | 0.185 | 0.047 |
| patch/dn_plane_r2_mean | 0.074 | 0.681 | 0.591 | 0.073 | 0.051 | 0.130 | 0.127 | 0.155 | 0.064 |
| patch/dn_gain_flow | 0.072 | 0.662 | 0.571 | 0.065 | 0.040 | 0.131 | 0.088 | 0.189 | 0.074 |

**Event level**, labels = **all** (object moves at some point in the sequence (protocol label)); eval patches n = 42010, mover share 0.136

| score | train recall@2% | pooled_auc | within_window_auc | recall2_pooled | recall2_window | recall5_pooled | recall5_window | recall2_trainthr | fpr2_trainthr |
|---|---|---|---|---|---|---|---|---|---|
| event/dens_s0.5 | 0.028 | 0.605 | 0.511 | 0.000 | 0.014 | 0.060 | 0.036 | 0.210 | 0.150 |
| event/ratio_s2.0 | 0.030 | 0.532 | 0.501 | 0.026 | 0.013 | 0.070 | 0.035 | 0.045 | 0.033 |
| event/plane_r2 | 0.023 | 0.561 | 0.519 | 0.025 | 0.021 | 0.055 | 0.052 | 0.024 | 0.018 |
| event/dn_dens_s1.0 | 0.036 | 0.557 | 0.544 | 0.029 | 0.017 | 0.078 | 0.045 | 0.224 | 0.143 |
| event/dn_ratio_s0.5 | 0.027 | 0.530 | 0.585 | 0.028 | 0.021 | 0.070 | 0.056 | 0.034 | 0.024 |
| event/dn_plane_r2 | 0.022 | 0.546 | 0.587 | 0.025 | 0.022 | 0.058 | 0.057 | 0.021 | 0.015 |

**All patch-level settings**, labels = **all** (object moves at some point in the sequence (protocol label)); eval patches n = 42010, mover share 0.136

| score | train recall@2% | pooled_auc | within_window_auc | recall2_pooled | recall2_window | recall5_pooled | recall5_window | recall2_trainthr | fpr2_trainthr |
|---|---|---|---|---|---|---|---|---|---|
| patch/count | 0.037 | 0.359 | 0.568 | 0.041 | 0.035 | 0.059 | 0.087 | 0.036 | 0.013 |
| patch/gain | 0.026 | 0.623 | 0.499 | 0.005 | 0.006 | 0.057 | 0.037 | 0.020 | 0.031 |
| patch/gain_flow | 0.066 | 0.649 | 0.534 | 0.059 | 0.034 | 0.129 | 0.079 | 0.172 | 0.071 |
| patch/dn_gain | 0.052 | 0.657 | 0.570 | 0.042 | 0.028 | 0.106 | 0.066 | 0.072 | 0.032 |
| patch/dn_gain_flow | 0.072 | 0.662 | 0.571 | 0.065 | 0.040 | 0.131 | 0.088 | 0.189 | 0.074 |
| patch/dens_s0.5_mean | 0.048 | 0.744 | 0.506 | 0.049 | 0.020 | 0.140 | 0.061 | 0.293 | 0.098 |
| patch/dens_s0.5_q90 | 0.024 | 0.725 | 0.522 | 0.022 | 0.020 | 0.087 | 0.046 | 0.060 | 0.039 |
| patch/dens_s1.0_mean | 0.038 | 0.730 | 0.484 | 0.041 | 0.019 | 0.131 | 0.058 | 0.247 | 0.088 |
| patch/dens_s1.0_q90 | 0.027 | 0.717 | 0.512 | 0.022 | 0.017 | 0.091 | 0.049 | 0.089 | 0.049 |
| patch/dens_s2.0_mean | 0.032 | 0.710 | 0.466 | 0.042 | 0.020 | 0.133 | 0.056 | 0.218 | 0.081 |
| patch/dens_s2.0_q90 | 0.023 | 0.704 | 0.489 | 0.027 | 0.020 | 0.082 | 0.044 | 0.069 | 0.043 |
| patch/ratio_s0.5_mean | 0.021 | 0.561 | 0.476 | 0.018 | 0.007 | 0.114 | 0.061 | 0.063 | 0.035 |
| patch/ratio_s0.5_q90 | 0.020 | 0.626 | 0.468 | 0.024 | 0.007 | 0.080 | 0.028 | 0.026 | 0.021 |
| patch/ratio_s1.0_mean | 0.022 | 0.599 | 0.478 | 0.033 | 0.007 | 0.130 | 0.058 | 0.079 | 0.032 |
| patch/ratio_s1.0_q90 | 0.020 | 0.622 | 0.470 | 0.027 | 0.007 | 0.095 | 0.028 | 0.034 | 0.023 |
| patch/ratio_s2.0_mean | 0.027 | 0.586 | 0.476 | 0.057 | 0.009 | 0.140 | 0.061 | 0.092 | 0.028 |
| patch/ratio_s2.0_q90 | 0.021 | 0.588 | 0.482 | 0.039 | 0.008 | 0.114 | 0.036 | 0.052 | 0.024 |
| patch/plane_r2_mean | 0.087 | 0.648 | 0.500 | 0.074 | 0.048 | 0.123 | 0.115 | 0.159 | 0.070 |
| patch/plane_r2_q90 | 0.056 | 0.581 | 0.561 | 0.055 | 0.033 | 0.090 | 0.087 | 0.100 | 0.061 |
| patch/plane_r3_mean | 0.076 | 0.602 | 0.500 | 0.080 | 0.043 | 0.147 | 0.109 | 0.155 | 0.053 |
| patch/plane_r3_q90 | 0.051 | 0.561 | 0.530 | 0.050 | 0.029 | 0.089 | 0.085 | 0.091 | 0.051 |
| patch/dn_dens_s0.5_mean | 0.049 | 0.752 | 0.518 | 0.044 | 0.018 | 0.143 | 0.060 | 0.336 | 0.109 |
| patch/dn_dens_s0.5_q90 | 0.051 | 0.745 | 0.539 | 0.028 | 0.016 | 0.121 | 0.049 | 0.192 | 0.071 |
| patch/dn_dens_s1.0_mean | 0.048 | 0.740 | 0.512 | 0.041 | 0.017 | 0.139 | 0.056 | 0.309 | 0.104 |
| patch/dn_dens_s1.0_q90 | 0.056 | 0.739 | 0.539 | 0.033 | 0.020 | 0.124 | 0.049 | 0.216 | 0.082 |
| patch/dn_dens_s2.0_mean | 0.043 | 0.721 | 0.505 | 0.036 | 0.016 | 0.135 | 0.056 | 0.276 | 0.098 |
| patch/dn_dens_s2.0_q90 | 0.051 | 0.726 | 0.529 | 0.033 | 0.018 | 0.112 | 0.052 | 0.211 | 0.085 |
| patch/dn_ratio_s0.5_mean | 0.062 | 0.628 | 0.591 | 0.070 | 0.027 | 0.193 | 0.103 | 0.185 | 0.047 |
| patch/dn_ratio_s0.5_q90 | 0.059 | 0.668 | 0.588 | 0.047 | 0.021 | 0.146 | 0.066 | 0.102 | 0.038 |
| patch/dn_ratio_s1.0_mean | 0.061 | 0.666 | 0.578 | 0.068 | 0.024 | 0.187 | 0.092 | 0.199 | 0.055 |
| patch/dn_ratio_s1.0_q90 | 0.050 | 0.672 | 0.590 | 0.045 | 0.023 | 0.153 | 0.065 | 0.117 | 0.040 |
| patch/dn_ratio_s2.0_mean | 0.056 | 0.627 | 0.586 | 0.097 | 0.030 | 0.177 | 0.099 | 0.157 | 0.038 |
| patch/dn_ratio_s2.0_q90 | 0.057 | 0.622 | 0.599 | 0.061 | 0.026 | 0.151 | 0.077 | 0.103 | 0.032 |
| patch/dn_plane_r2_mean | 0.074 | 0.681 | 0.591 | 0.073 | 0.051 | 0.130 | 0.127 | 0.155 | 0.064 |
| patch/dn_plane_r2_q90 | 0.053 | 0.608 | 0.611 | 0.055 | 0.035 | 0.091 | 0.085 | 0.097 | 0.055 |
| patch/dn_plane_r3_mean | 0.071 | 0.647 | 0.603 | 0.086 | 0.050 | 0.155 | 0.124 | 0.160 | 0.052 |
| patch/dn_plane_r3_q90 | 0.045 | 0.595 | 0.609 | 0.050 | 0.034 | 0.092 | 0.090 | 0.089 | 0.047 |

**All event-level settings**, labels = **all** (object moves at some point in the sequence (protocol label)); eval patches n = 42010, mover share 0.136

| score | train recall@2% | pooled_auc | within_window_auc | recall2_pooled | recall2_window | recall5_pooled | recall5_window | recall2_trainthr | fpr2_trainthr |
|---|---|---|---|---|---|---|---|---|---|
| event/dens_s0.5 | 0.028 | 0.605 | 0.511 | 0.000 | 0.014 | 0.060 | 0.036 | 0.210 | 0.150 |
| event/dens_s1.0 | 0.028 | 0.596 | 0.497 | 0.020 | 0.013 | 0.060 | 0.035 | 0.263 | 0.188 |
| event/dens_s2.0 | 0.033 | 0.581 | 0.482 | 0.020 | 0.012 | 0.059 | 0.034 | 0.370 | 0.269 |
| event/ratio_s0.5 | 0.025 | 0.520 | 0.493 | 0.018 | 0.012 | 0.048 | 0.032 | 0.037 | 0.038 |
| event/ratio_s1.0 | 0.026 | 0.539 | 0.497 | 0.020 | 0.012 | 0.057 | 0.032 | 0.040 | 0.036 |
| event/ratio_s2.0 | 0.030 | 0.532 | 0.501 | 0.026 | 0.013 | 0.070 | 0.035 | 0.045 | 0.033 |
| event/plane_r2 | 0.023 | 0.561 | 0.519 | 0.025 | 0.021 | 0.055 | 0.052 | 0.024 | 0.018 |
| event/plane_r3 | 0.023 | 0.544 | 0.523 | 0.030 | 0.020 | 0.064 | 0.050 | 0.025 | 0.015 |
| event/dn_dens_s0.5 | 0.033 | 0.562 | 0.550 | 0.029 | 0.018 | 0.078 | 0.047 | 0.170 | 0.108 |
| event/dn_dens_s1.0 | 0.036 | 0.557 | 0.544 | 0.029 | 0.017 | 0.078 | 0.045 | 0.224 | 0.143 |
| event/dn_dens_s2.0 | 0.039 | 0.548 | 0.536 | 0.029 | 0.016 | 0.076 | 0.044 | 0.286 | 0.197 |
| event/dn_ratio_s0.5 | 0.027 | 0.530 | 0.585 | 0.028 | 0.021 | 0.070 | 0.056 | 0.034 | 0.024 |
| event/dn_ratio_s1.0 | 0.029 | 0.544 | 0.585 | 0.033 | 0.021 | 0.082 | 0.056 | 0.040 | 0.024 |
| event/dn_ratio_s2.0 | 0.033 | 0.535 | 0.584 | 0.040 | 0.022 | 0.092 | 0.059 | 0.042 | 0.021 |
| event/dn_plane_r2 | 0.022 | 0.546 | 0.587 | 0.025 | 0.022 | 0.058 | 0.057 | 0.021 | 0.015 |
| event/dn_plane_r3 | 0.022 | 0.539 | 0.596 | 0.029 | 0.021 | 0.066 | 0.060 | 0.021 | 0.013 |

**Per sequence, labels = all**

| score | sequence | n | mover share | pooled AUC | recall@2% |
|---|---|---|---|---|---|
| patch/count | scene13_dyn_test_05_000000 | 29331 | 0.059 | 0.579 | 0.116 |
| patch/count | scene16_d_dyn_test_01_000001 | 4906 | 0.522 | 0.488 | 0.023 |
| patch/count | scene16_d_dyn_test_04_000000 | 7773 | 0.185 | 0.599 | 0.037 |
| patch/dens_s0.5_mean | scene13_dyn_test_05_000000 | 29331 | 0.059 | 0.670 | 0.038 |
| patch/dens_s0.5_mean | scene16_d_dyn_test_01_000001 | 4906 | 0.522 | 0.549 | 0.006 |
| patch/dens_s0.5_mean | scene16_d_dyn_test_04_000000 | 7773 | 0.185 | 0.430 | 0.036 |
| patch/ratio_s2.0_mean | scene13_dyn_test_05_000000 | 29331 | 0.059 | 0.720 | 0.102 |
| patch/ratio_s2.0_mean | scene16_d_dyn_test_01_000001 | 4906 | 0.522 | 0.406 | 0.003 |
| patch/ratio_s2.0_mean | scene16_d_dyn_test_04_000000 | 7773 | 0.185 | 0.573 | 0.105 |
| patch/plane_r2_mean | scene13_dyn_test_05_000000 | 29331 | 0.059 | 0.769 | 0.148 |
| patch/plane_r2_mean | scene16_d_dyn_test_01_000001 | 4906 | 0.522 | 0.467 | 0.009 |
| patch/plane_r2_mean | scene16_d_dyn_test_04_000000 | 7773 | 0.185 | 0.481 | 0.105 |
| patch/gain_flow | scene13_dyn_test_05_000000 | 29331 | 0.059 | 0.605 | 0.121 |
| patch/gain_flow | scene16_d_dyn_test_01_000001 | 4906 | 0.522 | 0.526 | 0.027 |
| patch/gain_flow | scene16_d_dyn_test_04_000000 | 7773 | 0.185 | 0.499 | 0.038 |
| patch/dn_dens_s1.0_q90 | scene13_dyn_test_05_000000 | 29331 | 0.059 | 0.691 | 0.040 |
| patch/dn_dens_s1.0_q90 | scene16_d_dyn_test_01_000001 | 4906 | 0.522 | 0.553 | 0.011 |
| patch/dn_dens_s1.0_q90 | scene16_d_dyn_test_04_000000 | 7773 | 0.185 | 0.433 | 0.031 |
| patch/dn_ratio_s0.5_mean | scene13_dyn_test_05_000000 | 29331 | 0.059 | 0.760 | 0.161 |
| patch/dn_ratio_s0.5_mean | scene16_d_dyn_test_01_000001 | 4906 | 0.522 | 0.488 | 0.007 |
| patch/dn_ratio_s0.5_mean | scene16_d_dyn_test_04_000000 | 7773 | 0.185 | 0.573 | 0.077 |
| patch/dn_plane_r2_mean | scene13_dyn_test_05_000000 | 29331 | 0.059 | 0.779 | 0.147 |
| patch/dn_plane_r2_mean | scene16_d_dyn_test_01_000001 | 4906 | 0.522 | 0.553 | 0.007 |
| patch/dn_plane_r2_mean | scene16_d_dyn_test_04_000000 | 7773 | 0.185 | 0.487 | 0.103 |
| patch/dn_gain_flow | scene13_dyn_test_05_000000 | 29331 | 0.059 | 0.606 | 0.123 |
| patch/dn_gain_flow | scene16_d_dyn_test_01_000001 | 4906 | 0.522 | 0.571 | 0.017 |
| patch/dn_gain_flow | scene16_d_dyn_test_04_000000 | 7773 | 0.185 | 0.510 | 0.058 |

**Chosen on train, patch level**, labels = **now** (positives only where the object moves >= 2 px in the window; still movers dropped); eval patches n = 38232, mover share 0.051

| score | train recall@2% | pooled_auc | within_window_auc | recall2_pooled | recall2_window | recall5_pooled | recall5_window | recall2_trainthr | fpr2_trainthr |
|---|---|---|---|---|---|---|---|---|---|
| patch/count | 0.061 | 0.464 | 0.575 | 0.090 | 0.052 | 0.118 | 0.114 | 0.083 | 0.013 |
| patch/dens_s0.5_mean | 0.050 | 0.759 | 0.550 | 0.091 | 0.022 | 0.195 | 0.083 | 0.332 | 0.098 |
| patch/ratio_s2.0_mean | 0.057 | 0.683 | 0.678 | 0.155 | 0.017 | 0.367 | 0.157 | 0.249 | 0.028 |
| patch/plane_r2_mean | 0.225 | 0.846 | 0.639 | 0.211 | 0.115 | 0.339 | 0.267 | 0.419 | 0.070 |
| patch/gain_flow | 0.183 | 0.835 | 0.654 | 0.139 | 0.056 | 0.296 | 0.150 | 0.380 | 0.071 |
| patch/dn_dens_s0.5_q90 | 0.062 | 0.758 | 0.571 | 0.059 | 0.013 | 0.198 | 0.051 | 0.269 | 0.071 |
| patch/dn_ratio_s0.5_mean | 0.161 | 0.758 | 0.713 | 0.174 | 0.042 | 0.448 | 0.213 | 0.430 | 0.047 |
| patch/dn_plane_r2_mean | 0.204 | 0.854 | 0.663 | 0.209 | 0.114 | 0.351 | 0.270 | 0.408 | 0.064 |
| patch/dn_gain_flow | 0.194 | 0.826 | 0.687 | 0.147 | 0.070 | 0.288 | 0.164 | 0.395 | 0.074 |

**Event level**, labels = **now** (positives only where the object moves >= 2 px in the window; still movers dropped); eval patches n = 38232, mover share 0.051

| score | train recall@2% | pooled_auc | within_window_auc | recall2_pooled | recall2_window | recall5_pooled | recall5_window | recall2_trainthr | fpr2_trainthr |
|---|---|---|---|---|---|---|---|---|---|
| event/dens_s0.5 | 0.028 | 0.581 | 0.574 | 0.000 | 0.015 | 0.064 | 0.042 | 0.197 | 0.150 |
| event/ratio_s2.0 | 0.040 | 0.592 | 0.631 | 0.065 | 0.014 | 0.152 | 0.048 | 0.106 | 0.033 |
| event/plane_r2 | 0.029 | 0.685 | 0.616 | 0.074 | 0.026 | 0.142 | 0.071 | 0.070 | 0.018 |
| event/dn_dens_s0.5 | 0.041 | 0.589 | 0.618 | 0.039 | 0.021 | 0.083 | 0.054 | 0.174 | 0.108 |
| event/dn_ratio_s0.5 | 0.034 | 0.614 | 0.639 | 0.053 | 0.022 | 0.117 | 0.061 | 0.062 | 0.024 |
| event/dn_plane_r2 | 0.029 | 0.671 | 0.649 | 0.075 | 0.028 | 0.150 | 0.076 | 0.063 | 0.015 |

**All patch-level settings**, labels = **now** (positives only where the object moves >= 2 px in the window; still movers dropped); eval patches n = 38232, mover share 0.051

| score | train recall@2% | pooled_auc | within_window_auc | recall2_pooled | recall2_window | recall5_pooled | recall5_window | recall2_trainthr | fpr2_trainthr |
|---|---|---|---|---|---|---|---|---|---|
| patch/count | 0.061 | 0.464 | 0.575 | 0.090 | 0.052 | 0.118 | 0.114 | 0.083 | 0.013 |
| patch/gain | 0.055 | 0.763 | 0.633 | 0.009 | 0.010 | 0.119 | 0.072 | 0.046 | 0.031 |
| patch/gain_flow | 0.183 | 0.835 | 0.654 | 0.139 | 0.056 | 0.296 | 0.150 | 0.380 | 0.071 |
| patch/dn_gain | 0.131 | 0.768 | 0.661 | 0.074 | 0.042 | 0.157 | 0.112 | 0.110 | 0.032 |
| patch/dn_gain_flow | 0.194 | 0.826 | 0.687 | 0.147 | 0.070 | 0.288 | 0.164 | 0.395 | 0.074 |
| patch/dens_s0.5_mean | 0.050 | 0.759 | 0.550 | 0.091 | 0.022 | 0.195 | 0.083 | 0.332 | 0.098 |
| patch/dens_s0.5_q90 | 0.022 | 0.735 | 0.542 | 0.050 | 0.014 | 0.143 | 0.049 | 0.111 | 0.039 |
| patch/dens_s1.0_mean | 0.029 | 0.732 | 0.533 | 0.078 | 0.019 | 0.169 | 0.074 | 0.271 | 0.088 |
| patch/dens_s1.0_q90 | 0.021 | 0.722 | 0.532 | 0.047 | 0.014 | 0.149 | 0.055 | 0.147 | 0.049 |
| patch/dens_s2.0_mean | 0.017 | 0.686 | 0.504 | 0.062 | 0.016 | 0.136 | 0.065 | 0.203 | 0.081 |
| patch/dens_s2.0_q90 | 0.016 | 0.691 | 0.511 | 0.050 | 0.018 | 0.118 | 0.046 | 0.103 | 0.043 |
| patch/ratio_s0.5_mean | 0.028 | 0.700 | 0.684 | 0.046 | 0.014 | 0.292 | 0.150 | 0.164 | 0.035 |
| patch/ratio_s0.5_q90 | 0.021 | 0.740 | 0.574 | 0.055 | 0.007 | 0.180 | 0.042 | 0.058 | 0.021 |
| patch/ratio_s1.0_mean | 0.040 | 0.719 | 0.689 | 0.086 | 0.012 | 0.341 | 0.146 | 0.211 | 0.032 |
| patch/ratio_s1.0_q90 | 0.021 | 0.760 | 0.585 | 0.065 | 0.006 | 0.225 | 0.048 | 0.082 | 0.023 |
| patch/ratio_s2.0_mean | 0.057 | 0.683 | 0.678 | 0.155 | 0.017 | 0.367 | 0.157 | 0.249 | 0.028 |
| patch/ratio_s2.0_q90 | 0.019 | 0.743 | 0.597 | 0.099 | 0.009 | 0.288 | 0.063 | 0.130 | 0.024 |
| patch/plane_r2_mean | 0.225 | 0.846 | 0.639 | 0.211 | 0.115 | 0.339 | 0.267 | 0.419 | 0.070 |
| patch/plane_r2_q90 | 0.135 | 0.767 | 0.653 | 0.156 | 0.040 | 0.249 | 0.125 | 0.275 | 0.061 |
| patch/plane_r3_mean | 0.194 | 0.805 | 0.658 | 0.226 | 0.108 | 0.396 | 0.259 | 0.413 | 0.053 |
| patch/plane_r3_q90 | 0.100 | 0.765 | 0.631 | 0.142 | 0.041 | 0.243 | 0.132 | 0.248 | 0.051 |
| patch/dn_dens_s0.5_mean | 0.054 | 0.767 | 0.575 | 0.068 | 0.021 | 0.178 | 0.088 | 0.354 | 0.109 |
| patch/dn_dens_s0.5_q90 | 0.062 | 0.758 | 0.571 | 0.059 | 0.013 | 0.198 | 0.051 | 0.269 | 0.071 |
| patch/dn_dens_s1.0_mean | 0.042 | 0.743 | 0.562 | 0.063 | 0.018 | 0.162 | 0.079 | 0.311 | 0.104 |
| patch/dn_dens_s1.0_q90 | 0.055 | 0.746 | 0.562 | 0.064 | 0.018 | 0.183 | 0.058 | 0.266 | 0.082 |
| patch/dn_dens_s2.0_mean | 0.024 | 0.698 | 0.538 | 0.041 | 0.016 | 0.117 | 0.068 | 0.236 | 0.098 |
| patch/dn_dens_s2.0_q90 | 0.035 | 0.713 | 0.542 | 0.046 | 0.016 | 0.122 | 0.053 | 0.212 | 0.085 |
| patch/dn_ratio_s0.5_mean | 0.161 | 0.758 | 0.713 | 0.174 | 0.042 | 0.448 | 0.213 | 0.430 | 0.047 |
| patch/dn_ratio_s0.5_q90 | 0.095 | 0.783 | 0.644 | 0.119 | 0.024 | 0.320 | 0.108 | 0.235 | 0.038 |
| patch/dn_ratio_s1.0_mean | 0.145 | 0.776 | 0.705 | 0.169 | 0.038 | 0.411 | 0.198 | 0.430 | 0.055 |
| patch/dn_ratio_s1.0_q90 | 0.097 | 0.797 | 0.650 | 0.104 | 0.026 | 0.344 | 0.112 | 0.271 | 0.040 |
| patch/dn_ratio_s2.0_mean | 0.142 | 0.717 | 0.723 | 0.256 | 0.055 | 0.414 | 0.211 | 0.383 | 0.038 |
| patch/dn_ratio_s2.0_q90 | 0.131 | 0.762 | 0.671 | 0.160 | 0.030 | 0.369 | 0.130 | 0.259 | 0.032 |
| patch/dn_plane_r2_mean | 0.204 | 0.854 | 0.663 | 0.209 | 0.114 | 0.351 | 0.270 | 0.408 | 0.064 |
| patch/dn_plane_r2_q90 | 0.128 | 0.777 | 0.670 | 0.154 | 0.039 | 0.251 | 0.124 | 0.265 | 0.055 |
| patch/dn_plane_r3_mean | 0.176 | 0.822 | 0.688 | 0.238 | 0.104 | 0.405 | 0.258 | 0.413 | 0.052 |
| patch/dn_plane_r3_q90 | 0.097 | 0.775 | 0.651 | 0.140 | 0.043 | 0.248 | 0.135 | 0.241 | 0.047 |

**All event-level settings**, labels = **now** (positives only where the object moves >= 2 px in the window; still movers dropped); eval patches n = 38232, mover share 0.051

| score | train recall@2% | pooled_auc | within_window_auc | recall2_pooled | recall2_window | recall5_pooled | recall5_window | recall2_trainthr | fpr2_trainthr |
|---|---|---|---|---|---|---|---|---|---|
| event/dens_s0.5 | 0.028 | 0.581 | 0.574 | 0.000 | 0.015 | 0.064 | 0.042 | 0.197 | 0.150 |
| event/dens_s1.0 | 0.029 | 0.559 | 0.565 | 0.020 | 0.013 | 0.061 | 0.041 | 0.233 | 0.188 |
| event/dens_s2.0 | 0.034 | 0.519 | 0.551 | 0.019 | 0.012 | 0.054 | 0.039 | 0.285 | 0.269 |
| event/ratio_s0.5 | 0.023 | 0.588 | 0.599 | 0.032 | 0.012 | 0.076 | 0.042 | 0.061 | 0.038 |
| event/ratio_s1.0 | 0.029 | 0.606 | 0.624 | 0.041 | 0.013 | 0.110 | 0.043 | 0.081 | 0.036 |
| event/ratio_s2.0 | 0.040 | 0.592 | 0.631 | 0.065 | 0.014 | 0.152 | 0.048 | 0.106 | 0.033 |
| event/plane_r2 | 0.029 | 0.685 | 0.616 | 0.074 | 0.026 | 0.142 | 0.071 | 0.070 | 0.018 |
| event/plane_r3 | 0.028 | 0.677 | 0.642 | 0.087 | 0.028 | 0.169 | 0.077 | 0.074 | 0.015 |
| event/dn_dens_s0.5 | 0.041 | 0.589 | 0.618 | 0.039 | 0.021 | 0.083 | 0.054 | 0.174 | 0.108 |
| event/dn_dens_s1.0 | 0.045 | 0.575 | 0.614 | 0.033 | 0.018 | 0.077 | 0.052 | 0.216 | 0.143 |
| event/dn_dens_s2.0 | 0.046 | 0.546 | 0.601 | 0.025 | 0.017 | 0.061 | 0.048 | 0.248 | 0.197 |
| event/dn_ratio_s0.5 | 0.034 | 0.614 | 0.639 | 0.053 | 0.022 | 0.117 | 0.061 | 0.062 | 0.024 |
| event/dn_ratio_s1.0 | 0.041 | 0.630 | 0.657 | 0.074 | 0.021 | 0.156 | 0.062 | 0.087 | 0.024 |
| event/dn_ratio_s2.0 | 0.050 | 0.615 | 0.660 | 0.100 | 0.023 | 0.198 | 0.069 | 0.104 | 0.021 |
| event/dn_plane_r2 | 0.029 | 0.671 | 0.649 | 0.075 | 0.028 | 0.150 | 0.076 | 0.063 | 0.015 |
| event/dn_plane_r3 | 0.030 | 0.667 | 0.663 | 0.086 | 0.028 | 0.174 | 0.082 | 0.067 | 0.013 |

**Per sequence, labels = now**

| score | sequence | n | mover share | pooled AUC | recall@2% |
|---|---|---|---|---|---|
| patch/count | scene13_dyn_test_05_000000 | 28428 | 0.029 | 0.642 | 0.192 |
| patch/count | scene16_d_dyn_test_01_000001 | 3074 | 0.237 | 0.582 | 0.063 |
| patch/count | scene16_d_dyn_test_04_000000 | 6730 | 0.059 | 0.634 | 0.056 |
| patch/dens_s0.5_mean | scene13_dyn_test_05_000000 | 28428 | 0.029 | 0.737 | 0.066 |
| patch/dens_s0.5_mean | scene16_d_dyn_test_01_000001 | 3074 | 0.237 | 0.521 | 0.016 |
| patch/dens_s0.5_mean | scene16_d_dyn_test_04_000000 | 6730 | 0.059 | 0.692 | 0.111 |
| patch/ratio_s2.0_mean | scene13_dyn_test_05_000000 | 28428 | 0.029 | 0.806 | 0.209 |
| patch/ratio_s2.0_mean | scene16_d_dyn_test_01_000001 | 3074 | 0.237 | 0.380 | 0.010 |
| patch/ratio_s2.0_mean | scene16_d_dyn_test_04_000000 | 6730 | 0.059 | 0.807 | 0.349 |
| patch/plane_r2_mean | scene13_dyn_test_05_000000 | 28428 | 0.029 | 0.924 | 0.303 |
| patch/plane_r2_mean | scene16_d_dyn_test_01_000001 | 3074 | 0.237 | 0.597 | 0.029 |
| patch/plane_r2_mean | scene16_d_dyn_test_04_000000 | 6730 | 0.059 | 0.867 | 0.370 |
| patch/gain_flow | scene13_dyn_test_05_000000 | 28428 | 0.029 | 0.879 | 0.231 |
| patch/gain_flow | scene16_d_dyn_test_01_000001 | 3074 | 0.237 | 0.642 | 0.060 |
| patch/gain_flow | scene16_d_dyn_test_04_000000 | 6730 | 0.059 | 0.832 | 0.127 |
| patch/dn_dens_s0.5_q90 | scene13_dyn_test_05_000000 | 28428 | 0.029 | 0.732 | 0.079 |
| patch/dn_dens_s0.5_q90 | scene16_d_dyn_test_01_000001 | 3074 | 0.237 | 0.526 | 0.021 |
| patch/dn_dens_s0.5_q90 | scene16_d_dyn_test_04_000000 | 6730 | 0.059 | 0.709 | 0.114 |
| patch/dn_ratio_s0.5_mean | scene13_dyn_test_05_000000 | 28428 | 0.029 | 0.893 | 0.327 |
| patch/dn_ratio_s0.5_mean | scene16_d_dyn_test_01_000001 | 3074 | 0.237 | 0.508 | 0.012 |
| patch/dn_ratio_s0.5_mean | scene16_d_dyn_test_04_000000 | 6730 | 0.059 | 0.818 | 0.251 |
| patch/dn_plane_r2_mean | scene13_dyn_test_05_000000 | 28428 | 0.029 | 0.928 | 0.302 |
| patch/dn_plane_r2_mean | scene16_d_dyn_test_01_000001 | 3074 | 0.237 | 0.631 | 0.018 |
| patch/dn_plane_r2_mean | scene16_d_dyn_test_04_000000 | 6730 | 0.059 | 0.866 | 0.359 |
| patch/dn_gain_flow | scene13_dyn_test_05_000000 | 28428 | 0.029 | 0.872 | 0.232 |
| patch/dn_gain_flow | scene16_d_dyn_test_01_000001 | 3074 | 0.237 | 0.646 | 0.041 |
| patch/dn_gain_flow | scene16_d_dyn_test_04_000000 | 6730 | 0.059 | 0.830 | 0.197 |

**Recall at 2% static FPR by the mover's own motion in the window** (eval, patch level; threshold = 98th percentile of static patches, pooled / within-window rank)

| score | 0-2 px | 2-5 px | 5-10 px | 10-20 px | 20-inf px |
|---|---|---|---|---|---|
| n mover patches | 3647 | 405 | 132 | 243 | 1164 |
| count | 0.007 / 0.026 | 0.005 / 0.012 | 0.000 / 0.015 | 0.074 / 0.053 | 0.133 / 0.068 |
| dens_s0.5_mean | 0.027 / 0.019 | 0.086 / 0.012 | 0.205 / 0.030 | 0.086 / 0.037 | 0.080 / 0.023 |
| ratio_s2.0_mean | 0.004 / 0.005 | 0.012 / 0.000 | 0.038 / 0.015 | 0.103 / 0.021 | 0.229 / 0.021 |
| plane_r2_mean | 0.002 / 0.015 | 0.022 / 0.025 | 0.038 / 0.000 | 0.144 / 0.169 | 0.311 / 0.142 |
| gain_flow | 0.010 / 0.017 | 0.027 / 0.010 | 0.023 / 0.008 | 0.029 / 0.033 | 0.215 / 0.082 |
| dn_dens_s0.5_q90 | 0.012 / 0.019 | 0.054 / 0.020 | 0.076 / 0.008 | 0.045 / 0.025 | 0.061 / 0.009 |
| dn_ratio_s0.5_mean | 0.014 / 0.019 | 0.062 / 0.022 | 0.083 / 0.023 | 0.177 / 0.086 | 0.223 / 0.041 |
| dn_plane_r2_mean | 0.002 / 0.019 | 0.022 / 0.022 | 0.030 / 0.000 | 0.144 / 0.156 | 0.308 / 0.145 |
| dn_gain_flow | 0.013 / 0.020 | 0.037 / 0.015 | 0.053 / 0.038 | 0.049 / 0.041 | 0.216 / 0.098 |

- scene13_dyn_test_01_000000: 2180 mover patches; independent motion >= 2 px in 26.5%, median 0.06 px, unknown 0.6%
- scene13_dyn_test_05_000000: 1722 mover patches; independent motion >= 2 px in 47.6%, median 1.11 px, unknown 3.7%
- scene16_d_dyn_test_01_000001: 2562 mover patches; independent motion >= 2 px in 28.5%, median 0.88 px, unknown 2.1%
- scene16_d_dyn_test_04_000000: 1438 mover patches; independent motion >= 2 px in 27.5%, median 0.06 px, unknown 0.9%
