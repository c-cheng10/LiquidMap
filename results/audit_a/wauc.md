# Item 1 (#12): within-window AUC, unweighted vs pair-weighted, and false alarms in mover-free windows

Drop 0%. FPR at each seed's validation 2%-FPR threshold, split by eval windows with / without a positive. Mean ± std over seeds.

| data | arm | seeds | wAUC (protocol) | wAUC pair-weighted | pooled AUC | FPR, mover-free windows | FPR, mixed windows |
|---|---|---|---|---|---|---|---|
| round2 (phase1_v2, old labels) | cfc | 5 | 0.674 ± 0.017 | 0.688 ± 0.008 | 0.580 ± 0.019 | 0.002 ± 0.001 | 0.006 ± 0.002 |
| round2 (phase1_v2, old labels) | gru | 5 | 0.663 ± 0.034 | 0.679 ± 0.014 | 0.537 ± 0.069 | 0.003 ± 0.003 | 0.004 ± 0.002 |
| round2 (phase1_v2, old labels) | cfc_drop | 10 | 0.667 ± 0.011 | 0.687 ± 0.014 | 0.609 ± 0.022 | 0.003 ± 0.003 | 0.007 ± 0.005 |
| round2 (phase1_v2, old labels) | gru_drop | 10 | 0.641 ± 0.034 | 0.686 ± 0.017 | 0.584 ± 0.045 | 0.003 ± 0.002 | 0.004 ± 0.003 |
| phase1_now (now labels) | cfc | 5 | 0.704 ± 0.020 | 0.784 ± 0.037 | 0.591 ± 0.051 | 0.058 ± 0.017 | 0.021 ± 0.008 |
| phase1_now (now labels) | gru | 5 | 0.687 ± 0.019 | 0.777 ± 0.024 | 0.570 ± 0.077 | 0.061 ± 0.024 | 0.023 ± 0.012 |
| phase1_now (now labels) | cfc_drop | 5 | 0.704 ± 0.017 | 0.786 ± 0.006 | 0.611 ± 0.022 | 0.070 ± 0.009 | 0.027 ± 0.008 |
| phase1_now (now labels) | gru_drop | 5 | 0.674 ± 0.030 | 0.814 ± 0.006 | 0.577 ± 0.043 | 0.056 ± 0.026 | 0.022 ± 0.013 |
| sim | cfc | 5 | 0.852 ± 0.007 | 0.823 ± 0.014 | 0.861 ± 0.019 | 0.010 ± 0.004 | 0.031 ± 0.008 |
| sim | gru | 5 | 0.851 ± 0.005 | 0.815 ± 0.008 | 0.855 ± 0.013 | 0.009 ± 0.003 | 0.031 ± 0.005 |
| sim | cfc_drop | 5 | 0.849 ± 0.004 | 0.809 ± 0.012 | 0.808 ± 0.016 | 0.009 ± 0.002 | 0.026 ± 0.003 |
| sim | gru_drop | 5 | 0.846 ± 0.007 | 0.809 ± 0.010 | 0.813 ± 0.023 | 0.009 ± 0.002 | 0.025 ± 0.004 |
| sim_v2e | cfc | 5 | 0.826 ± 0.006 | 0.785 ± 0.012 | 0.770 ± 0.042 | 0.012 ± 0.002 | 0.032 ± 0.015 |
| sim_v2e | gru | 5 | 0.808 ± 0.012 | 0.761 ± 0.015 | 0.810 ± 0.030 | 0.010 ± 0.001 | 0.050 ± 0.011 |
| sim_v2e | cfc_drop | 5 | 0.832 ± 0.008 | 0.791 ± 0.008 | 0.787 ± 0.025 | 0.016 ± 0.003 | 0.032 ± 0.014 |
| sim_v2e | gru_drop | 5 | 0.816 ± 0.007 | 0.772 ± 0.008 | 0.788 ± 0.013 | 0.018 ± 0.003 | 0.034 ± 0.011 |

CfC − GRU (mean over seeds):

| data | pair | wAUC (protocol) | wAUC pair-weighted | pooled AUC |
|---|---|---|---|---|
| round2 (phase1_v2, old labels) | cfc − gru | +0.011 | +0.009 | +0.043 |
| round2 (phase1_v2, old labels) | cfc_drop − gru_drop | +0.026 | +0.001 | +0.025 |
| phase1_now (now labels) | cfc − gru | +0.016 | +0.007 | +0.021 |
| phase1_now (now labels) | cfc_drop − gru_drop | +0.030 | -0.028 | +0.034 |
| sim | cfc − gru | +0.001 | +0.008 | +0.006 |
| sim | cfc_drop − gru_drop | +0.002 | -0.000 | -0.005 |
| sim_v2e | cfc − gru | +0.018 | +0.023 | -0.039 |
| sim_v2e | cfc_drop − gru_drop | +0.016 | +0.019 | -0.001 |
