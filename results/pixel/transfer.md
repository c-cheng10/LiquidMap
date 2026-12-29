## Transfer (window w10, no retraining; mean ± seed std)

**EVIMO2 moving-eval** (3 sequences, moving-now labels, paused movers = static)

| arm | seeds | event-pixel AUC | AP | recall@2% FA | IoU @ sim-val thr | IoU @ EVIMO2-val thr | IoU @ best eval thr (oracle) | patch within-window AUC | patch recall@2% |
|---|---|---|---|---|---|---|---|---|---|
| ConvGRU | 5 | 0.597 ± 0.014 | 0.147 ± 0.004 | 0.127 ± 0.008 | 0.100 ± 0.005 | 0.078 ± 0.003 | 0.100 ± 0.004 | 0.626 ± 0.018 | 0.107 ± 0.007 |
| ConvCfC | 5 | 0.587 ± 0.021 | 0.139 ± 0.007 | 0.122 ± 0.012 | 0.096 ± 0.006 | 0.076 ± 0.007 | 0.099 ± 0.006 | 0.635 ± 0.032 | 0.105 ± 0.011 |
| no recurrence | 5 | 0.586 ± 0.012 | 0.138 ± 0.018 | 0.121 ± 0.011 | 0.096 ± 0.006 | 0.075 ± 0.005 | 0.098 ± 0.006 | 0.633 ± 0.023 | 0.105 ± 0.007 |

**M3ED fast_flight_1, raw events** (static event pixels = not car/person)

| arm | seeds | static FA @ sim-val F1 thr | sim eval FA @ same | static FA @ sim-val 2% | sim eval FA @ same | static FA @ sim-val 5% | sim eval FA @ same | candidate px flagged @ 5% | AUC candidate vs static |
|---|---|---|---|---|---|---|---|---|---|
| ConvGRU | 5 | 0.837 ± 0.020 | 0.165 ± 0.020 | 0.679 ± 0.021 | 0.016 ± 0.003 | 0.747 ± 0.023 | 0.046 ± 0.006 | 0.570 ± 0.027 | 0.355 ± 0.016 |
| ConvCfC | 5 | 0.828 ± 0.041 | 0.139 ± 0.018 | 0.662 ± 0.101 | 0.016 ± 0.002 | 0.752 ± 0.055 | 0.046 ± 0.003 | 0.588 ± 0.041 | 0.367 ± 0.018 |
| no recurrence | 5 | 0.824 ± 0.026 | 0.142 ± 0.021 | 0.688 ± 0.046 | 0.017 ± 0.001 | 0.749 ± 0.038 | 0.047 ± 0.002 | 0.594 ± 0.047 | 0.377 ± 0.022 |

**M3ED fast_flight_1, matched events** (static event pixels = not car/person)

| arm | seeds | static FA @ sim-val F1 thr | sim eval FA @ same | static FA @ sim-val 2% | sim eval FA @ same | static FA @ sim-val 5% | sim eval FA @ same | candidate px flagged @ 5% | AUC candidate vs static |
|---|---|---|---|---|---|---|---|---|---|
| ConvGRU | 5 | 0.751 ± 0.024 | 0.165 ± 0.020 | 0.535 ± 0.026 | 0.016 ± 0.003 | 0.623 ± 0.028 | 0.046 ± 0.006 | 0.513 ± 0.031 | 0.398 ± 0.020 |
| ConvCfC | 5 | 0.745 ± 0.064 | 0.139 ± 0.018 | 0.549 ± 0.098 | 0.016 ± 0.002 | 0.641 ± 0.084 | 0.046 ± 0.003 | 0.543 ± 0.047 | 0.409 ± 0.029 |
| no recurrence | 5 | 0.744 ± 0.050 | 0.142 ± 0.021 | 0.571 ± 0.097 | 0.017 ± 0.001 | 0.647 ± 0.080 | 0.047 ± 0.002 | 0.554 ± 0.066 | 0.413 ± 0.007 |
