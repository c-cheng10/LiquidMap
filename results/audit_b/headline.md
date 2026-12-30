| setup | fold models | eval: removal / static loss (pp) | slow_0 control: removal / loss |
|---|---|---|---|
| fixed 2 s decay (OOF pick) | 1 | 34% / 1.12 | 15% / 0.75 |
| conflict2, no classifier (OOF pick) | 1 | 45% / 0.76 | 82% / 0.02 |
| G1 best as reported: ConvGRU w5, val_0 pick | 3 | 47% ± 1% / 2.06 ± 0.27 | 39% ± 10% / 0.26 ± 0.12 |
| G1 ConvGRU w10 as reported | 5 | 39% ± 2% / 2.61 ± 0.41 | 23% ± 10% / 0.07 ± 0.04 |
| G1 recipe under CV, G1 rule family (k3, hl 0.02) | 4 | 39% ± 7% / 1.97 ± 1.12 | 31% ± 9% / 0.11 ± 0.04 |
| G1 recipe under CV, re-picked rule | 4 | 44% ± 8% / 1.59 ± 0.82 | 23% ± 8% / 0.09 ± 0.03 |
| G1 recipe under CV, OR conflict2 | 4 | 58% ± 9% / 1.80 ± 0.95 | 84% ± 1% / -0.10 ± 0.09 |
| optimised: gru_s3200, net alone | 8 | 60% ± 3% / 1.68 ± 0.63 | 48% ± 13% / 0.58 ± 0.21 |
| optimised: gru_s3200, net OR conflict2 | 8 | 77% ± 3% / 1.92 ± 0.30 | 87% ± 2% / 0.36 ± 0.25 |

| optimised vs | metric | diff | Welch p | 95% CI (bootstrap: models × sequences) |
|---|---|---|---|---|
| optimised: gru_s3200, net alone vs fixed 2 s decay (OOF pick) | removal | +26.1 | 0.000 | [+21.1, +29.6] |
| optimised: gru_s3200, net alone vs fixed 2 s decay (OOF pick) | loss | +0.6 | 0.051 | [-0.0, +1.0] |
| optimised: gru_s3200, net alone vs conflict2, no classifier (OOF pick) | removal | +14.7 | 0.000 | [-29.3, +57.2] |
| optimised: gru_s3200, net alone vs conflict2, no classifier (OOF pick) | loss | +0.9 | 0.006 | [+0.1, +1.6] |
| optimised: gru_s3200, net alone vs G1 best as reported: ConvGRU w5, val_0 pick | removal | +12.4 | 0.000 | [+3.9, +20.1] |
| optimised: gru_s3200, net alone vs G1 best as reported: ConvGRU w5, val_0 pick | loss | -0.4 | 0.247 | [-1.3, +0.4] |
| optimised: gru_s3200, net alone vs G1 ConvGRU w10 as reported | removal | +20.4 | 0.000 | [+9.6, +31.0] |
| optimised: gru_s3200, net alone vs G1 ConvGRU w10 as reported | loss | -0.9 | 0.013 | [-2.4, +0.3] |
| optimised: gru_s3200, net alone vs G1 recipe under CV, G1 rule family (k3, hl 0.02) | removal | +20.4 | 0.015 | [+9.4, +28.6] |
| optimised: gru_s3200, net alone vs G1 recipe under CV, G1 rule family (k3, hl 0.02) | loss | -0.3 | 0.695 | [-2.2, +1.0] |
| optimised: gru_s3200, net alone vs G1 recipe under CV, OR conflict2 | removal | +1.4 | 0.807 | [-32.2, +43.2] |
| optimised: gru_s3200, net alone vs G1 recipe under CV, OR conflict2 | loss | -0.1 | 0.852 | [-1.5, +1.1] |
| optimised: gru_s3200, net OR conflict2 vs fixed 2 s decay (OOF pick) | removal | +43.0 | 0.000 | [+26.5, +57.3] |
| optimised: gru_s3200, net OR conflict2 vs fixed 2 s decay (OOF pick) | loss | +0.8 | 0.000 | [+0.6, +1.0] |
| optimised: gru_s3200, net OR conflict2 vs conflict2, no classifier (OOF pick) | removal | +31.6 | 0.000 | [+6.1, +59.5] |
| optimised: gru_s3200, net OR conflict2 vs conflict2, no classifier (OOF pick) | loss | +1.2 | 0.000 | [+0.7, +1.6] |
| optimised: gru_s3200, net OR conflict2 vs G1 best as reported: ConvGRU w5, val_0 pick | removal | +29.3 | 0.000 | [+15.7, +41.1] |
| optimised: gru_s3200, net OR conflict2 vs G1 best as reported: ConvGRU w5, val_0 pick | loss | -0.1 | 0.563 | [-0.8, +0.4] |
| optimised: gru_s3200, net OR conflict2 vs G1 ConvGRU w10 as reported | removal | +37.3 | 0.000 | [+25.9, +46.6] |
| optimised: gru_s3200, net OR conflict2 vs G1 ConvGRU w10 as reported | loss | -0.7 | 0.024 | [-2.0, +0.2] |
| optimised: gru_s3200, net OR conflict2 vs G1 recipe under CV, G1 rule family (k3, hl 0.02) | removal | +37.3 | 0.002 | [+21.1, +56.5] |
| optimised: gru_s3200, net OR conflict2 vs G1 recipe under CV, G1 rule family (k3, hl 0.02) | loss | -0.1 | 0.942 | [-1.8, +1.1] |
| optimised: gru_s3200, net OR conflict2 vs G1 recipe under CV, OR conflict2 | removal | +18.4 | 0.038 | [+2.1, +43.5] |
| optimised: gru_s3200, net OR conflict2 vs G1 recipe under CV, OR conflict2 | loss | +0.1 | 0.842 | [-1.1, +1.1] |