| setting | no decay: moved-ghost ratio / unseen recall | fixed 2 s (vs own none) | k3/hl 0.25, now FA 2% (vs own none) | delete at once, now clean (vs own none) | k3/hl 0.25 now FA 2% vs DEFAULT none: ghost reduction / recall drop |
|---|---|---|---|---|---|
| default | 0.0044 / 0.839 | 18% / 1.1 | 68% / 0.0 | 98% / 0.0 | 68% / 0.0 |
| carve_surface | 0.0044 / 0.834 | 18% / 1.2 | 69% / 0.0 | 98% / 0.0 | 69% / 0.5 |
| vox0.05 | 0.0037 / 0.732 | 16% / 2.8 | 62% / 0.0 | 95% / 0.0 | (other units) |
| vox0.2 | 0.0072 / 0.952 | 16% / 0.8 | 82% / 0.5 | 98% / 0.0 | (other units) |

Conservative pick among comparable settings: **carve_surface** (69% reduction).

| metric variant (default map) | fixed 2 s | k3/hl 0.25, now FA 2% | delete at once, now clean |
|---|---|---|---|
| dilation_d0 | 21% / 1.1 | 74% / 0.0 | 99% / 0.0 |
| default (1-voxel dilation, 3 s window) | 18% / 1.1 | 68% / 0.0 | 98% / 0.0 |
| dilation_d2 | 21% / 1.1 | 76% / 0.0 | 99% / 0.0 |
| recall_w1 | 18% / 0.4 | 68% / 0.0 | 98% / 0.0 |
| recall_w10 | 18% / 4.3 | 68% / 0.0 | 98% / 0.0 |
