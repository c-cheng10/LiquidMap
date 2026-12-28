| data | frames | camera travel per 50 ms (m, median) | per-frame median flow px (median / p90 over frames) | per-frame p90 flow px (median) | rotation-only median px | all static pixels: median / p90 / p99 px |
|---|---|---|---|---|---|---|
| EVIMO2 moving train+eval | 614 | 0.008 | 9.3 / 30.1 | 12.6 | 5.1 | 9.2 / 31.7 / 70.2 |
| sim fast (4-8 m/s) | 450 | 0.300 | 31.5 / 64.2 | 49.1 | 31.2 | 35.2 / 71.5 / 104.5 |
| sim slow (0.3 m/s) | 80 | 0.015 | 7.7 / 11.0 | 9.2 | 7.8 | 7.8 / 11.3 / 13.4 |
| M3ED fast_flight_1 (classifier view) | 264 | 0.119 | 5.8 / 18.2 | 8.5 | 4.7 | 6.6 / 20.9 / 45.3 |

Independent (object) motion of mover patches, px per 50 ms window (median / p90), from the label caches:

- EVIMO2 moving train+eval: 0.3 / 10.8 px; 41% of mover patches ≥ 2 px
- sim fast: 7.8 / 21.3 px; 92% of mover patches ≥ 2 px
