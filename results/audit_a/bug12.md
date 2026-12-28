# Bug 12 check: top false alarms vs distance to movers

Static patches: 36288; flagged at the eval 2% threshold: 727.

| distance from patch to nearest GT mover pixel | share of all static patches | share of top-2% false alarms |
|---|---|---|
| 0–1 px | 2.9% | 3.4% |
| 1–20 px | 5.0% | 4.5% |
| 20–60 px | 10.8% | 7.3% |
| 60–∞ px | 81.3% | 84.7% |
