#!/bin/sh
# Re-render the 7 sequences into D:/datasets/liquidsim_v2e (same scene.py seeds/configs as results/sim) for v2e.
cd "$(dirname "$0")/../.."
for n in ${@:-train_0 train_1 train_2 val_0 eval_0 eval_1 slow_0}; do
  cmd //c "D:\\isaacsim\\isaac-sim-6.2.0\\python.bat scripts\\sim\\render_flight.py $n --subframes 2 --out D:/datasets/liquidsim_v2e" > results/sim_v2e/logs/render_$n.log 2>&1
  grep -E "frames,|RENDER_DONE" results/sim_v2e/logs/render_$n.log | tail -1
done
