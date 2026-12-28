#!/bin/sh
# Render every sequence in scene.SEQS with Isaac Sim 6.2 (sequential; ~8 fps on an RTX 4060 Laptop at 2 RT subframes).
cd "$(dirname "$0")/../.."
for n in ${@:-train_0 train_1 train_2 val_0 eval_0 eval_1 slow_0}; do
  cmd //c "D:\\isaacsim\\isaac-sim-6.2.0\\python.bat scripts\\sim\\render_flight.py $n --subframes 2" > results/sim/logs/render_$n.log 2>&1
  grep -E "frames,|RENDER_DONE" results/sim/logs/render_$n.log | tail -1
done
