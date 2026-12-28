#!/bin/sh
# Build the phase-1 patch caches for each sequence once its events exist (stats.json written last by to_events.py).
cd "$(dirname "$0")/../.."
for n in ${@:-train_0 train_1 train_2 val_0 eval_0 eval_1 slow_0}; do
  until [ -f D:/datasets/liquidsim/$n/stats.json ]; do sleep 30; done
  PYTHONPATH=src .venv/Scripts/python scripts/sim_eval.py build $n > results/sim/logs/build_$n.log 2>&1
  tail -1 results/sim/logs/build_$n.log
done
