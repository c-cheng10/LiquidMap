#!/bin/sh
# Convert each sequence to events as soon as its render log says RENDER_DONE (runs alongside render_all.sh).
cd "$(dirname "$0")/../.."
for n in ${@:-train_0 train_1 train_2 val_0 eval_0 eval_1 slow_0}; do
  until grep -q "RENDER_DONE" results/sim/logs/render_$n.log 2>/dev/null; do sleep 20; done
  PYTHONPATH=src .venv/Scripts/python scripts/sim/to_events.py $n > results/sim/logs/convert_$n.log 2>&1
  tail -1 results/sim/logs/convert_$n.log
done
