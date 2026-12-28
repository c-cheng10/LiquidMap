#!/bin/sh
# 20 runs (cfc/gru x plain/drop x 5 seeds), 4 at a time on the GPU.
cd "$(dirname "$0")/../.."
run() { PYTHONPATH=src .venv/Scripts/python scripts/sim_eval.py train $1 $2 $3 > results/sim/logs/train_$1${3:+_drop}_s$2.log 2>&1; }
for s in 0 1 2 3 4; do
  run cfc $s & run gru $s & run cfc $s --drop & run gru $s --drop & wait
done
