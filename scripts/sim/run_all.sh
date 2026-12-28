#!/bin/sh
# Full E2 chain: render (Isaac Sim) -> events -> patch caches -> train/score -> zero-shot -> report -> map -> figure.
cd "$(dirname "$0")/../.."
E="env PYTHONPATH=src .venv/Scripts/python scripts/sim_eval.py"
sh scripts/sim/render_all.sh &
sh scripts/sim/convert_all.sh &
sh scripts/sim/build_all.sh train_0 train_1 train_2 &
sh scripts/sim/build_all.sh val_0 eval_0 &
sh scripts/sim/build_all.sh eval_1 slow_0 &
wait
$E check > results/sim/logs/check.log 2>&1
$E stats > results/sim/logs/stats.log 2>&1
sh scripts/sim/train_all.sh
$E score > results/sim/logs/score.log 2>&1
$E zeroshot > results/sim/logs/zeroshot.log 2>&1 &
$E report > results/sim/logs/report.log 2>&1
for n in eval_0 eval_1 slow_0; do $E map $n > results/sim/logs/map_$n.log 2>&1 & done
wait
$E maptable > results/sim/logs/maptable.log 2>&1
$E figure > results/sim/logs/figure.log 2>&1
echo ALL_DONE
