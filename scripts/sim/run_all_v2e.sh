#!/bin/sh
# v2e chain (workstream F1): wait for render_all_v2e.sh -> v2e events (.venv-v2e) -> GT check -> delete frames ->
# patch caches -> train/score -> zero-shot -> report -> map -> figure, all into liquidsim_v2e / sim_v2e.
cd "$(dirname "$0")/../.."
export PYTHONPATH=src LIQUIDSIM_ROOT=D:/datasets/liquidsim_v2e LIQUIDSIM_CACHE=D:/datasets/liquidmap_cache/sim_v2e LIQUIDSIM_OUT=results/sim_v2e
L=results/sim_v2e/logs
E=".venv/Scripts/python scripts/sim_eval.py"
SEQS="train_0 train_1 train_2 val_0 eval_0 eval_1 slow_0"
for n in $SEQS; do
  until grep -q "RENDER_DONE" $L/render_$n.log 2>/dev/null; do sleep 20; done
  .venv-v2e/Scripts/python scripts/sim/to_events_v2e.py $n --keep-render > $L/convert_$n.log 2>&1
  tail -1 $L/convert_$n.log
  $E build $n > $L/build_$n.log 2>&1 &
done
wait
.venv-v2e/Scripts/python scripts/sim/to_events_v2e.py gtcheck > $L/gtcheck.log 2>&1 || { echo GTCHECK_FAILED; exit 1; }
du -sh $LIQUIDSIM_ROOT/*/render > $L/render_disk.log; rm -rf $LIQUIDSIM_ROOT/*/render
$E check > $L/check.log 2>&1
$E stats > $L/stats.log 2>&1
run() { $E train $1 $2 $3 > $L/train_$1${3:+_drop}_s$2.log 2>&1; }
for s in 0 1 2 3 4; do run cfc $s & run gru $s & run cfc $s --drop & run gru $s --drop & wait; done
$E score > $L/score.log 2>&1
$E zeroshot > $L/zeroshot.log 2>&1 &
$E report > $L/report.log 2>&1
for n in eval_0 eval_1 slow_0; do $E map $n > $L/map_$n.log 2>&1 & done
wait
$E maptable > $L/maptable.log 2>&1
$E figure > $L/figure.log 2>&1
echo ALL_DONE
