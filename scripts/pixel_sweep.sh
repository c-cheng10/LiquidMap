#!/bin/sh
# G1 sweep: 3 arms x 5 window settings x seeds (one GPU job at a time; ~4 min each at 800 steps)
# usage: sh scripts/pixel_sweep.sh "0 1 2" "w5 w10 w20 w50 n" "gru cfc ff"
SEEDS=${1:-"0 1 2"}; TAGS=${2:-"w10 w5 w20 w50 n"}; ARMS=${3:-"gru cfc ff"}
for s in $SEEDS; do for t in $TAGS; do for a in $ARMS; do
  [ -f results/pixel/runs/${a}_${t}_s${s}.json ] && continue
  PYTHONPATH=src .venv/Scripts/python scripts/pixel_train.py train $a $t $s --steps 800 >> results/pixel/logs/train_${a}_${t}_s${s}.log 2>&1
done; done; done
