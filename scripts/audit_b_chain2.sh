#!/bin/sh
# Audit B GPU chain, part 2 (resumable): finish the step-count arms, second seed of the 3200-step GRU (headline),
# missing drop predictions, then capacity / inputs / drop / windows at 800 steps.
[ -f results/audit_b/PAUSE ] && exit 0
sh scripts/audit_b_queue.sh "ff_s1600"
sh scripts/audit_b_queue.sh "gru_s3200" 1
[ -f results/audit_b/PAUSE ] && exit 0
PYTHONPATH=src .venv/Scripts/python scripts/audit_b.py preddrop gru >> results/audit_b/logs/queue.log 2>&1
sh scripts/audit_b_queue.sh "gru_c5k,gru_c20k,gru_c80k,ff_c5k,ff_c20k,ff_c80k,gru_nogyro,gru_flow,gru_depth,gru_nocount,gru_dropfix,gru_dropres,gru_w25,gru_w100"
echo chain done >> results/audit_b/logs/queue.log
