#!/bin/sh
# Audit B GPU chain (one GPU job at a time, every step resumable): training queues, missing drop predictions, gyro-lag retrain.
[ -f results/audit_b/PAUSE ] && exit 0
for s in 0 1 2 3 4; do for a in gru cfc; do
  [ -f results/audit_b/PAUSE ] && exit 0
  [ -f results/audit_b/lag0/runs/${a}_s$s.npz ] || PYTHONPATH=src .venv/Scripts/python scripts/audit_b_lag.py train $a $s >> results/audit_b/logs/lag.log 2>&1
done; done
sh scripts/audit_b_queue.sh "gru,ff,cfc,gru_sw3,gru_sw10,gru_samp,gru_lr1e-3,gru_lr4e-3,gru_s1600,gru_s3200,ff_s1600"
[ -f results/audit_b/PAUSE ] && exit 0
PYTHONPATH=src .venv/Scripts/python scripts/audit_b.py preddrop gru >> results/audit_b/logs/queue.log 2>&1
sh scripts/audit_b_queue.sh "gru_nogyro,gru_flow,gru_depth,gru_nocount,gru_c5k,gru_c20k,gru_c80k,ff_c5k,ff_c20k,ff_c80k,gru_dropfix,gru_dropres,gru_w25,gru_w100"
echo chain done >> results/audit_b/logs/queue.log
