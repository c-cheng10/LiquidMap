#!/bin/sh
# Audit B CPU loop: OOF map sweeps for every config whose fold models are done (3 map workers). Stop: touch results/audit_b/STOP_POST
while [ ! -f results/audit_b/STOP_POST ] && [ ! -f results/audit_b/PAUSE ]; do
  PYTHONPATH=src .venv/Scripts/python scripts/audit_b.py post >> results/audit_b/logs/post.log 2>&1
  sleep 120
done
