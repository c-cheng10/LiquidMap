#!/bin/sh
# Audit B GPU queue: one training job at a time, resumable (finished runs are skipped; touch results/audit_b/PAUSE to stop
# after the current run). usage: sh scripts/audit_b_queue.sh "cfg1,cfg2" [seeds]
PYTHONPATH=src .venv/Scripts/python scripts/audit_b.py queue "$1" "${2:-0}" >> results/audit_b/logs/queue.log 2>&1
