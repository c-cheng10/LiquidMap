#!/bin/sh
# G1 post-processing loop: score new runs, sweep the map on val_0, then run the val-picked configs on eval.
# Stops when results/pixel/STOP_POST exists.
while [ ! -f results/pixel/STOP_POST ]; do
  PYTHONPATH=src .venv/Scripts/python scripts/pixel_eval.py seg >> results/pixel/logs/seg.log 2>&1
  PYTHONPATH=src .venv/Scripts/python scripts/pixel_eval.py mapval --workers 3 >> results/pixel/logs/mapval.log 2>&1
  PYTHONPATH=src .venv/Scripts/python scripts/pixel_eval.py mapeval --workers 3 >> results/pixel/logs/mapeval.log 2>&1
  sleep 120
done
