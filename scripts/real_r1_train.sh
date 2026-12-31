#!/bin/sh
# R1 GPU stage: sim-arm predictions, then the real/ft fold models (seeds 0-2). Resumable; honours results/real/PAUSE.
export PYTHONPATH=src LIQUIDMAP_DUTY=0.75 LIQUIDMAP_MAP_WORKERS=1 PYTHONWARNINGS=ignore
.venv/Scripts/python scripts/real_r1.py predsim
.venv/Scripts/python scripts/real_r1.py queue real,ft 0,1,2
