#!/usr/bin/env bash
# Evaluation behind results/ (per-time-slot probe with content standardisation).
set -euo pipefail
cd "$(dirname "$0")/.."
ENC="--latent runs/pilot_batch runs/latent_s1 --latent-ln runs/pilot_layer --latent-vic runs/vic_s0 runs/vic_s1 --pixel runs/pixel_s0"
OMP_NUM_THREADS=1 python3 -m vjepa_mini.evaluate $ENC --probes st-attentive --conditions ordered \
    --out results --name st_ordered > logs/eval_st_ordered.log 2>&1 &
OMP_NUM_THREADS=1 python3 -m vjepa_mini.evaluate $ENC --probes st-attentive --conditions time-shuffled frame-shuffled \
    --tasks motion speed dir_x --out results --name st_shuffled > logs/eval_st_shuffled.log 2>&1 &
wait
python3 scripts/report.py
OMP_NUM_THREADS=2 python3 scripts/diagnose.py > logs/diagnose.log 2>&1
