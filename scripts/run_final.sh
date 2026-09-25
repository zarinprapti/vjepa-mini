#!/usr/bin/env bash
# The runs behind results/ (after the pilots). Seed-0 V-JEPA / LN-target runs are
# runs/pilot_batch and runs/pilot_layer (3000 steps each, see logs/).
set -euo pipefail
cd "$(dirname "$0")/.."
tr() { OMP_NUM_THREADS=1 python3 -m vjepa_mini.train "$@"; }
[ -f runs/latent_s1/ckpt.pt ] || tr --mode latent --steps 3000 --seed 1 --out runs/latent_s1 > logs/latent_s1.log 2>&1 &
[ -f runs/pixel_s0/ckpt.pt ]  || tr --mode pixel  --steps 3000 --seed 0 --out runs/pixel_s0  > logs/pixel_s0.log 2>&1 &
wait
tr --mode latent --vic 1.0 --steps 1500 --seed 0 --out runs/vic_s0 > logs/vic_s0.log 2>&1 &
tr --mode latent --vic 1.0 --steps 1500 --seed 1 --out runs/vic_s1 > logs/vic_s1.log 2>&1 &
wait
OMP_NUM_THREADS=2 python3 -m vjepa_mini.evaluate --latent runs/pilot_batch runs/latent_s1 --latent-ln runs/pilot_layer \
    --latent-vic runs/vic_s0 runs/vic_s1 --pixel runs/pixel_s0 --out results > logs/evaluate.log 2>&1
python3 scripts/report.py
OMP_NUM_THREADS=2 python3 scripts/diagnose.py > logs/diagnose.log 2>&1
