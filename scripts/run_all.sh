#!/usr/bin/env bash
# Full experiment: pretraining runs, then the evaluation suite. ~3h on 2 CPU cores.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs runs
train() { OMP_NUM_THREADS=${THREADS:-1} python3 -m vjepa_mini.train --steps ${STEPS:-3000} "$@"; }
# Main method (seed 0) and the vanilla-target ablation, in parallel
[ -f runs/pilot_batch/ckpt.pt ] || train --mode latent --target-norm batch --seed 0 --out runs/pilot_batch > logs/pilot_batch.log 2>&1 &
[ -f runs/pilot_layer/ckpt.pt ] || train --mode latent --target-norm layer --seed 0 --out runs/pilot_layer > logs/pilot_layer.log 2>&1 &
wait
train --mode latent --target-norm batch --seed 1 --out runs/latent_s1 > logs/latent_s1.log 2>&1 &
train --mode pixel --seed 0 --out runs/pixel_s0 > logs/pixel_s0.log 2>&1 &
wait
THREADS=2 train --mode pixel --seed 1 --out runs/pixel_s1 > logs/pixel_s1.log 2>&1
python3 -m vjepa_mini.evaluate --latent runs/pilot_batch runs/latent_s1 --latent-ln runs/pilot_layer \
    --pixel runs/pixel_s0 runs/pixel_s1 --out results > logs/evaluate.log 2>&1
python3 scripts/report.py
