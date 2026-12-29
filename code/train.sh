#!/bin/bash
# GC-1 training script. Copied into the package as train.sh by tools/build_submission_package.py.
# Retrains the shipped Option B ensemble from scratch (E009 X-clean two-seed exact-TX-z recipe):
#
#   LUNAR_DATA=<dir with train_* and val_* .npy/.csv> PYTHON=venv/bin/python bash train.sh [--smoke]
#
# Per seed s in {42, 43} (stage-2 seed t = s + 100):
#   Stage 1 (x0-*, 36k steps, lr 2.5e-4): strict fit-only split (train minus internal dev & holdout terrains),
#     with simulator-exact TX z = floor(hm[tx_row+1, tx_col] + 3) features from step 0.
#   Stage 2 (x1-*, 18k steps, lr 1e-4): warm-started from Stage 1 EMA weights on train + val with our locked
#     holdout terrains (8% of train, fixed by salted hash in lunar/splits.py) excluded (54k total steps).
#
# Shipped Option B ensemble weights:
#   - 415 MHz (4 models, weights 0.20, 0.20, 0.30, 0.30):
#       x1-band58-v3-s42/band415, x1-band58-v3-s43/band415,
#       x1-cnx-tiny-pt-v2-s42/band415, x1-cnx-tiny-pt-v2-s43/band415
#   - 5.8 GHz (2 models conditioned on live 415 prediction, weights 0.50, 0.50):
#       x1-cnx-tiny-pt-v2-s42/band58, x1-cnx-tiny-pt-v2-s43/band58
#
# The ConvNeXt-Tiny member initializes its trunk from torchvision's public ImageNet-1K weights.
# Reference hardware: 1x NVIDIA GeForce RTX 5070 Ti (16 GB), torch 2.15.0+cu132, bf16 autocast (~34.5 GPU-h).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXTRA=("$@")
OUT=${RUNS:-runs}
PY=${PYTHON:-python3}

COMMON=(--exact-tx-z --min-lr 1e-5 --skip-eval --width 64 --subpixel-steps 96 --band415-v2 --band58-v2 --band58-v3
  --stage2-noise-sigma 0.0 --stage2-smooth-sigma 0.35 --stage2-blur-prob 0.35
  --batch-size 2 --grad-accum 2 --weight-decay 1e-3 --grad-clip 1.0 --ema-decay 0.997
  --head-lr-mult 2.0 --anneal-frac 0.15 --swa-last-k 0)
SEP=(--window-size 512 --save-every 1024 --band 415)
CNX=(--arch convnext_tiny_pretrained --pretrained --trunk-lr-mult 0.25 --window-size 256 --save-every 2048 --band both)

for s in ${SEEDS:-42 43}; do
  t=$((s + 100))
  "$PY" -m lunar.train --run-dir "$OUT/x0-band58-v3-s$s" "${SEP[@]}" --steps 36000 --lr 2.5e-4 --seed "$s" "${COMMON[@]}" "${EXTRA[@]}"
  "$PY" -m lunar.train --run-dir "$OUT/x1-band58-v3-s$s" --init-from "$OUT/x0-band58-v3-s$s" "${SEP[@]}" --train-on-val --exclude-holdout --steps 18000 --lr 1e-4 --seed "$t" "${COMMON[@]}" "${EXTRA[@]}"
  "$PY" -m lunar.train --run-dir "$OUT/x0-cnx-tiny-pt-v2-s$s" "${CNX[@]}" --steps 36000 --lr 2.5e-4 --seed "$s" "${COMMON[@]}" "${EXTRA[@]}"
  "$PY" -m lunar.train --run-dir "$OUT/x1-cnx-tiny-pt-v2-s$s" --init-from "$OUT/x0-cnx-tiny-pt-v2-s$s" "${CNX[@]}" --train-on-val --exclude-holdout --steps 18000 --lr 1e-4 --seed "$t" "${COMMON[@]}" "${EXTRA[@]}"
done
echo "done: trained Option B members under $OUT/x1-band58-v3-s{42,43} and $OUT/x1-cnx-tiny-pt-v2-s{42,43}"
