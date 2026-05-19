#!/usr/bin/env bash
# run_C3_denoised_flow_warp.sh
# Ablation C3: Decoupled warping with pre-denoised optical flow.
#
# A frozen single-frame NAFNet (from the A_single ablation) denoises all
# 11 SPAD frames.  Farneback flow is then computed from those denoised
# frames and used to warp raw PixelUnshuffle values.
#
# Usage:
#   ./run_C3_denoised_flow_warp.sh [DATA_ROOT] [SF_CKPT]
# Example:
#   ./run_C3_denoised_flow_warp.sh \
#       /home/samuel/dataset/i2-2kfps_v1_png \
#       /home/samuel/quanta_fuse_v2_b/runs_ablation/A_single/ckpts/best_model.pth

set -euo pipefail

DATA_ROOT="${1:-/home/samuel/dataset/i2-2kfps_v1_png}"
SF_CKPT="${2:-/home/samuel/quanta_fuse_v2_b/runs_ablation/A_single/ckpts/best_model.pth}"
CKPT_DIR="./runs/C3_denoised_flow_warp"

if [ ! -f "$SF_CKPT" ]; then
  echo "ERROR: single-frame checkpoint not found: $SF_CKPT"
  echo "       Pass path as second argument or set SF_CKPT"
  exit 1
fi

mkdir -p "$CKPT_DIR"

nohup python3 train_ablation.py \
  --align_mode       denoised_flow_warp \
  --num_input_frames 11 \
  --lambda_offset    0.0 \
  --sf_ckpt          "$SF_CKPT" \
  --data_root        "$DATA_ROOT" \
  --ckpt_dir         "$CKPT_DIR" \
  --epochs           100 \
  --steps_per_epoch  2000 \
  --batch            4 \
  --lr               2e-4 \
  --base_c           32 \
  --n_blocks         2 \
  --n_fpm            2 \
  --crop             256 \
  --img_size         512 \
  --workers          4 \
  --eval_frac        0.1 \
  --eval_batches     16 \
  --save_every       5 \
  --viz_every        10 \
  --seed             42 \
  --wandb_project    quanta-of-ablation \
  --wandb_run        C3_denoised_flow_warp \
  > "$CKPT_DIR/train.log" 2> "$CKPT_DIR/err.log" &

echo "Launched C3_denoised_flow_warp  PID=$!  log=$CKPT_DIR/train.log  err=$CKPT_DIR/err.log"
