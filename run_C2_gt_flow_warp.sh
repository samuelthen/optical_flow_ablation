#!/usr/bin/env bash
# run_C2_gt_flow_warp.sh
# Ablation C2: Decoupled warping with GT optical flow (upper ceiling).
#
# Farneback flow is computed from clean GT linear luminance, then used to
# warp raw PixelUnshuffle values — no learned alignment.
# This is the best achievable result for flow-based decoupled warping.

set -euo pipefail

DATA_ROOT="${1:-/home/samuel/dataset/i2-2kfps_v1_png}"
CKPT_DIR="./runs/C2_gt_flow_warp"

mkdir -p "$CKPT_DIR"

nohup python3 train_ablation.py \
  --align_mode       gt_flow_warp \
  --num_input_frames 11 \
  --lambda_offset    0.0 \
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
  --wandb_run        C2_gt_flow_warp \
  > "$CKPT_DIR/train.log" 2> "$CKPT_DIR/err.log" &

echo "Launched C2_gt_flow_warp  PID=$!  log=$CKPT_DIR/train.log  err=$CKPT_DIR/err.log"
