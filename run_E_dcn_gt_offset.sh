#!/usr/bin/env bash
# run_E_dcn_gt_offset.sh
# Ablation E: DCN with offset fidelity loss supervised by GT optical flow.
#
# Offset fidelity loss is computed against Farneback flows from clean GT
# linear luminance — NOT from noisy SPAD frames (the old buggy approach).
# This is the proposed full model.

set -euo pipefail

DATA_ROOT="${1:-/home/samuel/dataset/i2-2kfps_v1_png}"
CKPT_DIR="./runs/E_dcn_gt_offset"

mkdir -p "$CKPT_DIR"

nohup python3 train_ablation.py \
  --align_mode       dcn \
  --num_input_frames 11 \
  --lambda_offset    1.0 \
  --offset_t         10.0 \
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
  --wandb_run        E_dcn_gt_offset \
  > "$CKPT_DIR/train.log" 2> "$CKPT_DIR/err.log" &

echo "Launched E_dcn_gt_offset  PID=$!  log=$CKPT_DIR/train.log  err=$CKPT_DIR/err.log"
