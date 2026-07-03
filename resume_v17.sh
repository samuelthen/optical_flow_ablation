#!/usr/bin/env bash
# Resume all ablation runs using v17 script.
# v16 checkpoints are read-only (--resume points there; --ckpt_dir points to new v17 dirs).
# v17 J_spynet_dcn and S_shift_net resume from their own (fresh) v17 checkpoints.
# A_no_align_maxnorm is skipped — mode 'no_align_maxnorm' is not in v17.

set -euo pipefail
cd /home/samuel/optical_flow_ablation

COMMON="--data_root /home/samuel/dataset/i2-2kfps_v1_png/train
        --epochs 100 --steps_per_epoch 2000 --batch 4 --lr 2e-4
        --workers 4 --seed 42 --n_blocks 2 --n_fpm 2 --base_c 32
        --eval_batches 16 --crop 256 --eval_crop 256"

V16=runs/ablation_v16
V17=runs/ablation_v17
LOGS=runs/v17_logs

mkdir -p "$LOGS"

# ── GPU 0 ──────────────────────────────────────────────────────────────────
# J_spynet_dcn: resume v17 fresh run (ep 2) — v16 had a bug, keep v17 weights
CUDA_VISIBLE_DEVICES=0 nohup python3 -u train_ablation_v17.py \
  --mode spynet_dcn \
  --resume $V17/J_spynet_dcn/latest.pth \
  --ckpt_dir $V17/J_spynet_dcn \
  --wandb_run J_spynet_dcn_v17 \
  $COMMON > $LOGS/J_spynet.log 2>&1 &
echo "J_spynet_dcn      PID=$!"

# A_no_align: resume v16 ep 80
CUDA_VISIBLE_DEVICES=0 nohup python3 -u train_ablation_v17.py \
  --mode no_align \
  --resume $V16/A_no_align/latest.pth \
  --ckpt_dir $V17/A_no_align \
  --wandb_run A_no_align_v17 \
  $COMMON > $LOGS/A_no_align.log 2>&1 &
echo "A_no_align        PID=$!"

# L_ng_no_grad_loss: resume v16 ep 77
CUDA_VISIBLE_DEVICES=0 nohup python3 -u train_ablation_v17.py \
  --mode single_frame_no_grad \
  --resume $V16/L_ng_no_grad_loss/latest.pth \
  --ckpt_dir $V17/L_ng_no_grad_loss \
  --wandb_run L_ng_no_grad_loss_v17 \
  $COMMON > $LOGS/L_ng_no_grad_loss.log 2>&1 &
echo "L_ng_no_grad_loss PID=$!"

# ── GPU 1 ──────────────────────────────────────────────────────────────────
# S_shift_net: resume v17 fresh run (ep 2)
CUDA_VISIBLE_DEVICES=1 nohup python3 -u train_ablation_v17.py \
  --mode shift_net \
  --resume $V17/S_shift_net/latest.pth \
  --ckpt_dir $V17/S_shift_net \
  --wandb_run S_shift_net_v17 \
  $COMMON > $LOGS/S_shift_net.log 2>&1 &
echo "S_shift_net       PID=$!"

# L_single_frame: resume v16 ep 77
CUDA_VISIBLE_DEVICES=1 nohup python3 -u train_ablation_v17.py \
  --mode single_frame \
  --resume $V16/L_single_frame/latest.pth \
  --ckpt_dir $V17/L_single_frame \
  --wandb_run L_single_frame_v17 \
  $COMMON > $LOGS/L_single_frame.log 2>&1 &
echo "L_single_frame    PID=$!"

# K_d0_dcn_h2: resume v16 ep 77
CUDA_VISIBLE_DEVICES=1 nohup python3 -u train_ablation_v17.py \
  --mode dcn_d0 \
  --resume $V16/K_d0_dcn_h2/latest.pth \
  --ckpt_dir $V17/K_d0_dcn_h2 \
  --wandb_run K_d0_dcn_h2_v17 \
  $COMMON > $LOGS/K_d0_dcn_h2.log 2>&1 &
echo "K_d0_dcn_h2       PID=$!"

# ── GPU 2 ──────────────────────────────────────────────────────────────────
# K_d1_dcn_h4: resume v16 ep 77
CUDA_VISIBLE_DEVICES=2 nohup python3 -u train_ablation_v17.py \
  --mode dcn_d1 \
  --resume $V16/K_d1_dcn_h4/latest.pth \
  --ckpt_dir $V17/K_d1_dcn_h4 \
  --wandb_run K_d1_dcn_h4_v17 \
  $COMMON > $LOGS/K_d1_dcn_h4.log 2>&1 &
echo "K_d1_dcn_h4       PID=$!"

# K_d2_dcn_h8: resume v16 ep 77
CUDA_VISIBLE_DEVICES=2 nohup python3 -u train_ablation_v17.py \
  --mode dcn_d2 \
  --resume $V16/K_d2_dcn_h8/latest.pth \
  --ckpt_dir $V17/K_d2_dcn_h8 \
  --wandb_run K_d2_dcn_h8_v17 \
  $COMMON > $LOGS/K_d2_dcn_h8.log 2>&1 &
echo "K_d2_dcn_h8       PID=$!"

# K_d3_dcn_h16: resume v16 ep 77
CUDA_VISIBLE_DEVICES=2 nohup python3 -u train_ablation_v17.py \
  --mode dcn_d3 \
  --resume $V16/K_d3_dcn_h16/latest.pth \
  --ckpt_dir $V17/K_d3_dcn_h16 \
  --wandb_run K_d3_dcn_h16_v17 \
  $COMMON > $LOGS/K_d3_dcn_h16.log 2>&1 &
echo "K_d3_dcn_h16      PID=$!"

# ── GPU 3 ──────────────────────────────────────────────────────────────────
# C_oracle_raft: resume v16 ep 60 (needs raft_ckpt)
CUDA_VISIBLE_DEVICES=3 nohup python3 -u train_ablation_v17.py \
  --mode oracle_flow \
  --raft_ckpt /home/samuel/optical_flow_ablation/raft_small.pth \
  --resume $V16/C_oracle_raft/latest.pth \
  --ckpt_dir $V17/C_oracle_raft \
  --wandb_run C_oracle_raft_v17 \
  $COMMON > $LOGS/C_oracle_raft.log 2>&1 &
echo "C_oracle_raft     PID=$!"

# N_cascading_dcn: resume v16 ep 76
CUDA_VISIBLE_DEVICES=3 nohup python3 -u train_ablation_v17.py \
  --mode cascading_dcn \
  --resume $V16/N_cascading_dcn/latest.pth \
  --ckpt_dir $V17/N_cascading_dcn \
  --wandb_run N_cascading_dcn_v17 \
  $COMMON > $LOGS/N_cascading_dcn.log 2>&1 &
echo "N_cascading_dcn   PID=$!"

echo ""
echo "All 11 runs launched. Monitor with:"
echo "  tail -f runs/v17_logs/*.log"
echo "  watch -n5 'ps aux | grep train_ablation_v17 | grep -v grep | wc -l'"
