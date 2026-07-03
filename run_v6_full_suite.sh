#!/usr/bin/env bash
# run_v6_full_suite.sh — Launch all v6 MCA ablation runs across 4 GPUs.
#
# GPU 0: A_no_align → E_mca_r4_K2_bootstrap_feat → E_mca_r2_K2_bootstrap_raw
# GPU 1: B_raft_warp → E_mca_r4_K1_bootstrap_raw → E_mca_r4_K3_bootstrap_raw
# GPU 2: C_raft_dcn  → E_mca_r4_K2_center_raw   → E_mca_identity_floor
# GPU 3: D_dcn_raw   → E_mca_r4_K2_bootstrap_raw → E_mca_r8_K2_bootstrap_raw
#
# Run settings match v5 for fair comparison:
#   epochs=100, steps_per_epoch=2000, batch=4, lr=2e-4,
#   base_c=32, n_blocks=2, n_fpm=2, crop=256, img_size=512,
#   workers=4, eval_frac=0.1, eval_batches=16, seed=42

set -euo pipefail

DATA_ROOT="${1:-/home/samuel/dataset/i2-2kfps_v1_png}"
SCRIPT="$(dirname "$0")/train_ablation_v6.py"
RUNS_DIR="$(dirname "$0")/runs"
LOG_DIR="$(dirname "$0")/runs/v6_logs"
mkdir -p "$LOG_DIR"

COMMON=(
    --data_root      "$DATA_ROOT"
    --epochs         100
    --steps_per_epoch 2000
    --batch          4
    --lr             2e-4
    --base_c         32
    --n_blocks       2
    --n_fpm          2
    --crop           256
    --img_size       512
    --workers        4
    --eval_frac      0.1
    --eval_batches   16
    --save_every     5
    --seed           42
    --wandb_project  quanta-ablation-v6-mca
)

launch() {
    local GPU=$1
    local RUN_NAME=$2
    local CKPT_DIR="$RUNS_DIR/v6_${RUN_NAME}"
    shift 2
    local EXTRA=("$@")

    mkdir -p "$CKPT_DIR"
    echo "[GPU $GPU] Launching $RUN_NAME → $CKPT_DIR"
    CUDA_VISIBLE_DEVICES=$GPU nohup python3 "$SCRIPT" \
        "${COMMON[@]}" \
        --ckpt_dir "$CKPT_DIR" \
        --wandb_run "v6_${RUN_NAME}" \
        "${EXTRA[@]}" \
        > "$LOG_DIR/${RUN_NAME}.log" 2> "$LOG_DIR/${RUN_NAME}.err" &
    echo "  PID=$! log=$LOG_DIR/${RUN_NAME}.log"
}

# ── GPU 0: A → E_feat → E_r2 ─────────────────────────────────────────────────
(
    launch 0 "A_no_align" --align_mode no_align
    wait
    launch 0 "E_mca_r4_K2_bootstrap_feat" --align_mode mca --mca_radius 4 --mca_iters 2 --mca_ref_mode bootstrap --mca_value_path feat
    wait
    launch 0 "E_mca_r2_K2_bootstrap_raw" --align_mode mca --mca_radius 2 --mca_iters 2 --mca_ref_mode bootstrap --mca_value_path raw
    wait
) &
GPU0_PID=$!

# ── GPU 1: B → E_K1 → E_K3 ───────────────────────────────────────────────────
(
    launch 1 "B_raft_warp" --align_mode raft_warp
    wait
    launch 1 "E_mca_r4_K1_bootstrap_raw" --align_mode mca --mca_radius 4 --mca_iters 1 --mca_ref_mode bootstrap --mca_value_path raw
    wait
    launch 1 "E_mca_r4_K3_bootstrap_raw" --align_mode mca --mca_radius 4 --mca_iters 3 --mca_ref_mode bootstrap --mca_value_path raw
    wait
) &
GPU1_PID=$!

# ── GPU 2: C → E_center → E_identity ─────────────────────────────────────────
(
    launch 2 "C_raft_dcn" --align_mode raft_dcn
    wait
    launch 2 "E_mca_r4_K2_center_raw" --align_mode mca --mca_radius 4 --mca_iters 2 --mca_ref_mode center --mca_value_path raw
    wait
    launch 2 "E_mca_identity_floor" --align_mode mca --mca_radius 4 --mca_iters 2 --mca_ref_mode bootstrap --mca_value_path raw --mca_force_identity
    wait
) &
GPU2_PID=$!

# ── GPU 3: D → E_default → E_r8 ──────────────────────────────────────────────
(
    launch 3 "D_dcn_raw" --align_mode dcn_raw
    wait
    launch 3 "E_mca_r4_K2_bootstrap_raw" --align_mode mca --mca_radius 4 --mca_iters 2 --mca_ref_mode bootstrap --mca_value_path raw
    wait
    launch 3 "E_mca_r8_K2_bootstrap_raw" --align_mode mca --mca_radius 8 --mca_iters 2 --mca_ref_mode bootstrap --mca_value_path raw
    wait
) &
GPU3_PID=$!

echo ""
echo "All GPU queues launched:"
echo "  GPU 0 (pid $GPU0_PID): A_no_align → E_feat → E_r2"
echo "  GPU 1 (pid $GPU1_PID): B_raft_warp → E_K1 → E_K3"
echo "  GPU 2 (pid $GPU2_PID): C_raft_dcn → E_center → E_identity"
echo "  GPU 3 (pid $GPU3_PID): D_dcn_raw → E_default → E_r8"
echo ""
echo "Logs: $LOG_DIR/"
echo "Checkpoints: $RUNS_DIR/v6_*/"
echo ""
echo "Monitor with:"
echo "  tail -f $LOG_DIR/A_no_align.log"
echo "  tail -f $LOG_DIR/E_mca_r4_K2_bootstrap_raw.log"
echo ""
wait $GPU0_PID $GPU1_PID $GPU2_PID $GPU3_PID
echo "All v6 runs complete."
