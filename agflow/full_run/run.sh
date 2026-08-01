#!/bin/bash
# =============================================================================
# AGFlow — Full Dataset Training Script (400 GB)
# =============================================================================
# Purpose: Full-scale training on the complete SEN12MS-TS-CR dataset.
#
# Hardware: 8-16× A100 80GB recommended
# Time:     ~5-10 days for 3000 epochs
#           ~2-3 days if warm-started from test run checkpoint
#
# CIRM Slurm submission:
#   sbatch --nodes=2 --gres=gpu:a100:8 --cpus-per-task=8 --mem=512G \
#          --time=14-00:00:00 full_run/run.sh
#
# Or run directly on interactive node:
#   bash full_run/run.sh
# =============================================================================

set -e

# --- Configuration ---
CONFIG="configs/full_train.yaml"
DATA_ROOT=${DATA_ROOT:-/path/to/sen12ms_ts_cr}
LOG_DIR="logs/full_run"
CKPT_DIR="checkpoints/full_run"
WARM_START=${WARM_START:-""}        # Path to test run checkpoint for warm start
GPUS=${GPUS:-8}                      # Number of GPUs

# Parse Slurm environment variables
if [ -n "$SLURM_NTASKS" ]; then
    GPUS=$SLURM_NTASKS
fi
if [ -n "$SLURM_JOB_ID" ]; then
    echo "SLURM Job ID: $SLURM_JOB_ID"
fi

export DATA_ROOT="$DATA_ROOT"
export OMP_NUM_THREADS=8
export NCCL_DEBUG=INFO
export CUDA_LAUNCH_BLOCKING=0

echo "============================================"
echo " AGFlow Full Dataset Training"
echo "============================================"
echo " Config:     $CONFIG"
echo " GPUs:       $GPUS"
echo " Data:       $DATA_ROOT (~400 GB)"
echo " Log dir:    $LOG_DIR"
echo " Checkpts:   $CKPT_DIR"
echo " Warm start: ${WARM_START:-None}"
echo "============================================"
echo ""

# Update dataset root in config
sed -i "s|root:.*|root: $DATA_ROOT|" "$CONFIG"

mkdir -p "$LOG_DIR" "$CKPT_DIR"

# Build warm-start flag
WARM_FLAG=""
if [ -n "$WARM_START" ]; then
    WARM_FLAG="--resume $WARM_START"
    echo "[INFO] Warm-starting from: $WARM_START"
fi

# Launch distributed training
echo "Starting distributed training on $GPUS GPUs..."
echo ""

python -m torch.distributed.run \
    --nproc_per_node="$GPUS" \
    --master_port=29501 \
    training/train.py \
    --config "$CONFIG" \
    --distributed \
    $WARM_FLAG

echo ""
echo "============================================"
echo " Full training complete!"
echo "============================================"
echo " Final checkpoint:  ${CKPT_DIR}/latest.pt"
echo " Best checkpoint:   ${CKPT_DIR}/best.pt"
echo " Training logs:     $LOG_DIR"
echo "============================================"
