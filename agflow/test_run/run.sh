#!/bin/bash
# =============================================================================
# AGFlow — Test Run Script (128×128 crops)
# =============================================================================
# Purpose: Quick smoke test on ~2% of SEN12MS-TS-CR dataset.
#          Validates data pipeline, model forward pass, and loss convergence.
#
# Hardware: 1-4× A100 40/80GB
# Time:     ~1-2 hours on 1× A100, ~30 min on 4× A100
#
# Usage:
#   bash test_run/run.sh                    # Single GPU
#   bash test_run/run.sh --gpus 4           # Multi-GPU (DDP)
#   bash test_run/run.sh --resume           # Resume from checkpoint
# =============================================================================

set -e

# --- Configuration ---
CONFIG="configs/test_128.yaml"
GPUS=${1:-1}                        # Number of GPUs (default: 1)
DATA_ROOT=${DATA_ROOT:-/path/to/sen12ms_ts_cr/subset}
LOG_DIR="logs/test_128"
CKPT_DIR="checkpoints/test_128"
RESUME_FLAG=""

# Parse arguments
for arg in "$@"; do
    case "$arg" in
        --gpus=*) GPUS="${arg#*=}" ;;
        --resume) RESUME_FLAG="--resume ${CKPT_DIR}/latest.pt" ;;
        --256) CONFIG="configs/test_256.yaml"; LOG_DIR="logs/test_256"; CKPT_DIR="checkpoints/test_256" ;;
    esac
done

# Set dataset root in config
export DATA_ROOT="$DATA_ROOT"

echo "============================================"
echo " AGFlow Test Run"
echo "============================================"
echo " Config:    $CONFIG"
echo " GPUs:      $GPUS"
echo " Data:      $DATA_ROOT"
echo " Log dir:   $LOG_DIR"
echo " Checkpts:  $CKPT_DIR"
echo "============================================"
echo ""

# Update dataset root in config (using sed)
sed -i "s|root:.*|root: $DATA_ROOT|" "$CONFIG"

mkdir -p "$LOG_DIR" "$CKPT_DIR"

if [ "$GPUS" -gt 1 ]; then
    # Multi-GPU distributed training
    echo "Starting distributed training on $GPUS GPUs..."
    python -m torch.distributed.run \
        --nproc_per_node="$GPUS" \
        --master_port=29500 \
        training/train.py \
        --config "$CONFIG" \
        --test-run \
        $RESUME_FLAG
else
    # Single GPU training
    echo "Starting single-GPU training..."
    python training/train.py \
        --config "$CONFIG" \
        --test-run \
        $RESUME_FLAG
fi

echo ""
echo "============================================"
echo " Test run complete!"
echo " Check logs:  $LOG_DIR"
echo " Checkpoints: $CKPT_DIR"
echo "============================================"
