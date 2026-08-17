#!/bin/bash
# ── Multi-GPU DDP training (single node) ─────────────────────────────────────
# Usage:  bash scripts/run_ddp.sh [GPUS]
#   GPUS = number of GPUs (default: 4)
set -euo pipefail

GPUS=${1:-4}

# Change to project root
cd "$(dirname "$0")/.."

echo "=== AGFlow DDP Training ==="
echo "GPUs:  ${GPUS}"
echo "Effective batch: $((GPUS * ${AGFLOW_BATCH:-16}))"
echo ""

torchrun --nproc_per_node="${GPUS}" -m agflow_pipeline.train_ddp
