#!/bin/bash
# ── Single-GPU training ──────────────────────────────────────────────────────
# Usage:  bash scripts/run_single.sh
set -euo pipefail

# Change to project root (where agflow_pipeline/ lives)
cd "$(dirname "$0")/.."

echo "=== AGFlow Single-GPU Training ==="
echo "Config:  batch=${AGFLOW_BATCH:-16}  epochs=${AGFLOW_EPOCHS:-3000}  precision=${AGFLOW_PREC:-bf16}"
echo ""

python -m agflow_pipeline.train
