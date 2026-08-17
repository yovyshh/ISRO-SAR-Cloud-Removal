#!/bin/bash
# ── SLURM: Multi-GPU DDP AGFlow (single node, N GPUs) ────────────────────────
# Usage:  sbatch --gres=gpu:a100:4 scripts/run_slurm_ddp.slurm
#
# The GPU count is read from SLURM_GPUS_ON_NODE automatically.
# Override with:   export AGFLOW_GPUS=4  before sbatch.
#SBATCH --job-name=agflow_ddp
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:4            # ← change this to 1, 2, 4, 8
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=7-00:00:00
#SBATCH --partition=gpu
#SBATCH --output=logs/agflow_ddp_%j.out
#SBATCH --error=logs/agflow_ddp_%j.err

set -euo pipefail

# ── Cluster modules ──
module load cuda/12.1  2>/dev/null || true
module load python/3.10 2>/dev/null || true

# ── Environment ──
source agflow_env/bin/activate 2>/dev/null || true
cd "$(dirname "$0")/.."
mkdir -p logs

# ── GPU count ──
GPUS=${AGFLOW_GPUS:-${SLURM_GPUS_ON_NODE:-4}}
echo "============================================================"
echo "AGFlow — DDP Training"
echo "Node: $(hostname)  |  GPUs: ${GPUS}"
echo "GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "============================================================"

torchrun --nproc_per_node="${GPUS}" -m agflow_pipeline.train_ddp
