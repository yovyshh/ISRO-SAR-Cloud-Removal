#!/bin/bash
# ── SLURM: Multi-node DDP AGFlow (2+ nodes) ──────────────────────────────────
# Usage:  sbatch --nodes=2 scripts/run_slurm_multinode.slurm
#
# Uses srun + torchrun.  Automatically picks up SLURM_NNODES, GPUS_PER_NODE.
#SBATCH --job-name=agflow_mnode
#SBATCH --nodes=2                    # ← change: 2, 4, 8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:4            # ← GPUs per node
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=7-00:00:00
#SBATCH --partition=gpu
#SBATCH --output=logs/agflow_mnode_%j.out
#SBATCH --error=logs/agflow_mnode_%j.err

set -euo pipefail

# ── Cluster modules ──
module load cuda/12.1  2>/dev/null || true
module load python/3.10 2>/dev/null || true

source agflow_env/bin/activate 2>/dev/null || true
cd "$(dirname "$0")/.."
mkdir -p logs

GPUS_PER_NODE=${AGFLOW_GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:-4}}
TOTAL_GPUS=$((SLURM_NNODES * GPUS_PER_NODE))

echo "============================================================"
echo "AGFlow — Multi-Node DDP"
echo "Nodes: ${SLURM_NNODES}  |  GPUs/node: ${GPUS_PER_NODE}  |  Total GPUs: ${TOTAL_GPUS}"
echo "Master: ${SLURMD_NODENAME:-$(hostname)}"
echo "============================================================"

# Get master address from the first node
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=${AGFLOW_MASTER_PORT:-29500}

srun torchrun \
    --nnodes="${SLURM_NNODES}" \
    --nproc_per_node="${GPUS_PER_NODE}" \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    --rdzv_backend=c10d \
    --rdzv_id="${SLURM_JOB_ID}" \
    -m agflow_pipeline.train_ddp
