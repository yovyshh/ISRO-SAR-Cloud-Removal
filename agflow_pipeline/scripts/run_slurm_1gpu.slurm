#!/bin/bash
# ── SLURM: Single-GPU AGFlow training ────────────────────────────────────────
#SBATCH --job-name=agflow_1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --partition=gpu
#SBATCH --output=logs/agflow_1gpu_%j.out
#SBATCH --error=logs/agflow_1gpu_%j.err

set -euo pipefail

# ── Cluster modules (adjust for CUSAT CIRM) ──
module load cuda/12.1  2>/dev/null || true
module load python/3.10 2>/dev/null || true

# ── Environment ──
source agflow_env/bin/activate 2>/dev/null || true
cd "$(dirname "$0")/.."

echo "============================================================"
echo "AGFlow — Single GPU"
echo "Node: $(hostname)  |  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "============================================================"

python -m agflow_pipeline.train
