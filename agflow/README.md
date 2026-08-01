# AGFlow — Training Pipeline for SEN12MS-TS-CR
# ==============================================
# CUSAT CIRM Tejaswi HPC — A100 GPU Training
#
# Author: Based on "Asynchronous Remote Sensing Time-Series Fusion
#          for Cloud Removal and Anytime Reconstruction" (Fallah et al.)
#
# Project Structure
# -----------------
# agflow/
#   ├── README.md               ← You are here
#   ├── requirements.txt        ← Dependencies
#   ├── configs/                ← YAML training configurations
#   │   ├── test_128.yaml       ← Test run: 128×128 crops
#   │   ├── test_256.yaml       ← Test run: 256×256 crops (if memory allows)
#   │   └── full_train.yaml     ← Full dataset: 400 GB training
#   ├── data/
#   │   ├── dataset.py          ← SEN12MS-TS-CR PyTorch Dataset
#   │   └── download_sen12ms.py ← Download + prepare scripts
#   ├── models/
#   │   ├── __init__.py
#   │   ├── sdt.py              ← Sequential Denoising Transformer
#   │   ├── layers.py           ← Attention, AdaLN, RoPE, MLP
#   │   └── flow_matching.py    ← Flow matching formulation
#   ├── training/
#   │   └── train.py            ← Unified training script
#   ├── utils/
#   │   ├── metrics.py          ← MAE, RMSE, PSNR, SSIM, SAM
#   │   └── logging.py          ← Logger + checkpointing
#   ├── test_run/
#   │   ├── run.sh              ← Submit script for CIRM Slurm
#   │   └── EXPLANATION.md      ← Step-by-step code guide
#   ├── full_run/
#   │   ├── run.sh              ← Submit script for full dataset
#   │   └── EXPLANATION.md      ← Step-by-step code guide
#   ├── checkpoints/            ← Saved model weights
#   └── logs/                   ← Training logs + tensorboard
#
# Hardware Targets
# ----------------
#   Test run  (128×128): 1-4× A100 40/80GB, ~2-8 hours
#   Full run  (128×128): 4-16× A100 80GB, ~5-10 days
#
# Quick Start
# -----------
#   1. Install dependencies:  pip install -r requirements.txt
#   2. Download dataset:     python data/download_sen12ms.py
#   3. Create test subset:   python data/download_sen12ms.py --subset
#   4. Run test:            bash test_run/run.sh
#   5. Run full:            bash full_run/run.sh
