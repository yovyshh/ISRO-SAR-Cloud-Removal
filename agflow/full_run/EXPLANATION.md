AGFlow Full Dataset Training — Code Explanation
==================================================

This document explains the full-scale training pipeline on the complete
SEN12MS-TS-CR dataset (~400 GB, ~50,000 patches). It builds on the
test run but adds distributed training, data augmentation, and
production-scale checkpointing.


Differences from the Test Run
-------------------------------

| Aspect | Test Run | Full Run |
|--------|----------|----------|
| Dataset size | ~2% (30-60 GB) | 100% (~400 GB) |
| Training epochs | 50 | 3000 (paper default) |
| Augmentation | No | Yes (horizontal flips) |
| Weight decay | None | 1e-5 (regularization) |
| Dropout | 0.0 | 0.1 |
| GPUs | 1-4 | 8-16 |
| Distributed | Optional | Required |
| Warm start | No | Can start from test checkpoint |
| Checkpoint frequency | Every 10 epochs | Every 100 epochs |
| Validation | Every 10 epochs | Every 50 epochs |
| Estimated time | 1-2 hours | 5-10 days |

Test run → Full run is a LINEAR SCALE-UP in data volume and training time.
The model architecture and training algorithm are IDENTICAL.


Files in full_run/
-------------------

  full_run/
    run.sh           — Shell script to launch full training
    EXPLANATION.md   — This file


Distributed Training (Multi-GPU)
----------------------------------

Full training uses PyTorch DDP (DistributedDataParallel).

How it works:

  1. Each GPU gets a copy of the model
  2. The dataset is split across GPUs using DistributedSampler
  3. Each GPU processes its own mini-batch independently
  4. After each forward/backward, gradients are averaged across ALL GPUs
  5. The optimizer step is identical on all GPUs (same updated weights)

There are two launch methods:

### Method A: CIRM Slurm Submission

Create a Slurm submission script:

```bash
#!/bin/bash
#SBATCH --job-name=agflow_full
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=512G
#SBATCH --time=14-00:00:00
#SBATCH --output=logs/slurm_%j.out

source /path/to/venv/bin/activate
export DATA_ROOT=/path/to/sen12ms_ts_cr
bash full_run/run.sh
```

Then submit:

```bash
sbatch submit_job.sh
```

### Method B: Interactive Node

```bash
srun --gres=gpu:a100:8 --time=14-00:00:00 --pty bash
export DATA_ROOT=/path/to/sen12ms_ts_cr
bash full_run/run.sh
```

Or directly:

```bash
bash full_run/run.sh
```


Warm-Starting from Test Run Checkpoint
----------------------------------------

You don't have to start from scratch! Use the checkpoint from your
test run to warm-start the full training:

```bash
WARM_START=checkpoints/test_128/latest.pt bash full_run/run.sh
```

This loads the model weights from the test run. The training continues
from where the test run left off. Benefits:

  - Saves ~1-2 days of training time
  - The model already has reasonable weights
  - You can validate that the loss trajectory continues smoothly

The warm start loads model_state_dict only (not optimizer or scheduler).
This is intentional: the full run uses slightly different hyperparameters
(weight_decay, scheduler milestones) that shouldn't carry over from
the short test run.


Learning Rate Schedule
-----------------------

The full run uses a MultiStepLR schedule:

  - Epochs 0-1000:  LR = 2×10⁻⁴  (initial learning rate)
  - Epochs 1000-2000: LR = 1×10⁻⁴  (halved at 33%)
  - Epochs 2000-3000: LR = 5×10⁻⁵  (halved again at 66%)

This is the paper's default schedule. The LR reduction helps the model
converge to a sharper minimum in later stages.


Data Augmentation (Full Run Only)
----------------------------------

For the full run, we enable horizontal flips (50% probability):

  - Random horizontal flip:  torch.flip(dim=-1)
  - Applied to: S2, S1, mask, and target (all get the SAME flip)
  - No vertical flips or rotations (satellite images have consistent orientation)

Augmentation helps generalization on the diverse global scenes in
SEN12MS-TS-CR. The test run does NOT use augmentation because:
  - It's a quick smoke test, not about final accuracy
  - Augmentation adds complexity that could confuse debugging


Monitoring Training Progress
-----------------------------

### Console output

The training script prints:
  - Every 50 steps:  loss + learning rate
  - Every 50 epochs: validation metrics (MAE, RMSE, PSNR, SSIM, SAM)

Expected loss trajectory (approximate):
  - Epoch 0-10:    loss 0.5 → 0.3   (rapid initial improvement)
  - Epoch 10-100:  loss 0.3 → 0.1   (steady refinement)
  - Epoch 100-1000: loss 0.1 → 0.05  (gradual convergence)
  - Epoch 1000-3000: loss 0.05 → 0.03 (fine-tuning with lower LR)

### TensorBoard

```bash
tensorboard --logdir logs/full_run --port 6006
```

Open `http://localhost:6006` in your browser to see:
  - Training loss curve
  - Validation metrics over time
  - Learning rate schedule

### NVIDIA monitoring

```bash
watch -n 1 nvidia-smi
```

Check:
  - GPU utilization: should be >90% for efficient training
  - Memory usage: should be stable (not growing over time)
  - Temperature: should stay below 80°C
  - Power draw: should be at or near TDP for A100 (400W)


Checkpoint Management
---------------------

Full training generates LARGE checkpoints (~500 MB each for model weights).

The script keeps:
  - `latest.pt`: Most recent checkpoint (updated every 100 epochs)
  - `best.pt`: Best model by validation MAE
  - `epoch_XXXX.pt`: Named checkpoint for epochs (last 3 kept, older ones deleted)

Storage estimate for full run:
  - 3 epoch checkpoints × ~500 MB = 1.5 GB
  - 1 latest checkpoint ≈ 500 MB
  - 1 best checkpoint ≈ 500 MB
  - Total: ~2.5 GB for 3000 epochs


Evaluating the Final Model
----------------------------

After training completes, the best checkpoint is at:

    checkpoints/full_run/best.pt

To evaluate it on the test set:

```bash
python training/evaluate.py \
    --checkpoint checkpoints/full_run/best.pt \
    --config configs/full_train.yaml \
    --split test
```

This will:
  1. Load the trained model weights
  2. Run ODE sampling on the full test set
  3. Compute all metrics (MAE, RMSE, PSNR, SSIM, SAM)
  4. Save example reconstructions

(You'll need to create `training/evaluate.py` — it's a simplified version
of the validation loop in `training/train.py`.)


Expected Results (Approximate)
--------------------------------

Comparing against the paper's PASTIS-R results (SEN12MS-TS-CR is
a different dataset, so exact numbers will vary):

| Metric | AGFlow (paper, PASTIS-R) | Expected (SEN12MS-TS-CR) |
|--------|-------------------------|--------------------------|
| MAE    | 0.0133                  | 0.015-0.025 (harder dataset) |
| RMSE   | 0.0217                  | 0.025-0.035 |
| PSNR   | 33.65 dB                | 30-33 dB |
| SSIM   | 0.964                   | 0.92-0.96 |
| SAM    | 2.45°                   | 3-5° |

SEN12MS-TS-CR is more challenging than PASTIS-R (global instead of
France-only), so results may be slightly worse, but the relative
improvements over baselines should be consistent.
