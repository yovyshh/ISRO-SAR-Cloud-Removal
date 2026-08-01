AGFlow Test Run — Code Explanation
====================================

This document explains every piece of code in the test run pipeline,
from downloading a small subset of data to running a quick training
validation on the CUSAT CIRM HPC.


What is a "Test Run"?
---------------------

A test run trains AGFlow on just ~2% of the full dataset (about 30-60 GB
instead of 400 GB). This lets you verify:

  1. The data loads correctly (no corrupted files)
  2. The model builds and runs on your GPU(s)
  3. The loss decreases (training works at all)
  4. The validation metrics produce reasonable numbers
  5. Your GPU memory is sufficient

If the test run passes, you can confidently launch the full run knowing
it won't crash after days of training.


Files in test_run/
-------------------

  test_run/
    run.sh           — Shell script to launch the test training
    EXPLANATION.md   — This file (explains the test run code)


Files Used (shared with full run)
-----------------------------------

  configs/test_128.yaml   — Configuration for 128×128 crops
  configs/test_256.yaml   — Configuration for 256×256 crops (optional)
  data/dataset.py         — SEN12MS-TS-CR data loader
  data/download_sen12ms.py — Download script with --subset flag
  models/sdt.py           — The Sequential Denoising Transformer (SDT)
  models/layers.py        — Attention, AdaLN, RoPE, DateEncoder
  models/flow_matching.py — Flow matching loss + ODE solvers
  training/train.py       — Main training loop
  utils/metrics.py        — MAE, RMSE, PSNR, SSIM, SAM
  utils/logging.py        — Logger + checkpointing


Step-by-Step: How the Test Run Works
--------------------------------------

### Step 0: Prepare a subset of the dataset

Run the download script WITH the --subset flag:

    python data/download_sen12ms.py --root /data/sen12ms --subset

This will:
  - Download the full dataset (can be interrupted — just re-run)
  - OR if the full dataset already exists, just create a small subset
  - Randomly select 2% of scene directories
  - Symlink them into `/data/sen12ms/subset/`
  - Symlinks use ZERO extra disk space (they're just pointers)

The subset still contains train/val/test splits with the same structure
as the full dataset, just fewer scenes.

### Step 1: Load the configuration

Config files are YAML. They control everything:
  - crop_size=128 or 256
  - temporal_window=15 frames
  - batch_size=16 (per GPU)
  - num_epochs=50 (test) vs 3000 (full)
  - Model architecture: depth=4, hidden_dim=256, heads=4

The config is loaded by `training/train.py` using `yaml.safe_load()`.

### Step 2: Build the dataset

`SEN12MSTS_CR_Dataset` (in `data/dataset.py`):

  - Scans the dataset directory for all scene folders
  - Creates a list of training samples: each sample = one temporal window
  - For each sample, it loads:
    - S2 frames (10 spectral bands, cloudy/masked)
    - S1 frames (3 radar channels, always available)
    - Cloud masks (binary: 0=clear, 1=cloudy)
    - Target clean image
    - Date timestamps
  - Applies random spatial cropping to 128×128 (or 256×256)
  - Normalizes S2 (clip to [0,8000] → rescale) and S1 (standardize to [-2,2])

For the test run with `--test-run`, `create_subset()` selects a random
2% of samples using a fixed seed (42) so you get the same subset every time.

### Step 3: Build the model

`build_model()` in `models/sdt.py` creates the Sequential Denoising Transformer:

  - **PatchEmbed**: Converts each 128×128 frame into tokens
    - With patch_size=4, each frame becomes (128/4)² = 1024 tokens
    - With T=15 frames: 15 × 1024 = 15,360 tokens total
  - **DateEncoder**: Encodes acquisition dates as learned embeddings
    - Two components: absolute date φ(d_i) and query-relative φ(d_i-d_q)
    - Combined: e_i = λ_abs·e_abs_i + λ_Δ·e_Δ_i (Eq. 13)
  - **SpatialPositionEncoding**: Fixed 2D sine/cosine added to all tokens
  - **FlowTimeEmbedding**: Encodes τ (flow time) via sinusoidal + MLP: c = ψ(τ)
  - **TransformerBlocks ×4**: Each block contains:
    1. Self-Attention (temporal + spatial) with AdaLN
    2. Cross-Attention (SAR → optical) with Time-Aligned bias
    3. MLP (Feed-Forward) with AdaLN
  - **Output projection**: Converts tokens back to pixel-space velocity

Total parameters: ~50-100M (modest by modern standards).

### Step 4: Run the training loop

`training/train.py` → `train_epoch()`:

For each batch:

  1. Sample ε ~ N(0, I)  (Gaussian noise)
  2. Sample τ ~ U(0, 1)  (random flow time)
  3. Compute y_τ = (1-τ)·y + τ·ε  — linear interpolation (Eq. 3)
  4. Compute z_τ = m ⊙ y_τ + (1-m) ⊙ x  — mask input (Eq. 5)
  5. Predict v_θ(z_τ, τ, cond)  — model forward pass
  6. Compute L = MSE(m ⊙ v_θ, m ⊙ (ε - y))  — masked loss (Eq. 6)
  7. Backprop + Adam step

The loss is ONLY computed on masked pixels (clouds/gaps). Observed pixels
(clear areas) do not contribute to the loss — they stay frozen during
inference too.

### Step 5: Validate

`validate()` runs every N epochs:

  1. Start with pure noise at τ=1
  2. Integrate backward to τ=0 using Euler ODE solver (100 steps)
  3. At each step, only masked pixels change (observed pixels frozen)
  4. Compare reconstruction against ground truth
  5. Compute metrics: MAE, RMSE, PSNR, SSIM, SAM

The metrics are computed ONLY on masked pixels (paper protocol).

### Step 6: Log and save

  - Logs loss + LR to console every 20 steps
  - Logs validation metrics every 'validate_every' epochs
  - Saves checkpoints (model weights + optimizer state)
  - Tracks best model by validation MAE
  - TensorBoard logs for visualization


What to Check in Your Test Run
-------------------------------

  1. **Loss goes down**: Starting loss ~0.5-1.0 → should drop below 0.1
  2. **No NaN/Inf**: If loss becomes NaN, reduce learning rate
  3. **GPU memory**: Monitor with `nvidia-smi`. Batch 16 on A100 40GB should use ~20-25GB
  4. **Data loading speed**: Check that CPU-bound data loading isn't a bottleneck
  5. **Validation metrics**: MAE should drop from ~0.05 to ~0.02 during 50 epochs


Troubleshooting
----------------

| Problem | Likely Cause | Fix |
|---------|--------------|-----|
| CUDA out of memory | Batch too large | Reduce batch_size in yaml or use --256 (smaller batch) |
| Loss is NaN | LR too high | Halve learning_rate in config |
| Slow training | Data loading bottleneck | Increase num_workers in yaml |
| "No module named..." | Missing pip install | Run `pip install -r requirements.txt` |
| Dataset not found | Wrong root path | Set DATA_ROOT env var: `export DATA_ROOT=/path/to/data`|
| Symlink error on Windows | Not supported | Use `--subset-only` without symlinks (falls back to copy) |
