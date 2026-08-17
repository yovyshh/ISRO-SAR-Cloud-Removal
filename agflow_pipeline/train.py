"""
Single-GPU / non-distributed AGFlow training.
Supports all optimisations: BF16, gradient accumulation, cosine-LR warmup, early stopping,
checkpoint resuming, and validation-loop with optional ODE-sampling metrics.

Usage:
    python -m agflow_pipeline.train
"""
from __future__ import annotations

import os
import sys
import time
import random

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.cuda.amp import GradScaler, autocast

import numpy as np

from .config import config
from .dataset import SEN12MSTSCRDataset
from .model import AGFlowModel
from .utils import (
    build_scheduler,
    EarlyStopper,
    validate,
    validate_ode,
    save_checkpoint,
    load_checkpoint,
    format_time,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Seed
# ═══════════════════════════════════════════════════════════════════════════════

def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


# ═══════════════════════════════════════════════════════════════════════════════
# Main training loop
# ═══════════════════════════════════════════════════════════════════════════════

def train():
    _set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")

    os.makedirs(config.checkpoint_dir, exist_ok=True)

    # ── Dataset ───────────────────────────────────────────────────
    dataset = SEN12MSTSCRDataset(root_dir=config.data_dir, max_seq_len=config.max_seq_len)

    n_total = len(dataset)
    n_train = int(config.val_split * n_total)
    n_val = n_total - n_train
    train_ds, val_ds = random_split(dataset, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(config.seed))
    print(f"Dataset: {n_total} total → {n_train} train / {n_val} val")

    train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                              shuffle=True, num_workers=2, drop_last=True,
                              pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size,
                            shuffle=False, num_workers=2, drop_last=False,
                            pin_memory=True) if n_val > 0 else None

    # ── Model ─────────────────────────────────────────────────────
    model = AGFlowModel(use_checkpoint=config.gradient_checkpointing).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {n_params / 1e6:.2f} M  |  Checkpointing: {config.gradient_checkpointing}")

    # ── Optimizer + scaler ────────────────────────────────────────
    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scaler = GradScaler(enabled=config.mixed_precision)

    # ── Scheduler + early stopper ─────────────────────────────────
    scheduler, warmup = build_scheduler(optimizer, config)
    stopper = EarlyStopper(patience=config.early_stopping_patience,
                           min_delta=config.early_stopping_min_delta) \
        if config.early_stopping_patience > 0 else None

    # ── Resume ────────────────────────────────────────────────────
    start_epoch = load_checkpoint(model, optimizer, scheduler, warmup, scaler, config, device)
    print(f"Start epoch: {start_epoch + 1}")

    model.train()
    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(start_epoch, config.max_epochs):
        # ── Warmup ────────────────────────────────────────────────
        if warmup is not None and warmup.current_step < config.warmup_epochs:
            warmup.step()

        epoch_loss = 0.0
        epoch_start = time.time()
        accum_steps = config.gradient_accumulation_steps
        optimizer.zero_grad()

        for i, batch in enumerate(train_loader):
            s1 = batch["s1"].to(device, non_blocking=True)
            s2_cloudy = batch["s2_cloudy"].to(device, non_blocking=True)
            s2_clean = batch["s2_clean"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            
            # Extract temporal information for time-aligned cross-attention
            dates_s2 = batch.get("dates_s2")
            dates_s1 = batch.get("dates_s1")
            if dates_s2 is not None:
                dates_s2 = dates_s2.to(device, non_blocking=True)
            if dates_s1 is not None:
                dates_s1 = dates_s1.to(device, non_blocking=True)

            B, T, C, H, W = s2_clean.shape

            # Flow Matching: noise + interpolation
            noise = torch.randn_like(s2_clean)
            tau = torch.rand((B, 1), device=device)
            tau_4d = tau.view(B, 1, 1, 1, 1)
            y_tau = (1 - tau_4d) * s2_clean + tau_4d * noise
            z_tau = mask * y_tau + (1 - mask) * s2_cloudy
            v_target = noise - s2_clean

            with autocast(enabled=config.mixed_precision):
                v_pred = model(z_tau, s1, tau, dates_s2=dates_s2, dates_s1=dates_s1)
                loss_mse = F.mse_loss(v_pred * mask, v_target * mask)
                loss_l1 = F.l1_loss(v_pred * (1 - mask), v_target * (1 - mask))
                loss = (loss_mse + 0.1 * loss_l1) / accum_steps

            scaler.scale(loss).backward()

            # Gradient accumulation step
            if (i + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss += loss.item() * accum_steps
            global_step += 1

            if i % 20 == 0:
                lr_now = optimizer.param_groups[0]["lr"]
                print(f"Epoch {epoch + 1}/{config.max_epochs}  "
                      f"Step {i}/{len(train_loader)}  "
                      f"Loss {loss.item() * accum_steps:.4f}  "
                      f"LR {lr_now:.2e}")

        avg_loss = epoch_loss / len(train_loader)
        elapsed = time.time() - epoch_start
        print(f"── Epoch {epoch + 1}  |  Loss {avg_loss:.4f}  |  Time {format_time(elapsed)}  "
              f"|  LR {optimizer.param_groups[0]['lr']:.2e}")

        # ── Step scheduler (after warmup) ─────────────────────────
        if scheduler is not None and (warmup is None or warmup.current_step >= config.warmup_epochs):
            scheduler.step()

        # ── Validation ────────────────────────────────────────────
        val_loss = float("inf")
        if val_loader is not None and (epoch + 1) % config.validation_freq == 0:
            val_loss = validate(model, val_loader, device, config)
            print(f"   Val  MSE: {val_loss:.6f}")

            # ODE-sampling metrics (every 5th validation)
            if (epoch + 1) % (config.validation_freq * 5) == 0:
                ode_metrics = validate_ode(model, val_loader, device, config)
                print(f"   Val ODE: MAE {ode_metrics['mae']:.6f}  "
                      f"RMSE {ode_metrics['rmse']:.6f}  "
                      f"PSNR {ode_metrics['psnr']:.2f} dB")

            # Track best
            is_best = val_loss < best_val_loss - 1e-8
            if is_best:
                best_val_loss = val_loss

            save_checkpoint(model, optimizer, scheduler, warmup, epoch + 1, val_loss,
                            config, scaler=scaler, is_best=is_best,
                            extra={"train_loss": avg_loss})

            # Early stopping
            if stopper is not None and stopper.step(val_loss):
                print(f"[EarlyStop] No improvement for {config.early_stopping_patience} epochs → stopping")
                break
        else:
            # No val loader: just save periodic checkpoint
            save_checkpoint(model, optimizer, scheduler, warmup, epoch + 1, avg_loss,
                            config, scaler=scaler)

    print(f"Training finished.  Best val loss: {best_val_loss:.6f}")
    print(f"Checkpoints in: {os.path.abspath(config.checkpoint_dir)}")


if __name__ == "__main__":
    train()
