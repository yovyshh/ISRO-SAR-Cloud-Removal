"""Shared training utilities: LR scheduler, early stopping, validation, checkpoint mgmt."""
from __future__ import annotations

import os
import time
import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast


# ═══════════════════════════════════════════════════════════════════════════════
# LR Scheduler
# ═══════════════════════════════════════════════════════════════════════════════

def build_scheduler(optimizer, config):
    """Return (scheduler, warmup_scheduler_or_None)."""
    scheduler_name = config.lr_scheduler.lower()

    if scheduler_name == "cosine":
        main = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.cosine_t_max, eta_min=config.cosine_eta_min,
        )
    elif scheduler_name == "multistep":
        main = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[1000, 2000], gamma=0.5,
        )
    else:
        return None, None  # no scheduler, no warmup

    # Linear warmup — ramps from 0 → base_lr over warmup_epochs
    if config.warmup_epochs > 0:
        warmup = _LinearWarmup(optimizer, config.warmup_epochs, config.lr)
        return main, warmup
    return main, None


class _LinearWarmup:
    """Multiplicative warmup: lr goes 0 → base_lr over `steps` epochs."""

    def __init__(self, optimizer, epochs, target_lr):
        self.optimizer = optimizer
        self.steps = epochs
        self.target_lr = target_lr
        self.current_step = 0
        self._set_lr(1e-12)

    def step(self):
        self.current_step += 1
        frac = min(self.current_step / self.steps, 1.0)
        self._set_lr(self.target_lr * frac)

    def _set_lr(self, val):
        for g in self.optimizer.param_groups:
            g["lr"] = val


# ═══════════════════════════════════════════════════════════════════════════════
# Early Stopping
# ═══════════════════════════════════════════════════════════════════════════════

class EarlyStopper:
    """Stop training when validation loss hasn't improved for `patience` epochs."""

    def __init__(self, patience=200, min_delta=1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")

    def step(self, val_loss: float) -> bool:
        """Return True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        if self.counter >= self.patience:
            return True
        return False

    @property
    def stopped(self) -> bool:
        return self.counter >= self.patience


# ═══════════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def validate(model, dataloader, device, config):
    """Compute flow-matching MSE loss on the validation set (no ODE sampling)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    for batch in dataloader:
        s1 = batch["s1"].to(device)
        s2_cloudy = batch["s2_cloudy"].to(device)
        s2_clean = batch["s2_clean"].to(device)
        mask = batch["mask"].to(device)
        
        # Extract temporal information
        dates_s2 = batch.get("dates_s2")
        dates_s1 = batch.get("dates_s1")
        if dates_s2 is not None:
            dates_s2 = dates_s2.to(device)
        if dates_s1 is not None:
            dates_s1 = dates_s1.to(device)

        B, T, C, H, W = s2_clean.shape

        noise = torch.randn_like(s2_clean)
        tau = torch.rand((B, 1), device=device)
        tau_4d = tau.view(B, 1, 1, 1, 1)
        y_tau = (1 - tau_4d) * s2_clean + tau_4d * noise
        z_tau = mask * y_tau + (1 - mask) * s2_cloudy
        v_target = noise - s2_clean

        with autocast(enabled=config.mixed_precision):
            v_pred = model(z_tau, s1, tau, dates_s2=dates_s2, dates_s1=dates_s1)
            loss = F.mse_loss(v_pred * mask, v_target * mask)

        total_loss += loss.item() * B
        total_samples += B

    model.train()
    return total_loss / max(total_samples, 1)


@torch.no_grad()
def validate_ode(model, dataloader, device, config):
    """Run full ODE sampling on a few validation batches to get PSNR/SSIM estimates."""
    model.eval()

    mae_sum = 0.0
    mse_sum = 0.0
    count = 0

    for batch in dataloader:
        s1 = batch["s1"].to(device)
        s2_cloudy = batch["s2_cloudy"].to(device)
        s2_clean = batch["s2_clean"].to(device)
        mask = batch["mask"].to(device)
        
        # Extract temporal information
        dates_s2 = batch.get("dates_s2")
        dates_s1 = batch.get("dates_s1")
        if dates_s2 is not None:
            dates_s2 = dates_s2.to(device)
        if dates_s1 is not None:
            dates_s1 = dates_s1.to(device)

        with autocast(enabled=config.mixed_precision):
            reconstruction = model.sample(
                s2_cloudy, mask, s1, 
                steps=config.val_ode_steps,
                dates_s2=dates_s2,
                dates_s1=dates_s1
            )

        # Compute metrics on masked pixels only
        mask_bool = mask.bool().expand_as(reconstruction)
        pred_pixels = reconstruction[mask_bool]
        true_pixels = s2_clean[mask_bool]

        if pred_pixels.numel() == 0:
            continue

        mae_sum += F.l1_loss(pred_pixels, true_pixels, reduction="sum").item()
        mse_sum += F.mse_loss(pred_pixels, true_pixels, reduction="sum").item()
        count += pred_pixels.numel()

    model.train()
    if count == 0:
        return {"mae": float("nan"), "rmse": float("nan")}

    mae = mae_sum / count
    rmse = math.sqrt(mse_sum / count)

    # PSNR (in [-1, 1] normalised space → max range = 2)
    psnr = 20 * math.log10(2.0 / rmse) if rmse > 0 else float("inf")

    return {"mae": mae, "rmse": rmse, "psnr": psnr}


# ═══════════════════════════════════════════════════════════════════════════════
# Checkpoint Management
# ═══════════════════════════════════════════════════════════════════════════════

def save_checkpoint(model, optimizer, scheduler, warmup, epoch, loss, config,
                    scaler=None, is_best=False, extra=None):
    """Save training checkpoint.  Returns the path written."""
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    if warmup is not None:
        ckpt["warmup_step"] = warmup.current_step
    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()
    if extra:
        ckpt.update(extra)

    # Periodic checkpoint
    if epoch % 10 == 0:
        path = os.path.join(config.checkpoint_dir, f"agflow_epoch_{epoch}.pt")
        torch.save(ckpt, path)

    # Best-so-far checkpoint
    if is_best:
        best_path = os.path.join(config.checkpoint_dir, "agflow_best.pt")
        torch.save(ckpt, best_path)
        return best_path

    return path if epoch % 10 == 0 else ""


def load_checkpoint(model, optimizer, scheduler, warmup, scaler, config, device):
    """Resume from the latest periodic checkpoint, or best if not found."""
    import glob as _glob

    pattern = os.path.join(config.checkpoint_dir, "agflow_epoch_*.pt")
    ckpt_files = sorted(_glob.glob(pattern))
    path = ckpt_files[-1] if ckpt_files else os.path.join(config.checkpoint_dir, "agflow_best.pt")

    if not os.path.exists(path):
        return 0  # epoch 0 → start fresh

    print(f"[Resume] Loading: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if warmup is not None and "warmup_step" in ckpt:
        warmup.current_step = ckpt["warmup_step"]
    if scaler is not None and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    return ckpt.get("epoch", 0)


# ═══════════════════════════════════════════════════════════════════════════════
# Logging helpers
# ═══════════════════════════════════════════════════════════════════════════════

def format_time(seconds: float) -> str:
    h, r = divmod(int(seconds), 3600)
    m, s = divmod(r, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"
