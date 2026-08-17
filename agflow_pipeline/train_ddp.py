"""
Distributed Data-Parallel AGFlow training via torchrun.
Same optimisations as train.py, but wrapped in DDP for multi-GPU / multi-node.

Launch (single node, 4 GPUs):
    torchrun --nproc_per_node=4 -m agflow_pipeline.train_ddp

Launch (SLURM, multi-node):
    srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=$GPUS_PER_NODE \
                  --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
                  -m agflow_pipeline.train_ddp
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
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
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
# Distributed helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _setup_distributed():
    """Initialise the process group.  Reads env vars set by torchrun."""
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if world_size > 1 and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    return rank, local_rank, world_size


def _cleanup():
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def _is_main(rank):
    return rank == 0


def _seed_all(seed, rank):
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + rank)
        torch.backends.cudnn.deterministic = True


# ═══════════════════════════════════════════════════════════════════════════════
# Main training loop
# ═══════════════════════════════════════════════════════════════════════════════

def train():
    rank, local_rank, world_size = _setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    main = _is_main(rank)

    _seed_all(config.seed, rank)

    if main:
        print(f"Distributed: {world_size} GPU(s) across {world_size // max(1, torch.cuda.device_count())} node(s)")
        print(f"Device: {device}")
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        os.makedirs(config.log_dir, exist_ok=True)

    # ── Dataset ───────────────────────────────────────────────────
    dataset = SEN12MSTSCRDataset(root_dir=config.data_dir, max_seq_len=config.max_seq_len)
    n_total = len(dataset)
    n_train = int(config.val_split * n_total)
    n_val = n_total - n_train
    train_ds, val_ds = random_split(dataset, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(config.seed))
    if main:
        print(f"Dataset: {n_total} total → {n_train} train / {n_val} val")

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                              sampler=train_sampler, num_workers=2, drop_last=True,
                              pin_memory=True)

    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False) \
        if n_val > 0 else None
    val_loader = DataLoader(val_ds, batch_size=config.batch_size,
                            sampler=val_sampler, num_workers=2, drop_last=False,
                            pin_memory=True) if val_sampler is not None else None

    # ── Model ─────────────────────────────────────────────────────
    model = AGFlowModel(use_checkpoint=config.gradient_checkpointing).to(device)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                find_unused_parameters=False)
    if main:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Params: {n_params / 1e6:.2f} M  |  Checkpointing: {config.gradient_checkpointing}  "
              f"|  Batch/GPU: {config.batch_size}  |  Effective batch: {config.batch_size * world_size}")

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
    if main:
        print(f"Start epoch: {start_epoch + 1}")

    model.train()
    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(start_epoch, config.max_epochs):
        train_sampler.set_epoch(epoch)

        # Warmup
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

            B, T, C, H, W = s2_clean.shape

            noise = torch.randn_like(s2_clean)
            tau = torch.rand((B, 1), device=device)
            tau_4d = tau.view(B, 1, 1, 1, 1)
            y_tau = (1 - tau_4d) * s2_clean + tau_4d * noise
            z_tau = mask * y_tau + (1 - mask) * s2_cloudy
            v_target = noise - s2_clean

            with autocast(enabled=config.mixed_precision):
                v_pred = model(z_tau, s1, tau)
                loss_mse = F.mse_loss(v_pred * mask, v_target * mask)
                loss_l1 = F.l1_loss(v_pred * (1 - mask), v_target * (1 - mask))
                loss = (loss_mse + 0.1 * loss_l1) / accum_steps

            scaler.scale(loss).backward()

            if (i + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss += loss.item() * accum_steps
            global_step += 1

            if main and i % 20 == 0:
                lr_now = optimizer.param_groups[0]["lr"]
                print(f"Epoch {epoch + 1}/{config.max_epochs}  "
                      f"Step {i}/{len(train_loader)}  "
                      f"Loss {loss.item() * accum_steps:.4f}  "
                      f"LR {lr_now:.2e}")

        # Aggregate loss across ranks
        loss_tensor = torch.tensor([epoch_loss / len(train_loader)], device=device)
        if world_size > 1:
            torch.distributed.all_reduce(loss_tensor, op=torch.distributed.ReduceOp.AVG)
        avg_loss = loss_tensor.item()

        if main:
            elapsed = time.time() - epoch_start
            print(f"── Epoch {epoch + 1}  |  Loss {avg_loss:.4f}  |  Time {format_time(elapsed)}  "
                  f"|  LR {optimizer.param_groups[0]['lr']:.2e}")

        # Step scheduler
        if scheduler is not None and (warmup is None or warmup.current_step >= config.warmup_epochs):
            scheduler.step()

        # ── Validation (only rank 0 runs metrics) ──────────────────
        val_loss = float("inf")
        if val_loader is not None and (epoch + 1) % config.validation_freq == 0:
            # Run val on rank 0 only to avoid ODE overhead on all ranks
            raw_model = model.module if isinstance(model, DDP) else model
            val_loss = validate(raw_model, val_loader, device, config)

            if world_size > 1:
                v_tensor = torch.tensor([val_loss], device=device)
                torch.distributed.broadcast(v_tensor, src=0)
                val_loss = v_tensor.item()

            if main:
                print(f"   Val  MSE: {val_loss:.6f}")

                if (epoch + 1) % (config.validation_freq * 5) == 0:
                    ode_metrics = validate_ode(raw_model, val_loader, device, config)
                    print(f"   Val ODE: MAE {ode_metrics['mae']:.6f}  "
                          f"RMSE {ode_metrics['rmse']:.6f}  "
                          f"PSNR {ode_metrics['psnr']:.2f} dB")

                is_best = val_loss < best_val_loss - 1e-8
                if is_best:
                    best_val_loss = val_loss

                save_checkpoint(raw_model, optimizer, scheduler, warmup, epoch + 1, val_loss,
                                config, scaler=scaler, is_best=is_best,
                                extra={"train_loss": avg_loss, "world_size": world_size})

                if stopper is not None and stopper.step(val_loss):
                    print(f"[EarlyStop] No improvement for {config.early_stopping_patience} epochs → stopping")
            else:
                # Non-main ranks still need to know if main wants to stop
                pass  # barrier handled below

        else:
            if main:
                save_checkpoint(model.module, optimizer, scheduler, warmup, epoch + 1, avg_loss,
                                config, scaler=scaler)

        # Broadcast early-stopping decision
        stop_flag = torch.tensor([1 if (stopper and stopper.stopped) else 0], device=device)
        if world_size > 1:
            torch.distributed.broadcast(stop_flag, src=0)
        if stop_flag.item():
            if main:
                print("Stopping distributed training.")
            break

    if main:
        print(f"Training finished.  Best val loss: {best_val_loss:.6f}")
        print(f"Checkpoints in: {os.path.abspath(config.checkpoint_dir)}")

    _cleanup()


if __name__ == "__main__":
    train()
