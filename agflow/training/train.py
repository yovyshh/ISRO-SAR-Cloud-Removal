"""
AGFlow — Unified Training Script
=================================

Trains the Sequential Denoising Transformer (SDT) with flow matching
on the SEN12MS-TS-CR dataset.

Usage:
    # Test run (single GPU)
    CUDA_VISIBLE_DEVICES=0 python training/train.py \
        --config configs/test_128.yaml

    # Full run (multi-GPU distributed)
    python training/train.py \
        --config configs/full_train.yaml \
        --distributed

    # Resume from checkpoint
    python training/train.py \
        --config configs/full_train.yaml \
        --resume checkpoints/full_run/latest.pt
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.sdt import build_model
from models.flow_matching import flow_matching_loss, euler_solver
from data.dataset import SEN12MSCR_TS_Dataset, create_subset
from utils.metrics import compute_all_metrics
from utils.logging import Logger


def setup_distributed():
    """Initialize distributed training."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            rank=rank,
            world_size=world_size
        )
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    return 0, 1, 0


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def train_epoch(model, dataloader, optimizer, scheduler, logger, epoch, config, device,
                amp_enabled=False, amp_dtype=torch.float16):
    """Train for one epoch.
    
    This implements the AGFlow training loop:
      1. Sample y (clean target), x (cloudy input), mask m
      2. Sample ε ~ N(0, I), τ ~ U(0, 1)
      3. Compute z_τ = m ⊙ ((1-τ)y + τε) + (1-m) ⊙ x
      4. Predict v_θ(z_τ, τ, cond)
      5. Compute loss = MSE(m ⊙ v_pred, m ⊙ (ε - y))
      6. Backprop + Adam step
    """
    model.train()
    total_loss = 0
    n_batches = 0
    
    for batch_idx, batch in enumerate(dataloader):
        # Move data to GPU
        s2 = batch['s2'].to(device)           # (B, T, C, H, W)
        s1 = batch['s1'].to(device)           # (B, Ts, C1, H, W)
        mask = batch['mask'].to(device)        # (B, T, 1, H, W)
        target = batch['target'].to(device)    # (B, T, C, H, W)
        dates_s2 = batch['dates_s2'][0].to(device)  # (T,)
        dates_s1 = batch['dates_s1'][0].to(device)  # (Ts,)
        query_date = batch['query_date'][0].to(device)  # scalar
        
        # Cloudy input = target with mask applied (simulating clouds)
        # For real cloudy data, use batch['s2'] directly
        # Here we simulate: x = target where mask=1 is replaced with mean
        x = target.clone()
        x = x * (1 - mask) + mask * target.mean(dim=(2,3,4), keepdim=True)
        
        # Forward + loss (Eq. 3-6)
        with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=amp_dtype):
            loss, v_pred, v_target = flow_matching_loss(
                model, target, x, mask, s1,
                dates_s2, dates_s1, query_date
            )
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 
                                  config['training'].get('gradient_clip', 1.0))
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
        
        # Logging
        global_step = epoch * len(dataloader) + batch_idx
        lr = optimizer.param_groups[0]['lr']
        if global_step % config['training'].get('log_every', 20) == 0 and logger is not None:
            logger.log_step(global_step, loss.item(), lr)
    
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(model, dataloader, config, device):
    """Run validation: compute all paper metrics on the validation set.
    
    Uses Euler ODE solver to reconstruct clean images from noise,
    then compares against ground truth using masked metrics.
    """
    model.eval()
    all_metrics = {'mae': [], 'rmse': [], 'psnr': [], 'ssim': [], 'sam': []}
    
    for batch in dataloader:
        s2 = batch['s2'].to(device)
        s1 = batch['s1'].to(device)
        mask = batch['mask'].to(device)
        target = batch['target'].to(device)
        dates_s2 = batch['dates_s2'][0].to(device)
        dates_s1 = batch['dates_s1'][0].to(device)
        query_date = batch['query_date'][0].to(device)
        
        # Create noise and reconstruct via ODE
        noise = torch.randn_like(s2)
        
        # Use Euler solver with 100 steps
        reconstruction = euler_solver(
            model, noise, s1, dates_s2, dates_s1,
            query_date=query_date, num_steps=100, mask=mask
        )
        
        # Compute metrics on masked regions
        metrics = compute_all_metrics(reconstruction, target, mask)
        for k, v in metrics.items():
            all_metrics[k].append(v)
    
    # Average over batches
    avg_metrics = {k: sum(v) / len(v) for k, v in all_metrics.items()}
    return avg_metrics


def main():
    parser = argparse.ArgumentParser(description='AGFlow Training')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to YAML config file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint path')
    parser.add_argument('--distributed', action='store_true',
                       help='Enable distributed training')
    parser.add_argument('--test-run', action='store_true',
                       help='Use subset of data for testing')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup distributed
    rank, world_size, local_rank = setup_distributed()
    is_main = rank == 0
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    
    if is_main:
        print(f"\n{'='*60}")
        print(f"AGFlow Training — {config.get('data', {}).get('crop_size', 128)}×{config.get('data', {}).get('crop_size', 128)}")
        print(f"{'='*60}")
        print(f"World size: {world_size}")
        print(f"Device: {device}")
        print(f"Config: {args.config}")
        print()
    
    # Dataset
    dataset_config = config['data']
    if is_main:
        print("Loading dataset...")
    
    train_dataset = SEN12MSCR_TS_Dataset(
        root_dir=dataset_config['root'],
        split='train',
        crop_size=dataset_config['crop_size'],
        temporal_window=dataset_config['temporal_window'],
        bands_s2=dataset_config['bands_s2'],
        bands_s1=dataset_config['bands_s1'],
        normalize=dataset_config.get('normalize', True),
        augment=dataset_config.get('augment', False),
    )
    
    val_dataset = SEN12MSCR_TS_Dataset(
        root_dir=dataset_config['root'],
        split='val',
        crop_size=dataset_config['crop_size'],
        temporal_window=dataset_config['temporal_window'],
        bands_s2=dataset_config['bands_s2'],
        bands_s1=dataset_config['bands_s1'],
        normalize=dataset_config.get('normalize', True),
        augment=False,
    )
    
    # Use subset for test run
    if args.test_run:
        subset_frac = dataset_config.get('subset_size', 0.02)
        train_dataset = create_subset(train_dataset, fraction=subset_frac)
        val_dataset = create_subset(val_dataset, fraction=subset_frac)
    
    # Data samplers for distributed
    train_sampler = DistributedSampler(train_dataset) if args.distributed else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if args.distributed else None
    
    # Data loaders
    dl_config = config['data_loading']
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=dl_config.get('num_workers', 4),
        pin_memory=dl_config.get('pin_memory', True),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        sampler=val_sampler,
        num_workers=dl_config.get('num_workers', 4),
        pin_memory=dl_config.get('pin_memory', True),
        drop_last=False,
    )
    
    # Model
    if is_main:
        print("Building model...")
    model = build_model(config).to(device)
    
    if args.distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    
    total_params = sum(p.numel() for p in model.parameters())
    if is_main:
        print(f"Total parameters: {total_params:,}")
    
    # Optimizer + scheduler
    train_config = config['training']
    optimizer = optim.Adam(
        model.parameters(),
        lr=train_config['learning_rate'],
        weight_decay=train_config.get('weight_decay', 0),
    )
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=train_config['lr_milestones'],
        gamma=train_config['lr_gamma'],
    )
    
    # Mixed precision
    use_amp = train_config.get('mixed_precision', None)
    amp_enabled = use_amp is not None
    amp_dtype = torch.bfloat16 if use_amp == 'bf16' else torch.float16
    # Note: When amp_enabled, use torch.cuda.amp.autocast(dtype=amp_dtype)
    # around the forward pass. The scaler below handles fp16 gradient scaling.
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp == 'fp16'))
    
    # Logger
    log_config = config['logging']
    logger = Logger(
        log_config['log_dir'],
        log_config['checkpoint_dir'],
        log_config.get('use_tensorboard', True),
    ) if is_main else None
    
    start_epoch, global_step = 0, 0
    if args.resume:
        # All ranks must load checkpoint in distributed mode
        if is_main:
            start_epoch, global_step = logger.load_checkpoint(
                model.module if args.distributed else model,
                optimizer, scheduler, args.resume
            )
        elif args.distributed:
            # Non-main ranks also load the same checkpoint
            _tmp_logger = Logger(
                config['logging']['log_dir'],
                config['logging']['checkpoint_dir'],
                False,
            )
            start_epoch, global_step = _tmp_logger.load_checkpoint(
                model.module, optimizer, scheduler, args.resume
            )
        # Synchronize all ranks after loading
        if args.distributed:
            dist.barrier()
    
    # Training loop
    if is_main:
        print(f"\nStarting training: {config['training']['num_epochs']} epochs")
        print(f"{'='*60}\n")
    
    for epoch in range(start_epoch, config['training']['num_epochs']):
        if train_sampler:
            train_sampler.set_epoch(epoch)
        
        # Train
        avg_loss = train_epoch(
            model.module if args.distributed else model,
            train_loader, optimizer, scheduler, logger, epoch,
            config, device,
            amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        
        step = epoch * len(train_loader)
        if is_main:
            print(f"\nEpoch {epoch+1}/{config['training']['num_epochs']} | "
                  f"Avg Loss: {avg_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        # Validate
        if epoch % config['training'].get('validate_every', 10) == 0 and is_main:
            val_metrics = validate(
                model.module if args.distributed else model,
                val_loader, config, device
            )
            is_best = logger.log_validation(step, epoch, val_metrics)
            
            # Save checkpoint
            logger.save_checkpoint(
                model.module if args.distributed else model,
                optimizer, scheduler, epoch, step,
                metrics=val_metrics, is_best=is_best
            )
        
        # Step scheduler
        scheduler.step()
    
    if is_main:
        print(f"\n{'='*60}")
        print("Training complete!")
        print(f"{'='*60}")
    
    cleanup_distributed()


if __name__ == '__main__':
    main()
