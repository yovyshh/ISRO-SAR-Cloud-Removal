"""
Logging and Checkpointing Utilities
====================================
"""

import os
import glob
import time
import torch
from torch.utils.tensorboard import SummaryWriter


class Logger:
    """Training logger with tensorboard + console output.
    
    Logs loss, metrics, learning rate, and saves checkpoints.
    """
    
    def __init__(self, log_dir, checkpoint_dir, use_tensorboard=True):
        self.log_dir = log_dir
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        self.writer = SummaryWriter(log_dir) if use_tensorboard else None
        self.metrics_history = []
        self.start_time = time.time()
        self.best_val_loss = float('inf')
    
    def log_step(self, step, loss, lr):
        """Log training step metrics."""
        elapsed = time.time() - self.start_time
        
        if step % 20 == 0:
            print(f"Step {step:6d} | Loss: {loss:.6f} | "
                  f"LR: {lr:.2e} | Time: {elapsed:.0f}s")
        
        if self.writer:
            self.writer.add_scalar('train/loss', loss, step)
            self.writer.add_scalar('train/lr', lr, step)
    
    def log_validation(self, step, epoch, metrics):
        """Log validation metrics."""
        print(f"\n=== Validation @ Epoch {epoch} (Step {step}) ===")
        for name, value in metrics.items():
            print(f"  {name.upper()}: {value:.6f}")
            if self.writer:
                self.writer.add_scalar(f'val/{name}', value, step)
        print()
        
        # Track best model
        val_loss = metrics.get('mae', float('inf'))
        is_best = val_loss < self.best_val_loss
        if is_best:
            self.best_val_loss = val_loss
        return is_best
    
    def save_checkpoint(self, model, optimizer, scheduler, epoch, step,
                        metrics=None, is_best=False, filename=None):
        """Save training checkpoint."""
        if filename is None:
            filename = 'latest.pt'
        
        checkpoint = {
            'epoch': epoch,
            'step': step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'metrics': metrics,
            'best_val_loss': self.best_val_loss,
        }
        
        # Save latest
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save(checkpoint, path)
        
        # Save best separately
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best.pt')
            torch.save(checkpoint, best_path)
            print(f"  [BEST] New best model saved (val_loss={self.best_val_loss:.6f})")
        
        # Save epoch-specific
        ep_path = os.path.join(self.checkpoint_dir, f'epoch_{epoch:04d}.pt')
        torch.save(checkpoint, ep_path)
        print(f"  [SAVE] Checkpoint saved: {path}")
        
        # Clean up old checkpoints (keep last 3 epoch checkpoints)
        self._cleanup_checkpoints(max_keep=3)
    
    def load_checkpoint(self, model, optimizer=None, scheduler=None, path=None):
        """Load training checkpoint."""
        if path is None:
            path = os.path.join(self.checkpoint_dir, 'latest.pt')
        
        if not os.path.exists(path):
            print(f"[WARN] No checkpoint found at {path}")
            return 0, 0
        
        checkpoint = torch.load(path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer and checkpoint.get('optimizer_state_dict'):
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if scheduler and checkpoint.get('scheduler_state_dict'):
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        epoch = checkpoint.get('epoch', 0)
        step = checkpoint.get('step', 0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        print(f"[LOAD] Resumed from epoch {epoch}, step {step}")
        return epoch, step
    
    def _cleanup_checkpoints(self, max_keep=3):
        """Keep only the last N epoch checkpoints to save disk space."""
        pattern = os.path.join(self.checkpoint_dir, 'epoch_*.pt')
        files = sorted(glob.glob(pattern))
        while len(files) > max_keep:
            os.remove(files.pop(0))
    
    def close(self):
        if self.writer:
            self.writer.close()
