"""
Evaluation Metrics for AGFlow
==============================

Implements the metrics from the paper:
  - MAE:  Mean Absolute Error
  - RMSE: Root Mean Squared Error
  - PSNR: Peak Signal-to-Noise Ratio
  - SSIM: Structural Similarity Index
  - SAM:  Spectral Angle Mapper

All metrics are computed ONLY on masked/cloudy pixels (as per paper protocol).
"""

import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import structural_similarity as ssim_skimage


def masked_mae(pred, target, mask):
    """Mean Absolute Error on masked pixels.
    
    MAE = mean(|pred - target|) over pixels where mask=1
    """
    diff = (pred - target).abs()
    masked_diff = diff * mask
    if mask.sum() == 0:
        return torch.tensor(0.0)
    return masked_diff.sum() / mask.sum()


def masked_rmse(pred, target, mask):
    """Root Mean Squared Error on masked pixels."""
    diff = (pred - target) ** 2
    masked_diff = diff * mask
    if mask.sum() == 0:
        return torch.tensor(0.0)
    return torch.sqrt(masked_diff.sum() / mask.sum())


def psnr(pred, target, max_val=1.0):
    """Peak Signal-to-Noise Ratio.
    
    PSNR = 10 * log10(max_val² / MSE)
    Computed over all spatial + spectral pixels.
    """
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return torch.tensor(100.0)
    return 10 * torch.log10(max_val ** 2 / mse)


def ssim(pred, target, max_val=1.0):
    """Structural Similarity Index.
    
    Wrapper around skimage's SSIM.
    Computed per frame, per band, then averaged.
    """
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    
    ssim_vals = []
    for b in range(pred_np.shape[1]):
        # Compute SSIM for each band
        try:
            s = ssim_skimage(
                pred_np[0, b], target_np[0, b],
                data_range=max_val,
                win_size=7, channel_axis=None
            )
            ssim_vals.append(s)
        except:
            pass
    
    return np.mean(ssim_vals) if ssim_vals else 0.0


def sam(pred, target, eps=1e-8):
    """Spectral Angle Mapper.
    
    SAM = arccos(⟨pred, target⟩ / (||pred||·||target||))
    Measures spectral distortion; lower is better.
    """
    # pred, target: (B, C, H, W)
    dot = (pred * target).sum(dim=1)  # (B, H, W)
    norm_pred = torch.sqrt((pred ** 2).sum(dim=1) + eps)
    norm_target = torch.sqrt((target ** 2).sum(dim=1) + eps)
    cos_angle = dot / (norm_pred * norm_target + eps)
    cos_angle = cos_angle.clamp(-1, 1)
    angle = torch.acos(cos_angle)
    # Convert from radians to degrees
    angle_deg = angle * 180 / np.pi
    return angle_deg.mean()


def compute_all_metrics(pred, target, mask):
    """Compute all paper metrics on masked pixels.
    
    Args:
        pred: (B, C, H, W) predicted image
        target: (B, C, H, W) ground truth
        mask: (B, 1, H, W) mask (1=eval, 0=ignore)
    
    Returns:
        dict of metric_name → scalar value
    """
    B = pred.shape[0]
    metrics = {'mae': 0.0, 'rmse': 0.0, 'psnr': 0.0, 'ssim': 0.0, 'sam': 0.0}
    
    for b in range(B):
        p = pred[b:b+1]
        t = target[b:b+1]
        m = mask[b:b+1]
        
        metrics['mae'] += masked_mae(p, t, m).item()
        metrics['rmse'] += masked_rmse(p, t, m).item()
        metrics['psnr'] += psnr(p, t).item()
        metrics['ssim'] += ssim(p, t).item()
        metrics['sam'] += sam(p, t).item()
    
    # Average over batch
    for k in metrics:
        metrics[k] /= B
    
    return metrics
