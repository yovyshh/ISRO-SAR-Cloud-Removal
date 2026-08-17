import os
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from torchvision import transforms
from .config import config
from .model import AGFlowModel


def load_model(checkpoint_path=None):
    """Load the AGFlow model from a checkpoint or create a fresh one."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AGFlowModel().to(device)
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"Loaded epoch {ckpt.get('epoch', '?')} with loss {ckpt.get('loss', '?'):.4f}")
    else:
        print("No checkpoint loaded — using untrained model")
    
    model.eval()
    return model, device


def prepare_input(sar_paths, opt_paths, img_size=256):
    """
    Load SAR and optical images into tensors.
    sar_paths: list of paths to SAR images (one per timestamp)
    opt_paths: list of paths to cloudy optical images (one per timestamp)
    Returns: (s1_tensor, s2_tensor) each [1, T, C, H, W]
    """
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    s1_imgs, s2_imgs = [], []
    T = max(len(sar_paths), len(opt_paths))
    
    for i in range(T):
        # Load SAR
        sar_idx = min(i, len(sar_paths) - 1)
        s1_img = Image.open(sar_paths[sar_idx]).convert('RGB')
        s1_imgs.append(transform(s1_img))
        
        # Load optical (or use zero if not available)
        opt_idx = min(i, len(opt_paths) - 1)
        s2_img = Image.open(opt_paths[opt_idx]).convert('RGB')
        s2_imgs.append(transform(s2_img))
    
    s1_tensor = torch.stack(s1_imgs, dim=0).unsqueeze(0)  # [1, T, C, H, W]
    s2_tensor = torch.stack(s2_imgs, dim=0).unsqueeze(0)  # [1, T, C, H, W]
    return s1_tensor, s2_tensor


def create_cloud_mask_from_image(cloudy_opt, threshold=0.6):
    """
    Create a binary mask from a cloudy optical image.
    Pixels with values near the fill value (-1) or with high variance (clouds) are marked.
    Returns: mask [1, T, 1, H, W], 1 = missing (cloudy), 0 = observed (clear)
    """
    # In normalized space [-1, 1], clouds usually appear as white/bright pixels
    # Simple heuristic: pixels near the fill value (-1) or with high intensity are cloudy
    B, T, C, H, W = cloudy_opt.shape
    
    # Normalized grayscale: mean across channels
    gray = cloudy_opt.mean(dim=2, keepdim=True)  # [B, T, 1, H, W]
    
    # Detect fill-value pixels (near -1.0) and bright/white pixels
    mask_fill = (gray < -0.8).float()
    mask_bright = (gray > 0.8).float()
    
    mask = torch.clamp(mask_fill + mask_bright, 0, 1)
    return mask


def inference_single(sar_paths, opt_paths, checkpoint_path=None, output_dir="outputs", steps=50):
    """
    Run AGFlow inference on a single time series.
    
    Args:
        sar_paths: list of paths to SAR images (S1)
        opt_paths: list of paths to cloudy optical images (S2 or LISS-IV)
        checkpoint_path: path to model checkpoint (.pt)
        output_dir: directory to save results
        steps: number of ODE solver steps
    """
    model, device = load_model(checkpoint_path)
    os.makedirs(output_dir, exist_ok=True)
    
    # Prepare input
    s1_tensor, s2_cloudy = prepare_input(sar_paths, opt_paths)
    s1_tensor = s1_tensor.to(device)
    s2_cloudy = s2_cloudy.to(device)
    
    B, T, C, H, W = s2_cloudy.shape
    
    # Create mask (detect cloudy/fill pixels)
    mask = create_cloud_mask_from_image(s2_cloudy).to(device)
    
    print(f"Input: {T} timestamps, {H}x{W}, {mask.sum().item() / (T*H*W)*100:.1f}% masked pixels")
    
    # Run ODE sampling (paper §3.3 Eq. 7-8)
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=config.mixed_precision):
            output = model.sample(s2_cloudy, mask, s1_tensor, steps=steps)
    
    # Post-process: denormalize from [-1, 1] to [0, 1] for saving
    output_np = output.cpu().numpy()  # [B, T, C, H, W]
    
    for t in range(T):
        # Extract frame t: [C, H, W]
        frame = output_np[0, t]  # [C, H, W]
        frame = (frame * 0.5 + 0.5).clip(0, 1)  # denormalize
        frame = (frame * 255).astype(np.uint8).transpose(1, 2, 0)  # [H, W, C]
        
        out_path = os.path.join(output_dir, f"reconstructed_frame_{t}.png")
        Image.fromarray(frame).save(out_path)
        print(f"Saved: {out_path}")
    
    # Save input comparison
    for t in range(T):
        cloudy_frame = s2_cloudy.cpu().numpy()[0, t]
        cloudy_frame = (cloudy_frame * 0.5 + 0.5).clip(0, 1)
        cloudy_frame = (cloudy_frame * 255).astype(np.uint8).transpose(1, 2, 0)
        Image.fromarray(cloudy_frame).save(os.path.join(output_dir, f"input_cloudy_{t}.png"))
    
    return output


if __name__ == "__main__":
    # Example usage:
    # inference_single(
    #     sar_paths=["data/scene001/s1_spring.tif", "data/scene001/s1_summer.tif"],
    #     opt_paths=["data/scene001/s2_spring.tif", "data/scene001/s2_summer.tif"],
    #     checkpoint_path="checkpoints/agflow/agflow_epoch_50.pt",
    #     output_dir="outputs/agflow_results",
    #     steps=50
    # )
    print("AGFlow inference module loaded. Use inference_single() to run.")