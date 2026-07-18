import os
import glob
import torch
import cv2
import numpy as np
from tqdm import tqdm
from diffusers import AutoencoderKL

device = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    print("Loading VAE...")
    vae = AutoencoderKL.from_pretrained(
        "runwayml/stable-diffusion-inpainting", 
        subfolder="vae"
    ).to(device, dtype=torch.bfloat16)
    vae.eval()

    # Find dataset paths
    sar_paths = sorted(glob.glob("./data/**/S1/*.tif", recursive=True) + glob.glob("./data/**/S1/*.png", recursive=True))
    optical_paths = sorted(glob.glob("./data/**/S2/*.tif", recursive=True) + glob.glob("./data/**/S2/*.png", recursive=True))

    if not sar_paths or not optical_paths:
        print("No dataset found in ./data/")
        return

    out_dir = "cached_latents"
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"Found {len(sar_paths)} image pairs. Beginning latent caching...")

    with torch.no_grad():
        for idx, (s_path, o_path) in enumerate(tqdm(zip(sar_paths, optical_paths), total=len(sar_paths))):
            # Load images
            sar_img = cv2.imread(s_path, cv2.IMREAD_COLOR)
            opt_img = cv2.imread(o_path, cv2.IMREAD_COLOR)
            
            # Resize
            sar_img = cv2.resize(sar_img, (512, 512))
            opt_img = cv2.resize(opt_img, (512, 512))
            
            # Convert BGR to RGB
            sar_rgb = cv2.cvtColor(sar_img, cv2.COLOR_BGR2RGB)
            opt_rgb = cv2.cvtColor(opt_img, cv2.COLOR_BGR2RGB)
            
            # Convert to [-1, 1] Tensor
            sar_tensor = (torch.from_numpy(sar_rgb).float() / 127.5) - 1.0
            opt_tensor = (torch.from_numpy(opt_rgb).float() / 127.5) - 1.0
            
            sar_tensor = sar_tensor.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)
            opt_tensor = opt_tensor.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)
            
            # Encode via VAE
            sar_latent = vae.encode(sar_tensor).latent_dist.sample() * vae.config.scaling_factor
            opt_latent = vae.encode(opt_tensor).latent_dist.sample() * vae.config.scaling_factor
            
            # Save to disk as CPU float32 tensors for easy dataloading later
            torch.save(sar_latent[0].cpu().float(), os.path.join(out_dir, f"sar_{idx}.pt"))
            torch.save(opt_latent[0].cpu().float(), os.path.join(out_dir, f"opt_{idx}.pt"))

    print("Latent caching complete! Tensors saved to ./cached_latents/")

if __name__ == "__main__":
    main()
