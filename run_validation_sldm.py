import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
import glob
import cv2
import numpy as np
from tqdm import tqdm
from diffusers import AutoencoderKL
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

device = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------------------------------------
# SLDM ARCHITECTURE IMPORTS
# -------------------------------------------------------------
# To keep this clean, we will just import the classes from train_sldm
# but since they are in the same folder we can just copy them to avoid import issues 
# if the user edits train_sldm.py later.

def sigmoid_schedule(T, start=-3, end=3, tau=1.0):
    t = torch.linspace(0, T, T+1) / T
    v_start = torch.sigmoid(torch.tensor(start / tau))
    v_end = torch.sigmoid(torch.tensor(end / tau))
    alpha_bar = (-(t * (end - start) + start) / tau).sigmoid()
    alpha_bar = (v_end - alpha_bar) / (v_end - v_start)
    return alpha_bar.clamp(1e-5, 1.0)

def get_timestep_embedding(timesteps, embedding_dim):
    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb

class ConditionEncoder(nn.Module):
    def __init__(self, in_ch=9, widths=[64, 128, 256, 512]):
        super().__init__()
        self.stages = nn.ModuleList()
        c_in = in_ch
        for w in widths:
            self.stages.append(nn.Sequential(
                nn.Conv2d(c_in, w, 3, padding=1), nn.GroupNorm(8, w), nn.SiLU(),
                nn.Conv2d(w, w, 3, padding=1), nn.GroupNorm(8, w), nn.SiLU(),
            ))
            c_in = w
        self.downsamples = nn.ModuleList([
            nn.Conv2d(widths[0], widths[0], 3, stride=2, padding=1),
            nn.Conv2d(widths[1], widths[1], 3, stride=2, padding=1),
            nn.Conv2d(widths[2], widths[2], 3, stride=2, padding=1),
        ])

    def forward(self, cond):
        feats = []
        x = cond
        for i, stage in enumerate(self.stages):
            x = stage(x)
            feats.append(x)
            if i < len(self.downsamples):
                x = self.downsamples[i](x)
        return feats

class UNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_emb_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.t_proj = nn.Linear(t_emb_dim, out_ch)
    def forward(self, x, t_emb):
        h = self.conv1(x)
        h = self.norm1(h)
        h = F.silu(h)
        t = self.t_proj(F.silu(t_emb))[:, :, None, None]
        h = h + t
        h = self.conv2(h)
        h = self.norm2(h)
        h = F.silu(h)
        if x.shape[1] == h.shape[1]: return x + h
        return h

class SmallLatentUNet(nn.Module):
    def __init__(self, in_ch=4, out_ch=4, widths=[64, 128, 256, 512]):
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(256, 1024), nn.SiLU(), nn.Linear(1024, 1024))
        self.init_conv = nn.Conv2d(in_ch, widths[0], 3, padding=1)
        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        c_in = widths[0]
        for w in widths:
            self.encoders.append(UNetBlock(c_in, w, 1024))
            if w != widths[-1]: self.downsamples.append(nn.Conv2d(w, w, 3, stride=2, padding=1))
            c_in = w
        self.mid1 = UNetBlock(widths[-1], widths[-1], 1024)
        self.mid2 = UNetBlock(widths[-1], widths[-1], 1024)
        self.decoders = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        rev_widths = list(reversed(widths))
        c_in = rev_widths[0]
        for i, w in enumerate(rev_widths):
            self.decoders.append(UNetBlock(c_in, w, 1024))
            if i < len(rev_widths) - 1:
                next_w = rev_widths[i+1]
                self.upsamples.append(nn.ConvTranspose2d(w, next_w, kernel_size=2, stride=2))
                c_in = next_w
        self.final_conv = nn.Conv2d(widths[0], out_ch, 3, padding=1)
    def forward(self, x, t, sar_feats):
        t_emb = get_timestep_embedding(t, 256).to(x.dtype)
        t_emb = self.time_mlp(t_emb)
        x = self.init_conv(x)
        skips = []
        for i, enc in enumerate(self.encoders):
            x = enc(x, t_emb)
            x = x + sar_feats[i]
            skips.append(x)
            if i < len(self.downsamples): x = self.downsamples[i](x)
        x = self.mid1(x, t_emb)
        x = self.mid2(x, t_emb)
        for i, dec in enumerate(self.decoders):
            skip = skips.pop()
            x = x + skip
            x = dec(x, t_emb)
            if i < len(self.upsamples): x = self.upsamples[i](x)
        return self.final_conv(x)


@torch.no_grad()
def ddim_sample(model, cond_encoder, sar, cloudy_opt, mask, T=1000, steps=5):
    alpha_bars = sigmoid_schedule(T).to(sar.device, dtype=sar.dtype)
    cond_input = torch.cat([sar, cloudy_opt, mask], dim=1)
    sar_feats = cond_encoder(cond_input)
    x_t = torch.randn_like(sar)
    step_size = T // steps
    timesteps = list(range(0, T, step_size))[::-1]
    
    for i, t in enumerate(timesteps):
        t_tensor = torch.tensor([t], device=sar.device)
        pred_y0 = model(x_t, t_tensor, sar_feats)
        alpha_bar_t = alpha_bars[t]
        if i < len(timesteps) - 1:
            prev_t = timesteps[i+1]
            alpha_bar_prev = alpha_bars[prev_t]
        else:
            alpha_bar_prev = torch.tensor(1.0, device=sar.device, dtype=sar.dtype)
        eps_theta = (x_t - alpha_bar_t.sqrt() * pred_y0) / (1 - alpha_bar_t).sqrt()
        x_t = alpha_bar_prev.sqrt() * pred_y0 + (1 - alpha_bar_prev).sqrt() * eps_theta
    return pred_y0

def create_synthetic_cloud_mask(image_shape):
    mask = np.zeros((image_shape[0], image_shape[1]), dtype=np.uint8)
    x = np.random.randint(100, image_shape[1] - 100)
    y = np.random.randint(100, image_shape[0] - 100)
    r = np.random.randint(60, 120)
    cv2.circle(mask, (x, y), r, 255, -1)
    mask = cv2.GaussianBlur(mask, (51, 51), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return mask

def main():
    print("Loading Models for SLDM Validation...")
    
    vae = AutoencoderKL.from_pretrained("runwayml/stable-diffusion-inpainting", subfolder="vae").to(device, dtype=torch.bfloat16)
    vae.eval()
    
    model = SmallLatentUNet().to(device, dtype=torch.bfloat16)
    cond_encoder = ConditionEncoder().to(device, dtype=torch.bfloat16)
    
    ckpt = torch.load("checkpoints_sldm/epoch_100.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model'])
    cond_encoder.load_state_dict(ckpt['cond_encoder'])
    model.eval()
    cond_encoder.eval()

    sar_paths = sorted(glob.glob("./data/**/S1/*.tif", recursive=True) + glob.glob("./data/**/S1/*.png", recursive=True))
    optical_paths = sorted(glob.glob("./data/**/S2/*.tif", recursive=True) + glob.glob("./data/**/S2/*.png", recursive=True))
    
    num_samples = min(50, len(sar_paths))
    print(f"Running SLDM Data-Prediction Validation on {num_samples} samples...")
    
    total_psnr = 0.0
    total_ssim = 0.0
    
    np.random.seed(42)
    torch.manual_seed(42)

    def to_tensor(img_cv2):
        img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(img_rgb).float() / 127.5 - 1.0
        return tensor.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)

    for i in tqdm(range(num_samples), desc="Validating SLDM Pipeline"):
        sar_img = cv2.imread(sar_paths[i], cv2.IMREAD_COLOR)
        optical_clear = cv2.imread(optical_paths[i], cv2.IMREAD_COLOR)
        
        sar_img = cv2.resize(sar_img, (512, 512))
        optical_clear = cv2.resize(optical_clear, (512, 512))
        
        mask_np = create_synthetic_cloud_mask((512, 512))
        cloudy_optical = optical_clear.copy()
        cloudy_optical[mask_np > 0] = [127, 127, 127]
        
        sar_tensor = to_tensor(sar_img)
        cloudy_tensor = to_tensor(cloudy_optical)
        
        mask_tensor = torch.from_numpy(mask_np).float() / 255.0
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0).to(device, dtype=torch.bfloat16)
        
        with torch.no_grad():
            sar_latents = vae.encode(sar_tensor).latent_dist.sample() * vae.config.scaling_factor
            cloudy_latents = vae.encode(cloudy_tensor).latent_dist.sample() * vae.config.scaling_factor
            
            mask_latents = F.interpolate(mask_tensor, size=(64, 64), mode='bilinear', align_corners=False)
            cloudy_latents = cloudy_latents * (1 - mask_latents) # Explicit zeroing of masked region
            
            pred_y0 = ddim_sample(model, cond_encoder, sar_latents, cloudy_latents, mask_latents, steps=5)
            
            # Recomposite
            final_y0 = pred_y0 * mask_latents + cloudy_latents * (1 - mask_latents)
            
            decoded = vae.decode(final_y0 / vae.config.scaling_factor).sample
            
            decoded = (decoded / 2 + 0.5).clamp(0, 1)
            decoded = decoded.cpu().float().permute(0, 2, 3, 1).numpy()[0]
            
            output_rgb = (decoded * 255).astype(np.uint8)
            gt_rgb = cv2.cvtColor(optical_clear, cv2.COLOR_BGR2RGB)
            
            total_psnr += psnr(gt_rgb, output_rgb)
            total_ssim += ssim(gt_rgb, output_rgb, channel_axis=2)

    avg_psnr = total_psnr / num_samples
    avg_ssim = total_ssim / num_samples
    
    print("\n==================================")
    print(f" SLDM (DIFFCR) PIPELINE (Avg over {num_samples} samples)")
    print("==================================")
    print(f" Mean PSNR: {avg_psnr:.2f} dB")
    print(f" Mean SSIM: {avg_ssim:.4f}")
    print("==================================\n")

if __name__ == "__main__":
    main()
