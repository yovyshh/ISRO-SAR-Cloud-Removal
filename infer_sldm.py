import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
import glob
import cv2
import numpy as np
from diffusers import AutoencoderKL

device = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------------------------------------
# ARCHITECTURE (Copied from train_sldm.py)
# -------------------------------------------------------------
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
                nn.Conv2d(c_in, w, 3, padding=1),
                nn.GroupNorm(8, w),
                nn.SiLU(),
                nn.Conv2d(w, w, 3, padding=1),
                nn.GroupNorm(8, w),
                nn.SiLU(),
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
        if x.shape[1] == h.shape[1]:
            return x + h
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
                
        out = self.final_conv(x)
        return out


# -------------------------------------------------------------
# INFERENCE LOGIC
# -------------------------------------------------------------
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

def main():
    print("Loading Models...")
    vae = AutoencoderKL.from_pretrained("runwayml/stable-diffusion-inpainting", subfolder="vae").to(device, dtype=torch.bfloat16)
    vae.eval()
    
    model = SmallLatentUNet().to(device, dtype=torch.bfloat16)
    cond_encoder = ConditionEncoder().to(device, dtype=torch.bfloat16)
    
    ckpt = torch.load("checkpoints_sldm/epoch_100.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model'])
    cond_encoder.load_state_dict(ckpt['cond_encoder'])
    model.eval()
    cond_encoder.eval()

    # Find a test image
    sar_paths = sorted(glob.glob("./data/**/S1/*.tif", recursive=True) + glob.glob("./data/**/S1/*.png", recursive=True))
    opt_paths = sorted(glob.glob("./data/**/S2/*.tif", recursive=True) + glob.glob("./data/**/S2/*.png", recursive=True))
    
    # Grab the 42nd image to avoid training set bias if it was ordered
    idx = 42
    sar_img = cv2.imread(sar_paths[idx], cv2.IMREAD_COLOR)
    opt_img = cv2.imread(opt_paths[idx], cv2.IMREAD_COLOR)
    
    sar_img = cv2.resize(sar_img, (512, 512))
    opt_img = cv2.resize(opt_img, (512, 512))
    
    # Create circular mask in center
    mask = np.zeros((512, 512, 3), dtype=np.uint8)
    cv2.circle(mask, (256, 256), 100, (255, 255, 255), -1)
    
    cloudy_opt = opt_img.copy()
    # Mask out the center to simulate cloud (white out)
    cloudy_opt[mask == 255] = 255 
    
    # Preprocess
    def to_tensor(img):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t = (torch.from_numpy(rgb).float() / 127.5) - 1.0
        return t.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)

    sar_t = to_tensor(sar_img)
    opt_t = to_tensor(cloudy_opt)
    mask_t = torch.from_numpy(mask[:,:,0]).float().unsqueeze(0).unsqueeze(0).to(device, dtype=torch.bfloat16) / 255.0
    
    # Encode
    with torch.no_grad():
        sar_lat = vae.encode(sar_t).latent_dist.sample() * vae.config.scaling_factor
        opt_lat = vae.encode(opt_t).latent_dist.sample() * vae.config.scaling_factor
        mask_lat = F.interpolate(mask_t, size=(64, 64), mode='bilinear', align_corners=False)
        
        # Zero out the masked region in latent space to be safe
        cloudy_lat = opt_lat * (1 - mask_lat)
        
        print("Running 5-step DDIM Data-Prediction Inference...")
        pred_y0 = ddim_sample(model, cond_encoder, sar_lat, cloudy_lat, mask_lat, steps=5)
        
        # In latent space, force the unmasked regions to be EXACTLY the ground truth (Explicit Inpainting)
        final_y0 = pred_y0 * mask_lat + opt_lat * (1 - mask_lat)
        
        # Decode
        decoded = vae.decode(final_y0 / vae.config.scaling_factor).sample
        
    # Postprocess
    out_img = ((decoded.squeeze(0).permute(1, 2, 0).float().cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    out_img = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
    
    # Save comparison grid
    grid = np.concatenate([sar_img, cloudy_opt, out_img, opt_img], axis=1)
    cv2.imwrite("test_output_sldm.png", grid)
    print("Saved test_output_sldm.png! (SAR | Cloudy | SLDM Output | Ground Truth)")

if __name__ == "__main__":
    main()
