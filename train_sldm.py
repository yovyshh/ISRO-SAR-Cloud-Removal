import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
import glob
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"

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
        # in_ch = 4 (SAR) + 4 (Cloudy Opt) + 1 (Mask) = 9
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
        self.time_mlp = nn.Sequential(
            nn.Linear(256, 1024),
            nn.SiLU(),
            nn.Linear(1024, 1024)
        )
        
        self.init_conv = nn.Conv2d(in_ch, widths[0], 3, padding=1)
        
        # Encoders
        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        
        c_in = widths[0]
        for w in widths:
            self.encoders.append(UNetBlock(c_in, w, 1024))
            if w != widths[-1]:
                self.downsamples.append(nn.Conv2d(w, w, 3, stride=2, padding=1))
            c_in = w
            
        # Middle
        self.mid1 = UNetBlock(widths[-1], widths[-1], 1024)
        self.mid2 = UNetBlock(widths[-1], widths[-1], 1024)
        
        # Decoders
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
            if i < len(self.downsamples):
                x = self.downsamples[i](x)
                
        x = self.mid1(x, t_emb)
        x = self.mid2(x, t_emb)
        
        for i, dec in enumerate(self.decoders):
            skip = skips.pop()
            x = x + skip
            x = dec(x, t_emb)
            if i < len(self.upsamples):
                x = self.upsamples[i](x)
                
        out = self.final_conv(x)
        return out

class LatentDataset(Dataset):
    def __init__(self, latents_dir):
        self.opt_files = sorted(glob.glob(os.path.join(latents_dir, "opt_*.pt")))
        self.sar_files = sorted(glob.glob(os.path.join(latents_dir, "sar_*.pt")))
        
    def __len__(self):
        return len(self.opt_files)
        
    def __getitem__(self, idx):
        y0 = torch.load(self.opt_files[idx])
        sar = torch.load(self.sar_files[idx])
        return y0, sar

def generate_random_masks(b, h, w, device):
    masks = torch.zeros((b, 1, h, w), device=device, dtype=torch.bfloat16)
    for i in range(b):
        if torch.rand(1) > 0.5:
            # Box
            w_m = torch.randint(w//4, w//2, (1,)).item()
            h_m = torch.randint(h//4, h//2, (1,)).item()
            x = torch.randint(0, w - w_m, (1,)).item()
            y = torch.randint(0, h - h_m, (1,)).item()
            masks[i, 0, y:y+h_m, x:x+w_m] = 1.0
        else:
            # Circle
            r = torch.randint(h//6, h//3, (1,)).item()
            x = torch.randint(r, w - r, (1,)).item()
            y = torch.randint(r, h - r, (1,)).item()
            Y, X = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
            dist = torch.sqrt((X - x)**2 + (Y - y)**2)
            masks[i, 0, dist <= r] = 1.0
    return masks

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def main():
    print("Initializing Custom Latent Diffusion Model (Data-Prediction Objective)...")
    
    model = SmallLatentUNet().to(device, dtype=torch.bfloat16)
    cond_encoder = ConditionEncoder().to(device, dtype=torch.bfloat16)
    
    total_params = count_parameters(model) + count_parameters(cond_encoder)
    print(f"Total Parameters: {total_params / 1e6:.2f} M")
    
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(cond_encoder.parameters()), lr=1e-4)
    
    dataset = LatentDataset("cached_latents")
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    T = 1000
    alpha_bars = sigmoid_schedule(T).to(device, dtype=torch.bfloat16)
    
    os.makedirs("checkpoints_sldm", exist_ok=True)
    
    print("Starting Training...")
    epochs = 100
    for epoch in range(1, epochs + 1):
        epoch_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{epochs}")
        
        for y0, sar in pbar:
            y0 = y0.to(device, dtype=torch.bfloat16)
            sar = sar.to(device, dtype=torch.bfloat16)
            b, c, h, w = y0.shape
            
            mask = generate_random_masks(b, h, w, device)
            cloudy_y0 = y0 * (1 - mask)
            cond_input = torch.cat([sar, cloudy_y0, mask], dim=1) # 9 channels
            
            t = torch.randint(0, T, (b,), device=device)
            noise = torch.randn_like(y0)
            
            alpha_bar_t = alpha_bars[t].view(-1, 1, 1, 1)
            noisy_latent = alpha_bar_t.sqrt() * y0 + (1 - alpha_bar_t).sqrt() * noise
            
            sar_feats = cond_encoder(cond_input)
            
            # Predict clean latent (Data-Prediction Objective)
            pred_y0 = model(noisy_latent, t, sar_feats)
            
            loss = F.l1_loss(pred_y0, y0)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        print(f"Epoch {epoch} Average Loss: {epoch_loss / len(dataloader):.4f}")
        
        if epoch % 10 == 0:
            torch.save({
                'model': model.state_dict(),
                'cond_encoder': cond_encoder.state_dict()
            }, f"checkpoints_sldm/epoch_{epoch}.pt")

if __name__ == "__main__":
    main()
