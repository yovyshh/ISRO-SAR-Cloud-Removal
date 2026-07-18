import torch
import torch.nn as nn
import torch.optim as optim
import os
import cv2
import numpy as np
import glob
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"

class CoarseUNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Shallow 3-layer U-Net with Skip Connections (Standard encoder-decoder with concatenations)
        # Input: SAR (3 channels) + Cloudy Optical (3 channels) = 6 input channels
        self.enc1 = self.conv_block(6, 64)
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = self.conv_block(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = self.conv_block(128, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(256, 128) # Input will be 128 (upsampled) + 128 (skip) = 256
        
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self.conv_block(128, 64)  # Input will be 64 (upsampled) + 64 (skip) = 128
        
        self.final = nn.Conv2d(64, 3, kernel_size=1)
        
    def conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        
        # Decoder with Skip Connections
        d2 = self.up2(e3)
        d2 = torch.cat([d2, e2], dim=1) # Skip connection
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1) # Skip connection
        d1 = self.dec1(d1)
        
        return torch.sigmoid(self.final(d1))

class SARPrefillDataset(Dataset):
    def __init__(self, base_dir, image_size=512):
        self.samples = []
        self.image_size = image_size
        
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ])

        categories = ['agri', 'barrenland', 'grassland', 'urban']
        for cat in categories:
            s1_dir = os.path.join(base_dir, cat, 's1')
            s2_dir = os.path.join(base_dir, cat, 's2')
            if os.path.isdir(s1_dir) and os.path.isdir(s2_dir):
                for s1_file in sorted(os.listdir(s1_dir)):
                    s1_path = os.path.join(s1_dir, s1_file)
                    s2_path = os.path.join(s2_dir, s1_file.replace('_s1_', '_s2_'))
                    if os.path.isfile(s2_path):
                        self.samples.append((s1_path, s2_path))

    def _generate_synthetic_cloud_mask(self):
        mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        num_clouds = torch.randint(1, 5, (1,)).item()
        for _ in range(num_clouds):
            x = torch.randint(0, self.image_size, (1,)).item()
            y = torch.randint(0, self.image_size, (1,)).item()
            r = torch.randint(self.image_size // 8, self.image_size // 3, (1,)).item()
            cv2.circle(mask, (x, y), r, 255, -1)
        mask = cv2.GaussianBlur(mask, (51, 51), 0)
        mask = (mask > 127).astype(np.float32)
        return torch.from_numpy(mask).unsqueeze(0)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s1_path, s2_path = self.samples[idx]
        sar_tensor = self.transform(Image.open(s1_path).convert("RGB"))
        opt_tensor_clean = self.transform(Image.open(s2_path).convert("RGB"))
        
        cloud_mask = self._generate_synthetic_cloud_mask()
        
        # Cloudy optical is neutral gray (0.5 in [0,1] space) where masked
        opt_tensor_cloudy = opt_tensor_clean * (1 - cloud_mask) + 0.5 * cloud_mask
        
        return sar_tensor, opt_tensor_cloudy, opt_tensor_clean

def main():
    model = CoarseUNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.L1Loss() # Mean Absolute Error for color correctness without blurry L2 smoothing
    
    start_epoch = 0
    checkpoint_dir = "checkpoints_unet"
    if os.path.exists(checkpoint_dir):
        checkpoints = glob.glob(os.path.join(checkpoint_dir, "unet_epoch_*.pt"))
        if checkpoints:
            latest_ckpt = max(checkpoints, key=os.path.getctime)
            start_epoch = int(os.path.basename(latest_ckpt).split('_')[-1].split('.')[0])
            print(f"Resuming training from {latest_ckpt} at Epoch {start_epoch}")
            model.load_state_dict(torch.load(latest_ckpt, map_location=device, weights_only=True))
    
    dataset = SARPrefillDataset('./data', 512)
    # Batch size 8 is totally safe for this tiny 3-layer UNet on a 12GB RTX 5070
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)
    
    epochs = 10
    print("Beginning Coarse U-Net Training...")
    
    for epoch in range(start_epoch, epochs):
        model.train()
        loss_avg = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for sar, cloudy, clean in pbar:
            sar = sar.to(device)
            cloudy = cloudy.to(device)
            clean = clean.to(device)
            
            # Concatenate SAR and Cloudy Optical to give the network full context
            inputs = torch.cat([sar, cloudy], dim=1)
            
            pred = model(inputs)
            loss = criterion(pred, clean)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            loss_avg += loss.item()
            pbar.set_postfix({"loss": loss.item()})
            
        print(f"Epoch {epoch+1} finished. Avg L1 Loss: {loss_avg / len(dataloader)}")
        
        os.makedirs("checkpoints_unet", exist_ok=True)
        torch.save(model.state_dict(), f"checkpoints_unet/unet_epoch_{epoch+1}.pt")
        
if __name__ == "__main__":
    main()
