import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from diffusers import (
    ControlNetModel,
    UNet2DConditionModel,
    DDPMScheduler,
    AutoencoderKL
)
from transformers import CLIPTextModel, CLIPTokenizer

# ==========================================================
# ISRO-Aligned LISS-IV/Sentinel Cloud Inpainting Pipeline
# ==========================================================

class SARInpaintingDataset(Dataset):
    def __init__(self, base_dir, image_size=512):
        self.samples = []
        self.image_size = image_size
        
        self.transform_opt = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
        
        self.transform_sar = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ])

        categories = ['agri', 'barrenland', 'grassland', 'urban']
        for cat in categories:
            s1_dir = os.path.join(base_dir, cat, 's1')
            s2_dir = os.path.join(base_dir, cat, 's2')
            
            if os.path.isdir(s1_dir) and os.path.isdir(s2_dir):
                s1_files = sorted(os.listdir(s1_dir))
                for s1_file in s1_files:
                    s1_path = os.path.join(s1_dir, s1_file)
                    s2_file = s1_file.replace('_s1_', '_s2_')
                    s2_path = os.path.join(s2_dir, s2_file)
                    
                    if os.path.isfile(s2_path):
                        self.samples.append((s1_path, s2_path, cat))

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
        s1_path, s2_path, category = self.samples[idx]
        
        sar_img = Image.open(s1_path).convert("RGB")
        opt_img = Image.open(s2_path).convert("RGB")
        
        sar_tensor = self.transform_sar(sar_img)
        opt_tensor_clean = self.transform_opt(opt_img)
        
        cloud_mask = self._generate_synthetic_cloud_mask()
        
        # Cloud mask is 1 for clouds. We mask the optical image with 0s (or -1 in normalized space).
        opt_tensor_cloudy = opt_tensor_clean * (1 - cloud_mask)
        
        category_prompts = {
            'agri': 'detailed agricultural fields, crops, farms',
            'barrenland': 'dry barren land, desert, dirt, rocky terrain',
            'grassland': 'lush green grasslands, nature, open fields',
            'urban': 'dense urban city structures, buildings, concrete, roads'
        }
        
        base_prompt = "Sentinel-2 optical satellite imagery, true color composite, multispectral remote sensing, high-resolution earth observation, orthophoto"
        specific_prompt = category_prompts.get(category, "")
        final_prompt = f"{base_prompt}, {specific_prompt}"
        
        return {
            "sar": sar_tensor,
            "optical_clean": opt_tensor_clean,
            "optical_cloudy": opt_tensor_cloudy,
            "cloud_mask": cloud_mask,
            "text": final_prompt
        }

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Initializing Inpainting ControlNet Training on: {device}")
    
    # We use SD 1.5 Inpainting model
    model_id = "runwayml/stable-diffusion-inpainting"
    
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", variant="fp16", use_safetensors=True).to(device)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", variant="fp16", use_safetensors=True).to(device)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", variant="fp16", use_safetensors=True).to(device)
    
    # Freeze the base models!
    unet.requires_grad_(False)
    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    
    # Initialize the ControlNet Adapter
    checkpoint_dir = "checkpoints_controlnet"
    start_epoch = 0
    if os.path.exists(checkpoint_dir):
        epochs_saved = [int(d.split('_')[1]) for d in os.listdir(checkpoint_dir) if d.startswith('epoch_')]
        if epochs_saved:
            latest_epoch = max(epochs_saved)
            start_epoch = latest_epoch
            print(f"Resuming training from checkpoint: epoch_{latest_epoch}")
            controlnet = ControlNetModel.from_pretrained(f"{checkpoint_dir}/epoch_{latest_epoch}", use_safetensors=True).to(device)
        else:
            controlnet = ControlNetModel.from_unet(unet).to(device)
    else:
        controlnet = ControlNetModel.from_unet(unet).to(device)
        
    controlnet.train()
    
    optimizer = torch.optim.AdamW(controlnet.parameters(), lr=1e-5)
    
    dataset = SARInpaintingDataset(base_dir='./data', image_size=512)
    # Batch size 2 is extremely safe for 12GB VRAM
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)

    epochs = 10
    print("Beginning Training Loop...")
    for epoch in range(start_epoch, epochs):
        loss_avg = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for batch in pbar:
            # 1. Move to device
            sar_images = batch["sar"].to(device, dtype=torch.bfloat16)
            clean_images = batch["optical_clean"].to(device, dtype=torch.bfloat16)
            cloudy_images = batch["optical_cloudy"].to(device, dtype=torch.bfloat16)
            masks = batch["cloud_mask"].to(device, dtype=torch.bfloat16)
            
            # Cast models to bfloat16 for speed and VRAM savings on RTX 5070
            vae.to(dtype=torch.bfloat16)
            text_encoder.to(dtype=torch.bfloat16)
            unet.to(dtype=torch.bfloat16)
            controlnet.to(dtype=torch.bfloat16)
            
            # 2. Encode to Latents using VAE
            with torch.no_grad():
                latents_clean = vae.encode(clean_images).latent_dist.sample() * vae.config.scaling_factor
                latents_cloudy = vae.encode(cloudy_images).latent_dist.sample() * vae.config.scaling_factor
                
                # Resize mask to match latent dimensions (512 -> 64)
                mask_latents = F.interpolate(masks, size=(latents_clean.shape[2], latents_clean.shape[3]))
                
                # Encode text prompts
                text_inputs = tokenizer(batch["text"], padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
                encoder_hidden_states = text_encoder(text_inputs.input_ids.to(device))[0]
            
            # 3. Add Noise to the clear latents
            noise = torch.randn_like(latents_clean)
            bsz = latents_clean.shape[0]
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device).long()
            noisy_latents = noise_scheduler.add_noise(latents_clean, noise, timesteps)
            
            # 4. Construct the 9-channel Inpainting Input for UNet/ControlNet
            # [noisy_latents (4), mask (1), masked_image_latents (4)]
            latent_model_input = torch.cat([noisy_latents, mask_latents, latents_cloudy], dim=1)
            
            # 5. ControlNet Forward Pass
            # It uses the 9-channel latent input, the timestep, the text prompt, AND the SAR image (3-channel condition)
            down_block_res_samples, mid_block_res_sample = controlnet(
                latent_model_input,
                timesteps,
                encoder_hidden_states=encoder_hidden_states,
                controlnet_cond=sar_images,
                return_dict=False
            )
            
            # 6. UNet Forward Pass
            noise_pred = unet(
                latent_model_input,
                timesteps,
                encoder_hidden_states=encoder_hidden_states,
                down_block_additional_residuals=down_block_res_samples,
                mid_block_additional_residual=mid_block_res_sample,
            ).sample
            
            # 7. Calculate Loss (MSE between actual noise and predicted noise)
            loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
            
            # 8. Backpropagate
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            loss_avg += loss.item()
            pbar.set_postfix({"loss": loss.item()})
            
        print(f"Epoch {epoch+1} finished. Avg Loss: {loss_avg / len(dataloader)}")
        
        # Save ControlNet weights
        os.makedirs("checkpoints_controlnet", exist_ok=True)
        controlnet.save_pretrained(f"checkpoints_controlnet/epoch_{epoch+1}")
        print(f"Checkpoint saved to checkpoints_controlnet/epoch_{epoch+1}")

if __name__ == "__main__":
    main()
