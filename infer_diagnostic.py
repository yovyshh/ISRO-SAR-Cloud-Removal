import torch
import torch.nn as nn
from diffusers import StableDiffusionControlNetInpaintPipeline, ControlNetModel, DDIMScheduler
from PIL import Image
import os
import glob
import cv2
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"

class CoarseUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = self.conv_block(6, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = self.conv_block(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = self.conv_block(128, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(256, 128)
        
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self.conv_block(128, 64)
        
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
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        d2 = self.up2(e3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        return torch.sigmoid(self.final(d1))

def create_synthetic_cloud_mask(image_shape):
    mask = np.zeros((image_shape[0], image_shape[1]), dtype=np.float32)
    center = (image_shape[1] // 2, image_shape[0] // 2)
    cv2.circle(mask, center, 100, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (51, 51), 0)
    return mask

def main():
    print("Loading Diagnostic Pipeline (No LCM-LoRA, DDIM 50-step base)...")
    
    coarse_unet = CoarseUNet().to(device)
    coarse_unet.load_state_dict(torch.load("checkpoints_unet/unet_epoch_10.pt", map_location=device, weights_only=True))
    coarse_unet.eval()

    checkpoint_dir = "checkpoints_controlnet"
    epochs_saved = [int(d.split('_')[1]) for d in os.listdir(checkpoint_dir) if d.startswith('epoch_')]
    latest_epoch = max(epochs_saved)
    controlnet = ControlNetModel.from_pretrained(
        f"{checkpoint_dir}/epoch_{latest_epoch}",
        use_safetensors=True,
    ).to(device, dtype=torch.bfloat16)

    model_id = "runwayml/stable-diffusion-inpainting"
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        model_id,
        controlnet=controlnet,
        variant="fp16",
        use_safetensors=True,
        torch_dtype=torch.bfloat16
    ).to(device)
    
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    unet = pipe.unet
    vae = pipe.vae
    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder
    scheduler = pipe.scheduler

    sar_paths = sorted(glob.glob("./data/**/S1/*.tif", recursive=True) + glob.glob("./data/**/S1/*.png", recursive=True))
    optical_paths = sorted(glob.glob("./data/**/S2/*.tif", recursive=True) + glob.glob("./data/**/S2/*.png", recursive=True))
    
    def to_tensor(img_cv2):
        img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(img_rgb).float() / 127.5 - 1.0
        return tensor.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)
        
    prompt = "high resolution satellite imagery, sharp optical features, Sentinel-2"
    text_inputs = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
    encoder_hidden_states = text_encoder(text_inputs.input_ids.to(device))[0]

    # Test on 3 fixed crops
    for img_idx in range(3):
        print(f"\nProcessing Image {img_idx + 1}/3")
        sar_img = cv2.imread(sar_paths[img_idx], cv2.IMREAD_COLOR)
        optical_clear = cv2.imread(optical_paths[img_idx], cv2.IMREAD_COLOR)
        sar_img = cv2.resize(sar_img, (512, 512))
        optical_clear = cv2.resize(optical_clear, (512, 512))
        
        mask_np = create_synthetic_cloud_mask((512, 512))
        
        cloudy_optical = optical_clear.copy()
        mask_hard = (mask_np > 0.5).astype(np.float32)
        cloudy_optical[mask_hard > 0] = [127, 127, 127]
        
        sar_tensor = torch.from_numpy(cv2.cvtColor(sar_img, cv2.COLOR_BGR2RGB)).float() / 255.0
        sar_tensor = sar_tensor.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)
        
        sar_coarse = torch.from_numpy(cv2.cvtColor(sar_img, cv2.COLOR_BGR2RGB)).float() / 255.0
        sar_coarse = sar_coarse.permute(2, 0, 1).unsqueeze(0).to(device)
        cloudy_coarse = torch.from_numpy(cv2.cvtColor(cloudy_optical, cv2.COLOR_BGR2RGB)).float() / 255.0
        cloudy_coarse = cloudy_coarse.permute(2, 0, 1).unsqueeze(0).to(device)

        mask_tensor = torch.from_numpy(mask_np).float().unsqueeze(0).unsqueeze(0).to(device, dtype=torch.bfloat16)
        
        with torch.no_grad():
            coarse_input = torch.cat([sar_coarse, cloudy_coarse], dim=1)
            coarse_rgb = coarse_unet(coarse_input)
            coarse_rgb_scaled = (coarse_rgb * 2.0 - 1.0).to(torch.bfloat16)
            
            coarse_preview = (coarse_rgb[0].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            coarse_pil = Image.fromarray(coarse_preview)
            
            coarse_latents = vae.encode(coarse_rgb_scaled).latent_dist.sample() * vae.config.scaling_factor
            
            cloudy_tensor = to_tensor(cloudy_optical)
            latents_cloudy = vae.encode(cloudy_tensor).latent_dist.sample() * vae.config.scaling_factor
            mask_latents = F.interpolate(mask_tensor, size=(latents_cloudy.shape[2], latents_cloudy.shape[3]))
            
            clean_bg_latents = latents_cloudy.clone()
            
            # TEST MULTIPLE T VALUES
            for start_step in [24, 32]:
                print(f"  Testing start_step = {start_step} (out of 50)")
                scheduler.set_timesteps(50, device=device)
                t_start = scheduler.timesteps[start_step]
                
                noise = torch.randn_like(coarse_latents)
                latents = scheduler.add_noise(coarse_latents, noise, torch.tensor([t_start], device=device))
                
                for i, t in enumerate(scheduler.timesteps[start_step:]):
                    latent_model_input = scheduler.scale_model_input(latents, t)
                    latent_model_input = torch.cat([latent_model_input, mask_latents, latents_cloudy], dim=1)
                    
                    down_res, mid_res = controlnet(
                        latent_model_input, t, encoder_hidden_states=encoder_hidden_states, controlnet_cond=sar_tensor, return_dict=False
                    )
                    noise_pred = unet(
                        latent_model_input, t, encoder_hidden_states=encoder_hidden_states,
                        down_block_additional_residuals=down_res, mid_block_additional_residual=mid_res,
                    ).sample
                    
                    latents = scheduler.step(noise_pred, t, latents).prev_sample
                    
                    if t > 0:
                        noise_bg = scheduler.add_noise(clean_bg_latents, noise, torch.tensor([t], device=device))
                    else:
                        noise_bg = clean_bg_latents
                    latents = (1 - mask_latents) * noise_bg + mask_latents * latents

                decoded = vae.decode(latents / vae.config.scaling_factor).sample
                decoded = (decoded / 2 + 0.5).clamp(0, 1)
                decoded = decoded.cpu().float().permute(0, 2, 3, 1).numpy()[0]
                output_pil = Image.fromarray((decoded * 255).astype(np.uint8))

                combined = Image.new('RGB', (512*3, 512))
                combined.paste(Image.fromarray(cv2.cvtColor(optical_clear, cv2.COLOR_BGR2RGB)), (0, 0))
                combined.paste(coarse_pil, (512, 0))
                combined.paste(output_pil, (512*2, 0))
                
                filename = f"test_diagnostic_img{img_idx}_step{start_step}.png"
                combined.save(filename)
                print(f"    Saved {filename}")

if __name__ == "__main__":
    main()
