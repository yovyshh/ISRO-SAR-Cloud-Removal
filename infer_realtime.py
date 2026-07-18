import torch
import torch.nn as nn
from diffusers import StableDiffusionControlNetInpaintPipeline, ControlNetModel, LCMScheduler
from PIL import Image
import os
import glob
import cv2
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================================
# 1. COARSE U-NET ARCHITECTURE
# ==========================================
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
    mask = np.zeros((image_shape[0], image_shape[1]), dtype=np.uint8)
    center = (image_shape[1] // 2, image_shape[0] // 2)
    cv2.circle(mask, center, 100, 255, -1)
    mask = cv2.GaussianBlur(mask, (51, 51), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return mask

def main():
    print("Loading Two-Stage Realtime Pipeline...")
    
    # 1. Load Coarse U-Net
    coarse_unet = CoarseUNet().to(device)
    coarse_unet.load_state_dict(torch.load("checkpoints_unet/unet_epoch_10.pt", map_location=device, weights_only=True))
    coarse_unet.eval()
    print("Coarse U-Net Loaded!")

    # 2. Load ControlNet
    checkpoint_dir = "checkpoints_controlnet"
    epochs_saved = [int(d.split('_')[1]) for d in os.listdir(checkpoint_dir) if d.startswith('epoch_')]
    latest_epoch = max(epochs_saved)
    controlnet = ControlNetModel.from_pretrained(
        f"{checkpoint_dir}/epoch_{latest_epoch}",
        use_safetensors=True,
    ).to(device, dtype=torch.bfloat16)
    print("ControlNet Loaded!")

    # 3. Load Pipeline & LCM-LoRA
    model_id = "runwayml/stable-diffusion-inpainting"
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        model_id,
        controlnet=controlnet,
        variant="fp16",
        use_safetensors=True,
        torch_dtype=torch.bfloat16
    ).to(device)
    
    # Inject LCM-LoRA for 4-step generation!
    pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    print("LCM-LoRA Injected Successfully!")

    # Grab internal components for custom 9-channel loop
    unet = pipe.unet
    vae = pipe.vae
    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder
    scheduler = pipe.scheduler

    # Setup Image
    sar_paths = glob.glob("./data/**/S1/*.tif", recursive=True) + glob.glob("./data/**/S1/*.png", recursive=True)
    optical_paths = glob.glob("./data/**/S2/*.tif", recursive=True) + glob.glob("./data/**/S2/*.png", recursive=True)
    
    sar_img = cv2.imread(sar_paths[0], cv2.IMREAD_COLOR)
    optical_clear = cv2.imread(optical_paths[0], cv2.IMREAD_COLOR)
    sar_img = cv2.resize(sar_img, (512, 512))
    optical_clear = cv2.resize(optical_clear, (512, 512))
    
    mask_np = create_synthetic_cloud_mask((512, 512))
    cloudy_optical = optical_clear.copy()
    cloudy_optical[mask_np > 0] = [127, 127, 127]
    
    # Save previews
    sar_pil = Image.fromarray(cv2.cvtColor(sar_img, cv2.COLOR_BGR2RGB))
    cloudy_pil = Image.fromarray(cv2.cvtColor(cloudy_optical, cv2.COLOR_BGR2RGB))
    
    # Tensors
    def to_tensor(img_cv2):
        img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(img_rgb).float() / 127.5 - 1.0
        return tensor.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)

    sar_tensor = torch.from_numpy(cv2.cvtColor(sar_img, cv2.COLOR_BGR2RGB)).float() / 255.0
    sar_tensor = sar_tensor.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)
    
    # Coarse UNet expects [0, 1] inputs, not [-1, 1]
    sar_coarse = torch.from_numpy(cv2.cvtColor(sar_img, cv2.COLOR_BGR2RGB)).float() / 255.0
    sar_coarse = sar_coarse.permute(2, 0, 1).unsqueeze(0).to(device)
    cloudy_coarse = torch.from_numpy(cv2.cvtColor(cloudy_optical, cv2.COLOR_BGR2RGB)).float() / 255.0
    cloudy_coarse = cloudy_coarse.permute(2, 0, 1).unsqueeze(0).to(device)

    mask_tensor = torch.from_numpy(mask_np).float() / 255.0
    mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0).to(device, dtype=torch.bfloat16)
    
    # ==========================================
    # STAGE 1: COARSE PRE-FILL
    # ==========================================
    with torch.no_grad():
        print("Stage 1: Coarse U-Net Color Prefill...")
        coarse_input = torch.cat([sar_coarse, cloudy_coarse], dim=1)
        coarse_rgb = coarse_unet(coarse_input)
        
        # Scale to [-1, 1] for VAE
        coarse_rgb_scaled = (coarse_rgb * 2.0 - 1.0).to(torch.bfloat16)
        
        # Save Coarse Image output for visual comparison
        coarse_preview = (coarse_rgb[0].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        coarse_pil = Image.fromarray(coarse_preview)
        
    # ==========================================
    # STAGE 2: LCM SDEdit WARM-START
    # ==========================================
    with torch.no_grad():
        print("Stage 2: LCM-Distilled Diffusion...")
        prompt = "high resolution satellite imagery, sharp optical features, Sentinel-2"
        text_inputs = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
        encoder_hidden_states = text_encoder(text_inputs.input_ids.to(device))[0]
        
        # 1. Encode Coarse RGB to latents
        coarse_latents = vae.encode(coarse_rgb_scaled).latent_dist.sample() * vae.config.scaling_factor
        
        # 2. Encode Cloudy image for the conditioning channel
        cloudy_tensor = to_tensor(cloudy_optical)
        latents_cloudy = vae.encode(cloudy_tensor).latent_dist.sample() * vae.config.scaling_factor
        mask_latents = F.interpolate(mask_tensor, size=(latents_cloudy.shape[2], latents_cloudy.shape[3]))
        
        # 3. Setup LCM Scheduler for exactly 8 steps!
        scheduler.set_timesteps(8, device=device)
        
        # 4. SDEdit Warm-Starting: Skip the highest noise steps!
        # We start at index 2 (out of 8).
        start_step = 2
        t_start = scheduler.timesteps[start_step]
        
        # Inject exact noise for t_start into the perfect Coarse Latents
        noise = torch.randn_like(coarse_latents)
        latents = scheduler.add_noise(coarse_latents, noise, torch.tensor([t_start], device=device))
        
        for i, t in enumerate(tqdm(scheduler.timesteps[start_step:])):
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

        decoded = vae.decode(latents / vae.config.scaling_factor).sample
        decoded = (decoded / 2 + 0.5).clamp(0, 1)
        decoded = decoded.cpu().float().permute(0, 2, 3, 1).numpy()[0]
        output_pil = Image.fromarray((decoded * 255).astype(np.uint8))

    # Save 5 panels!
    # Ground Truth -> Input -> SAR -> Coarse UNet -> Final Output
    combined = Image.new('RGB', (512*5, 512))
    combined.paste(Image.fromarray(cv2.cvtColor(optical_clear, cv2.COLOR_BGR2RGB)), (0, 0))
    combined.paste(cloudy_pil, (512, 0))
    combined.paste(sar_pil, (512*2, 0))
    combined.paste(coarse_pil, (512*3, 0))
    combined.paste(output_pil, (512*4, 0))
    
    combined.save("test_output_realtime.png")
    print("Test complete! Saved 'test_output_realtime.png'")

if __name__ == "__main__":
    main()
