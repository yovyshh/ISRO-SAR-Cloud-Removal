import torch
from diffusers import ControlNetModel, UNet2DConditionModel, AutoencoderKL, DDIMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
import os
import glob
import cv2
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

device = "cuda" if torch.cuda.is_available() else "cpu"

def create_synthetic_cloud_mask(image_shape):
    mask = np.zeros((image_shape[0], image_shape[1]), dtype=np.uint8)
    # Randomize cloud position and size for robust validation
    x = np.random.randint(100, image_shape[1] - 100)
    y = np.random.randint(100, image_shape[0] - 100)
    r = np.random.randint(60, 120)
    cv2.circle(mask, (x, y), r, 255, -1)
    mask = cv2.GaussianBlur(mask, (51, 51), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return mask

def to_tensor(img_cv2):
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(img_rgb).float() / 127.5 - 1.0
    return tensor.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)

def main():
    print("Loading Models for Large-Scale Validation...")
    model_id = "runwayml/stable-diffusion-inpainting"
    
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", variant="fp16", use_safetensors=True).to(device, dtype=torch.bfloat16)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", variant="fp16", use_safetensors=True).to(device, dtype=torch.bfloat16)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", variant="fp16", use_safetensors=True).to(device, dtype=torch.bfloat16)
    scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")
    
    checkpoint_dir = "checkpoints_controlnet"
    epochs_saved = [int(d.split('_')[1]) for d in os.listdir(checkpoint_dir) if d.startswith('epoch_')]
    latest_epoch = max(epochs_saved)
    
    controlnet = ControlNetModel.from_pretrained(f"{checkpoint_dir}/epoch_{latest_epoch}", use_safetensors=True).to(device, dtype=torch.bfloat16)

    sar_paths = sorted(glob.glob("./data/**/S1/*.tif", recursive=True) + glob.glob("./data/**/S1/*.png", recursive=True))
    optical_paths = sorted(glob.glob("./data/**/S2/*.tif", recursive=True) + glob.glob("./data/**/S2/*.png", recursive=True))
    
    # We will test on 50 diverse samples to get a statistically significant baseline
    num_samples = min(50, len(sar_paths))
    print(f"Running Validation on {num_samples} samples...")
    
    total_psnr = 0.0
    total_ssim = 0.0
    
    prompt = "high resolution satellite imagery, sharp optical features, Sentinel-2"
    text_inputs = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
    encoder_hidden_states = text_encoder(text_inputs.input_ids.to(device))[0]
    
    # Set random seed for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)

    for i in tqdm(range(num_samples), desc="Validating"):
        sar_img = cv2.imread(sar_paths[i], cv2.IMREAD_COLOR)
        optical_clear = cv2.imread(optical_paths[i], cv2.IMREAD_COLOR)
        
        sar_img = cv2.resize(sar_img, (512, 512))
        optical_clear = cv2.resize(optical_clear, (512, 512))
        
        mask_np = create_synthetic_cloud_mask((512, 512))
        cloudy_optical = optical_clear.copy()
        cloudy_optical[mask_np > 0] = [127, 127, 127]
        
        sar_tensor = torch.from_numpy(cv2.cvtColor(sar_img, cv2.COLOR_BGR2RGB)).float() / 255.0
        sar_tensor = sar_tensor.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)
        cloudy_tensor = to_tensor(cloudy_optical)
        mask_tensor = torch.from_numpy(mask_np).float() / 255.0
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0).to(device, dtype=torch.bfloat16)

        with torch.no_grad():
            latents_cloudy = vae.encode(cloudy_tensor).latent_dist.sample() * vae.config.scaling_factor
            mask_latents = F.interpolate(mask_tensor, size=(latents_cloudy.shape[2], latents_cloudy.shape[3]))
            scheduler.set_timesteps(50, device=device)
            latents = torch.randn_like(latents_cloudy, device=device, dtype=torch.bfloat16)
            
            for t in scheduler.timesteps:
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
            
            output_rgb = (decoded * 255).astype(np.uint8)
            gt_rgb = cv2.cvtColor(optical_clear, cv2.COLOR_BGR2RGB)
            
            total_psnr += psnr(gt_rgb, output_rgb)
            total_ssim += ssim(gt_rgb, output_rgb, channel_axis=2)

    avg_psnr = total_psnr / num_samples
    avg_ssim = total_ssim / num_samples
    
    print("\n==================================")
    print(f" TRUE BASELINE (Avg over {num_samples} samples)")
    print("==================================")
    print(f" Mean PSNR: {avg_psnr:.2f} dB")
    print(f" Mean SSIM: {avg_ssim:.4f}")
    print("==================================\n")

if __name__ == "__main__":
    main()
