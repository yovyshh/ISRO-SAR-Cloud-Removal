import torch
from diffusers import ControlNetModel, UNet2DConditionModel, AutoencoderKL, DDIMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from PIL import Image
import os
import glob
import cv2
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"

def create_synthetic_cloud_mask(image_shape):
    mask = np.zeros((image_shape[0], image_shape[1]), dtype=np.uint8)
    center = (image_shape[1] // 2, image_shape[0] // 2)
    cv2.circle(mask, center, 100, 255, -1)
    mask = cv2.GaussianBlur(mask, (51, 51), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return mask

def main():
    print("Loading Custom Baseline Inference Loop...")
    model_id = "runwayml/stable-diffusion-inpainting"
    
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", variant="fp16", use_safetensors=True).to(device, dtype=torch.bfloat16)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", variant="fp16", use_safetensors=True).to(device, dtype=torch.bfloat16)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", variant="fp16", use_safetensors=True).to(device, dtype=torch.bfloat16)
    scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")
    
    checkpoint_dir = "checkpoints_controlnet"
    epochs_saved = [int(d.split('_')[1]) for d in os.listdir(checkpoint_dir) if d.startswith('epoch_')]
    latest_epoch = max(epochs_saved)
    print(f"Loading trained 9-channel ControlNet weights from epoch_{latest_epoch}")
    
    controlnet = ControlNetModel.from_pretrained(
        f"{checkpoint_dir}/epoch_{latest_epoch}",
        use_safetensors=True,
    ).to(device, dtype=torch.bfloat16)

    print("Finding a sample image...")
    sar_paths = glob.glob("./data/**/S1/*.tif", recursive=True) + glob.glob("./data/**/S1/*.png", recursive=True)
    optical_paths = glob.glob("./data/**/S2/*.tif", recursive=True) + glob.glob("./data/**/S2/*.png", recursive=True)
    
    if not sar_paths or not optical_paths:
        print("ERROR: Could not find sample images.")
        return

    # Grab the first image pair
    sar_img = cv2.imread(sar_paths[0], cv2.IMREAD_COLOR)
    optical_clear = cv2.imread(optical_paths[0], cv2.IMREAD_COLOR)
    
    sar_img = cv2.resize(sar_img, (512, 512))
    optical_clear = cv2.resize(optical_clear, (512, 512))
    
    mask_np = create_synthetic_cloud_mask((512, 512))
    cloudy_optical = optical_clear.copy()
    # In training, we multiplied normalized [-1, 1] tensors by (1 - mask). 0 in normalized space is 127 (Gray).
    cloudy_optical[mask_np > 0] = [127, 127, 127] 
    
    # Save preview panels
    sar_pil = Image.fromarray(cv2.cvtColor(sar_img, cv2.COLOR_BGR2RGB))
    cloudy_pil = Image.fromarray(cv2.cvtColor(cloudy_optical, cv2.COLOR_BGR2RGB))
    
    # Convert to Tensors for VAE
    def to_tensor(img_cv2):
        img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(img_rgb).float() / 127.5 - 1.0
        return tensor.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)

    sar_tensor = torch.from_numpy(cv2.cvtColor(sar_img, cv2.COLOR_BGR2RGB)).float() / 255.0
    sar_tensor = sar_tensor.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)

    cloudy_tensor = to_tensor(cloudy_optical)
    
    mask_tensor = torch.from_numpy(mask_np).float() / 255.0
    mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0).to(device, dtype=torch.bfloat16)

    print("Running Custom 50-Step Inference...")
    prompt = "high resolution satellite imagery, sharp optical features, Sentinel-2"
    text_inputs = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
    with torch.no_grad():
        encoder_hidden_states = text_encoder(text_inputs.input_ids.to(device))[0]
        
        # Encode cloudy image for latents
        latents_cloudy = vae.encode(cloudy_tensor).latent_dist.sample() * vae.config.scaling_factor
        mask_latents = F.interpolate(mask_tensor, size=(latents_cloudy.shape[2], latents_cloudy.shape[3]))
        
        scheduler.set_timesteps(50, device=device)
        
        # Start from pure noise
        latents = torch.randn_like(latents_cloudy, device=device, dtype=torch.bfloat16)
        
        for t in tqdm(scheduler.timesteps):
            # MANDATORY: Scale the latents for the current timestep before concatenating!
            latent_model_input = scheduler.scale_model_input(latents, t)
            
            # The custom 9-channel input we used during training
            latent_model_input = torch.cat([latent_model_input, mask_latents, latents_cloudy], dim=1)
            
            down_block_res_samples, mid_block_res_sample = controlnet(
                latent_model_input,
                t,
                encoder_hidden_states=encoder_hidden_states,
                controlnet_cond=sar_tensor,
                return_dict=False
            )
            
            noise_pred = unet(
                latent_model_input,
                t,
                encoder_hidden_states=encoder_hidden_states,
                down_block_additional_residuals=down_block_res_samples,
                mid_block_additional_residual=mid_block_res_sample,
            ).sample
            
            latents = scheduler.step(noise_pred, t, latents).prev_sample

        # Decode final image
        decoded = vae.decode(latents / vae.config.scaling_factor).sample
        decoded = (decoded / 2 + 0.5).clamp(0, 1)
        decoded = decoded.cpu().float().permute(0, 2, 3, 1).numpy()[0]
        output_pil = Image.fromarray((decoded * 255).astype(np.uint8))

    combined = Image.new('RGB', (512*4, 512))
    combined.paste(Image.fromarray(cv2.cvtColor(optical_clear, cv2.COLOR_BGR2RGB)), (0, 0))
    combined.paste(cloudy_pil, (512, 0))
    combined.paste(sar_pil, (512*2, 0))
    combined.paste(output_pil, (512*3, 0))
    
    combined.save("test_output_baseline.png")
    print("Test complete! Saved 'test_output_baseline.png'")

if __name__ == "__main__":
    main()
