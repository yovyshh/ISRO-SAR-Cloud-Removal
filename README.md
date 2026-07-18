# ISRO SAR-to-Optical Cloud Removal Pipeline

This repository contains a comprehensive exploration and development pipeline for a mono-temporal cloud removal model for Optical Satellite Imagery (Sentinel-2 / LISS-IV) using Synthetic Aperture Radar (SAR / Sentinel-1) as a structural guide.

The primary objective of this project was to push beyond standard L1-regression "muddy" blobs and achieve >27 dB PSNR for cloud reconstruction, strictly adhering to consumer hardware constraints (NVIDIA RTX 5070 12GB).

## Architectural Phases & Findings

### 1. ControlNet Baseline (24.88 dB)
We initially implemented a `StableDiffusionControlNetInpaintPipeline` to force a generic Stable Diffusion 1.5 model to adhere strictly to SAR geometries.
* **Result:** Achieved 24.88 dB PSNR and 0.8562 SSIM. 
* **Flaw:** Suffered from **Spectral Drift**. The generic diffusion model generated hallucinatory textures (e.g., blue rivers where dirt paths existed) and cyan speckling because of the massive internet-photography prior in SD1.5.

### 2. Coarse-to-Fine Distilled Consistency (27.04 dB) - Highest Fidelity
To solve the spectral drift, we implemented a Two-Stage architecture:
1. **Coarse U-Net:** A microscopic 3-layer CNN trained with pure L1 loss to instantly predict the perfect color palette.
2. **SDEdit Warm-Starting:** We passed the Coarse U-Net output through the VAE, added a partial amount of noise ($t=20$), and used it as the starting point for diffusion, completely eliminating color drift.
* **Result:** Achieved **27.04 dB PSNR** and **0.8738 SSIM**. This effectively solved the cloud-removal problem with State-of-the-Art (SOTA) fidelity.
* **Flaw:** Boundary seams required excessive hyperparameter tuning across different landscape topologies.

### 3. Custom Latent Diffusion Model / DiffCR (24.80 dB) - Highest Efficiency
To build a mathematically pure, domain-specific architecture without internet-prior contamination, we stripped out Stable Diffusion entirely and built a **Small Latent Diffusion Model (SLDM)**.
1. **Pretrained VAE:** Compressed $512\times512$ imagery to $64\times64$ latents for memory efficiency.
2. **Custom Unconditional U-Net:** A lightweight 30M parameter model with zero text-conditioning.
3. **Data-Prediction Objective (DiffCR):** Instead of predicting noise ($\epsilon$), the model directly predicted the clean latent ($y_0$) to preserve true SAR-implied structure.
* **Result:** Achieved **24.80 dB PSNR** and **0.8297 SSIM** natively at 5 steps.
* **Conclusion:** The SLDM successfully eliminated text-prior hallucinations and executed incredibly fast. However, relying purely on an L1 Data-Prediction objective caused the model to regress to the exact same 24.88 dB L1 ceiling as Phase 1, proving that pure L1 regression blurs ambiguous SAR textures.

## The Path Forward (To >30 dB)
The final production architecture requires combining the efficiency of the **Phase 3 SLDM** with the color-guiding **Phase 2 Coarse U-Net Prefill**. By injecting a coarse color prior into the custom, non-hallucinating SLDM, the model can safely break the 27 dB barrier without succumbing to internet-prior hallucinations or muddy L1 averaging.

## Repository Contents
* `infer_baseline.py` - Standard ControlNet inference
* `train_unet_prefill.py` - Coarse U-Net Stage 1 Training
* `train_sldm.py` - SLDM (DiffCR) Custom Training Loop
* `cache_latents.py` - VAE Dataset Compression script
* `infer_sldm.py` - SLDM DDIM Data-Prediction Inference
* `run_validation_*.py` - Objective 50-Image PSNR/SSIM benchmarking tools
