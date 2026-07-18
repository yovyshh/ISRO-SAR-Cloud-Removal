import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

def main():
    print("Calculating Quantitative Metrics (SSIM & PSNR) against Ground Truth...")
    
    # Load the 4-panel test image
    img = cv2.imread('test_output_baseline.png')
    if img is None:
        print("Error loading test_output_baseline.png")
        return
        
    # The image is 512x2048 (4 panels of 512x512)
    # Panel 1: Ground Truth (0-512)
    # Panel 4: Prediction (1536-2048)
    gt = img[:, 0:512]
    pred = img[:, 1536:2048]
    
    # Calculate metrics
    p_val = psnr(gt, pred)
    
    # Using channel_axis=2 for RGB/BGR
    s_val = ssim(gt, pred, channel_axis=2)
    
    print("\n==================================")
    print(" BASELINE MODEL SCORES (EPOCH 10)")
    print("==================================")
    print(f" PSNR: {p_val:.2f} dB  (Higher is better, >30 is excellent)")
    print(f" SSIM: {s_val:.4f}     (Higher is better, 1.0 is perfect)")
    print("==================================\n")

if __name__ == "__main__":
    main()
