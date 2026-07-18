import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# Import our custom modules
from dataset import SentinelDataset
from model import AttentionUNetDS
from loss import HybridAntiHallucinationLoss

def main():
    # --- Configurations & Hyperparameters ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training initialized on Device: {device}")
    
    data_dir = './data'      # Extract the Kaggle dataset here
    batch_size = 16          # Lowered for base_filters=64 on 12GB VRAM
    num_workers = 4          # Limits overhead on 16GB System RAM
    epochs = 50
    lr = 2e-4
    
    # Ensure checkpoints directory exists
    os.makedirs('checkpoints', exist_ok=True)
    
    # --- Data Loading ---
    print("Crawling dataset folder structure...")
    train_dataset = SentinelDataset(root_dir=data_dir)
    print(f"Dataset successfully mapped {len(train_dataset)} Image Pairs.")
    
    # pin_memory=False drastically reduces system RAM spikes overhead
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False, 
        drop_last=True
    )
    
    # --- Model & Loss Initialization ---
    model = AttentionUNetDS(in_channels=3, out_channels=3, base_filters=64).to(device)
    criterion = HybridAntiHallucinationLoss(edge_multiplier=5.0).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # AMP GradScaler for leveraging RTX Tensor Cores
    scaler = GradScaler()
    
    # --- Training Loop ---
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        
        # TQDM progress bar
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}/{epochs}")
        
        for step, (sar_img, opt_img) in pbar:
            sar_img = sar_img.to(device)
            opt_img = opt_img.to(device)
            
            # Maximize VRAM efficiency by dropping gradients completely from memory
            optimizer.zero_grad(set_to_none=True)
            
            # Autocast routes matrix multiplications down to bfloat16 natively for Blackwell
            with autocast(dtype=torch.bfloat16):
                preds = model(sar_img)
                loss, l1_loss, ssim_loss = criterion(preds, opt_img)
            
            # Scale gradients and step
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            epoch_loss += loss.item()
            
            # Required Logging Print: Every 20 steps
            if (step + 1) % 20 == 0:
                print(f"\n[Epoch {epoch} | Step {step+1}/{len(train_loader)}] "
                      f"Total Loss: {loss.item():.4f} | "
                      f"Edge-L1: {l1_loss.item():.4f} | "
                      f"MS-SSIM: {ssim_loss.item():.4f}")
                      
        avg_epoch_loss = epoch_loss / len(train_loader)
        print(f"\n--- Epoch {epoch} completed. Average Loss: {avg_epoch_loss:.4f} ---")
        
        # Save model state purely every 5 epochs
        if epoch % 5 == 0:
            ckpt_name = f"checkpoints/model_epoch_{epoch}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'loss': avg_epoch_loss
            }, ckpt_name)
            print(f"Checkpoint strictly saved at: {ckpt_name}")

if __name__ == '__main__':
    main()
