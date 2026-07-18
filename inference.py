import torch
from torchvision import transforms
from PIL import Image
from model import AttentionUNetDS
import argparse
import os

def main():
    parser = argparse.ArgumentParser(description="Run SAR to Optical translation")
    parser.add_argument('--input', type=str, required=True, help='Path to input SAR image')
    parser.add_argument('--output', type=str, default='output.png', help='Path to save output Optical image')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/model_epoch_50.pth', help='Path to trained model checkpoint')
    args = parser.parse_args()

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running inference on: {device}")

    # Load Model
    model = AttentionUNetDS(in_channels=3, out_channels=3, base_filters=32)
    
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found at {args.checkpoint}. Please train the model first.")
        
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Prepare Image
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    sar_img = Image.open(args.input).convert('RGB')
    input_tensor = transform(sar_img).unsqueeze(0).to(device) # Add batch dimension

    # Inference
    with torch.no_grad():
        output_tensor = model(input_tensor)
        
    # Un-normalize from [-1, 1] back to [0, 1]
    output_tensor = (output_tensor.squeeze(0) * 0.5) + 0.5
    output_tensor = torch.clamp(output_tensor, 0, 1)

    # Save Image
    output_pil = transforms.ToPILImage()(output_tensor.cpu())
    output_pil.save(args.output)
    print(f"Translation complete! Saved to {args.output}")

if __name__ == '__main__':
    main()
