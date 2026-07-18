import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure
from torchvision.models import vgg16, VGG16_Weights

class SobelOperator(nn.Module):
    """ Extracts structural edges dynamically """
    def __init__(self):
        super().__init__()
        kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        
        # Repeat kernel across 3 input channels to apply per-channel
        self.register_buffer('weight_x', kernel_x.repeat(3, 1, 1, 1))
        self.register_buffer('weight_y', kernel_y.repeat(3, 1, 1, 1))
        
    def forward(self, x):
        # Apply filters independently via groups=3
        gx = F.conv2d(x, self.weight_x, padding=1, groups=3)
        gy = F.conv2d(x, self.weight_y, padding=1, groups=3)
        
        # Calculate Edge Magnitude and flatten over the 3 channels
        magnitude = torch.sqrt(gx**2 + gy**2 + 1e-6)
        mag_max, _ = torch.max(magnitude, dim=1, keepdim=True)
        return mag_max

class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        # Load pre-trained VGG16 features
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        # Extract features from the first few layers (relu1_2, relu2_2, relu3_3)
        self.slice1 = nn.Sequential()
        self.slice2 = nn.Sequential()
        self.slice3 = nn.Sequential()
        for x in range(4):
            self.slice1.add_module(str(x), vgg[x])
        for x in range(4, 9):
            self.slice2.add_module(str(x), vgg[x])
        for x in range(9, 16):
            self.slice3.add_module(str(x), vgg[x])
        
        # Freeze VGG parameters
        for param in self.parameters():
            param.requires_grad = False
            
        # VGG expects ImageNet normalization. Our inputs are [-1, 1], so we map to [0, 1] then normalize
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        # Convert from [-1, 1] to [0, 1]
        x = (x + 1.0) / 2.0
        x = (x - self.mean) / self.std
        
        h1 = self.slice1(x)
        h2 = self.slice2(h1)
        h3 = self.slice3(h2)
        return [h1, h2, h3]

class HybridAntiHallucinationLoss(nn.Module):
    def __init__(self, edge_multiplier=5.0, edge_threshold=0.2):
        super().__init__()
        self.sobel = SobelOperator()
        # Data range is 2.0 because target data is normalized between [-1.0, 1.0]
        self.ms_ssim = MultiScaleStructuralSimilarityIndexMeasure(data_range=2.0)
        self.vgg_loss = VGGPerceptualLoss()
        self.edge_multiplier = edge_multiplier
        self.edge_threshold = edge_threshold
        
    def forward(self, pred, target):
        # MS-SSIM requires FP32 context (AMP casts to float16, which destabilizes MS-SSIM maths)
        pred_f32 = pred.float()
        target_f32 = target.float()
        
        # 1. Calculate the Edge Mask on Ground Truth Target
        edges = self.sobel(target_f32)
        b, _, h, w = edges.shape
        
        # Normalize edges to [0, 1] dynamically per image inside the batch
        edges_flat = edges.view(b, -1)
        edges_norm = edges / (edges_flat.max(dim=1)[0].view(b, 1, 1, 1) + 1e-6)
        
        # Create mask: 1 at structural edges, 0 elsewhere
        edge_mask = (edges_norm > self.edge_threshold).float()
        
        # 2. Edge-Weighted L1 Loss
        # Base weight is 1.0; at structural edges it becomes (1.0 + 4.0) = 5.0
        weight_map = 1.0 + (self.edge_multiplier - 1.0) * edge_mask
        
        l1_pixelwise = torch.abs(pred_f32 - target_f32).mean(dim=1, keepdim=True)
        weighted_l1_loss = (l1_pixelwise * weight_map).mean()
        
        # 3. MS-SSIM Loss
        ms_ssim_val = self.ms_ssim(pred_f32, target_f32)
        ms_ssim_loss = 1.0 - ms_ssim_val
        
        # 4. VGG Perceptual Loss
        vgg_pred = self.vgg_loss(pred_f32)
        vgg_target = self.vgg_loss(target_f32)
        perceptual_loss = 0.0
        for p, t in zip(vgg_pred, vgg_target):
            perceptual_loss += F.l1_loss(p, t)
        
        # Combine Loss (Perceptual loss receives a 0.1 weight to balance against L1)
        total_loss = weighted_l1_loss + ms_ssim_loss + (0.1 * perceptual_loss)
        
        return total_loss, weighted_l1_loss, ms_ssim_loss
