import torch
import torch.nn as nn

class DepthwiseSeparableConv(nn.Module):
    """
    A lightweight alternative to standard convolutions.
    Uses groups=in_channels for spatial feature extraction, 
    followed by 1x1 conv for channel combination.
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, 
                                   padding=1, stride=stride, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(in_channels, out_channels)
        self.conv2 = DepthwiseSeparableConv(out_channels, out_channels)

    def forward(self, x):
        return self.conv2(self.conv1(x))

class UpConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = DepthwiseSeparableConv(in_channels, out_channels)

    def forward(self, x):
        return self.conv(self.up(x))

class AttentionBlock(nn.Module):
    """ Attention mechanism to filter out irrelevant spatial activations """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class AttentionUNetDS(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, base_filters=32):
        super().__init__()
        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Encoder
        self.Conv1 = ConvBlock(in_channels, base_filters)
        self.Conv2 = ConvBlock(base_filters, base_filters*2)
        self.Conv3 = ConvBlock(base_filters*2, base_filters*4)
        self.Conv4 = ConvBlock(base_filters*4, base_filters*8)
        self.Conv5 = ConvBlock(base_filters*8, base_filters*16)
        
        # Decoder with Attention
        self.Up5 = UpConv(base_filters*16, base_filters*8)
        self.Att5 = AttentionBlock(F_g=base_filters*8, F_l=base_filters*8, F_int=base_filters*4)
        self.Up_conv5 = ConvBlock(base_filters*16, base_filters*8)
        
        self.Up4 = UpConv(base_filters*8, base_filters*4)
        self.Att4 = AttentionBlock(F_g=base_filters*4, F_l=base_filters*4, F_int=base_filters*2)
        self.Up_conv4 = ConvBlock(base_filters*8, base_filters*4)
        
        self.Up3 = UpConv(base_filters*4, base_filters*2)
        self.Att3 = AttentionBlock(F_g=base_filters*2, F_l=base_filters*2, F_int=base_filters)
        self.Up_conv3 = ConvBlock(base_filters*4, base_filters*2)
        
        self.Up2 = UpConv(base_filters*2, base_filters)
        self.Att2 = AttentionBlock(F_g=base_filters, F_l=base_filters, F_int=base_filters//2)
        self.Up_conv2 = ConvBlock(base_filters*2, base_filters)
        
        self.Conv_1x1 = nn.Conv2d(base_filters, out_channels, kernel_size=1)
        self.Tanh = nn.Tanh() # Confines output strictly to [-1, 1] matching dataset config

    def forward(self, x):
        e1 = self.Conv1(x)
        e2 = self.Conv2(self.Maxpool(e1))
        e3 = self.Conv3(self.Maxpool(e2))
        e4 = self.Conv4(self.Maxpool(e3))
        e5 = self.Conv5(self.Maxpool(e4))
        
        d5 = self.Up5(e5)
        x4 = self.Att5(g=d5, x=e4)
        d5 = self.Up_conv5(torch.cat((x4, d5), dim=1))
        
        d4 = self.Up4(d5)
        x3 = self.Att4(g=d4, x=e3)
        d4 = self.Up_conv4(torch.cat((x3, d4), dim=1))
        
        d3 = self.Up3(d4)
        x2 = self.Att3(g=d3, x=e2)
        d3 = self.Up_conv3(torch.cat((x2, d3), dim=1))
        
        d2 = self.Up2(d3)
        x1 = self.Att2(g=d2, x=e1)
        d2 = self.Up_conv2(torch.cat((x1, d2), dim=1))
        
        return self.Tanh(self.Conv_1x1(d2))
