"""
backend/attention.py

DermAI Module 7 – Phase 7.5A: Modular Attention Mechanisms
==========================================================
Provides standalone, reusable deep learning attention modules:
1. ChannelAttention: Squeeze-and-Excitation / inter-channel dependency modeling
2. SpatialAttention: Inter-spatial feature relationship gating
3. CBAM (Convolutional Block Attention Module): Sequential channel + spatial attention
4. ResNet18_CBAM: ResNet-18 architecture enhanced with CBAM attention before pooling

Academic Reference:
Woo, S., Park, J., Lee, J. Y., & Kweon, I. S. (2018).
CBAM: Convolutional Block Attention Module.
European Conference on Computer Vision (ECCV), pp. 3-19.

Technology Stack Compliance:
- Strictly adheres to DermAI project PDF constraints.
- Pure PyTorch (torch.nn) implementation with zero external dependencies.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
from torchvision import models


class ChannelAttention(nn.Module):
    """
    Channel Attention Module (Woo et al., ECCV 2018).

    Exploits inter-channel relationships of features by producing a 1D channel
    attention map M_c in [0, 1] via both Average-Pooling and Max-Pooling
    followed by a shared Multi-Layer Perceptron (MLP).
    """

    def __init__(self, in_planes: int, ratio: int = 16):
        super().__init__()
        if in_planes <= 0:
            raise ValueError(f"in_planes must be > 0, got {in_planes}")
        if ratio <= 0:
            raise ValueError(f"ratio must be > 0, got {ratio}")

        reduced_planes = max(1, in_planes // ratio)
        self.in_planes = in_planes
        self.reduced_planes = reduced_planes

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # Shared MLP implemented via 1x1 convolutions for tensor efficiency
        self.mlp = nn.Sequential(
            nn.Conv2d(in_planes, reduced_planes, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_planes, in_planes, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def compute_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the channel attention scale weights in [0, 1] of shape (B, C, 1, 1)."""
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, C, H, W)
        Output: (B, C, H, W) scaled by channel attention weights.
        """
        weights = self.compute_weights(x)
        return x * weights


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module (Woo et al., ECCV 2018).

    Exploits inter-spatial relationships of features by producing a 2D spatial
    attention map M_s in [0, 1] via channel-wise average and max pooling
    followed by a standard spatial convolution.
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        if kernel_size % 2 == 0 or kernel_size < 3:
            raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size}")

        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def compute_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the 2D spatial attention weights in [0, 1] of shape (B, 1, H, W)."""
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(combined))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, C, H, W)
        Output: (B, C, H, W) scaled by spatial attention weights.
        """
        weights = self.compute_weights(x)
        return x * weights


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (Woo et al., ECCV 2018).

    Combines Channel Attention and Spatial Attention in series:
      F'  = M_c(F) * F
      F'' = M_s(F') * F'
      Output = F'' + F (if use_residual=True)
    """

    def __init__(
        self,
        in_planes: int,
        ratio: int = 16,
        kernel_size: int = 7,
        use_residual: bool = True,
    ):
        super().__init__()
        self.in_planes = in_planes
        self.use_residual = use_residual

        self.ca = ChannelAttention(in_planes, ratio=ratio)
        self.sa = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, C, H, W)
        Output: (B, C, H, W) with channel and spatial attention applied.
        """
        identity = x
        out = self.ca(x)
        out = self.sa(out)
        if self.use_residual:
            out = out + identity
        return out

    def get_attention_maps(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract both intermediate channel weights (B, C, 1, 1) and
        spatial weights (B, 1, H, W) for visual inspection / explainability.
        """
        chan_weights = self.ca.compute_weights(x)
        x_chan = x * chan_weights
        spatial_weights = self.sa.compute_weights(x_chan)
        return chan_weights, spatial_weights


class ResNet18_CBAM(nn.Module):
    """
    ResNet-18 augmented with CBAM Attention.

    Architecture Structure:
    1. Standard ResNet-18 convolutional backbone (conv1 through layer4).
    2. CBAM attention module operating on the final 512-channel feature map.
    3. Global Average Pooling -> 512-dimensional vector.
    4. 6-Class Linear Classifier Head (ACK, BCC, MEL, NEV, SCC, SEK).
    """

    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        unfreeze_top: bool = True,
        cbam_ratio: int = 16,
        cbam_kernel_size: int = 7,
    ):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        base_model = models.resnet18(weights=weights)

        # Freeze all base parameters initially
        for param in base_model.parameters():
            param.requires_grad = False

        # Stem & Residual layers
        self.conv1 = base_model.conv1
        self.bn1 = base_model.bn1
        self.relu = base_model.relu
        self.maxpool = base_model.maxpool

        self.layer1 = base_model.layer1
        self.layer2 = base_model.layer2
        self.layer3 = base_model.layer3
        self.layer4 = base_model.layer4

        # CBAM Attention block operating on 512-d feature maps of layer4
        self.cbam = CBAM(
            in_planes=512,
            ratio=cbam_ratio,
            kernel_size=cbam_kernel_size,
            use_residual=True,
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

        # Ensure CBAM and FC parameters are trainable
        for param in self.cbam.parameters():
            param.requires_grad = True
        for param in self.fc.parameters():
            param.requires_grad = True

        # Unfreeze layer4 if unfreeze_top is set
        if unfreeze_top:
            for param in self.layer4.parameters():
                param.requires_grad = True

        # Metadata tags
        self.arch_name = "resnet18_cbam"
        self.num_classes = num_classes

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through feature layers, returning (layer4_out, cbam_out)."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        layer4_out = self.layer4(x)
        cbam_out = self.cbam(layer4_out)
        return layer4_out, cbam_out

    def get_spatial_attention_map(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract the 2D spatial attention weight map of shape (B, 1, H_feat, W_feat)
        produced by the internal CBAM module on input tensor x.
        Weights are strictly bounded in [0.0, 1.0].
        """
        layer4_out, _ = self.forward_features(x)
        _, spatial_weights = self.cbam.get_attention_maps(layer4_out)
        return spatial_weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, 3, 224, 224)
        Output: (B, 6) classification logits.
        """
        _, cbam_out = self.forward_features(x)
        pooled = self.avgpool(cbam_out)
        flat = torch.flatten(pooled, 1)
        logits = self.fc(flat)
        return logits

