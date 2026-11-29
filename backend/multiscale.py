"""
backend/multiscale.py

DermAI Module 7 – Phase 7.5B: Multi-Scale Feature Extraction
============================================================
Provides deep neural multi-scale feature extraction for dermatological lesion
classification (PAD-UFES-20 six-class task).

Clinical & Architectural Rationale:
- Layer 2 (128 channels, 28x28): Captures high-frequency border contours and fine pigment textures.
- Layer 3 (256 channels, 14x14): Captures intermediate asymmetric structural patterns and color variegation.
- Layer 4 (512 channels, 7x7): Captures high-level macroscopic lesion semantics.
- Adaptive Multi-Scale Pooling & Projection: Fuses 128 + 256 + 512 = 896 dimensions into a 512-d
  regularized bottleneck before 6-class classification.

Technology Stack Compliance:
- Strictly adheres to DermAI project PDF constraints.
- Pure PyTorch (torch.nn) implementation with zero external dependencies.
"""

from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
from torchvision import models


class MultiScaleFeatureNeck(nn.Module):
    """
    Adaptive pooling and projection neck fusing multi-depth feature maps.

    Accepts:
      f2: (B, 128, H2, W2)
      f3: (B, 256, H3, W3)
      f4: (B, 512, H4, W4)
    Pools each to 1x1, concatenates to 896 dimensions, and projects to output_dim (512).
    """

    def __init__(self, in_channels: Tuple[int, int, int] = (128, 256, 512), output_dim: int = 512, dropout: float = 0.2):
        super().__init__()
        self.in_channels = in_channels
        self.total_in = sum(in_channels)
        self.output_dim = output_dim

        self.pool2 = nn.AdaptiveAvgPool2d((1, 1))
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.pool4 = nn.AdaptiveAvgPool2d((1, 1))

        self.projection = nn.Sequential(
            nn.Linear(self.total_in, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )

    def forward(self, f2: torch.Tensor, f3: torch.Tensor, f4: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          fused_concatenated: Raw concatenated vector (B, 896)
          projected: Regularized projection vector (B, output_dim)
        """
        p2 = torch.flatten(self.pool2(f2), 1)
        p3 = torch.flatten(self.pool3(f3), 1)
        p4 = torch.flatten(self.pool4(f4), 1)

        fused = torch.cat([p2, p3, p4], dim=1)
        projected = self.projection(fused)
        return fused, projected


class ResNet18_MultiScale(nn.Module):
    """
    ResNet-18 architecture with multi-scale feature aggregation across layers 2, 3, and 4.
    """

    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        unfreeze_top: bool = True,
        bottleneck_dim: int = 512,
        dropout: float = 0.2,
    ):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        base_model = models.resnet18(weights=weights)

        # Freeze base parameters initially
        for param in base_model.parameters():
            param.requires_grad = False

        self.conv1 = base_model.conv1
        self.bn1 = base_model.bn1
        self.relu = base_model.relu
        self.maxpool = base_model.maxpool

        self.layer1 = base_model.layer1
        self.layer2 = base_model.layer2
        self.layer3 = base_model.layer3
        self.layer4 = base_model.layer4

        # Multi-scale neck and classifier
        self.neck = MultiScaleFeatureNeck(
            in_channels=(128, 256, 512),
            output_dim=bottleneck_dim,
            dropout=dropout,
        )
        self.fc = nn.Linear(bottleneck_dim, num_classes)

        # Trainable flags
        for param in self.neck.parameters():
            param.requires_grad = True
        for param in self.fc.parameters():
            param.requires_grad = True

        if unfreeze_top:
            for param in self.layer3.parameters():
                param.requires_grad = True
            for param in self.layer4.parameters():
                param.requires_grad = True

        self.arch_name = "resnet18_multiscale"
        self.num_classes = num_classes

    def forward_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract intermediate features from layers 2, 3, and 4."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        fused, proj = self.neck(f2, f3, f4)
        return {
            "layer2": f2,
            "layer3": f3,
            "layer4": f4,
            "fused_concat": fused,
            "projected": proj,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, 3, 224, 224)
        Output: (B, 6) classification logits.
        """
        features = self.forward_features(x)
        logits = self.fc(features["projected"])
        return logits
