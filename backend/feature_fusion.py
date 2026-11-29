"""
backend/feature_fusion.py

DermAI Module 7 – Phase 7.5C: Lightweight Feature Fusion
========================================================
Provides dual-branch deep convolutional feature fusion for dermatological
lesion classification (PAD-UFES-20 six-class task).

Architectural Structure:
- Branch A (ResNet-18): Extracts residual representations (512-dim pooled).
- Branch B (MobileNetV2): Extracts inverted-residual depthwise representations (1280-dim pooled).
- Projections: Maps both representations to a common D=256 bottleneck.
- Gated Feature Fusion: Computes adaptive attention weights [alpha_res, alpha_mob]
  via softmax gating to balance complementary visual representations.
- Classification Head: Multi-class linear layer producing 6-class diagnostic logits.

Technology Stack Compliance:
- Strictly adheres to DermAI project PDF constraints.
- Pure PyTorch (torch.nn) implementation with zero external dependencies.
"""

from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
from torchvision import models


class GatedFeatureFusionBlock(nn.Module):
    """
    Adaptive gating block that learns input-dependent weighting between two feature streams.
    """

    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.feature_dim = feature_dim
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * feature_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // 2, 2),
            nn.Softmax(dim=1),
        )

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Input:
          feat_a: (B, D)
          feat_b: (B, D)
        Returns:
          fused: (B, 2*D) gated and concatenated feature representation.
          weights: (B, 2) softmax gating weights for branch A and branch B.
        """
        cat_features = torch.cat([feat_a, feat_b], dim=1)
        weights = self.gate_mlp(cat_features)
        alpha = weights[:, 0:1]
        beta = weights[:, 1:2]

        weighted_a = alpha * feat_a
        weighted_b = beta * feat_b
        fused = torch.cat([weighted_a, weighted_b], dim=1)
        return fused, weights


class FusionResNetMobileNet(nn.Module):
    """
    Dual-branch CNN feature fusion architecture combining ResNet-18 and MobileNetV2.
    """

    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        unfreeze_top: bool = True,
        projected_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.projected_dim = projected_dim

        # Branch A: ResNet-18
        res_weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        res_base = models.resnet18(weights=res_weights)
        for param in res_base.parameters():
            param.requires_grad = False

        self.branch_resnet = nn.Module()
        self.branch_resnet.conv1 = res_base.conv1
        self.branch_resnet.bn1 = res_base.bn1
        self.branch_resnet.relu = res_base.relu
        self.branch_resnet.maxpool = res_base.maxpool
        self.branch_resnet.layer1 = res_base.layer1
        self.branch_resnet.layer2 = res_base.layer2
        self.branch_resnet.layer3 = res_base.layer3
        self.branch_resnet.layer4 = res_base.layer4
        self.branch_resnet.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Branch B: MobileNetV2
        mob_weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        mob_base = models.mobilenet_v2(weights=mob_weights)
        for param in mob_base.parameters():
            param.requires_grad = False

        self.branch_mobilenet = nn.Module()
        self.branch_mobilenet.features = mob_base.features
        self.branch_mobilenet.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Projections to common dimension D
        self.proj_resnet = nn.Sequential(
            nn.Linear(512, projected_dim),
            nn.LayerNorm(projected_dim),
            nn.ReLU(inplace=True),
        )
        self.proj_mobilenet = nn.Sequential(
            nn.Linear(1280, projected_dim),
            nn.LayerNorm(projected_dim),
            nn.ReLU(inplace=True),
        )

        # Gated fusion block
        self.fusion = GatedFeatureFusionBlock(feature_dim=projected_dim)

        # 6-Class classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(2 * projected_dim, num_classes),
        )

        # Set requires_grad flags for head, fusion, projections
        for p in self.proj_resnet.parameters():
            p.requires_grad = True
        for p in self.proj_mobilenet.parameters():
            p.requires_grad = True
        for p in self.fusion.parameters():
            p.requires_grad = True
        for p in self.classifier.parameters():
            p.requires_grad = True

        if unfreeze_top:
            for p in self.branch_resnet.layer4.parameters():
                p.requires_grad = True
            for p in self.branch_mobilenet.features[17:].parameters():
                p.requires_grad = True

        self.arch_name = "fusion_resnet_mobilenet"
        self.num_classes = num_classes

    def forward_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass through both branches, projections, and gating block."""
        # Branch A forward
        xr = self.branch_resnet.conv1(x)
        xr = self.branch_resnet.bn1(xr)
        xr = self.branch_resnet.relu(xr)
        xr = self.branch_resnet.maxpool(xr)
        xr = self.branch_resnet.layer1(xr)
        xr = self.branch_resnet.layer2(xr)
        xr = self.branch_resnet.layer3(xr)
        xr = self.branch_resnet.layer4(xr)
        pooled_res = torch.flatten(self.branch_resnet.avgpool(xr), 1)
        proj_res = self.proj_resnet(pooled_res)

        # Branch B forward
        xm = self.branch_mobilenet.features(x)
        pooled_mob = torch.flatten(self.branch_mobilenet.avgpool(xm), 1)
        proj_mob = self.proj_mobilenet(pooled_mob)

        # Gated fusion
        fused, gate_weights = self.fusion(proj_res, proj_mob)

        return {
            "resnet_pooled": pooled_res,
            "mobilenet_pooled": pooled_mob,
            "resnet_projected": proj_res,
            "mobilenet_projected": proj_mob,
            "fused": fused,
            "gate_weights": gate_weights,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, 3, 224, 224)
        Output: (B, 6) classification logits.
        """
        feat_dict = self.forward_features(x)
        logits = self.classifier(feat_dict["fused"])
        return logits

