"""
backend/tests/test_feature_fusion.py

Unit tests for DermAI Lightweight Feature Fusion (Module 7 – Phase 7.5C).
Tests:
1. GatedFeatureFusionBlock output shape (B, 2*D) and softmax gate weights sum to 1.0.
2. FusionResNetMobileNet instantiation with pretrained=False.
3. 6-class output contract on (B, 3, 224, 224) input tensor.
4. Dual-branch forward_features extraction and dimensions.
5. End-to-end gradient flow through both ResNet and MobileNet branches.
6. Model factory registration and normalization aliases.
7. Model metadata inspection.
8. Parameter-group separation (unfrozen branch layers vs projection + fusion + head).
9. Grad-CAM target layer resolution.
10. Preservation of all original architectures.
"""

import math
import pytest
import torch
import torch.nn as nn

from feature_fusion import (
    GatedFeatureFusionBlock,
    FusionResNetMobileNet,
)
from model_factory import (
    SUPPORTED_ARCHITECTURES,
    create_model,
    get_model_metadata,
    get_target_gradcam_layer,
    get_trainable_param_groups,
    normalize_arch_name,
)


class TestGatedFeatureFusionBlock:
    def test_fusion_block_shape_and_softmax_weights(self):
        block = GatedFeatureFusionBlock(feature_dim=256)
        fa = torch.randn(2, 256)
        fb = torch.randn(2, 256)

        fused, weights = block(fa, fb)
        assert fused.shape == (2, 512)
        assert weights.shape == (2, 2)
        assert not torch.isnan(fused).any()

        # Gate weights sum to 1.0 per row
        row_sums = weights.sum(dim=1)
        assert torch.allclose(row_sums, torch.ones(2), atol=1e-5)
        # Weights bounded in [0, 1]
        assert torch.all(weights >= 0.0) and torch.all(weights <= 1.0)

    def test_fusion_block_gradient_flow(self):
        block = GatedFeatureFusionBlock(feature_dim=128)
        fa = torch.randn(2, 128, requires_grad=True)
        fb = torch.randn(2, 128, requires_grad=True)

        fused, _ = block(fa, fb)
        loss = fused.sum()
        loss.backward()

        assert fa.grad is not None and not torch.isnan(fa.grad).any()
        assert fb.grad is not None and not torch.isnan(fb.grad).any()


class TestFusionResNetMobileNetArchitecture:
    def test_model_creation_and_forward(self):
        model = FusionResNetMobileNet(num_classes=6, pretrained=False, unfreeze_top=True)
        assert isinstance(model, nn.Module)
        assert model.arch_name == "fusion_resnet_mobilenet"
        assert model.num_classes == 6

        dummy_input = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            logits = model(dummy_input)

        assert logits.shape == (2, 6)
        assert not torch.isnan(logits).any()

    def test_dual_branch_forward_features(self):
        model = FusionResNetMobileNet(num_classes=6, pretrained=False)
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            feats = model.forward_features(dummy_input)

        assert feats["resnet_pooled"].shape == (1, 512)
        assert feats["mobilenet_pooled"].shape == (1, 1280)
        assert feats["resnet_projected"].shape == (1, 256)
        assert feats["mobilenet_projected"].shape == (1, 256)
        assert feats["fused"].shape == (1, 512)
        assert feats["gate_weights"].shape == (1, 2)

    def test_dual_branch_end_to_end_gradient_flow(self):
        model = FusionResNetMobileNet(num_classes=6, pretrained=False, unfreeze_top=True)
        dummy_input = torch.randn(2, 3, 224, 224)
        logits = model(dummy_input)
        loss = logits.sum()
        loss.backward()

        # Check gradients flow into classifier and fusion
        assert model.classifier[1].weight.grad is not None
        assert model.fusion.gate_mlp[0].weight.grad is not None
        # Check gradients flow into both ResNet and MobileNet unfrozen branches
        assert model.branch_resnet.layer4[1].conv2.weight.grad is not None
        assert model.branch_mobilenet.features[18][0].weight.grad is not None


class TestModelFactoryFusionIntegration:
    def test_supported_architectures_contains_fusion(self):
        assert "fusion_resnet_mobilenet" in SUPPORTED_ARCHITECTURES

    def test_normalize_arch_name_fusion_aliases(self):
        assert normalize_arch_name("fusion_resnet_mobilenet") == "fusion_resnet_mobilenet"
        assert normalize_arch_name("FusionResNetMobileNet") == "fusion_resnet_mobilenet"
        assert normalize_arch_name("resnet_mobilenet_fusion") == "fusion_resnet_mobilenet"
        assert normalize_arch_name("dual_cnn_fusion") == "fusion_resnet_mobilenet"
        assert normalize_arch_name("fusion_cnn") == "fusion_resnet_mobilenet"

    def test_get_model_metadata_fusion(self):
        meta = get_model_metadata("fusion_resnet_mobilenet")
        assert meta["name"] == "ResNet-18 + MobileNetV2 Dual Fusion"
        assert meta["arch_id"] == "fusion_resnet_mobilenet"
        assert meta["feature_channels"] == 512
        assert meta["target_layer_name"] == "branch_resnet.layer4"

    def test_create_model_factory_fusion(self):
        model = create_model(arch="fusion_resnet_mobilenet", num_classes=6, pretrained=False, unfreeze_top=True)
        assert isinstance(model, FusionResNetMobileNet)
        assert model.arch_name == "fusion_resnet_mobilenet"

        # Check requires_grad flags
        assert all(p.requires_grad for p in model.classifier.parameters())
        assert all(p.requires_grad for p in model.fusion.parameters())
        assert all(p.requires_grad for p in model.proj_resnet.parameters())
        assert all(p.requires_grad for p in model.proj_mobilenet.parameters())
        assert all(p.requires_grad for p in model.branch_resnet.layer4.parameters())
        assert all(p.requires_grad for p in model.branch_mobilenet.features[17:].parameters())
        # Base layers should be frozen
        assert all(not p.requires_grad for p in model.branch_resnet.layer1.parameters())
        assert all(not p.requires_grad for p in model.branch_mobilenet.features[:10].parameters())

    def test_parameter_groups_separation_fusion(self):
        model = create_model(arch="fusion_resnet_mobilenet", num_classes=6, pretrained=False, unfreeze_top=True)
        groups = get_trainable_param_groups(model, arch="fusion_resnet_mobilenet", base_lr=0.0005, top_lr_ratio=0.2)

        assert len(groups) == 2
        # Group 0: unfrozen top branch parameters at base_lr * 0.2 = 0.0001
        assert groups[0]["lr"] == 0.0001
        # Group 1: projection + fusion + classifier head at base_lr = 0.0005
        assert groups[1]["lr"] == 0.0005

        trainable_in_groups = sum(len(g["params"]) for g in groups)
        trainable_in_model = sum(1 for p in model.parameters() if p.requires_grad)
        assert trainable_in_groups == trainable_in_model

    def test_gradcam_target_layer_fusion(self):
        model = create_model(arch="fusion_resnet_mobilenet", num_classes=6, pretrained=False)
        target = get_target_gradcam_layer(model, arch="fusion_resnet_mobilenet")
        assert target is model.branch_resnet.layer4

    def test_previous_models_preserved(self):
        model_res18 = create_model(arch="resnet18", num_classes=6, pretrained=False)
        assert model_res18.arch_name == "resnet18"

        model_mob = create_model(arch="mobilenet_v2", num_classes=6, pretrained=False)
        assert model_mob.arch_name == "mobilenet_v2"

        model_ms = create_model(arch="resnet18_multiscale", num_classes=6, pretrained=False)
        assert model_ms.arch_name == "resnet18_multiscale"

