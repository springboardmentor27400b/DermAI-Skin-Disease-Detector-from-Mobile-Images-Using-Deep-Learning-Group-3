"""
backend/tests/test_multiscale.py

Unit tests for DermAI Multi-Scale Feature Extraction (Module 7 – Phase 7.5B).
Tests:
1. MultiScaleFeatureNeck adaptive pooling, concatenation (896-d), and projection (512-d).
2. ResNet18_MultiScale creation with pretrained=False (safe for CPU memory).
3. 6-class output contract on (B, 3, 224, 224) input tensor.
4. Extraction of intermediate feature maps (layers 2, 3, 4).
5. Gradient flow through multi-scale neck and residual blocks.
6. Model factory registration and normalization aliases.
7. Model metadata inspection.
8. Parameter-group separation (unfrozen layers 3 and 4 vs neck + head).
9. Grad-CAM target layer resolution (model.layer4).
10. Preservation of baseline ResNet-18 and ResNet-18 CBAM.
"""

import pytest
import torch
import torch.nn as nn

from multiscale import (
    MultiScaleFeatureNeck,
    ResNet18_MultiScale,
)
from model_factory import (
    SUPPORTED_ARCHITECTURES,
    create_model,
    get_model_metadata,
    get_target_gradcam_layer,
    get_trainable_param_groups,
    normalize_arch_name,
)


class TestMultiScaleNeck:
    def test_neck_pooling_concatenation_and_projection(self):
        neck = MultiScaleFeatureNeck(in_channels=(128, 256, 512), output_dim=512)
        f2 = torch.randn(2, 128, 28, 28)
        f3 = torch.randn(2, 256, 14, 14)
        f4 = torch.randn(2, 512, 7, 7)

        fused, proj = neck(f2, f3, f4)
        assert fused.shape == (2, 896)
        assert proj.shape == (2, 512)
        assert not torch.isnan(proj).any()

    def test_neck_gradient_flow(self):
        neck = MultiScaleFeatureNeck(in_channels=(128, 256, 512), output_dim=512)
        f2 = torch.randn(2, 128, 28, 28, requires_grad=True)
        f3 = torch.randn(2, 256, 14, 14, requires_grad=True)
        f4 = torch.randn(2, 512, 7, 7, requires_grad=True)

        _, proj = neck(f2, f3, f4)
        loss = proj.sum()
        loss.backward()

        assert f2.grad is not None and not torch.isnan(f2.grad).any()
        assert f3.grad is not None and not torch.isnan(f3.grad).any()
        assert f4.grad is not None and not torch.isnan(f4.grad).any()


class TestResNet18MultiScaleArchitecture:
    def test_multiscale_model_creation_and_forward(self):
        model = ResNet18_MultiScale(num_classes=6, pretrained=False, unfreeze_top=True)
        assert isinstance(model, nn.Module)
        assert model.arch_name == "resnet18_multiscale"
        assert model.num_classes == 6

        dummy_input = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            logits = model(dummy_input)

        assert logits.shape == (2, 6)
        assert not torch.isnan(logits).any()

    def test_multiscale_forward_features(self):
        model = ResNet18_MultiScale(num_classes=6, pretrained=False)
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            feat_dict = model.forward_features(dummy_input)

        assert feat_dict["layer2"].shape == (1, 128, 28, 28)
        assert feat_dict["layer3"].shape == (1, 256, 14, 14)
        assert feat_dict["layer4"].shape == (1, 512, 7, 7)
        assert feat_dict["fused_concat"].shape == (1, 896)
        assert feat_dict["projected"].shape == (1, 512)

    def test_multiscale_end_to_end_gradient_flow(self):
        model = ResNet18_MultiScale(num_classes=6, pretrained=False, unfreeze_top=True)
        dummy_input = torch.randn(2, 3, 224, 224)
        logits = model(dummy_input)
        loss = logits.sum()
        loss.backward()

        # Check gradients exist on trainable layers
        assert model.fc.weight.grad is not None
        assert model.neck.projection[0].weight.grad is not None
        assert model.layer4[1].conv2.weight.grad is not None
        assert model.layer3[1].conv2.weight.grad is not None


class TestModelFactoryMultiScaleIntegration:
    def test_supported_architectures_contains_multiscale(self):
        assert "resnet18_multiscale" in SUPPORTED_ARCHITECTURES

    def test_normalize_arch_name_multiscale_aliases(self):
        assert normalize_arch_name("resnet18_multiscale") == "resnet18_multiscale"
        assert normalize_arch_name("ResNet18-MultiScale") == "resnet18_multiscale"
        assert normalize_arch_name("resnetmultiscale") == "resnet18_multiscale"
        assert normalize_arch_name("multiscale") == "resnet18_multiscale"

    def test_get_model_metadata_multiscale(self):
        meta = get_model_metadata("resnet18_multiscale")
        assert meta["name"] == "ResNet-18 Multi-Scale"
        assert meta["arch_id"] == "resnet18_multiscale"
        assert meta["feature_channels"] == 512
        assert meta["target_layer_name"] == "layer4"
        assert "multi-scale" in meta["description"].lower()

    def test_create_model_factory_multiscale(self):
        model = create_model(arch="resnet18_multiscale", num_classes=6, pretrained=False, unfreeze_top=True)
        assert isinstance(model, ResNet18_MultiScale)
        assert model.arch_name == "resnet18_multiscale"

        # Check requires_grad flags
        assert all(p.requires_grad for p in model.fc.parameters())
        assert all(p.requires_grad for p in model.neck.parameters())
        assert all(p.requires_grad for p in model.layer4.parameters())
        assert all(p.requires_grad for p in model.layer3.parameters())
        assert all(not p.requires_grad for p in model.layer1.parameters())

    def test_parameter_groups_separation_multiscale(self):
        model = create_model(arch="resnet18_multiscale", num_classes=6, pretrained=False, unfreeze_top=True)
        groups = get_trainable_param_groups(model, arch="resnet18_multiscale", base_lr=0.0005, top_lr_ratio=0.2)

        assert len(groups) == 2
        # Group 0: layer3 + layer4 params at base_lr * 0.2 = 0.0001
        assert groups[0]["lr"] == 0.0001
        # Group 1: neck + fc head at base_lr = 0.0005
        assert groups[1]["lr"] == 0.0005

        trainable_in_groups = sum(len(g["params"]) for g in groups)
        trainable_in_model = sum(1 for p in model.parameters() if p.requires_grad)
        assert trainable_in_groups == trainable_in_model

    def test_gradcam_target_layer_multiscale(self):
        model = create_model(arch="resnet18_multiscale", num_classes=6, pretrained=False)
        target = get_target_gradcam_layer(model, arch="resnet18_multiscale")
        assert target is model.layer4

    def test_existing_models_preserved(self):
        model_res18 = create_model(arch="resnet18", num_classes=6, pretrained=False)
        assert model_res18.arch_name == "resnet18"
        assert not hasattr(model_res18, "neck")

        model_cbam = create_model(arch="resnet18_cbam", num_classes=6, pretrained=False)
        assert model_cbam.arch_name == "resnet18_cbam"
        assert hasattr(model_cbam, "cbam")

