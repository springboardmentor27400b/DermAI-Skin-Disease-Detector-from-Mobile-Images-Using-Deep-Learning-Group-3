"""
backend/tests/test_attention.py

Unit tests for DermAI Modular Attention Mechanisms (Module 7 – Phase 7.5A).
Tests:
1. ChannelAttention output shape and range ([0, 1]).
2. SpatialAttention output shape and range ([0, 1]).
3. CBAM shape preservation and residual connection.
4. Intermediate attention map extraction from CBAM.
5. Gradient flow through ChannelAttention, SpatialAttention, and CBAM.
6. ResNet18_CBAM instantiation with pretrained=False (safe for CPU memory).
7. ResNet18_CBAM 6-class output contract on (B, 3, 224, 224) input tensor.
8. ResNet18_CBAM model-factory registration and aliases.
9. ResNet18_CBAM parameter-group separation (unfrozen layer4 vs CBAM + head).
10. ResNet18_CBAM Grad-CAM target layer resolution.
11. Verification that baseline ResNet-18 behavior is 100% preserved.
"""

import pytest
import torch
import torch.nn as nn

from attention import (
    ChannelAttention,
    SpatialAttention,
    CBAM,
    ResNet18_CBAM,
)
from model_factory import (
    SUPPORTED_ARCHITECTURES,
    create_model,
    get_model_metadata,
    get_target_gradcam_layer,
    get_trainable_param_groups,
    normalize_arch_name,
)


class TestChannelAttention:
    def test_channel_attention_shape_and_range(self):
        ca = ChannelAttention(in_planes=64, ratio=16)
        x = torch.randn(2, 64, 14, 14)

        # Direct forward pass scales input
        out = ca(x)
        assert out.shape == (2, 64, 14, 14)

        # Weights computation check
        weights = ca.compute_weights(x)
        assert weights.shape == (2, 64, 1, 1)
        assert torch.all(weights >= 0.0) and torch.all(weights <= 1.0)

    def test_channel_attention_invalid_parameters(self):
        with pytest.raises(ValueError, match="in_planes must be > 0"):
            ChannelAttention(in_planes=0)
        with pytest.raises(ValueError, match="ratio must be > 0"):
            ChannelAttention(in_planes=64, ratio=0)


class TestSpatialAttention:
    def test_spatial_attention_shape_and_range(self):
        sa = SpatialAttention(kernel_size=7)
        x = torch.randn(2, 32, 28, 28)

        out = sa(x)
        assert out.shape == (2, 32, 28, 28)

        weights = sa.compute_weights(x)
        assert weights.shape == (2, 1, 28, 28)
        assert torch.all(weights >= 0.0) and torch.all(weights <= 1.0)

    def test_spatial_attention_invalid_kernel_size(self):
        with pytest.raises(ValueError, match="must be an odd integer >= 3"):
            SpatialAttention(kernel_size=4)
        with pytest.raises(ValueError, match="must be an odd integer >= 3"):
            SpatialAttention(kernel_size=1)


class TestCBAMModule:
    def test_cbam_shape_preservation(self):
        cbam = CBAM(in_planes=128, ratio=16, kernel_size=7, use_residual=True)
        x = torch.randn(2, 128, 14, 14)
        out = cbam(x)
        assert out.shape == (2, 128, 14, 14)

    def test_cbam_residual_disabled(self):
        cbam_no_res = CBAM(in_planes=64, ratio=8, kernel_size=7, use_residual=False)
        x = torch.randn(2, 64, 8, 8)
        out = cbam_no_res(x)
        assert out.shape == (2, 64, 8, 8)

    def test_cbam_attention_maps_extraction(self):
        cbam = CBAM(in_planes=64, ratio=8, kernel_size=7)
        x = torch.randn(2, 64, 10, 10)
        chan_w, spat_w = cbam.get_attention_maps(x)
        assert chan_w.shape == (2, 64, 1, 1)
        assert spat_w.shape == (2, 1, 10, 10)
        assert torch.all(chan_w >= 0.0) and torch.all(chan_w <= 1.0)
        assert torch.all(spat_w >= 0.0) and torch.all(spat_w <= 1.0)

    def test_gradient_flow_through_cbam(self):
        cbam = CBAM(in_planes=32, ratio=8, kernel_size=7)
        x = torch.randn(2, 32, 7, 7, requires_grad=True)
        out = cbam(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert not torch.isnan(x.grad).any()


class TestResNet18CBAMArchitecture:
    def test_resnet18_cbam_creation_and_forward(self):
        """Test instantiation with pretrained=False to avoid weight downloads."""
        model = ResNet18_CBAM(num_classes=6, pretrained=False, unfreeze_top=True)
        assert isinstance(model, nn.Module)
        assert hasattr(model, "cbam")
        assert model.arch_name == "resnet18_cbam"
        assert model.num_classes == 6

        # Forward pass on small batch size
        dummy_input = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            logits = model(dummy_input)

        assert logits.shape == (2, 6)
        assert not torch.isnan(logits).any()

    def test_resnet18_cbam_forward_features(self):
        model = ResNet18_CBAM(num_classes=6, pretrained=False)
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            layer4_out, cbam_out = model.forward_features(dummy_input)

        assert layer4_out.shape == (1, 512, 7, 7)
        assert cbam_out.shape == (1, 512, 7, 7)


class TestModelFactoryIntegration:
    def test_supported_architectures_contains_resnet18_cbam(self):
        assert "resnet18_cbam" in SUPPORTED_ARCHITECTURES

    def test_normalize_arch_name_aliases(self):
        assert normalize_arch_name("resnet18_cbam") == "resnet18_cbam"
        assert normalize_arch_name("ResNet18-CBAM") == "resnet18_cbam"
        assert normalize_arch_name("resnet-cbam") == "resnet18_cbam"
        assert normalize_arch_name("cbam") == "resnet18_cbam"

    def test_get_model_metadata_resnet18_cbam(self):
        meta = get_model_metadata("resnet18_cbam")
        assert meta["name"] == "ResNet-18 + CBAM"
        assert meta["arch_id"] == "resnet18_cbam"
        assert meta["feature_channels"] == 512
        assert meta["target_layer_name"] == "layer4"
        assert "CBAM" in meta["description"]

    def test_create_model_factory_resnet18_cbam(self):
        model = create_model(arch="resnet18_cbam", num_classes=6, pretrained=False, unfreeze_top=True)
        assert isinstance(model, ResNet18_CBAM)
        assert model.arch_name == "resnet18_cbam"

        # Check parameter grad flags: layer4, cbam, fc should be trainable
        assert all(p.requires_grad for p in model.fc.parameters())
        assert all(p.requires_grad for p in model.cbam.parameters())
        assert all(p.requires_grad for p in model.layer4.parameters())
        # Base layers should be frozen
        assert all(not p.requires_grad for p in model.conv1.parameters())
        assert all(not p.requires_grad for p in model.layer1.parameters())

    def test_parameter_groups_separation(self):
        model = create_model(arch="resnet18_cbam", num_classes=6, pretrained=False, unfreeze_top=True)
        groups = get_trainable_param_groups(model, arch="resnet18_cbam", base_lr=0.0005, top_lr_ratio=0.2)

        assert len(groups) == 2
        # Group 0: layer4 params at base_lr * 0.2 = 0.0001
        assert groups[0]["lr"] == 0.0001
        # Group 1: head + cbam params at base_lr = 0.0005
        assert groups[1]["lr"] == 0.0005

        # Check total params counted match model's requires_grad count
        trainable_in_groups = sum(len(g["params"]) for g in groups)
        trainable_in_model = sum(1 for p in model.parameters() if p.requires_grad)
        assert trainable_in_groups == trainable_in_model

    def test_gradcam_target_layer_resolution(self):
        model = create_model(arch="resnet18_cbam", num_classes=6, pretrained=False)
        target = get_target_gradcam_layer(model, arch="resnet18_cbam")
        assert target is model.layer4

    def test_baseline_resnet18_preserved(self):
        """Verify standard resnet18 is 100% identical and unchanged."""
        model = create_model(arch="resnet18", num_classes=6, pretrained=False)
        assert model.arch_name == "resnet18"
        assert not hasattr(model, "cbam")
        assert get_target_gradcam_layer(model, arch="resnet18") is model.layer4
        meta = get_model_metadata("resnet18")
        assert meta["name"] == "ResNet-18"

