"""
backend/tests/test_model_factory.py

Unit tests for DermAI Model Architecture Factory (Module 7 - Phase 7A).
Tests model creation, layer freezing/unfreezing, forward passes, parameter groups,
Grad-CAM layer resolution, and backward compatibility with the existing ResNet-18 checkpoint.
"""

import gc
from pathlib import Path
import pytest
import torch
import torch.nn as nn
from torchvision import models

from model_factory import (
    SUPPORTED_ARCHITECTURES,
    create_model,
    get_model_metadata,
    get_target_gradcam_layer,
    get_trainable_param_groups,
    normalize_arch_name,
)

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
CHECKPOINT_PATH = MODELS_DIR / "resnet18_weighted.pth"

# Architectures tested with live tensor execution (ViT-B/16 is tested via mock to adhere to Stage 3A no-instantiation rule)
REAL_FORWARD_ARCHITECTURES: tuple = tuple(
    a for a in SUPPORTED_ARCHITECTURES if a != "vit_b_16"
)


class MockViTModel(nn.Module):
    """Lightweight mock of torchvision VisionTransformer for testing factory wiring without allocating 86.6M params."""
    def __init__(self):
        super().__init__()
        self.conv_proj = nn.Conv2d(3, 8, kernel_size=16, stride=16)
        self.class_token = nn.Parameter(torch.zeros(1, 1, 8))
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(8),
                nn.Linear(8, 8),
            )
            for _ in range(12)
        ])
        self.encoder.ln = nn.LayerNorm(8)
        self.heads = nn.Sequential()
        self.heads.head = nn.Linear(768, 1000)

    def forward(self, x):
        return torch.randn(x.shape[0], 6)


class TestModelFactoryArchitecture:
    """Tests architecture normalization, metadata, and validation."""

    def test_supported_architectures_list(self):
        assert "resnet18" in SUPPORTED_ARCHITECTURES
        assert "resnet50" in SUPPORTED_ARCHITECTURES
        assert "mobilenet_v2" in SUPPORTED_ARCHITECTURES
        assert "efficientnet_b0" in SUPPORTED_ARCHITECTURES
        assert "densenet121" in SUPPORTED_ARCHITECTURES
        assert "convnext_tiny" in SUPPORTED_ARCHITECTURES
        assert "swin_t" in SUPPORTED_ARCHITECTURES
        assert "vit_b_16" in SUPPORTED_ARCHITECTURES

    @pytest.mark.parametrize(
        "raw_name, expected",
        [
            ("resnet18", "resnet18"),
            ("ResNet-18", "resnet18"),
            ("RESNET_18", "resnet18"),
            ("resnet", "resnet18"),
            ("resnet50", "resnet50"),
            ("ResNet-50", "resnet50"),
            ("RESNET_50", "resnet50"),
            ("resnet_50", "resnet50"),
            ("mobilenet_v2", "mobilenet_v2"),
            ("MobileNet-V2", "mobilenet_v2"),
            ("mobilenetv2", "mobilenet_v2"),
            ("efficientnet_b0", "efficientnet_b0"),
            ("EfficientNet-B0", "efficientnet_b0"),
            ("efficientnetb0", "efficientnet_b0"),
            ("densenet121", "densenet121"),
            ("DenseNet-121", "densenet121"),
            ("densenet_121", "densenet121"),
            ("densenet", "densenet121"),
            ("convnext_tiny", "convnext_tiny"),
            ("ConvNeXt-Tiny", "convnext_tiny"),
            ("convnexttiny", "convnext_tiny"),
            ("convnext", "convnext_tiny"),
            ("swin_t", "swin_t"),
            ("Swin-T", "swin_t"),
            ("swint", "swin_t"),
            ("swin", "swin_t"),
            ("swin_tiny", "swin_t"),
            ("Swin-Tiny", "swin_t"),
            ("swin_transformer_tiny", "swin_t"),
            ("swin_transformer", "swin_t"),
            ("vit_b_16", "vit_b_16"),
            ("ViT-B/16", "vit_b_16"),
            ("vit", "vit_b_16"),
            ("vit_base_patch16_224", "vit_b_16"),
            ("vit_base_patch16", "vit_b_16"),
            ("vitb16", "vit_b_16"),
        ],
    )
    def test_normalize_arch_name_valid(self, raw_name, expected):
        assert normalize_arch_name(raw_name) == expected

    def test_normalize_arch_name_invalid(self):
        with pytest.raises(ValueError, match="Unsupported architecture"):
            normalize_arch_name("vgg16")

        with pytest.raises(ValueError, match="Unsupported architecture"):
            normalize_arch_name("deit")

        with pytest.raises(ValueError, match="Unsupported architecture"):
            normalize_arch_name("alexnet")

    def test_normalize_arch_name_type_error(self):
        with pytest.raises(TypeError, match="must be a string"):
            normalize_arch_name(123)

    @pytest.mark.parametrize("arch", SUPPORTED_ARCHITECTURES)
    def test_get_model_metadata(self, arch):
        meta = get_model_metadata(arch)
        assert "name" in meta
        assert "parameters_approx" in meta
        assert "feature_channels" in meta
        assert "target_layer_name" in meta
        assert meta["feature_channels"] in (512, 768, 1024, 1280, 2048)


class TestModelCreationAndForwardPass:
    """Tests model instantiation, head configuration, and tensor forward passes."""

    @pytest.mark.parametrize("arch", REAL_FORWARD_ARCHITECTURES)
    @pytest.mark.parametrize("num_classes", [2, 6, 10])
    def test_create_model_output_shape(self, arch, num_classes):
        model = create_model(
            arch=arch,
            num_classes=num_classes,
            pretrained=False,
            unfreeze_top=True,
        )
        assert isinstance(model, nn.Module)
        assert model.arch_name == arch
        assert model.num_classes == num_classes

        # Forward pass with standard DermAI batch
        dummy_input = torch.randn(2, 3, 224, 224)
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)

        assert output.shape == (2, num_classes)
        assert not torch.isnan(output).any()
        del model, dummy_input, output
        gc.collect()

    def test_freezing_behavior_unfreeze_top_true(self):
        # 1. ResNet-18: layer4 and fc should be trainable; layer1-3 frozen
        model_rn = create_model("resnet18", num_classes=6, pretrained=False, unfreeze_top=True)
        assert all(p.requires_grad for p in model_rn.fc.parameters())
        assert all(p.requires_grad for p in model_rn.layer4.parameters())
        assert not any(p.requires_grad for p in model_rn.layer1.parameters())
        assert not any(p.requires_grad for p in model_rn.layer2.parameters())
        del model_rn
        gc.collect()

        # 1b. ResNet-50: layer4 and fc should be trainable; layer1-3 frozen
        model_rn50 = create_model("resnet50", num_classes=6, pretrained=False, unfreeze_top=True)
        assert all(p.requires_grad for p in model_rn50.fc.parameters())
        assert all(p.requires_grad for p in model_rn50.layer4.parameters())
        assert not any(p.requires_grad for p in model_rn50.layer1.parameters())
        assert not any(p.requires_grad for p in model_rn50.layer2.parameters())
        assert not any(p.requires_grad for p in model_rn50.layer3.parameters())
        del model_rn50
        gc.collect()

        # 2. MobileNetV2: classifier and top features trainable; lower features frozen
        model_mb = create_model("mobilenet_v2", num_classes=6, pretrained=False, unfreeze_top=True)
        assert all(p.requires_grad for p in model_mb.classifier.parameters())
        assert all(p.requires_grad for p in model_mb.features[17:].parameters())
        assert not any(p.requires_grad for p in model_mb.features[:10].parameters())
        del model_mb
        gc.collect()

        # 3. EfficientNet-B0: classifier and top features trainable; lower features frozen
        model_eff = create_model("efficientnet_b0", num_classes=6, pretrained=False, unfreeze_top=True)
        assert all(p.requires_grad for p in model_eff.classifier.parameters())
        assert all(p.requires_grad for p in model_eff.features[7:].parameters())
        assert not any(p.requires_grad for p in model_eff.features[:5].parameters())
        del model_eff
        gc.collect()

        # 4. DenseNet-121: classifier, denseblock4 and norm5 trainable; lower denseblocks frozen
        model_dn = create_model("densenet121", num_classes=6, pretrained=False, unfreeze_top=True)
        assert all(p.requires_grad for p in model_dn.classifier.parameters())
        assert all(p.requires_grad for p in model_dn.features.denseblock4.parameters())
        assert all(p.requires_grad for p in model_dn.features.norm5.parameters())
        assert not any(p.requires_grad for p in model_dn.features.denseblock1.parameters())
        assert not any(p.requires_grad for p in model_dn.features.denseblock2.parameters())
        del model_dn
        gc.collect()

        # 5. ConvNeXt-Tiny: classifier and features[7] trainable; features[:5] frozen
        model_cn = create_model("convnext_tiny", num_classes=6, pretrained=False, unfreeze_top=True)
        assert all(p.requires_grad for p in model_cn.classifier.parameters())
        assert all(p.requires_grad for p in model_cn.features[7].parameters())
        assert not any(p.requires_grad for p in model_cn.features[:5].parameters())
        del model_cn
        gc.collect()

        # 6. Swin-T: head, features[7] and norm trainable; features[:7] frozen
        model_sw = create_model("swin_t", num_classes=6, pretrained=False, unfreeze_top=True)
        assert all(p.requires_grad for p in model_sw.head.parameters())
        assert all(p.requires_grad for p in model_sw.features[7].parameters())
        assert all(p.requires_grad for p in model_sw.norm.parameters())
        assert not any(p.requires_grad for p in model_sw.features[:7].parameters())
        del model_sw
        gc.collect()

    def test_freezing_behavior_unfreeze_top_false(self):
        # When unfreeze_top=False, strictly the classification head should train
        model_rn = create_model("resnet18", num_classes=6, pretrained=False, unfreeze_top=False)
        assert all(p.requires_grad for p in model_rn.fc.parameters())
        assert not any(p.requires_grad for p in model_rn.layer4.parameters())
        del model_rn
        gc.collect()

        model_rn50 = create_model("resnet50", num_classes=6, pretrained=False, unfreeze_top=False)
        assert all(p.requires_grad for p in model_rn50.fc.parameters())
        assert not any(p.requires_grad for p in model_rn50.layer4.parameters())
        del model_rn50
        gc.collect()

        model_mb = create_model("mobilenet_v2", num_classes=6, pretrained=False, unfreeze_top=False)
        assert all(p.requires_grad for p in model_mb.classifier.parameters())
        assert not any(p.requires_grad for p in model_mb.features.parameters())
        del model_mb
        gc.collect()

        model_eff = create_model("efficientnet_b0", num_classes=6, pretrained=False, unfreeze_top=False)
        assert all(p.requires_grad for p in model_eff.classifier.parameters())
        assert not any(p.requires_grad for p in model_eff.features.parameters())
        del model_eff
        gc.collect()

        model_dn = create_model("densenet121", num_classes=6, pretrained=False, unfreeze_top=False)
        assert all(p.requires_grad for p in model_dn.classifier.parameters())
        assert not any(p.requires_grad for p in model_dn.features.parameters())
        del model_dn
        gc.collect()

        model_cn = create_model("convnext_tiny", num_classes=6, pretrained=False, unfreeze_top=False)
        assert all(p.requires_grad for p in model_cn.classifier.parameters())
        assert not any(p.requires_grad for p in model_cn.features.parameters())
        del model_cn
        gc.collect()

        model_sw = create_model("swin_t", num_classes=6, pretrained=False, unfreeze_top=False)
        assert all(p.requires_grad for p in model_sw.head.parameters())
        assert not any(p.requires_grad for p in model_sw.features.parameters())
        assert not any(p.requires_grad for p in model_sw.norm.parameters())
        del model_sw
        gc.collect()


class TestOptimizationAndGradCAMLayerResolution:
    """Tests parameter grouping for optimizers and target layer resolution for explainability."""

    @pytest.mark.parametrize("arch", REAL_FORWARD_ARCHITECTURES)
    def test_get_trainable_param_groups_differential_lr(self, arch):
        base_lr = 0.0005
        top_ratio = 0.2
        model = create_model(arch, num_classes=6, pretrained=False, unfreeze_top=True)
        groups = get_trainable_param_groups(
            model=model,
            arch=arch,
            base_lr=base_lr,
            top_lr_ratio=top_ratio,
        )

        assert len(groups) == 2
        # Group 0: Top feature block at reduced learning rate
        assert groups[0]["lr"] == pytest.approx(base_lr * top_ratio)
        assert len(groups[0]["params"]) > 0
        assert all(p.requires_grad for p in groups[0]["params"])

        # Group 1: Linear classification head at base learning rate
        assert groups[1]["lr"] == pytest.approx(base_lr)
        assert len(groups[1]["params"]) > 0
        assert all(p.requires_grad for p in groups[1]["params"])
        del model, groups
        gc.collect()

    def test_get_target_gradcam_layer(self):
        model_rn = create_model("resnet18", pretrained=False)
        target_rn = get_target_gradcam_layer(model_rn)
        assert target_rn is model_rn.layer4
        del model_rn, target_rn
        gc.collect()

        model_rn50 = create_model("resnet50", pretrained=False)
        target_rn50 = get_target_gradcam_layer(model_rn50)
        assert target_rn50 is model_rn50.layer4
        del model_rn50, target_rn50
        gc.collect()

        model_mb = create_model("mobilenet_v2", pretrained=False)
        target_mb = get_target_gradcam_layer(model_mb)
        assert target_mb is model_mb.features[-1]
        del model_mb, target_mb
        gc.collect()

        model_eff = create_model("efficientnet_b0", pretrained=False)
        target_eff = get_target_gradcam_layer(model_eff)
        assert target_eff is model_eff.features[-1]
        del model_eff, target_eff
        gc.collect()

        model_dn = create_model("densenet121", pretrained=False)
        target_dn = get_target_gradcam_layer(model_dn)
        assert target_dn is model_dn.features.norm5
        del model_dn, target_dn
        gc.collect()

        model_cn = create_model("convnext_tiny", pretrained=False)
        target_cn = get_target_gradcam_layer(model_cn)
        assert target_cn is model_cn.features[7]
        del model_cn, target_cn
        gc.collect()

        model_sw = create_model("swin_t", pretrained=False)
        with pytest.raises(NotImplementedError, match="Grad-CAM is not supported for Swin Transformer"):
            get_target_gradcam_layer(model_sw)
        del model_sw
        gc.collect()

        # ViT-B/16: verify explicit NotImplementedError without constructing real model
        mock_vit = MockViTModel()
        mock_vit.arch_name = "vit_b_16"
        with pytest.raises(NotImplementedError, match="Grad-CAM is not supported for Vision Transformer"):
            get_target_gradcam_layer(mock_vit, arch="vit_b_16")
        del mock_vit
        gc.collect()


class TestDenseNet121Integration:
    """Dedicated integration and isolation tests for DenseNet-121."""

    def test_densenet121_output_shape_6_classes(self):
        model = create_model("densenet121", num_classes=6, pretrained=False, unfreeze_top=True)
        assert isinstance(model.classifier, nn.Linear)
        assert model.classifier.in_features == 1024
        assert model.classifier.out_features == 6

        dummy = torch.randn(2, 3, 224, 224)
        model.eval()
        with torch.no_grad():
            out = model(dummy)
        assert out.shape == (2, 6)
        assert not torch.isnan(out).any()
        del model, dummy, out
        gc.collect()

    def test_densenet121_freezing_unfreeze_top_true(self):
        model = create_model("densenet121", num_classes=6, pretrained=False, unfreeze_top=True)
        assert all(p.requires_grad for p in model.classifier.parameters())
        assert all(p.requires_grad for p in model.features.denseblock4.parameters())
        assert all(p.requires_grad for p in model.features.norm5.parameters())
        assert not any(p.requires_grad for p in model.features.denseblock1.parameters())
        del model
        gc.collect()

    def test_densenet121_freezing_unfreeze_top_false(self):
        model = create_model("densenet121", num_classes=6, pretrained=False, unfreeze_top=False)
        assert all(p.requires_grad for p in model.classifier.parameters())
        assert not any(p.requires_grad for p in model.features.parameters())
        del model
        gc.collect()

    def test_densenet121_param_groups(self):
        model = create_model("densenet121", num_classes=6, pretrained=False, unfreeze_top=True)
        groups = get_trainable_param_groups(model, "densenet121", base_lr=0.001, top_lr_ratio=0.1)
        assert len(groups) == 2
        assert groups[0]["lr"] == pytest.approx(0.0001)
        assert groups[1]["lr"] == pytest.approx(0.001)
        del model, groups
        gc.collect()

    def test_densenet121_gradcam_layer(self):
        model = create_model("densenet121", pretrained=False)
        target = get_target_gradcam_layer(model)
        assert target is model.features.norm5
        del model, target
        gc.collect()


class TestConvNeXtTinyIntegration:
    """Dedicated integration and isolation tests for ConvNeXt-Tiny."""

    def test_convnext_tiny_output_shape_6_classes(self):
        model = create_model("convnext_tiny", num_classes=6, pretrained=False, unfreeze_top=True)
        assert isinstance(model.classifier[2], nn.Linear)
        assert model.classifier[2].in_features == 768
        assert model.classifier[2].out_features == 6

        dummy = torch.randn(2, 3, 224, 224)
        model.eval()
        with torch.no_grad():
            out = model(dummy)
        assert out.shape == (2, 6)
        assert not torch.isnan(out).any()
        del model, dummy, out
        gc.collect()

    def test_convnext_tiny_freezing_unfreeze_top_true(self):
        model = create_model("convnext_tiny", num_classes=6, pretrained=False, unfreeze_top=True)
        assert all(p.requires_grad for p in model.classifier.parameters())
        assert all(p.requires_grad for p in model.features[7].parameters())
        assert not any(p.requires_grad for p in model.features[:5].parameters())
        del model
        gc.collect()

    def test_convnext_tiny_freezing_unfreeze_top_false(self):
        model = create_model("convnext_tiny", num_classes=6, pretrained=False, unfreeze_top=False)
        assert all(p.requires_grad for p in model.classifier.parameters())
        assert not any(p.requires_grad for p in model.features.parameters())
        del model
        gc.collect()

    def test_convnext_tiny_param_groups(self):
        model = create_model("convnext_tiny", num_classes=6, pretrained=False, unfreeze_top=True)
        groups = get_trainable_param_groups(model, "convnext_tiny", base_lr=0.0005, top_lr_ratio=0.2)
        assert len(groups) == 2
        assert groups[0]["lr"] == pytest.approx(0.0001)
        assert groups[1]["lr"] == pytest.approx(0.0005)
        del model, groups
        gc.collect()

    def test_convnext_tiny_gradcam_layer(self):
        model = create_model("convnext_tiny", pretrained=False)
        target = get_target_gradcam_layer(model)
        assert target is model.features[7]
        del model, target
        gc.collect()


class TestResNet18BackwardCompatibility:
    """Verifies that the factory produces models 100% compatible with existing checkpoints."""

    def test_factory_loads_existing_weighted_checkpoint(self):
        assert CHECKPOINT_PATH.is_file(), f"Weighted checkpoint missing: {CHECKPOINT_PATH}"

        # 1. Instantiate via factory
        factory_model = create_model("resnet18", num_classes=6, pretrained=False)

        # 2. Load existing state dict
        state_dict = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
        incompatible = factory_model.load_state_dict(state_dict, strict=True)

        assert len(incompatible.missing_keys) == 0
        assert len(incompatible.unexpected_keys) == 0

        # 3. Instantiate reference model manually exactly as in predict.py / evaluate_model.py
        ref_model = models.resnet18(weights=None)
        ref_model.fc = nn.Linear(512, 6)
        ref_model.load_state_dict(state_dict, strict=True)

        # 4. Compare inference outputs on deterministic tensor
        torch.manual_seed(42)
        dummy_input = torch.randn(4, 3, 224, 224)

        factory_model.eval()
        ref_model.eval()
        with torch.no_grad():
            factory_out = factory_model(dummy_input)
            ref_out = ref_model(dummy_input)

        torch.testing.assert_close(factory_out, ref_out, rtol=1e-5, atol=1e-6)
        del factory_model, ref_model, dummy_input, factory_out, ref_out
        gc.collect()


class TestSwinTIntegration:
    """Dedicated integration and isolation tests for Swin Transformer Tiny (Swin-T)."""

    def test_swin_t_output_shape_6_classes_batch_1(self):
        model = create_model("swin_t", num_classes=6, pretrained=False, unfreeze_top=True)
        assert isinstance(model.head, nn.Linear)
        assert model.head.in_features == 768
        assert model.head.out_features == 6

        dummy = torch.randn(1, 3, 224, 224)
        model.eval()
        with torch.no_grad():
            out = model(dummy)
        assert out.shape == (1, 6)
        assert not torch.isnan(out).any()
        del model, dummy, out
        gc.collect()

    def test_swin_t_feature_tensor_dimensions(self):
        model = create_model("swin_t", num_classes=6, pretrained=False, unfreeze_top=True)
        dummy = torch.randn(1, 3, 224, 224)

        captured = {}
        def hook_fn(name):
            def hook(m, inp, out):
                captured[name] = tuple(out.shape)
            return hook

        h1 = model.features[7].register_forward_hook(hook_fn("features[7]"))
        h2 = model.norm.register_forward_hook(hook_fn("norm"))
        h3 = model.permute.register_forward_hook(hook_fn("permute"))

        try:
            model.eval()
            with torch.no_grad():
                _ = model(dummy)
        finally:
            h1.remove()
            h2.remove()
            h3.remove()

        # Swin-T features[7] and norm produce channels-last (B, H, W, C) = (1, 7, 7, 768)
        assert captured["features[7]"] == (1, 7, 7, 768)
        assert captured["norm"] == (1, 7, 7, 768)
        # Permute rearranges to (B, C, H, W) = (1, 768, 7, 7)
        assert captured["permute"] == (1, 768, 7, 7)

        del model, dummy
        gc.collect()

    def test_swin_t_freezing_unfreeze_top_true(self):
        model = create_model("swin_t", num_classes=6, pretrained=False, unfreeze_top=True)
        assert all(p.requires_grad for p in model.head.parameters())
        assert all(p.requires_grad for p in model.features[7].parameters())
        assert all(p.requires_grad for p in model.norm.parameters())
        assert not any(p.requires_grad for p in model.features[:7].parameters())
        del model
        gc.collect()

    def test_swin_t_freezing_unfreeze_top_false(self):
        model = create_model("swin_t", num_classes=6, pretrained=False, unfreeze_top=False)
        assert all(p.requires_grad for p in model.head.parameters())
        assert not any(p.requires_grad for p in model.features.parameters())
        assert not any(p.requires_grad for p in model.norm.parameters())
        del model
        gc.collect()

    def test_swin_t_param_groups(self):
        model = create_model("swin_t", num_classes=6, pretrained=False, unfreeze_top=True)
        groups = get_trainable_param_groups(model, "swin_t", base_lr=0.0005, top_lr_ratio=0.2)
        assert len(groups) == 2
        assert groups[0]["lr"] == pytest.approx(0.0001)
        assert len(groups[0]["params"]) == 28  # 26 in features[7] + 2 in norm
        assert groups[1]["lr"] == pytest.approx(0.0005)
        assert len(groups[1]["params"]) == 2   # weight, bias in head
        del model, groups
        gc.collect()

    def test_swin_t_gradcam_not_implemented(self):
        model = create_model("swin_t", pretrained=False)
        with pytest.raises(NotImplementedError, match="Grad-CAM is not supported for Swin Transformer"):
            get_target_gradcam_layer(model)
        del model
        gc.collect()

    def test_swin_t_metadata(self):
        meta = get_model_metadata("swin_t")
        assert meta["name"] == "Swin-T"
        assert meta["arch_id"] == "swin_t"
        assert meta["parameters_approx"] == "28.3M"
        assert meta["feature_channels"] == 768
        assert meta["target_layer_name"] is None
        assert meta["mobile_optimized"] is False


class TestViTB16Integration:
    """
    Dedicated integration and isolation tests for ViT-B/16.
    In accordance with Phase 7.3b Stage 3A rules, all tests use lightweight
    mocking to verify wiring, freezing, parameter groups, and Grad-CAM handling
    WITHOUT instantiating the real 86.6M parameter model or downloading weights.
    """

    @pytest.fixture
    def mock_vit_constructor(self, monkeypatch):
        """Mock torchvision.models.vit_b_16 to return a lightweight mock structure."""
        recorded_kwargs = {}

        def _mock_vit(*args, **kwargs):
            recorded_kwargs.update(kwargs)
            mock = MockViTModel()
            mock._recorded_kwargs = recorded_kwargs
            return mock

        monkeypatch.setattr(models, "vit_b_16", _mock_vit)
        return recorded_kwargs

    def test_vit_b_16_registration_and_metadata(self):
        assert "vit_b_16" in SUPPORTED_ARCHITECTURES
        meta = get_model_metadata("vit_b_16")
        assert meta["name"] == "ViT-B/16"
        assert meta["arch_id"] == "vit_b_16"
        assert meta["parameters_approx"] == "86.6M"
        assert meta["feature_channels"] == 768
        assert meta["target_layer_name"] is None
        assert meta["mobile_optimized"] is False

    def test_vit_b_16_normalization_and_aliases(self):
        assert normalize_arch_name("vit_b_16") == "vit_b_16"
        assert normalize_arch_name("ViT-B/16") == "vit_b_16"
        assert normalize_arch_name("vit") == "vit_b_16"
        assert normalize_arch_name("vit_base_patch16_224") == "vit_b_16"
        assert normalize_arch_name("vit_base_patch16") == "vit_b_16"
        assert normalize_arch_name("vitb16") == "vit_b_16"

    def test_vit_b_16_explicit_weights_none_enforced(self, mock_vit_constructor):
        # Must pass weights=None explicitly to prevent 330MB download
        _ = create_model("vit_b_16", num_classes=6, pretrained=False)
        assert mock_vit_constructor.get("weights") is None

    def test_vit_b_16_mocked_head_replacement_six_classes(self, mock_vit_constructor):
        model = create_model("vit_b_16", num_classes=6, pretrained=False, unfreeze_top=True)
        assert isinstance(model.heads.head, nn.Linear)
        assert model.heads.head.out_features == 6
        assert model.heads.head.in_features == 768
        assert model.arch_name == "vit_b_16"
        assert model.num_classes == 6

    def test_vit_b_16_mocked_freezing_unfreeze_top_true(self, mock_vit_constructor):
        model = create_model("vit_b_16", num_classes=6, pretrained=False, unfreeze_top=True)
        # 1. Classification head trainable
        assert all(p.requires_grad for p in model.heads.parameters())
        # 2. Final encoder layer and LayerNorm trainable
        assert all(p.requires_grad for p in model.encoder.layers[-1].parameters())
        assert all(p.requires_grad for p in model.encoder.ln.parameters())
        # 3. Earlier encoder layers (0..10) strictly frozen
        for layer in model.encoder.layers[:-1]:
            assert not any(p.requires_grad for p in layer.parameters())

    def test_vit_b_16_mocked_freezing_unfreeze_top_false(self, mock_vit_constructor):
        model = create_model("vit_b_16", num_classes=6, pretrained=False, unfreeze_top=False)
        # Strictly classification head trainable
        assert all(p.requires_grad for p in model.heads.parameters())
        # All encoder layers frozen
        for layer in model.encoder.layers:
            assert not any(p.requires_grad for p in layer.parameters())
        assert not any(p.requires_grad for p in model.encoder.ln.parameters())

    def test_vit_b_16_mocked_param_groups_differential_lr(self, mock_vit_constructor):
        model = create_model("vit_b_16", num_classes=6, pretrained=False, unfreeze_top=True)
        groups = get_trainable_param_groups(model, "vit_b_16", base_lr=0.0005, top_lr_ratio=0.2)

        assert len(groups) == 2
        # Group 0: Top transformer block + ln at base_lr * top_lr_ratio
        assert groups[0]["lr"] == pytest.approx(0.0001)
        assert len(groups[0]["params"]) > 0
        assert all(p.requires_grad for p in groups[0]["params"])

        # Group 1: Heads at base_lr
        assert groups[1]["lr"] == pytest.approx(0.0005)
        assert len(groups[1]["params"]) > 0
        assert all(p.requires_grad for p in groups[1]["params"])

        # Zero parameter overlap between groups
        top_ids = {id(p) for p in groups[0]["params"]}
        head_ids = {id(p) for p in groups[1]["params"]}
        assert top_ids.isdisjoint(head_ids)

    def test_vit_b_16_gradcam_not_implemented(self):
        mock_model = MockViTModel()
        mock_model.arch_name = "vit_b_16"
        with pytest.raises(NotImplementedError, match="Grad-CAM is not supported for Vision Transformer"):
            get_target_gradcam_layer(mock_model, arch="vit_b_16")


class TestResNet50Integration:
    """Targeted integration tests for ResNet-50 architecture in DermAI model factory."""

    def test_resnet50_head_replacement(self):
        model = create_model("resnet50", num_classes=6, pretrained=False)
        assert isinstance(model.fc, nn.Linear)
        assert model.fc.in_features == 2048
        assert model.fc.out_features == 6
        assert model.arch_name == "resnet50"
        del model
        gc.collect()

    def test_resnet50_forward_pass_shape(self):
        model = create_model("resnet50", num_classes=6, pretrained=False)
        model.eval()
        dummy_input = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            output = model(dummy_input)
        assert output.shape == (2, 6)
        assert not torch.isnan(output).any()
        del model, dummy_input, output
        gc.collect()

    def test_resnet50_differential_param_groups(self):
        model = create_model("resnet50", num_classes=6, pretrained=False, unfreeze_top=True)
        base_lr = 0.001
        top_lr_ratio = 0.1
        groups = get_trainable_param_groups(
            model=model,
            arch="resnet50",
            base_lr=base_lr,
            top_lr_ratio=top_lr_ratio,
        )
        assert len(groups) == 2
        assert groups[0]["lr"] == pytest.approx(base_lr * top_lr_ratio)
        assert groups[1]["lr"] == pytest.approx(base_lr)
        # Verify layer4 parameters in group 0, fc parameters in group 1
        layer4_param_ids = {id(p) for p in model.layer4.parameters() if p.requires_grad}
        fc_param_ids = {id(p) for p in model.fc.parameters() if p.requires_grad}
        group0_ids = {id(p) for p in groups[0]["params"]}
        group1_ids = {id(p) for p in groups[1]["params"]}
        assert group0_ids == layer4_param_ids
        assert group1_ids == fc_param_ids
        del model, groups
        gc.collect()

    def test_resnet50_gradcam_target_layer(self):
        model = create_model("resnet50", pretrained=False)
        target = get_target_gradcam_layer(model)
        assert target is model.layer4
        del model, target
        gc.collect()


