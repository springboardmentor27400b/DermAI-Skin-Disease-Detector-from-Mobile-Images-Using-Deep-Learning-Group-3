"""
backend/model_factory.py

DermAI Model Architecture Factory for Module 7 (Advanced Deep Learning Intelligence Engine).
Provides a unified factory interface to construct, configure, freeze/unfreeze,
and inspect supported deep learning architectures (ResNet-18, ResNet-50, MobileNetV2,
EfficientNet-B0, DenseNet-121, ConvNeXt-Tiny, Swin-T, ViT-B/16, ResNet-18+CBAM,
ResNet-18 Multi-Scale, and ResNet-18+MobileNetV2 Dual Fusion).

Note on DeiT:
    DeiT (Data-efficient Image Transformers) is specified in Module 7 requirements
    as an optional transformer candidate. DeiT is not included in torchvision core
    and requires the external library `timm`. In accordance with DermAI dependency
    minimization policies, `timm` is omitted. Requesting 'deit' raises ValueError.
"""

from typing import Any, Dict, List, Tuple
import torch
import torch.nn as nn
from torchvision import models


SUPPORTED_ARCHITECTURES: Tuple[str, ...] = (
    "resnet18",
    "resnet50",
    "mobilenet_v2",
    "efficientnet_b0",
    "densenet121",
    "convnext_tiny",
    "swin_t",
    "vit_b_16",
    "resnet18_cbam",
    "resnet18_multiscale",
    "fusion_resnet_mobilenet",
)


def normalize_arch_name(arch: str) -> str:
    """
    Normalize an architecture string into a canonical identifier.
    e.g. 'ResNet-18', 'resnet18', 'resnet_18' -> 'resnet18'
         'ResNet-50', 'resnet50', 'resnet_50' -> 'resnet50'
         'MobileNet-V2', 'mobilenetv2', 'mobilenet_v2' -> 'mobilenet_v2'
         'EfficientNet-B0', 'efficientnetb0', 'efficientnet_b0' -> 'efficientnet_b0'
    """
    if not isinstance(arch, str):
        raise TypeError(f"Architecture name must be a string, got {type(arch).__name__}")

    cleaned = arch.strip().lower().replace("-", "").replace("_", "").replace("/", "")

    if cleaned in ("resnet18", "resnet"):
        return "resnet18"
    elif cleaned in ("resnet50",):
        return "resnet50"
    elif cleaned in ("mobilenetv2", "mobilenet"):
        return "mobilenet_v2"
    elif cleaned in ("efficientnetb0", "efficientnet"):
        return "efficientnet_b0"
    elif cleaned in ("densenet121", "densenet"):
        return "densenet121"
    elif cleaned in ("convnexttiny", "convnext"):
        return "convnext_tiny"
    elif cleaned in ("swint", "swin", "swintiny", "swintransformertiny", "swintransformer"):
        return "swin_t"
    elif cleaned in ("vitb16", "vit", "vitbasepatch16224", "vitbasepatch16"):
        return "vit_b_16"
    elif cleaned in ("resnet18cbam", "resnetcbam", "cbam", "resnet18_cbam"):
        return "resnet18_cbam"
    elif cleaned in ("resnet18multiscale", "resnetmultiscale", "multiscale", "resnet18_multiscale"):
        return "resnet18_multiscale"
    elif cleaned in ("fusionresnetmobilenet", "resnetmobilenetfusion", "dualcnnfusion", "fusioncnn"):
        return "fusion_resnet_mobilenet"
    else:
        raise ValueError(
            f"Unsupported architecture: '{arch}'. "
            f"Supported architectures are: {list(SUPPORTED_ARCHITECTURES)}"
        )


def get_model_metadata(arch: str) -> Dict[str, Any]:
    """Return static metadata for a supported architecture."""
    norm_arch = normalize_arch_name(arch)

    metadata = {
        "resnet18": {
            "name": "ResNet-18",
            "arch_id": "resnet18",
            "parameters_approx": "11.2M",
            "feature_channels": 512,
            "target_layer_name": "layer4",
            "description": "Deep Residual Network with 18 layers and skip connections.",
            "mobile_optimized": False,
        },
        "resnet50": {
            "name": "ResNet-50",
            "arch_id": "resnet50",
            "parameters_approx": "25.6M",
            "feature_channels": 2048,
            "target_layer_name": "layer4",
            "description": "Deeper Residual Network with 50 layers utilizing 3-layer bottleneck blocks.",
            "mobile_optimized": False,
        },
        "mobilenet_v2": {
            "name": "MobileNetV2",
            "arch_id": "mobilenet_v2",
            "parameters_approx": "3.5M",
            "feature_channels": 1280,
            "target_layer_name": "features[-1]",
            "description": "Lightweight CNN with inverted residual bottleneck blocks.",
            "mobile_optimized": True,
        },
        "efficientnet_b0": {
            "name": "EfficientNet-B0",
            "arch_id": "efficientnet_b0",
            "parameters_approx": "5.3M",
            "feature_channels": 1280,
            "target_layer_name": "features[-1]",
            "description": "Compound-scaled CNN with MBConv blocks and squeeze-and-excitation.",
            "mobile_optimized": True,
        },
        "densenet121": {
            "name": "DenseNet-121",
            "arch_id": "densenet121",
            "parameters_approx": "8.0M",
            "feature_channels": 1024,
            "target_layer_name": "features.norm5",
            "description": "Densely Connected Convolutional Network with 121 layers and feature reuse.",
            "mobile_optimized": False,
        },
        "convnext_tiny": {
            "name": "ConvNeXt-Tiny",
            "arch_id": "convnext_tiny",
            "parameters_approx": "28.6M",
            "feature_channels": 768,
            "target_layer_name": "features[7]",
            "description": "Modernized pure convolutional network with 7x7 depthwise convolutions and inverted bottleneck design.",
            "mobile_optimized": False,
        },
        "swin_t": {
            "name": "Swin-T",
            "arch_id": "swin_t",
            "parameters_approx": "28.3M",
            "feature_channels": 768,
            "target_layer_name": None,
            "description": "Hierarchical Vision Transformer using shifted windows and localized self-attention.",
            "mobile_optimized": False,
        },
        "vit_b_16": {
            "name": "ViT-B/16",
            "arch_id": "vit_b_16",
            "parameters_approx": "86.6M",
            "feature_channels": 768,
            "target_layer_name": None,
            "description": "Vision Transformer Base with 16x16 patch resolution and multi-head self-attention.",
            "mobile_optimized": False,
        },
        "resnet18_cbam": {
            "name": "ResNet-18 + CBAM",
            "arch_id": "resnet18_cbam",
            "parameters_approx": "11.2M",
            "feature_channels": 512,
            "target_layer_name": "layer4",
            "description": "ResNet-18 augmented with Channel and Spatial Convolutional Block Attention Modules (CBAM).",
            "mobile_optimized": False,
        },
        "resnet18_multiscale": {
            "name": "ResNet-18 Multi-Scale",
            "arch_id": "resnet18_multiscale",
            "parameters_approx": "11.7M",
            "feature_channels": 512,
            "target_layer_name": "layer4",
            "description": "ResNet-18 with multi-scale feature aggregation across layers 2, 3, and 4.",
            "mobile_optimized": False,
        },
        "fusion_resnet_mobilenet": {
            "name": "ResNet-18 + MobileNetV2 Dual Fusion",
            "arch_id": "fusion_resnet_mobilenet",
            "parameters_approx": "13.4M",
            "feature_channels": 512,
            "target_layer_name": "branch_resnet.layer4",
            "description": "Lightweight dual-branch CNN fusion combining ResNet-18 residual and MobileNetV2 inverted-residual features with adaptive softmax gating.",
            "mobile_optimized": False,
        },
    }
    return metadata[norm_arch]


def create_model(
    arch: str = "resnet18",
    num_classes: int = 6,
    pretrained: bool = True,
    unfreeze_top: bool = True,
) -> nn.Module:
    """
    Construct and return a PyTorch CNN model adapted for DermAI multi-class lesion classification.

    Parameters:
    -----------
    arch: str
        Target architecture ('resnet18', 'mobilenet_v2', 'efficientnet_b0').
    num_classes: int
        Number of output disease classes (default: 6).
    pretrained: bool
        Whether to load standard ImageNet weights.
    unfreeze_top: bool
        Whether to unfreeze the final convolutional block for fine-tuning.

    Returns:
    --------
    nn.Module configured with requires_grad flags according to unfreeze_top.
    """
    norm_arch = normalize_arch_name(arch)

    if norm_arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)

        # Freeze base parameters
        for param in model.parameters():
            param.requires_grad = False

        # Replace classification head
        in_features = model.fc.in_features  # 512
        model.fc = nn.Linear(in_features, num_classes)
        for param in model.fc.parameters():
            param.requires_grad = True

        # Unfreeze top convolutional block
        if unfreeze_top:
            for param in model.layer4.parameters():
                param.requires_grad = True

    elif norm_arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)

        # Freeze base parameters
        for param in model.parameters():
            param.requires_grad = False

        # Replace classification head
        in_features = model.fc.in_features  # 2048
        model.fc = nn.Linear(in_features, num_classes)
        for param in model.fc.parameters():
            param.requires_grad = True

        # Unfreeze top convolutional block
        if unfreeze_top:
            for param in model.layer4.parameters():
                param.requires_grad = True

    elif norm_arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)

        # Freeze base parameters
        for param in model.parameters():
            param.requires_grad = False

        # Replace classification head (dropout 0.2 + linear)
        in_features = model.classifier[1].in_features  # 1280
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes),
        )
        for param in model.classifier.parameters():
            param.requires_grad = True

        # Unfreeze top convolutional feature block (features[17:] comprises last bottleneck + 1x1 conv)
        if unfreeze_top:
            for param in model.features[17:].parameters():
                param.requires_grad = True

    elif norm_arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)

        # Freeze base parameters
        for param in model.parameters():
            param.requires_grad = False

        # Replace classification head (dropout 0.2 + linear)
        in_features = model.classifier[1].in_features  # 1280
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes),
        )
        for param in model.classifier.parameters():
            param.requires_grad = True

        # Unfreeze top feature block (features[7:] comprises top MBConv + 1x1 conv)
        if unfreeze_top:
            for param in model.features[7:].parameters():
                param.requires_grad = True

    elif norm_arch == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)

        # Freeze base parameters
        for param in model.parameters():
            param.requires_grad = False

        # Replace classification head
        in_features = model.classifier.in_features  # 1024
        model.classifier = nn.Linear(in_features, num_classes)
        for param in model.classifier.parameters():
            param.requires_grad = True

        # Unfreeze top dense block (denseblock4) and final transition normalization (norm5)
        if unfreeze_top:
            for param in model.features.denseblock4.parameters():
                param.requires_grad = True
            for param in model.features.norm5.parameters():
                param.requires_grad = True

    elif norm_arch == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)

        # Freeze base parameters
        for param in model.parameters():
            param.requires_grad = False

        # Replace classification linear head
        in_features = model.classifier[2].in_features  # 768
        model.classifier[2] = nn.Linear(in_features, num_classes)
        for param in model.classifier.parameters():
            param.requires_grad = True

        # Unfreeze top feature block (features[7] comprises the final stage ConvNeXt blocks)
        if unfreeze_top:
            for param in model.features[7].parameters():
                param.requires_grad = True

    elif norm_arch == "swin_t":
        weights = models.Swin_T_Weights.DEFAULT if pretrained else None
        model = models.swin_t(weights=weights)

        # Freeze base parameters
        for param in model.parameters():
            param.requires_grad = False

        # Replace classification linear head
        in_features = model.head.in_features  # 768
        model.head = nn.Linear(in_features, num_classes)
        for param in model.head.parameters():
            param.requires_grad = True

        # Unfreeze top transformer stage (features[7] comprises the final stage Swin blocks) and final norm
        if unfreeze_top:
            for param in model.features[7].parameters():
                param.requires_grad = True
            for param in model.norm.parameters():
                param.requires_grad = True

    elif norm_arch == "vit_b_16":
        # Explicit weights=None to prevent automatic download of 330MB ImageNet weights on resource-constrained environments
        model = models.vit_b_16(weights=None)

        # Freeze base parameters
        for param in model.parameters():
            param.requires_grad = False

        # Replace classification linear head (heads.head)
        in_features = model.heads.head.in_features if hasattr(model.heads, "head") and hasattr(model.heads.head, "in_features") else 768
        model.heads.head = nn.Linear(in_features, num_classes)
        for param in model.heads.parameters():
            param.requires_grad = True

        # Unfreeze top transformer encoder block (encoder.layers[-1]) and final normalization (encoder.ln)
        if unfreeze_top:
            for param in model.encoder.layers[-1].parameters():
                param.requires_grad = True
            for param in model.encoder.ln.parameters():
                param.requires_grad = True

    elif norm_arch == "resnet18_cbam":
        from attention import ResNet18_CBAM
        model = ResNet18_CBAM(
            num_classes=num_classes,
            pretrained=pretrained,
            unfreeze_top=unfreeze_top,
        )

    elif norm_arch == "resnet18_multiscale":
        from multiscale import ResNet18_MultiScale
        model = ResNet18_MultiScale(
            num_classes=num_classes,
            pretrained=pretrained,
            unfreeze_top=unfreeze_top,
        )

    elif norm_arch == "fusion_resnet_mobilenet":
        from feature_fusion import FusionResNetMobileNet
        model = FusionResNetMobileNet(
            num_classes=num_classes,
            pretrained=pretrained,
            unfreeze_top=unfreeze_top,
        )

    # Attach metadata directly to model instance for runtime introspection
    model.arch_name = norm_arch
    model.num_classes = num_classes

    return model


def get_trainable_param_groups(
    model: nn.Module,
    arch: str,
    base_lr: float = 0.0005,
    top_lr_ratio: float = 0.2,
) -> List[Dict[str, Any]]:
    """
    Return optimizer parameter groups with differential learning rates:
    - Unfrozen top convolutional feature layers train at `base_lr * top_lr_ratio`.
    - Fully-connected classification head trains at `base_lr`.
    """
    norm_arch = normalize_arch_name(arch)

    if norm_arch in ("resnet18", "resnet50"):
        head_params = list(model.fc.parameters())
        top_params = [
            p for p in model.layer4.parameters() if p.requires_grad
        ]
    elif norm_arch == "mobilenet_v2":
        head_params = list(model.classifier.parameters())
        top_params = [
            p for p in model.features[17:].parameters() if p.requires_grad
        ]
    elif norm_arch == "efficientnet_b0":
        head_params = list(model.classifier.parameters())
        top_params = [
            p for p in model.features[7:].parameters() if p.requires_grad
        ]
    elif norm_arch == "densenet121":
        head_params = list(model.classifier.parameters())
        top_params = [
            p for p in model.features.denseblock4.parameters() if p.requires_grad
        ] + [
            p for p in model.features.norm5.parameters() if p.requires_grad
        ]
    elif norm_arch == "convnext_tiny":
        head_params = list(model.classifier.parameters())
        top_params = [
            p for p in model.features[7].parameters() if p.requires_grad
        ]
    elif norm_arch == "swin_t":
        head_params = list(model.head.parameters())
        top_params = [
            p for p in model.features[7].parameters() if p.requires_grad
        ] + [
            p for p in model.norm.parameters() if p.requires_grad
        ]
    elif norm_arch == "vit_b_16":
        head_params = list(model.heads.parameters())
        top_params = [
            p for p in model.encoder.layers[-1].parameters() if p.requires_grad
        ] + [
            p for p in model.encoder.ln.parameters() if p.requires_grad
        ]
    elif norm_arch == "resnet18_cbam":
        head_params = list(model.fc.parameters()) + list(model.cbam.parameters())
        top_params = [
            p for p in model.layer4.parameters() if p.requires_grad
        ]
    elif norm_arch == "resnet18_multiscale":
        head_params = list(model.fc.parameters()) + list(model.neck.parameters())
        top_params = [
            p for p in model.layer4.parameters() if p.requires_grad
        ] + [
            p for p in model.layer3.parameters() if p.requires_grad
        ]
    elif norm_arch == "fusion_resnet_mobilenet":
        head_params = (
            list(model.proj_resnet.parameters())
            + list(model.proj_mobilenet.parameters())
            + list(model.fusion.parameters())
            + list(model.classifier.parameters())
        )
        top_params = (
            [p for p in model.branch_resnet.layer4.parameters() if p.requires_grad]
            + [p for p in model.branch_mobilenet.features[17:].parameters() if p.requires_grad]
        )
    else:
        raise ValueError(f"Unknown architecture: {norm_arch}")

    if top_params:
        return [
            {"params": top_params, "lr": base_lr * top_lr_ratio},
            {"params": head_params, "lr": base_lr},
        ]
    else:
        return [{"params": head_params, "lr": base_lr}]


def get_target_gradcam_layer(model: nn.Module, arch: str = None) -> nn.Module:
    """
    Return the final convolutional layer suitable for Grad-CAM gradient calculation.
    """
    arch_name = arch or getattr(model, "arch_name", "resnet18")
    norm_arch = normalize_arch_name(arch_name)

    if norm_arch in ("resnet18", "resnet50", "resnet18_cbam", "resnet18_multiscale"):
        return model.layer4
    elif norm_arch == "fusion_resnet_mobilenet":
        return model.branch_resnet.layer4
    elif norm_arch in ("mobilenet_v2", "efficientnet_b0"):
        return model.features[-1]
    elif norm_arch == "densenet121":
        return model.features.norm5
    elif norm_arch == "convnext_tiny":
        return model.features[7]
    elif norm_arch == "swin_t":
        raise NotImplementedError(
            "Grad-CAM is not supported for Swin Transformer ('swin_t'). "
            "Swin Transformer utilizes window-based multi-head self-attention with channels-last "
            "feature layouts (B, H, W, C) rather than standard 2D convolutional feature maps (B, C, H, W). "
            "Visual explanation for Swin architectures requires attention-rollout or transformer-specific attribution."
        )
    elif norm_arch == "vit_b_16":
        raise NotImplementedError(
            "Grad-CAM is not supported for Vision Transformer ('vit_b_16'). "
            "ViT-B/16 operates on 1D token sequences (B, 197, 768) and a single class token (B, 768) rather than "
            "standard 2D convolutional feature maps (B, C, H, W). "
            "Transformer-specific explainability (such as Attention Rollout or relevancy propagation) is not implemented yet."
        )
    else:
        raise ValueError(f"Unknown architecture for Grad-CAM: {norm_arch}")

