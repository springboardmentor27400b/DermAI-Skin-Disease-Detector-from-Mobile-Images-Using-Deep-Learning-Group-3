"""Supported CNN and Transformer architectures for image classification."""

from __future__ import annotations

from torch import nn
from torchvision import models

SUPPORTED_ARCHITECTURES = (
    "baseline_cnn",
    "resnet18",
    "densenet121",
    "efficientnet_b0",
    "mobilenet_v3_small",
    "convnext_tiny",
    "vit_b_16",
    "swin_t",
    "deit_tiny_patch16_224",
)


class BaselineCNN(nn.Module):
    """Compact convolutional baseline trained from random initialization."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.35), nn.Linear(256, num_classes)
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


def create_classifier(architecture: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if architecture == "baseline_cnn":
        return BaselineCNN(num_classes)
    torchvision_builders = {
        "resnet18": (models.resnet18, models.ResNet18_Weights, "fc"),
        "densenet121": (models.densenet121, models.DenseNet121_Weights, "classifier"),
        "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights, "classifier"),
        "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights, "classifier"),
        "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights, "classifier"),
        "vit_b_16": (models.vit_b_16, models.ViT_B_16_Weights, "heads.head"),
        "swin_t": (models.swin_t, models.Swin_T_Weights, "head"),
    }
    if architecture in torchvision_builders:
        builder, weights_enum, head_path = torchvision_builders[architecture]
        model = builder(weights=weights_enum.DEFAULT if pretrained else None)
        if head_path in {"fc", "head"}:
            old_head = getattr(model, head_path)
            setattr(model, head_path, nn.Linear(old_head.in_features, num_classes))
        elif head_path == "classifier":
            if isinstance(model.classifier, nn.Linear):
                model.classifier = nn.Linear(model.classifier.in_features, num_classes)
            else:
                old_head = model.classifier[-1]
                model.classifier[-1] = nn.Linear(old_head.in_features, num_classes)
        elif head_path == "heads.head":
            old_head = model.heads.head
            model.heads.head = nn.Linear(old_head.in_features, num_classes)
        return model
    if architecture == "deit_tiny_patch16_224":
        try:
            import timm
        except ImportError as error:
            raise RuntimeError(
                "DeiT support requires the optional 'timm' package (see requirements-ml.txt)."
            ) from error
        return timm.create_model(architecture, pretrained=pretrained, num_classes=num_classes)
    raise ValueError(f"Unsupported architecture: {architecture}")
