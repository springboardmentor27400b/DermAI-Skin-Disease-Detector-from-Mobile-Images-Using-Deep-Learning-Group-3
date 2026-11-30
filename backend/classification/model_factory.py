
import torch.nn as nn
from torchvision import models


MODEL_CONFIGS = {
    "resnet50": {
        "builder": models.resnet50,
        "weights": models.ResNet50_Weights.DEFAULT,
    },
    "densenet121": {
        "builder": models.densenet121,
        "weights": models.DenseNet121_Weights.DEFAULT,
    },
    "efficientnet_b0": {
        "builder": models.efficientnet_b0,
        "weights": models.EfficientNet_B0_Weights.DEFAULT,
    },
    "mobilenet_v3_large": {
        "builder": models.mobilenet_v3_large,
        "weights": models.MobileNet_V3_Large_Weights.DEFAULT,
    },
    "convnext_tiny": {
        "builder": models.convnext_tiny,
        "weights": models.ConvNeXt_Tiny_Weights.DEFAULT,
    },
    "vit_b_16": {
        "builder": models.vit_b_16,
        "weights": models.ViT_B_16_Weights.DEFAULT,
    },
    "swin_t": {
        "builder": models.swin_t,
        "weights": models.Swin_T_Weights.DEFAULT,
    },
}


def list_available_models():
    """Return the supported classification model names."""
    return list(MODEL_CONFIGS.keys())


def build_model(model_name, num_classes, pretrained=True):
    """Build a classification model with a custom output classifier."""
    model_name = model_name.lower().strip()

    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Available models: {list_available_models()}"
        )

    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("num_classes must be an integer greater than 1.")

    config = MODEL_CONFIGS[model_name]
    weights = config["weights"] if pretrained else None
    model = config["builder"](weights=weights)

    if model_name == "resnet50":
        input_features = model.fc.in_features
        model.fc = nn.Linear(input_features, num_classes)

    elif model_name == "densenet121":
        input_features = model.classifier.in_features
        model.classifier = nn.Linear(input_features, num_classes)

    elif model_name == "vit_b_16":
        input_features = model.heads.head.in_features
        model.heads.head = nn.Linear(input_features, num_classes)

    elif model_name == "swin_t":
        input_features = model.head.in_features
        model.head = nn.Linear(input_features, num_classes)

    else:
        input_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(input_features, num_classes)

    return model


def freeze_backbone(model, model_name):
    """Freeze feature extraction layers and keep the classifier trainable."""
    model_name = model_name.lower().strip()

    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported model: {model_name}")

    for parameter in model.parameters():
        parameter.requires_grad = False

    if model_name == "resnet50":
        classifier = model.fc

    elif model_name == "densenet121":
        classifier = model.classifier

    elif model_name == "vit_b_16":
        classifier = model.heads

    elif model_name == "swin_t":
        classifier = model.head

    else:
        classifier = model.classifier[-1]

    for parameter in classifier.parameters():
        parameter.requires_grad = True

    return model

def configure_finetuning(
    model,
    model_name,
    strategy="feature_extraction",
    unfreeze_last_n=1,
):
    """
    Configure which model layers are trainable.

    Strategies:
        feature_extraction: train classifier only.
        partial_finetune: train classifier and selected final backbone stages.
        full_finetune: train the entire model.
    """
    model_name = model_name.lower().strip()

    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported model: {model_name}")

    if strategy not in {
        "feature_extraction",
        "partial_finetune",
        "full_finetune",
    }:
        raise ValueError(f"Unsupported fine-tuning strategy: {strategy}")

    if not isinstance(unfreeze_last_n, int) or unfreeze_last_n < 1:
        raise ValueError("unfreeze_last_n must be a positive integer.")

    # Full fine-tuning: all parameters are trainable.
    if strategy == "full_finetune":
        for parameter in model.parameters():
            parameter.requires_grad = True
        return model

    # Freeze everything before selectively enabling layers.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Identify the classification head.
    if model_name == "resnet50":
        classifier = model.fc
    elif model_name == "densenet121":
        classifier = model.classifier
    elif model_name == "vit_b_16":
        classifier = model.heads
    elif model_name == "swin_t":
        classifier = model.head
    else:
        classifier = model.classifier[-1]

    # The classification head is always trainable.
    for parameter in classifier.parameters():
        parameter.requires_grad = True

    if strategy == "feature_extraction":
        return model

    # Identify backbone stages from last to first.
    if model_name == "resnet50":
        stages = [
            model.layer4,
            model.layer3,
            model.layer2,
            model.layer1,
        ]

    elif model_name == "densenet121":
        stages = [
            module
            for name, module in reversed(
                list(model.features.named_children())
            )
            if name.startswith(("denseblock", "transition"))
        ]

    elif model_name in {"efficientnet_b0", "mobilenet_v3_large"}:
        stages = list(reversed(list(model.features.children())))

    elif model_name == "convnext_tiny":
        stages = list(reversed(list(model.features.children())))

    elif model_name == "vit_b_16":
        stages = list(reversed(list(model.encoder.layers.children())))

    elif model_name == "swin_t":
        stages = list(reversed(list(model.features.children())))

    else:
        raise ValueError(
            f"Fine-tuning stages are not configured for {model_name}"
        )

    if not stages:
        raise ValueError(
            f"No fine-tuning stages found for {model_name}"
        )

    # Unfreeze the requested number of final backbone stages.
    for stage in stages[:unfreeze_last_n]:
        for parameter in stage.parameters():
            parameter.requires_grad = True

    return model
