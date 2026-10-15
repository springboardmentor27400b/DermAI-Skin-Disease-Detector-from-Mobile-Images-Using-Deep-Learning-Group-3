"""Architecture registry shared by training (ml/train.py) and serving (backend)."""
ARCHS = ["resnet50", "densenet121", "efficientnet_b0", "mobilenet_v3_large", "convnext_tiny", "vit_b_16", "swin_t"]


def build(name: str, n_classes: int, pretrained: bool = True):
    """Returns (model, target_layer). target_layer is None for transformers (saliency fallback is used)."""
    import torch.nn as nn
    from torchvision import models as m

    w = "DEFAULT" if pretrained else None
    if name == "resnet50":
        net = m.resnet50(weights=w); net.fc = nn.Linear(net.fc.in_features, n_classes); return net, net.layer4[-1]
    if name == "densenet121":
        net = m.densenet121(weights=w); net.classifier = nn.Linear(net.classifier.in_features, n_classes); return net, net.features[-1]
    if name == "efficientnet_b0":
        net = m.efficientnet_b0(weights=w); net.classifier[1] = nn.Linear(net.classifier[1].in_features, n_classes); return net, net.features[-1]
    if name == "mobilenet_v3_large":
        net = m.mobilenet_v3_large(weights=w); net.classifier[3] = nn.Linear(net.classifier[3].in_features, n_classes); return net, net.features[-1]
    if name == "convnext_tiny":
        net = m.convnext_tiny(weights=w); net.classifier[2] = nn.Linear(net.classifier[2].in_features, n_classes); return net, net.features[-1]
    if name == "vit_b_16":
        net = m.vit_b_16(weights=w); net.heads.head = nn.Linear(net.heads.head.in_features, n_classes); return net, None
    if name == "swin_t":
        net = m.swin_t(weights=w); net.head = nn.Linear(net.head.in_features, n_classes); return net, None
    raise ValueError(f"Unknown architecture {name}. Choose from {ARCHS}")
