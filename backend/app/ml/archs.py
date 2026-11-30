"""Model constructors used to load optional backend checkpoints."""
ARCHS = ["resnet50", "densenet121", "efficientnet_b0", "mobilenet_v2", "mobilenet_v3_large",
         "convnext_tiny", "resnet50_multiscale_fusion", "vit_b_16", "swin_t", "vit_tiny"]


def _resnet50_multiscale_fusion(n_classes: int, pretrained: bool = True):
    """Fuse pooled features from all four ResNet stages for multi-scale classification."""
    import torch
    import torch.nn as nn
    from torchvision import models as m

    backbone = m.resnet50(weights="DEFAULT" if pretrained else None)

    class MultiScaleFusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1, self.bn1 = backbone.conv1, backbone.bn1
            self.relu, self.maxpool = backbone.relu, backbone.maxpool
            self.layer1, self.layer2 = backbone.layer1, backbone.layer2
            self.layer3, self.layer4 = backbone.layer3, backbone.layer4
            self.projections = nn.ModuleList([
                nn.Sequential(nn.Conv2d(channels, 128, kernel_size=1, bias=False),
                              nn.BatchNorm2d(128), nn.ReLU(inplace=True))
                for channels in (256, 512, 1024, 2048)
            ])
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(512, n_classes))

        def forward(self, image):
            x = self.maxpool(self.relu(self.bn1(self.conv1(image))))
            features = []
            for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
                x = stage(x)
                features.append(x)
            scales = [self.pool(project(feature)).flatten(1)
                      for project, feature in zip(self.projections, features)]
            return self.classifier(torch.cat(scales, dim=1))

    return MultiScaleFusion()


def _tiny_vit(n_classes: int):
    """Compact patch transformer for small-data, CPU-friendly experiments."""
    import torch
    import torch.nn as nn

    class AttentionBlock(nn.Module):
        def __init__(self, width, heads):
            super().__init__()
            self.norm1 = nn.LayerNorm(width)
            self.attention = nn.MultiheadAttention(width, heads, dropout=0.1, batch_first=True)
            self.norm2 = nn.LayerNorm(width)
            self.mlp = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(),
                                     nn.Dropout(0.1), nn.Linear(width * 4, width))
            self.last_attention = None

        def forward(self, tokens):
            normalized = self.norm1(tokens)
            attended, weights = self.attention(normalized, normalized, normalized,
                                               need_weights=not self.training,
                                               average_attn_weights=False)
            self.last_attention = weights.detach() if weights is not None else None
            tokens = tokens + attended
            return tokens + self.mlp(self.norm2(tokens))

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            width, patch, grid, layers, heads = 96, 16, 14, 4, 4
            self.patch_embed = nn.Conv2d(3, width, kernel_size=patch, stride=patch)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
            self.pos_embed = nn.Parameter(torch.zeros(1, grid * grid + 1, width))
            self.encoder = nn.ModuleList([AttentionBlock(width, heads) for _ in range(layers)])
            self.norm = nn.LayerNorm(width)
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

        def forward(self, image):
            tokens = self.patch_embed(image).flatten(2).transpose(1, 2)
            cls = self.cls_token.expand(tokens.shape[0], -1, -1)
            tokens = torch.cat((cls, tokens), dim=1)
            if tokens.shape[1] != self.pos_embed.shape[1]:
                side = int((tokens.shape[1] - 1) ** 0.5)
                position = self.pos_embed[:, 1:].transpose(1, 2).reshape(1, -1, 14, 14)
                position = nn.functional.interpolate(position, size=(side, side), mode="bicubic",
                                                     align_corners=False)
                position = position.flatten(2).transpose(1, 2)
                pos = torch.cat((self.pos_embed[:, :1], position), dim=1)
            else:
                pos = self.pos_embed
            tokens = tokens + pos
            for block in self.encoder:
                tokens = block(tokens)
            return self.norm(tokens[:, 0])

        def attention_rollout(self, output_size):
            """Return class-token attention rollout as an input-sized heatmap."""
            attentions = [block.last_attention for block in self.encoder]
            if not attentions or any(value is None for value in attentions):
                return None
            joint = torch.eye(attentions[0].shape[-1], device=attentions[0].device)
            for value in attentions:
                matrix = value[0].mean(dim=0)
                matrix = matrix + torch.eye(matrix.shape[0], device=matrix.device)
                matrix = matrix / matrix.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                joint = matrix @ joint
            patch_scores = joint[0, 1:]
            side = int(patch_scores.numel() ** 0.5)
            heatmap = patch_scores.reshape(1, 1, side, side)
            heatmap = nn.functional.interpolate(heatmap, size=output_size, mode="bilinear",
                                                align_corners=False)[0, 0]
            return heatmap

    class TinyVisionTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = Backbone()
            self.head = nn.Linear(96, n_classes)

        def forward(self, image):
            return self.head(self.backbone(image))

    return TinyVisionTransformer()


def build(name: str, n_classes: int, pretrained: bool = True):
    """Returns (model, target_layer). target_layer is None for transformers (saliency fallback is used)."""
    import torch.nn as nn
    from torchvision import models as m

    w = "DEFAULT" if pretrained else None
    if name == "resnet50_multiscale_fusion":
        net = _resnet50_multiscale_fusion(n_classes, pretrained=pretrained)
        return net, net.layer4[-1]
    if name == "resnet50":
        net = m.resnet50(weights=w); net.fc = nn.Linear(net.fc.in_features, n_classes); return net, net.layer4[-1]
    if name == "densenet121":
        net = m.densenet121(weights=w); net.classifier = nn.Linear(net.classifier.in_features, n_classes); return net, net.features[-1]
    if name == "efficientnet_b0":
        net = m.efficientnet_b0(weights=w); net.classifier[1] = nn.Linear(net.classifier[1].in_features, n_classes); return net, net.features[-1]
    if name == "mobilenet_v3_large":
        net = m.mobilenet_v3_large(weights=w); net.classifier[3] = nn.Linear(net.classifier[3].in_features, n_classes); return net, net.features[-1]
    if name == "mobilenet_v2":
        net = m.mobilenet_v2(weights=w); net.classifier[1] = nn.Linear(net.classifier[1].in_features, n_classes); return net, net.features[-1]
    if name == "convnext_tiny":
        net = m.convnext_tiny(weights=w); net.classifier[2] = nn.Linear(net.classifier[2].in_features, n_classes); return net, net.features[-1]
    if name == "vit_b_16":
        net = m.vit_b_16(weights=w); net.heads.head = nn.Linear(net.heads.head.in_features, n_classes); return net, None
    if name == "swin_t":
        net = m.swin_t(weights=w); net.head = nn.Linear(net.head.in_features, n_classes); return net, None
    if name == "vit_tiny":
        net = _tiny_vit(n_classes); return net, None
    raise ValueError(f"Unknown architecture {name}. Choose from {ARCHS}")
