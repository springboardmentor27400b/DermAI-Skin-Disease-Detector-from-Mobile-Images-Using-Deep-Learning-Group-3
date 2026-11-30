import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1):
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = ConvBNReLU(
            in_channels, out_channels, 3,
            stride=stride, padding=1
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv2(self.conv1(x)) + self.shortcut(x))


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling."""

    def __init__(self, in_channels, out_channels=128):
        super().__init__()

        self.branch1 = ConvBNReLU(in_channels, out_channels, 1)

        self.branch2 = ConvBNReLU(
            in_channels, out_channels, 3, padding=6, dilation=6
        )
        self.branch3 = ConvBNReLU(
            in_channels, out_channels, 3, padding=12, dilation=12
        )
        self.branch4 = ConvBNReLU(
            in_channels, out_channels, 3, padding=18, dilation=18
        )

        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.GroupNorm(1, out_channels),
            nn.ReLU(inplace=True),
        )

        self.project = ConvBNReLU(out_channels * 5, out_channels, 1)

    def forward(self, x):
        size = x.shape[-2:]

        pooled = self.pool(x)
        pooled = F.interpolate(
            pooled, size=size, mode="bilinear", align_corners=False
        )

        features = [
            self.branch1(x),
            self.branch2(x),
            self.branch3(x),
            self.branch4(x),
            pooled,
        ]

        return self.project(torch.cat(features, dim=1))


class DeepLabV3Plus(nn.Module):
    """
    Lightweight DeepLabV3+ for binary skin-lesion segmentation.

    Input:  [B, 3, H, W]
    Output: [B, 1, H, W] raw segmentation logits.

    This is a custom lightweight encoder, not a pretrained ResNet.
    """

    def __init__(self, in_channels=3, out_channels=1, base_channels=32):
        super().__init__()

        if min(in_channels, out_channels, base_channels) < 1:
            raise ValueError("Channel counts must be positive.")

        self.stem = nn.Sequential(
            ConvBNReLU(in_channels, base_channels, 3, stride=2, padding=1),
            ConvBNReLU(base_channels, base_channels, 3, padding=1),
        )

        self.low_level = ResidualBlock(
            base_channels, base_channels * 2, stride=2
        )

        self.encoder2 = ResidualBlock(
            base_channels * 2, base_channels * 4, stride=2
        )
        self.encoder3 = ResidualBlock(
            base_channels * 4, base_channels * 8, stride=2
        )
        self.encoder4 = ResidualBlock(
            base_channels * 8, base_channels * 16, stride=2
        )

        self.aspp = ASPP(base_channels * 16, 128)

        self.low_projection = ConvBNReLU(
            base_channels * 2, 48, 1
        )

        self.decoder = nn.Sequential(
            ConvBNReLU(128 + 48, 128, 3, padding=1),
            ConvBNReLU(128, 128, 3, padding=1),
        )

        self.classifier = nn.Conv2d(128, out_channels, 1)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError("Input must have shape [B, C, H, W].")

        if min(x.shape[-2:]) < 32:
            raise ValueError("Input height and width must be at least 32.")

        original_size = x.shape[-2:]

        x = self.stem(x)
        low = self.low_level(x)

        x = self.encoder2(low)
        x = self.encoder3(x)
        x = self.encoder4(x)

        high = self.aspp(x)
        high = F.interpolate(
            high, size=low.shape[-2:],
            mode="bilinear", align_corners=False
        )

        low = self.low_projection(low)

        x = self.decoder(torch.cat([high, low], dim=1))
        x = self.classifier(x)

        return F.interpolate(
            x, size=original_size,
            mode="bilinear", align_corners=False
        )

