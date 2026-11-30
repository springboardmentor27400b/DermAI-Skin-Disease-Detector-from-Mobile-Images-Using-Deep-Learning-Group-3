import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two convolution layers with batch normalization and ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    """
    Lightweight U-Net for binary skin-lesion segmentation.

    Input: RGB image tensor [B, 3, H, W]
    Output: raw segmentation logits [B, 1, H, W]

    Apply sigmoid to logits to obtain probabilities.
    """

    def __init__(self, in_channels=3, out_channels=1, base_channels=16):
        super().__init__()

        if in_channels < 1 or out_channels < 1 or base_channels < 1:
            raise ValueError("Channel counts must be positive.")

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = DoubleConv(base_channels, base_channels * 2)
        self.down2 = DoubleConv(base_channels * 2, base_channels * 4)
        self.down3 = DoubleConv(base_channels * 4, base_channels * 8)
        self.down4 = DoubleConv(base_channels * 8, base_channels * 16)

        self.up4 = nn.ConvTranspose2d(
            base_channels * 16, base_channels * 8, kernel_size=2, stride=2
        )
        self.conv4 = DoubleConv(base_channels * 16, base_channels * 8)

        self.up3 = nn.ConvTranspose2d(
            base_channels * 8, base_channels * 4, kernel_size=2, stride=2
        )
        self.conv3 = DoubleConv(base_channels * 8, base_channels * 4)

        self.up2 = nn.ConvTranspose2d(
            base_channels * 4, base_channels * 2, kernel_size=2, stride=2
        )
        self.conv2 = DoubleConv(base_channels * 4, base_channels * 2)

        self.up1 = nn.ConvTranspose2d(
            base_channels * 2, base_channels, kernel_size=2, stride=2
        )
        self.conv1 = DoubleConv(base_channels * 2, base_channels)

        self.out = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    @staticmethod
    def _match_size(x, reference):
        if x.shape[-2:] != reference.shape[-2:]:
            x = F.interpolate(
                x,
                size=reference.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return x

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError("Input must have shape [B, C, H, W].")

        if min(x.shape[-2:]) < 16:
            raise ValueError("Input height and width must be at least 16.")

        x1 = self.inc(x)
        x2 = self.down1(self.pool(x1))
        x3 = self.down2(self.pool(x2))
        x4 = self.down3(self.pool(x3))
        x5 = self.down4(self.pool(x4))

        x = self.up4(x5)
        x = self._match_size(x, x4)
        x = self.conv4(torch.cat([x4, x], dim=1))

        x = self.up3(x)
        x = self._match_size(x, x3)
        x = self.conv3(torch.cat([x3, x], dim=1))

        x = self.up2(x)
        x = self._match_size(x, x2)
        x = self.conv2(torch.cat([x2, x], dim=1))

        x = self.up1(x)
        x = self._match_size(x, x1)
        x = self.conv1(torch.cat([x1, x], dim=1))

        return self.out(x)
