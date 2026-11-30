
import torch
import torch.nn as nn
import torch.nn.functional as F


class CheckpointConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class CheckpointUNet(nn.Module):
    """U-Net architecture matching unet_final.pth."""

    def __init__(self):
        super().__init__()

        self.pool = nn.MaxPool2d(2, 2)

        self.enc1 = CheckpointConvBlock(3, 32)
        self.enc2 = CheckpointConvBlock(32, 64)
        self.enc3 = CheckpointConvBlock(64, 128)
        self.enc4 = CheckpointConvBlock(128, 256)

        self.bottleneck = CheckpointConvBlock(256, 512)

        self.up4 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.dec4 = CheckpointConvBlock(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec3 = CheckpointConvBlock(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec2 = CheckpointConvBlock(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.dec1 = CheckpointConvBlock(64, 32)

        self.output = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = F.interpolate(
            d4, size=e4.shape[-2:],
            mode="bilinear", align_corners=False
        )
        d4 = self.dec4(torch.cat([e4, d4], dim=1))

        d3 = self.up3(d4)
        d3 = F.interpolate(
            d3, size=e3.shape[-2:],
            mode="bilinear", align_corners=False
        )
        d3 = self.dec3(torch.cat([e3, d3], dim=1))

        d2 = self.up2(d3)
        d2 = F.interpolate(
            d2, size=e2.shape[-2:],
            mode="bilinear", align_corners=False
        )
        d2 = self.dec2(torch.cat([e2, d2], dim=1))

        d1 = self.up1(d2)
        d1 = F.interpolate(
            d1, size=e1.shape[-2:],
            mode="bilinear", align_corners=False
        )
        d1 = self.dec1(torch.cat([e1, d1], dim=1))

        return self.output(d1)
