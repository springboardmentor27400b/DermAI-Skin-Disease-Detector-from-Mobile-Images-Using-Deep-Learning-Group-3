import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class AttentionGate(nn.Module):
    """Attention gate for filtering encoder features."""

    def __init__(self, skip_channels, gate_channels, intermediate_channels):
        super().__init__()

        self.skip_projection = nn.Sequential(
            nn.Conv2d(skip_channels, intermediate_channels, 1, bias=False),
            nn.BatchNorm2d(intermediate_channels),
        )

        self.gate_projection = nn.Sequential(
            nn.Conv2d(gate_channels, intermediate_channels, 1, bias=False),
            nn.BatchNorm2d(intermediate_channels),
        )

        self.attention = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(intermediate_channels, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, skip, gate):
        gate = F.interpolate(
            gate, size=skip.shape[-2:],
            mode="bilinear", align_corners=False
        )

        combined = self.skip_projection(skip) + self.gate_projection(gate)
        attention_map = self.attention(combined)

        return skip * attention_map


class AttentionUNet(nn.Module):
    """
    Attention U-Net for binary skin-lesion segmentation.

    Input:  [B, 3, H, W]
    Output: [B, 1, H, W] raw segmentation logits.
    """

    def __init__(self, in_channels=3, out_channels=1, base_channels=16):
        super().__init__()

        if min(in_channels, out_channels, base_channels) < 1:
            raise ValueError("Channel counts must be positive.")

        filters = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        ]

        self.pool = nn.MaxPool2d(2, 2)

        self.enc1 = ConvBlock(in_channels, filters[0])
        self.enc2 = ConvBlock(filters[0], filters[1])
        self.enc3 = ConvBlock(filters[1], filters[2])
        self.enc4 = ConvBlock(filters[2], filters[3])
        self.bottleneck = ConvBlock(filters[3], filters[4])

        self.up4 = nn.ConvTranspose2d(filters[4], filters[3], 2, 2)
        self.att4 = AttentionGate(filters[3], filters[3], filters[3] // 2)
        self.dec4 = ConvBlock(filters[3] * 2, filters[3])

        self.up3 = nn.ConvTranspose2d(filters[3], filters[2], 2, 2)
        self.att3 = AttentionGate(filters[2], filters[2], filters[2] // 2)
        self.dec3 = ConvBlock(filters[2] * 2, filters[2])

        self.up2 = nn.ConvTranspose2d(filters[2], filters[1], 2, 2)
        self.att2 = AttentionGate(filters[1], filters[1], filters[1] // 2)
        self.dec2 = ConvBlock(filters[1] * 2, filters[1])

        self.up1 = nn.ConvTranspose2d(filters[1], filters[0], 2, 2)
        self.att1 = AttentionGate(filters[0], filters[0], filters[0] // 2)
        self.dec1 = ConvBlock(filters[0] * 2, filters[0])

        self.final = nn.Conv2d(filters[0], out_channels, 1)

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

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = self._match_size(d4, e4)
        a4 = self.att4(e4, d4)
        d4 = self.dec4(torch.cat([a4, d4], dim=1))

        d3 = self.up3(d4)
        d3 = self._match_size(d3, e3)
        a3 = self.att3(e3, d3)
        d3 = self.dec3(torch.cat([a3, d3], dim=1))

        d2 = self.up2(d3)
        d2 = self._match_size(d2, e2)
        a2 = self.att2(e2, d2)
        d2 = self.dec2(torch.cat([a2, d2], dim=1))

        d1 = self.up1(d2)
        d1 = self._match_size(d1, e1)
        a1 = self.att1(e1, d1)
        d1 = self.dec1(torch.cat([a1, d1], dim=1))

        return self.final(d1)
