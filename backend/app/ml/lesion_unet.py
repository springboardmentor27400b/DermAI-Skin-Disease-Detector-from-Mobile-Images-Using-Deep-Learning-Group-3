"""Small binary U-Net for expert-annotated lesion masks."""


def build_unet(in_channels: int = 3, out_channels: int = 1, base_channels: int = 32):
    import torch
    from torch import nn

    class ConvBlock(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.layers(x)

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            widths = [base_channels * (2 ** level) for level in range(5)]
            self.encoder = nn.ModuleList()
            self.pool = nn.MaxPool2d(2)
            previous = in_channels
            for width in widths:
                self.encoder.append(ConvBlock(previous, width))
                previous = width
            self.up = nn.ModuleList()
            self.decoder = nn.ModuleList()
            for level in range(3, -1, -1):
                self.up.append(nn.ConvTranspose2d(widths[level + 1], widths[level], 2, stride=2))
                self.decoder.append(ConvBlock(widths[level] * 2, widths[level]))
            self.output = nn.Conv2d(widths[0], out_channels, kernel_size=1)

        def forward(self, x):
            skips = []
            for level, block in enumerate(self.encoder):
                x = block(x)
                if level < len(self.encoder) - 1:
                    skips.append(x)
                    x = self.pool(x)
            for upsample, block, skip in zip(self.up, self.decoder, reversed(skips)):
                x = upsample(x)
                if x.shape[-2:] != skip.shape[-2:]:
                    x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                x = block(torch.cat((skip, x), dim=1))
            return self.output(x)

    return UNet()
