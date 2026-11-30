"""Small U-Net baseline for binary dermoscopy lesion segmentation."""
import torch
from torch import nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=(8, 16, 32, 64)):
        super().__init__()
        self.encoders, self.pools = nn.ModuleList(), nn.ModuleList()
        current = in_channels
        for width in features:
            self.encoders.append(DoubleConv(current, width))
            self.pools.append(nn.MaxPool2d(2))
            current = width
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        current = features[-1] * 2
        self.upconvs, self.decoders = nn.ModuleList(), nn.ModuleList()
        for width in reversed(features):
            self.upconvs.append(nn.ConvTranspose2d(current, width, 2, stride=2))
            self.decoders.append(DoubleConv(width * 2, width))
            current = width
        self.output = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for encoder, pool in zip(self.encoders, self.pools):
            x = encoder(x)
            skips.append(x)
            x = pool(x)
        x = self.bottleneck(x)
        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = upconv(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat((skip, x), dim=1))
        return self.output(x)


def soft_dice_loss(logits, targets, eps=1e-6):
    probabilities = torch.sigmoid(logits).flatten(1)
    targets = targets.float().flatten(1)
    intersection = (probabilities * targets).sum(1)
    denominator = probabilities.sum(1) + targets.sum(1)
    return 1 - ((2 * intersection + eps) / (denominator + eps)).mean()


def segmentation_metrics(probabilities, targets, threshold=0.5):
    """Return per-image means and pooled pixel metrics for N x H x W arrays."""
    import numpy as np

    probabilities = np.asarray(probabilities)
    targets = np.asarray(targets) > 0.5
    if probabilities.shape != targets.shape or probabilities.ndim < 2:
        raise ValueError("probabilities and targets must have the same N x H x W shape")
    predicted = probabilities >= threshold
    axes = tuple(range(1, predicted.ndim))
    tp = (predicted & targets).sum(axis=axes).astype(np.float64)
    fp = (predicted & ~targets).sum(axis=axes).astype(np.float64)
    fn = (~predicted & targets).sum(axis=axes).astype(np.float64)
    tn = (~predicted & ~targets).sum(axis=axes).astype(np.float64)
    eps = 1e-8

    def mean_median(values):
        return {"mean": float(values.mean()), "median": float(np.median(values))}

    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    sensitivity = (tp + eps) / (tp + fn + eps)
    specificity = (tn + eps) / (tn + fp + eps)
    accuracy = (tp + tn + eps) / (tp + fp + fn + tn + eps)
    ptp, pfp, pfn, ptn = (v.sum() for v in (tp, fp, fn, tn))
    return {
        "threshold": float(threshold), "image_count": int(len(tp)),
        "per_image": {
            "dice": mean_median(dice), "iou": mean_median(iou),
            "sensitivity": mean_median(sensitivity), "specificity": mean_median(specificity),
            "pixel_accuracy": mean_median(accuracy),
        },
        "pooled_pixels": {
            "dice": float((2 * ptp + eps) / (2 * ptp + pfp + pfn + eps)),
            "iou": float((ptp + eps) / (ptp + pfp + pfn + eps)),
            "sensitivity": float((ptp + eps) / (ptp + pfn + eps)),
            "specificity": float((ptn + eps) / (ptn + pfp + eps)),
            "pixel_accuracy": float((ptp + ptn + eps) / (ptp + pfp + pfn + ptn + eps)),
        },
    }
