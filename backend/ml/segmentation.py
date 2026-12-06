"""Optional binary U-Net segmentation inference and checkpoint loading.

No DermAI lesion masks are available for training. This module provides a
small, modular architecture and a strict interface for externally trained
checkpoints; it does not train or claim a validated model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

SEGMENTATION_INPUT_SIZE = 256
SEGMENTATION_THRESHOLD = 0.5
BASE_CHANNELS = 16


class ConvBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class UNet(nn.Module):
    """Compact four-level U-Net for a single foreground mask channel."""

    def __init__(self, base_channels: int = BASE_CHANNELS):
        super().__init__()
        c1, c2, c3, c4, c5 = (base_channels * factor for factor in (1, 2, 4, 8, 16))
        self.encoder1 = ConvBlock(3, c1)
        self.encoder2 = ConvBlock(c1, c2)
        self.encoder3 = ConvBlock(c2, c3)
        self.encoder4 = ConvBlock(c3, c4)
        self.bottleneck = ConvBlock(c4, c5)
        self.pool = nn.MaxPool2d(2)
        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.decoder4 = ConvBlock(c4 * 2, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.decoder3 = ConvBlock(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.decoder2 = ConvBlock(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.decoder1 = ConvBlock(c1 * 2, c1)
        self.output = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        e1 = self.encoder1(inputs)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        e4 = self.encoder4(self.pool(e3))
        center = self.bottleneck(self.pool(e4))
        d4 = self.decoder4(torch.cat((self.up4(center), e4), dim=1))
        d3 = self.decoder3(torch.cat((self.up3(d4), e3), dim=1))
        d2 = self.decoder2(torch.cat((self.up2(d3), e2), dim=1))
        d1 = self.decoder1(torch.cat((self.up1(d2), e1), dim=1))
        return self.output(d1)


def load_segmentation_model(checkpoint_path: Path, device: str | None = None) -> dict:
    """Load a U-Net checkpoint with explicit input/normalization metadata."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Segmentation checkpoint not found: {checkpoint_path}")
    target_device = torch.device(device or "cpu")
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"Could not safely read segmentation checkpoint: {error}") from error
    if not isinstance(checkpoint, dict) or checkpoint.get("architecture") != "unet":
        raise ValueError("Checkpoint architecture must be 'unet'.")
    if checkpoint.get("input_size") != SEGMENTATION_INPUT_SIZE:
        raise ValueError("Checkpoint input_size must be 256.")
    if checkpoint.get("pixel_range") != "float_0_1_rgb":
        raise ValueError("Checkpoint pixel_range must be 'float_0_1_rgb'.")
    base_channels = checkpoint.get("base_channels", BASE_CHANNELS)
    if not isinstance(base_channels, int) or not 4 <= base_channels <= 64:
        raise ValueError("Checkpoint base_channels must be an integer from 4 to 64.")
    state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint is missing model_state_dict.")

    threshold = checkpoint.get("threshold", SEGMENTATION_THRESHOLD)
    if not isinstance(threshold, (int, float)) or not 0.0 < threshold < 1.0:
        raise ValueError("Checkpoint threshold must be between 0.0 and 1.0.")

    model = UNet(base_channels=base_channels)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise ValueError(f"Checkpoint weights are incompatible with this U-Net: {error}") from error
    try:
        model.to(target_device)
    except RuntimeError:
        if target_device.type != "cuda":
            raise
        target_device = torch.device("cpu")
        model.to(target_device)
    model.eval()
    return {
        "model": model,
        "device": target_device,
        "input_size": SEGMENTATION_INPUT_SIZE,
        "threshold": float(threshold),
        "model_version": str(checkpoint.get("model_version", "external-unet")),
    }


def predict_binary_mask(image: Image.Image, loaded_model: dict) -> tuple[np.ndarray, dict]:
    """Predict a deterministic binary mask from a canonical unenhanced RGB image."""
    model = loaded_model["model"]
    device = loaded_model["device"]
    resized = image.convert("RGB").resize(
        (SEGMENTATION_INPUT_SIZE, SEGMENTATION_INPUT_SIZE), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)

    try:
        tensor = tensor.to(device)
        with torch.inference_mode():
            logits = model(tensor)
    except RuntimeError:
        if device.type != "cuda":
            raise
        # Small-device memory/runtime failures fall back to CPU inference.
        model.to("cpu")
        loaded_model["device"] = torch.device("cpu")
        with torch.inference_mode():
            logits = model(tensor.cpu())

    if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[1] != 1:
        raise ValueError("Segmentation model must return one binary-mask logit channel.")
    probabilities = torch.sigmoid(logits)
    probabilities = F.interpolate(
        probabilities,
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    threshold = float(loaded_model["threshold"])
    mask = (probabilities >= threshold).cpu().numpy()
    return mask, {
        "model_version": loaded_model["model_version"],
        "device": str(loaded_model["device"]),
        "threshold": threshold,
        "mean_probability": float(probabilities.mean().cpu()),
        "probabilities_calibrated": False,
    }
