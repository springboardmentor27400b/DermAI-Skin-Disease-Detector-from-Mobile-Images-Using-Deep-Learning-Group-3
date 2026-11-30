"""Predict an ISIC-style binary lesion mask with the trained U-Net baseline."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from segmentation_model import UNet


def predict(image_path: Path, checkpoint_path: Path, mask_path: Path, overlay_path: Path | None = None):
    if not image_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError("Image and trained checkpoint files must exist")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("arch") != "unet_lesion":
        raise ValueError("Checkpoint is not a DermAI ISIC lesion U-Net")
    size = int(checkpoint["input_size"])
    with Image.open(image_path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    original_size = image.size
    resized = image.resize((size, size), Image.Resampling.BILINEAR)
    x = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    model = UNet()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        probability = torch.sigmoid(model(torch.from_numpy(x)[None]))[0, 0].numpy()
    threshold = float(checkpoint.get("threshold", 0.5))
    binary = Image.fromarray(((probability >= threshold) * 255).astype(np.uint8))
    binary = binary.resize(original_size, Image.Resampling.NEAREST)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    binary.save(mask_path)
    if overlay_path:
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        base = np.asarray(image, dtype=np.float32).copy()
        mask = np.asarray(binary) > 0
        interior = np.pad(mask, 1, constant_values=False)
        border = mask & (~interior[:-2, 1:-1] | ~interior[2:, 1:-1]
                         | ~interior[1:-1, :-2] | ~interior[1:-1, 2:])
        base[mask] = base[mask] * 0.65 + np.array([0, 155, 235], dtype=np.float32) * 0.35
        base[border] = (255, 245, 0)
        Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).save(overlay_path)
    return {"input": str(image_path), "mask": str(mask_path), "overlay": str(overlay_path) if overlay_path else None,
            "threshold": threshold, "model": "unet_lesion", "domain": "dermoscopy benchmark only"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("deliverables/model_training/segmentation/isic2016_unet/best.pt"))
    parser.add_argument("--mask", type=Path, default=Path("segmentation_mask.png"))
    parser.add_argument("--overlay", type=Path, default=Path("segmentation_overlay.png"))
    args=parser.parse_args()
    print(json.dumps(predict(args.image, args.checkpoint, args.mask, args.overlay), indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
