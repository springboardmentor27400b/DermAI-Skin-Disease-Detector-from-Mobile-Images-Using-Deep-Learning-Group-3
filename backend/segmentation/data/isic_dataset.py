from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class ISICSegmentationDataset(Dataset):
    """ISIC 2018 image and binary lesion-mask dataset."""

    def __init__(self, image_dir, mask_dir, image_size=256):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size

        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

        if not self.mask_dir.is_dir():
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")

        self.samples = []

        for image_path in sorted(self.image_dir.glob("*.jpg")):
            mask_path = self.mask_dir / f"{image_path.stem}_segmentation.png"

            if mask_path.is_file():
                self.samples.append((image_path, mask_path))

        if not self.samples:
            raise RuntimeError("No matching ISIC image-mask pairs found.")

        print(
            f"Loaded {len(self.samples)} image-mask pairs "
            f"from {self.image_dir}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = image.resize(
                (self.image_size, self.image_size),
                Image.Resampling.BILINEAR,
            )
            image_array = np.asarray(image, dtype=np.float32) / 255.0

        with Image.open(mask_path) as mask:
            mask = mask.convert("L")
            mask = mask.resize(
                (self.image_size, self.image_size),
                Image.Resampling.NEAREST,
            )
            mask_array = np.asarray(mask, dtype=np.float32)
            mask_array = (mask_array >= 128).astype(np.float32)

        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        )

        mask_tensor = torch.from_numpy(
            mask_array[None, :, :].copy()
        )

        return image_tensor, mask_tensor
