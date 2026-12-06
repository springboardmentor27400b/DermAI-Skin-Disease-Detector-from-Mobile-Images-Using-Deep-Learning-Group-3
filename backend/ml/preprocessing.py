"""Shared image geometry and model tensor transforms for train and inference."""

from __future__ import annotations

from PIL import Image, ImageOps

CANVAS_SIZE = 512
INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def prepare_pil_image(image: Image.Image) -> Image.Image:
    """Apply the shared EXIF, RGB, aspect-fit, and white-letterbox steps."""
    prepared = ImageOps.exif_transpose(image).convert("RGB")
    prepared.thumbnail((CANVAS_SIZE, CANVAS_SIZE), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "white")
    canvas.paste(
        prepared,
        ((CANVAS_SIZE - prepared.width) // 2, (CANVAS_SIZE - prepared.height) // 2),
    )
    return canvas


def build_tensor_transform(training: bool = False):
    """Build one model-input transform; stochastic operations are train-only."""
    from torchvision import transforms

    steps = [transforms.Resize((INPUT_SIZE, INPUT_SIZE))]
    if training:
        steps.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomAffine(
                    degrees=15,
                    translate=(0.02, 0.02),
                    scale=(0.95, 1.05),
                    fill=(255, 255, 255),
                ),
            ]
        )
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(steps)
