"""Raw image -> resize -> ImageNet normalization -> model tensor (numpy, torch not required).

The optional classifier accepts full-frame images. The classical ROI estimate
is used for quality/visualization only and is not used to crop classifier input.
"""
import numpy as np
from PIL import Image, ImageOps

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE = 224


def gray_world(im: Image.Image) -> Image.Image:
    a = np.asarray(im, dtype=np.float32)
    m = a.reshape(-1, 3).mean(0)
    gain = np.clip(m.mean() / np.clip(m, 1, None), 0.8, 1.25)  # mild, to avoid colour artefacts
    return Image.fromarray(np.clip(a * gain, 0, 255).astype(np.uint8))


def crop_roi(im: Image.Image, bbox, margin=0.2) -> Image.Image:
    w, h = im.size
    try:
        values = tuple(float(value) for value in bbox)
    except (TypeError, ValueError) as exc:
        raise ValueError("bbox must contain four normalized coordinates") from exc
    if len(values) != 4:
        raise ValueError("bbox must contain four normalized coordinates")
    x0, y0, x1, y1 = values
    if not all(np.isfinite(values)) or not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("bbox must be a non-empty normalized box within the image")
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("margin must be a finite non-negative number")
    cx, cy = (x0 + x1) / 2 * w, (y0 + y1) / 2 * h
    side = max((x1 - x0) * w, (y1 - y0) * h) * (1 + 2 * margin)
    side = min(max(side, SIZE), min(w, h))
    l = int(min(max(cx - side / 2, 0), w - side))
    t = int(min(max(cy - side / 2, 0), h - side))
    return im.crop((l, t, int(l + side), int(t + side)))


def preprocess(im: Image.Image, bbox=None, size: int = SIZE,
               input_mode: str = "full_frame") -> tuple[Image.Image, np.ndarray]:
    """Prepare the image using the transform recorded by its checkpoint.

    Existing checkpoints use full-frame inputs. ROI mode is available only for
    checkpoints trained with the same crop contract; enabling it for a
    full-frame checkpoint would change its input distribution.
    """
    if not isinstance(im, Image.Image):
        raise TypeError("im must be a decoded PIL Image.Image")
    if im.width < 1 or im.height < 1:
        raise ValueError("im must have non-zero width and height")
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("size must be a positive integer")
    if input_mode not in {"full_frame", "roi"}:
        raise ValueError("input_mode must be 'full_frame' or 'roi'")
    if input_mode == "roi" and bbox is None:
        raise ValueError("ROI input mode requires a lesion bounding box")
    im = ImageOps.exif_transpose(im)
    if "A" in im.getbands() or "transparency" in im.info:
        rgba = im.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        rgb = im.convert("RGB")
    if input_mode == "roi":
        rgb = crop_roi(rgb, bbox)
    # Match the default PIL interpolation used by the training transform.
    resized = rgb.resize((size, size), Image.Resampling.BILINEAR)
    arr = (np.asarray(resized, dtype=np.float32) / 255.0 - MEAN) / STD
    return resized, arr.transpose(2, 0, 1).copy()
