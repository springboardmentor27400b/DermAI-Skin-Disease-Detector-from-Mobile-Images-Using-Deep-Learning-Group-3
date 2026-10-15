"""Raw image -> ROI crop -> colour normalisation -> resize -> model tensor (numpy, torch not required)."""
import numpy as np
from PIL import Image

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
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2 * w, (y0 + y1) / 2 * h
    side = max((x1 - x0) * w, (y1 - y0) * h) * (1 + 2 * margin)
    side = min(max(side, SIZE), min(w, h))
    l = int(min(max(cx - side / 2, 0), w - side))
    t = int(min(max(cy - side / 2, 0), h - side))
    return im.crop((l, t, int(l + side), int(t + side)))


def preprocess(im: Image.Image, bbox) -> tuple[Image.Image, np.ndarray]:
    roi = gray_world(crop_roi(im, bbox)).resize((SIZE, SIZE), Image.BICUBIC)
    arr = (np.asarray(roi, dtype=np.float32) / 255.0 - MEAN) / STD
    return roi, arr.transpose(2, 0, 1).copy()
