"""Classical lesion-region baseline (no masks in PAD-UFES-20, so no trained segmenter).
Estimates skin background from the image border and thresholds colour distance (Otsu).
Replace with U-Net / DeepLabV3+ if you obtain mask annotations."""
import numpy as np
from PIL import Image


def _otsu(vals: np.ndarray) -> float:
    hist, edges = np.histogram(vals, bins=64)
    p = hist / max(hist.sum(), 1)
    w = np.cumsum(p)
    mu = np.cumsum(p * edges[:-1])
    sb = (mu[-1] * w - mu) ** 2 / np.clip(w * (1 - w), 1e-9, None)
    return float(edges[int(np.argmax(sb))])


def segment(im: Image.Image) -> dict:
    s = 128
    a = np.asarray(im.resize((s, s)), dtype=np.float32)
    b = s // 10
    ring = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    dist = np.linalg.norm(a - np.median(ring, axis=0), axis=2)
    mask = dist > _otsu(dist.ravel())
    frac = float(mask.mean())
    if frac < 0.005 or frac > 0.9:  # degenerate: fall back to the whole image
        return {"mask": np.ones((s, s), bool) if frac > 0.9 else mask, "bbox": (0.0, 0.0, 1.0, 1.0), "area": frac, "border": 0.0}
    ys, xs = np.where(mask)
    x0, x1 = np.percentile(xs, [1, 99]) / s
    y0, y1 = np.percentile(ys, [1, 99]) / s
    edge = int(mask[0].sum() + mask[-1].sum() + mask[:, 0].sum() + mask[:, -1].sum())
    return {"mask": mask, "bbox": (float(x0), float(y0), float(x1), float(y1)), "area": frac, "border": edge / (4 * s)}


def overlay_mask(im: Image.Image, mask: np.ndarray) -> Image.Image:
    base = im.copy()
    base.thumbnail((512, 512))
    m = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize(base.size))
    arr = np.asarray(base, dtype=np.float32)
    edge = (m > 127) ^ np.roll(m > 127, 1, axis=0)
    tint = arr.copy()
    tint[m > 127] = tint[m > 127] * 0.7 + np.array([0, 120, 255]) * 0.3
    tint[edge] = [255, 255, 0]
    return Image.fromarray(tint.astype(np.uint8))
