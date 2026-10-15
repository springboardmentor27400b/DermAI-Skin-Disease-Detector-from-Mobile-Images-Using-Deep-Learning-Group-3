"""Image validation and quality assessment (blur, exposure, contrast, resolution, lesion visibility)."""
import datetime as dt
import io

import numpy as np
from PIL import Image, ImageOps

from ..config import settings

# Starting thresholds. Calibrate them on real phone images from your dataset.
BLUR_MIN = 12.0
BRIGHT_RANGE = (40.0, 225.0)
CONTRAST_MIN = 14.0


class QualityError(ValueError):
    pass


def load_image(raw: bytes) -> Image.Image:
    if len(raw) > settings.max_upload_mb * 1024 * 1024:
        raise QualityError(f"File is larger than {settings.max_upload_mb} MB")
    try:
        Image.open(io.BytesIO(raw)).verify()
        im = Image.open(io.BytesIO(raw))
    except Exception:
        raise QualityError("File is not a valid image")
    if im.format not in ("JPEG", "PNG"):
        raise QualityError("Only JPG and PNG images are supported")
    im = ImageOps.exif_transpose(im).convert("RGB")  # orientation fix; re-encoding drops EXIF/GPS
    if min(im.size) < settings.min_side_px:
        raise QualityError(f"Resolution too low (shorter side must be at least {settings.min_side_px}px)")
    return im


def assess(im: Image.Image) -> dict:
    small = im.copy()
    small.thumbnail((256, 256))
    g = np.asarray(small.convert("L"), dtype=np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    blur, bright, contrast = float(lap.var()), float(g.mean()), float(g.std())
    over, under = float((g > 250).mean()), float((g < 10).mean())
    checks = {
        "sharp": blur > BLUR_MIN,
        "exposure": BRIGHT_RANGE[0] < bright < BRIGHT_RANGE[1] and over < 0.25 and under < 0.25,
        "contrast": contrast > CONTRAST_MIN,
    }
    severe = blur < BLUR_MIN / 3 or bright < 25 or bright > 240  # severely blurred or badly exposed: reject outright
    return finalize({"width": im.width, "height": im.height, "blur": round(blur, 1), "brightness": round(bright, 1),
                     "contrast": round(contrast, 1), "severe": severe, "checks": checks})


def add_lesion_check(q: dict, area_fraction: float, border: float = 0.0) -> dict:
    valid = 0.005 < area_fraction < 0.85
    q["checks"]["lesion_visible"] = valid
    q["checks"]["framing"] = (not valid) or area_fraction >= 0.03  # lesion not tiny in the frame (too much background)
    q["checks"]["lesion_complete"] = (not valid) or border < 0.05  # lesion not cut off by the image edge
    return finalize(q)


def exif_date(raw: bytes):
    """Capture date only (YYYY-MM-DD). Nothing else from EXIF, such as GPS, is ever stored."""
    try:
        ex = Image.open(io.BytesIO(raw)).getexif()
        v = ex.get_ifd(0x8769).get(36867) or ex.get(306)
        return dt.datetime.strptime(str(v)[:10], "%Y:%m:%d").date().isoformat()
    except Exception:  # noqa: BLE001
        return None


def finalize(q: dict) -> dict:
    failed = [k for k, v in q["checks"].items() if not v]
    q["failed"] = failed
    q["label"] = "Poor" if q.get("severe") or len(failed) > 1 else "Acceptable" if failed else "Good"
    return q
