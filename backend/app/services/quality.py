"""Independent, heuristic photo-quality checks for the DermAI upload workflow.

Thresholds are starting points and must be calibrated on representative mobile
photos. Lesion visibility/framing use a candidate proposal and are not clinical
segmentation. Occlusion is confirmed by the user because no validated detector is
available in this project.
"""
import datetime as dt
import io

import numpy as np
from PIL import Image, ImageOps

from ..config import settings

# Starting thresholds; calibrate against representative capture conditions.
BLUR_MIN = 12.0
LOW_LIGHT_MIN = 40.0
OVEREXPOSURE_MEAN_MAX = 225.0
CONTRAST_MIN = 14.0
CLIPPED_PIXEL_MAX = 0.25


class QualityError(ValueError):
    pass


class UploadTooLargeError(QualityError):
    pass


async def read_upload_bounded(upload, limit_bytes: int | None = None,
                              chunk_size: int = 1024 * 1024) -> bytes:
    """Read an uploaded image without buffering more than the configured limit."""
    limit = limit_bytes if limit_bytes is not None else settings.max_upload_mb * 1024 * 1024
    if limit < 1 or chunk_size < 1:
        raise ValueError("Upload size limit and chunk size must be positive")
    data = bytearray()
    while len(data) <= limit:
        chunk = await upload.read(min(chunk_size, limit + 1 - len(data)))
        if not chunk:
            break
        data.extend(chunk)
    if len(data) > limit:
        size_mb = max(1, int(np.ceil(limit / (1024 * 1024))))
        raise UploadTooLargeError(f"Image exceeds the {size_mb} MB upload limit")
    return bytes(data)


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
    im = ImageOps.exif_transpose(im)  # apply EXIF orientation exactly once to decoded pixels
    # Grayscale/palette images become RGB; transparency is composited onto white.
    if "A" in im.getbands() or "transparency" in im.info:
        rgba = im.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        im = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        im = im.convert("RGB")
    # Resolution is graded below so low-resolution uploads can receive a useful
    # quality result and recapture guidance instead of a generic decode error.
    return im


def assess(im: Image.Image) -> dict:
    small = im.copy()
    small.thumbnail((256, 256))
    g = np.asarray(small.convert("L"), dtype=np.float32)
    if min(g.shape) >= 3:
        lap = (4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1]
               - g[1:-1, :-2] - g[1:-1, 2:])
        blur = float(lap.var())
    else:
        blur = 0.0
    bright, contrast = float(g.mean()), float(g.std())
    over, under = float((g > 250).mean()), float((g < 10).mean())
    min_side = min(im.size)
    checks = {
        "sharp": blur > BLUR_MIN,
        "low_light": bright >= LOW_LIGHT_MIN,
        "overexposure": bright <= OVEREXPOSURE_MEAN_MAX and over <= CLIPPED_PIXEL_MAX,
        "underexposure": under <= CLIPPED_PIXEL_MAX,
        "contrast": contrast > CONTRAST_MIN,
        "resolution": min_side >= settings.min_side_px,
        # Filled by the lesion-proposal and user-review stages, respectively.
        "lesion_visible": None,
        "excessive_background": None,
        "lesion_complete": None,
        "occlusion": None,
    }
    severe = (blur < BLUR_MIN / 3 or bright < 25 or bright > 240
              or min_side < settings.min_side_px)
    return finalize({
        "width": im.width,
        "height": im.height,
        "minimum_side_px": settings.min_side_px,
        "blur": round(blur, 1),
        "brightness": round(bright, 1),
        "overexposed_fraction": round(over, 4),
        "underexposed_fraction": round(under, 4),
        "contrast": round(contrast, 1),
        "severe": severe,
        "checks": checks,
    })


def add_lesion_check(q: dict, area_fraction: float, border: float = 0.0,
                     usable: bool = True, method: str | None = None) -> dict:
    # Only a trained segmentation model may turn candidate geometry into a
    # gating decision. Classical/user-guided proposals are surfaced as signals,
    # not used to reject photos because their framing is not calibrated.
    valid = usable and 0.005 < area_fraction < 0.85
    candidate_signals = {
        "lesion_visible": valid if usable else None,
        # Check values consistently mean pass=True and fail=False.
        "excessive_background": area_fraction >= 0.03 if usable else None,
        "lesion_complete": (border < 0.05) if valid else None,
    }
    trusted = method == "trained-unet"
    for name, value in candidate_signals.items():
        q["checks"][name] = value if trusted else None
    q["lesion_visibility"] = {
        "status": "candidate" if usable else "not_assessed",
        "method": "candidate region proposal",
        "validated": trusted,
        "candidate_signals": candidate_signals,
    }
    return finalize(q)


def add_occlusion_check(q: dict, occlusion_present: bool | None = None) -> dict:
    """Record user visual review; true means the lesion is obstructed."""
    q["checks"]["occlusion"] = None if occlusion_present is None else not occlusion_present
    if occlusion_present is True:
        q["severe"] = True  # an obscured target should be recaptured before screening
    q["occlusion_review"] = {
        "status": "needs_visual_review" if occlusion_present is None else "user_reviewed",
        "occlusion_present": occlusion_present,
        "automated_detection": False,
    }
    return finalize(q)


def exif_date(raw: bytes):
    """Capture date only (YYYY-MM-DD). Never persist other EXIF fields like GPS."""
    try:
        ex = Image.open(io.BytesIO(raw)).getexif()
        v = ex.get_ifd(0x8769).get(36867) or ex.get(306)
        return dt.datetime.strptime(str(v)[:10], "%Y:%m:%d").date().isoformat()
    except Exception:  # noqa: BLE001
        return None


def finalize(q: dict) -> dict:
    checks = q["checks"]
    failed = [k for k, value in checks.items() if value is False]
    pending = [k for k, value in checks.items() if value is None]
    q["failed"] = failed
    q["pending"] = pending
    q["label"] = "Poor" if q.get("severe") or len(failed) > 1 else "Acceptable" if failed or pending else "Good"
    q["category"] = {"Good": "Good Quality", "Acceptable": "Acceptable Quality", "Poor": "Poor Quality"}[q["label"]]
    return q
