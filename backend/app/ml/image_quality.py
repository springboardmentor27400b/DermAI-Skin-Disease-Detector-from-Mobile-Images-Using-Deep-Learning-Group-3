"""
DermAI - Clinical Image Quality Evaluation Module (Milestone 2 - Module 11)
Performs automated computer vision quality checks on uploaded skin photos:
1. Blur detection via Laplacian operator variance
2. Brightness & exposure evaluation (underexposure, low-light, overexposure glare)
3. Contrast measurement
4. Minimum clinical resolution validation
5. Synthesis into Good / Acceptable / Poor with clear clinical recapture messages.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger("dermai.quality")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Configurable quality thresholds
BLUR_THRESHOLD_GOOD = 120.0
BLUR_THRESHOLD_ACCEPTABLE = 50.0

BRIGHTNESS_MIN_ACCEPTABLE = 45.0
BRIGHTNESS_OPTIMAL_MIN = 65.0
BRIGHTNESS_OPTIMAL_MAX = 195.0
BRIGHTNESS_MAX_ACCEPTABLE = 215.0

CONTRAST_MIN_ACCEPTABLE = 28.0
MIN_DIMENSION_PIXELS = 180


def load_image_cv(image_input: Union[str, Path, Image.Image, np.ndarray, bytes]) -> np.ndarray:
    """Safely loads an image into BGR/RGB numpy format."""
    if isinstance(image_input, (str, Path)):
        p = Path(image_input)
        if not p.exists():
            raise FileNotFoundError(f"Image not found at {p}")
        bgr = cv2.imread(str(p))
        if bgr is None:
            raise ValueError(f"Could not decode image at {p}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    elif isinstance(image_input, Image.Image):
        return np.array(image_input.convert("RGB"))

    elif isinstance(image_input, bytes):
        arr = np.frombuffer(image_input, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Could not decode image bytes")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    elif isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            return cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        elif image_input.shape[2] == 4:
            return cv2.cvtColor(image_input, cv2.COLOR_RGBA2RGB)
        return image_input

    raise TypeError(f"Unsupported image input type: {type(image_input)}")


def evaluate_image_quality(
    image_input: Union[str, Path, Image.Image, np.ndarray, bytes],
) -> Dict[str, Any]:
    """
    Analyzes an uploaded skin lesion photo and provides an objective quality audit.
    Returns:
        Dictionary containing scores, exposure status, resolution, overall rating,
        and recapture advice when necessary.
    """
    rgb = load_image_cv(image_input)
    height, width, channels = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    issues: List[str] = []
    positive_aspects: List[str] = []

    # 1. Blur Detection via Laplacian Variance (CV_32F cuts memory bandwidth by 2x vs CV_64F)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    blur_score = float(laplacian.var())

    if blur_score >= BLUR_THRESHOLD_GOOD:
        blur_status = "Sharp Focus"
        positive_aspects.append("Lesion edges and skin texture are in clear focus.")
    elif blur_score >= BLUR_THRESHOLD_ACCEPTABLE:
        blur_status = "Slight Softness"
        positive_aspects.append("Focus is adequate for preliminary lesion inspection.")
    else:
        blur_status = "Blurry / Out of Focus"
        issues.append("Camera focus is blurred; fine borders and pigment patterns are obscured.")

    # 2 & 3. Single-pass luminance histogram computes brightness, exposure & contrast together
    total_pixels = float(gray.size)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    bins = np.arange(256, dtype=np.float64)

    mean_brightness = float(np.dot(hist, bins) / total_pixels)
    contrast_score = float(np.sqrt(max(0.0, np.dot(hist, (bins - mean_brightness) ** 2) / total_pixels)))
    overexposed_pixel_pct = float(hist[250:].sum() / total_pixels * 100.0)
    underexposed_pixel_pct = float(hist[:16].sum() / total_pixels * 100.0)

    exposure_status = "Balanced Lighting"
    if overexposed_pixel_pct > 15.0 or mean_brightness > BRIGHTNESS_MAX_ACCEPTABLE:
        exposure_status = "Overexposed / Camera Glare"
        issues.append("High glare or bright flash reflection obscures pigment details.")
    elif underexposed_pixel_pct > 25.0 or mean_brightness < BRIGHTNESS_MIN_ACCEPTABLE:
        exposure_status = "Underexposed / Low Light"
        issues.append("Lighting is too dark; shadowing hides the skin lesion boundaries.")
    elif mean_brightness < BRIGHTNESS_OPTIMAL_MIN:
        exposure_status = "Dim / Sub-optimal Lighting"
        issues.append("Image is slightly dim; natural daylight is recommended.")
    else:
        positive_aspects.append("Exposure and illumination are well-balanced.")

    if contrast_score < CONTRAST_MIN_ACCEPTABLE:
        contrast_status = "Low Contrast"
        issues.append("Contrast between skin background and lesion is very low.")
    else:
        contrast_status = "Good Contrast"
        positive_aspects.append("Lesion contrasts clearly against surrounding healthy skin.")

    # 4. Resolution Validation
    resolution_valid = bool(width >= MIN_DIMENSION_PIXELS and height >= MIN_DIMENSION_PIXELS)
    if not resolution_valid:
        issues.append(f"Image resolution ({width}×{height}) is below recommended minimum ({MIN_DIMENSION_PIXELS}×{MIN_DIMENSION_PIXELS}).")
    else:
        positive_aspects.append(f"Resolution is adequate ({width}×{height} px).")

    # 5. Overall Synthesis Rating
    # Poor Quality if severe blur, extreme darkness, or heavy glare
    if (
        blur_score < BLUR_THRESHOLD_ACCEPTABLE
        or mean_brightness < BRIGHTNESS_MIN_ACCEPTABLE
        or overexposed_pixel_pct > 20.0
        or not resolution_valid
    ):
        overall_rating = "Poor Quality"
        can_proceed_to_ai = False
        recapture_needed = True
        recapture_message = (
            "We detected image quality issues that may reduce the reliability of neural screening. "
            f"Primary findings: {'; '.join(issues)}. "
            "Recommendation: Wipe your phone camera lens, move into bright indirect daylight, "
            "tap the screen directly on the skin spot to lock focus, and retake the photo from 10-15 cm away."
        )
    elif blur_score < BLUR_THRESHOLD_GOOD or len(issues) > 0:
        overall_rating = "Acceptable Quality"
        can_proceed_to_ai = True
        recapture_needed = False
        recapture_message = (
            "Photo quality is acceptable for clinical analysis, though minor lighting or focus limitations were noted. "
            "For highest accuracy, ensure steady hands and even illumination."
        )
    else:
        overall_rating = "Good Quality"
        can_proceed_to_ai = True
        recapture_needed = False
        recapture_message = "Image quality is optimal for deep learning analysis."

    return {
        "overall_quality": overall_rating,
        "can_proceed_to_ai": can_proceed_to_ai,
        "recapture_recommended": recapture_needed,
        "recapture_message": recapture_message,
        "blur_score": round(blur_score, 2),
        "blur_status": blur_status,
        "brightness_score": round(mean_brightness, 2),
        "exposure_status": exposure_status,
        "contrast_score": round(contrast_score, 2),
        "contrast_status": contrast_status,
        "resolution": {"width": width, "height": height},
        "resolution_valid": resolution_valid,
        "issues_detected": issues,
        "positive_aspects": positive_aspects,
    }

