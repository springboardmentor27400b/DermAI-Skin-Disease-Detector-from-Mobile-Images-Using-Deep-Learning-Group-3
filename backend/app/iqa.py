"""
Image Quality Assessment (IQA) Module for DermAI.

Provides multi-metric heuristic assessment of skin lesion images:
- Laplacian variance for blur detection
- Mean luminance for brightness
- Dark/bright pixel ratios for underexposure/overexposure
- Standard deviation for contrast
- Resolution, aspect ratio, and file integrity validation

NOTE: These heuristic thresholds are experimental research candidates
and are NOT clinically validated diagnostic criteria.
"""

from io import BytesIO
from pathlib import Path
from typing import Any, Union
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import scipy.ndimage as ndi


# -------------------------------------------------------------------------
# Candidate Heuristic Thresholds (Experimental - Research Prototype Only)
# -------------------------------------------------------------------------
BLUR_THRESHOLD_MILD = 100.0       # < 100 indicates noticeable blur
BLUR_THRESHOLD_SEVERE = 50.0      # < 50 indicates severe blur

BRIGHTNESS_MIN_NORMAL = 40.0     # < 40 indicates underexposure
BRIGHTNESS_MAX_NORMAL = 220.0    # > 220 indicates overexposure
BRIGHTNESS_MIN_SEVERE = 25.0     # < 25 indicates severe underexposure
BRIGHTNESS_MAX_SEVERE = 235.0    # > 235 indicates severe overexposure

CONTRAST_MIN_NORMAL = 25.0       # < 25 indicates low contrast
CONTRAST_MIN_SEVERE = 15.0       # < 15 indicates very low contrast

DARK_PIXEL_RATIO_SEVERE = 0.50   # > 50% pixels < 30 luminance
BRIGHT_PIXEL_RATIO_SEVERE = 0.50 # > 50% pixels > 230 luminance

MIN_DIMENSION = 64
MAX_DIMENSION = 8192
EVALUATION_MAX_DIM = 512         # Standardized canvas dimension for reproducible IQA


def _load_image(image_input: Union[str, Path, bytes, Image.Image]) -> tuple[Image.Image, dict]:
    """
    Safely loads and verifies image input, handling EXIF orientation and format metadata.
    """
    meta = {
        "format": "UNKNOWN",
        "original_width": 0,
        "original_height": 0,
        "is_valid": False,
        "error": None,
    }

    if isinstance(image_input, Image.Image):
        img = ImageOps.exif_transpose(image_input).convert("RGB")
        meta["format"] = getattr(image_input, "format", "PIL") or "PIL"
        meta["original_width"], meta["original_height"] = img.size
        meta["is_valid"] = True
        return img, meta

    raw_bytes = None
    if isinstance(image_input, (str, Path)):
        p = Path(image_input)
        if not p.is_file():
            meta["error"] = f"File not found: {p}"
            return None, meta
        try:
            raw_bytes = p.read_bytes()
            meta["format"] = p.suffix.lstrip(".").upper()
        except Exception as e:
            meta["error"] = f"Failed to read image file: {e}"
            return None, meta
    elif isinstance(image_input, (bytes, bytearray)):
        raw_bytes = bytes(image_input)
    else:
        meta["error"] = f"Unsupported image_input type: {type(image_input)}"
        return None, meta

    try:
        # Verify integrity with Pillow
        with Image.open(BytesIO(raw_bytes)) as probe:
            detected_format = probe.format or meta["format"]
            meta["format"] = str(detected_format).upper()
            probe.verify()

        # Open and transpose EXIF
        with Image.open(BytesIO(raw_bytes)) as actual:
            actual = ImageOps.exif_transpose(actual)
            img = actual.convert("RGB")
            meta["original_width"], meta["original_height"] = img.size
            meta["is_valid"] = True
            return img, meta

    except (UnidentifiedImageError, OSError, ValueError) as exc:
        meta["error"] = f"Image integrity or decoding error: {exc}"
        return None, meta


def assess_image_quality(image_input: Union[str, Path, bytes, Image.Image]) -> dict[str, Any]:
    """
    Performs algorithmic image quality assessment.

    Returns structured evaluation with:
    - overall_quality: "good" | "acceptable" | "poor"
    - blur_score: float (Laplacian variance on standardized canvas)
    - brightness_score: float (Mean luminance)
    - contrast_score: float (Standard deviation of luminance)
    - dark_pixel_ratio: float (fraction of pixels with luminance < 30)
    - bright_pixel_ratio: float (fraction of pixels with luminance > 225)
    - exposure_assessment: "normal" | "underexposed" | "overexposed"
    - quality_warnings: list of strings
    - recapture_recommendation: optional string recommendation for the patient
    - assessment_method & assessment_version
    - resolution: width and height
    """
    img, meta = _load_image(image_input)

    if not meta["is_valid"] or img is None:
        return {
            "overall_quality": "poor",
            "is_valid": False,
            "error": meta.get("error") or "Unreadable or corrupted image",
            "blur_score": 0.0,
            "brightness_score": 0.0,
            "contrast_score": 0.0,
            "dark_pixel_ratio": 1.0,
            "bright_pixel_ratio": 0.0,
            "exposure_assessment": "invalid",
            "quality_warnings": ["Image cannot be decoded or verified. File may be corrupted."],
            "recapture_recommendation": "Please upload a valid, uncorrupted image file (JPEG, PNG, or WEBP).",
            "resolution": {"width": 0, "height": 0},
            "format": meta.get("format", "UNKNOWN"),
            "assessment_method": "Heuristic Multimetric IQA (Laplacian, Luminance, Contrast)",
            "assessment_version": "1.0.0-experimental",
            "disclaimer": "Experimental heuristic quality assessment for research decision support. Not clinically certified.",
        }

    orig_w, orig_h = meta["original_width"], meta["original_height"]
    warnings: list[str] = []
    is_poor = False
    is_acceptable = False

    # 1. Resolution Check
    if orig_w < MIN_DIMENSION or orig_h < MIN_DIMENSION:
        warnings.append(f"Image resolution ({orig_w}x{orig_h}) is below minimum requirement ({MIN_DIMENSION}x{MIN_DIMENSION}px).")
        is_poor = True
    elif orig_w > MAX_DIMENSION or orig_h > MAX_DIMENSION:
        warnings.append(f"Image resolution ({orig_w}x{orig_h}) exceeds maximum supported ({MAX_DIMENSION}x{MAX_DIMENSION}px).")
        is_poor = True

    # 2. Standardize dimension for reproducible metric calculation
    # Standardizing to max EVALUATION_MAX_DIM removes megapixel bias from Laplacian variance
    img_eval = img.copy()
    if max(orig_w, orig_h) > EVALUATION_MAX_DIM:
        img_eval.thumbnail((EVALUATION_MAX_DIM, EVALUATION_MAX_DIM), Image.Resampling.LANCZOS)

    # Convert to grayscale luminance array
    gray_img = img_eval.convert("L")
    gray_arr = np.array(gray_img, dtype=np.float64)

    # 3. Blur Assessment (Laplacian Variance)
    # Using 3x3 discrete Laplace operator: [[0, 1, 0], [1, -4, 1], [0, 1, 0]]
    laplacian_matrix = ndi.laplace(gray_arr)
    blur_score = float(np.var(laplacian_matrix))

    if blur_score < BLUR_THRESHOLD_SEVERE:
        warnings.append(f"Severe blur detected (score: {blur_score:.1f} < {BLUR_THRESHOLD_SEVERE}). Details may be obscured.")
        is_poor = True
    elif blur_score < BLUR_THRESHOLD_MILD:
        warnings.append(f"Mild blur detected (score: {blur_score:.1f} < {BLUR_THRESHOLD_MILD}). Fine skin texture may be soft.")
        is_acceptable = True

    # 4. Brightness & Exposure Assessment
    brightness_score = float(np.mean(gray_arr))
    dark_ratio = float(np.mean(gray_arr < 30.0))
    bright_ratio = float(np.mean(gray_arr > 225.0))

    exposure_assessment = "normal"
    if brightness_score < BRIGHTNESS_MIN_SEVERE or dark_ratio > DARK_PIXEL_RATIO_SEVERE:
        exposure_assessment = "underexposed"
        warnings.append(f"Severe underexposure detected (brightness: {brightness_score:.1f}, dark pixels: {dark_ratio*100:.1f}%).")
        is_poor = True
    elif brightness_score > BRIGHTNESS_MAX_SEVERE or bright_ratio > BRIGHT_PIXEL_RATIO_SEVERE:
        exposure_assessment = "overexposed"
        warnings.append(f"Severe overexposure / glare detected (brightness: {brightness_score:.1f}, bright pixels: {bright_ratio*100:.1f}%).")
        is_poor = True
    elif brightness_score < BRIGHTNESS_MIN_NORMAL:
        exposure_assessment = "underexposed"
        warnings.append(f"Image is moderately dark (brightness: {brightness_score:.1f} < {BRIGHTNESS_MIN_NORMAL}).")
        is_acceptable = True
    elif brightness_score > BRIGHTNESS_MAX_NORMAL:
        exposure_assessment = "overexposed"
        warnings.append(f"Image is moderately bright or washed out (brightness: {brightness_score:.1f} > {BRIGHTNESS_MAX_NORMAL}).")
        is_acceptable = True

    # 5. Contrast Assessment
    contrast_score = float(np.std(gray_arr))
    if contrast_score < CONTRAST_MIN_SEVERE:
        warnings.append(f"Extremely low contrast detected (std: {contrast_score:.1f} < {CONTRAST_MIN_SEVERE}). Lesion boundaries may be indistinct.")
        is_poor = True
    elif contrast_score < CONTRAST_MIN_NORMAL:
        warnings.append(f"Low contrast detected (std: {contrast_score:.1f} < {CONTRAST_MIN_NORMAL}).")
        is_acceptable = True

    # 6. Overall Categorization & Recapture Guidance
    if is_poor:
        overall_quality = "poor"
        recapture_recommendation = (
            "Image quality is suboptimal for reliable AI analysis. "
            "Please retake the photo in well-diffused daylight, hold the camera steady to avoid motion blur, "
            "and ensure the skin lesion is in clear focus without camera flash reflection."
        )
    elif is_acceptable:
        overall_quality = "acceptable"
        recapture_recommendation = (
            "Image quality is acceptable for screening review, but improved lighting "
            "and sharper focus would increase analysis confidence."
        )
    else:
        overall_quality = "good"
        recapture_recommendation = None

    return {
        "overall_quality": overall_quality,
        "is_valid": True,
        "blur_score": round(blur_score, 2),
        "brightness_score": round(brightness_score, 2),
        "contrast_score": round(contrast_score, 2),
        "dark_pixel_ratio": round(dark_ratio, 4),
        "bright_pixel_ratio": round(bright_ratio, 4),
        "exposure_assessment": exposure_assessment,
        "quality_warnings": warnings,
        "recapture_recommendation": recapture_recommendation,
        "resolution": {"width": orig_w, "height": orig_h},
        "format": meta["format"],
        "assessment_method": "Heuristic Multimetric IQA (Laplacian, Luminance, Contrast)",
        "assessment_version": "1.0.0-experimental",
        "thresholds_used": {
            "blur_mild": BLUR_THRESHOLD_MILD,
            "blur_severe": BLUR_THRESHOLD_SEVERE,
            "brightness_min": BRIGHTNESS_MIN_NORMAL,
            "brightness_max": BRIGHTNESS_MAX_NORMAL,
            "contrast_min": CONTRAST_MIN_NORMAL,
        },
        "disclaimer": "Experimental heuristic quality assessment for research decision support. Not clinically certified.",
    }
