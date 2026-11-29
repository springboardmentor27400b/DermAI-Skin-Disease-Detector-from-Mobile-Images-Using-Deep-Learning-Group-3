"""
DermAI Heuristic Image Quality Assessment Module
================================================
Evaluates technical photo quality (sharpness, brightness, contrast, focus score,
resolution, shadow/highlight clipping, occlusion, framing, and local lesion visibility)
for mobile dermatology photographs prior to neural network inference.

Disclaimer:
    These metrics are computational image processing heuristics (OpenCV/NumPy)
    designed to identify technical photograph defects (e.g. motion blur, poor lighting,
    low contrast, low resolution, clipping, occlusion, framing issues) that may compromise
    deep-learning feature extraction.
    They DO NOT assess clinical lesion characteristics, provide a medical diagnosis,
    or guarantee biological hair identification.
"""

from pathlib import Path
import math
from typing import Any, Dict, Optional, Union
import cv2
import numpy as np


# -----------------------------------------------------------------------------
# Module 11 Phase 11.2 Quality Thresholds and Constants
# -----------------------------------------------------------------------------
# Dynamic range clipping thresholds
SHADOW_FLOOR_THRESHOLD = 12             # Grayscale luma <= 12 (bottom ~5% of [0, 255])
MAX_SHADOW_CLIPPING_RATIO = 0.15        # > 15% shadow clipping flags underexposure

HIGHLIGHT_CEILING_THRESHOLD = 245       # Grayscale luma >= 245 (top ~4% of [0, 255])
MAX_HIGHLIGHT_CLIPPING_RATIO = 0.10     # > 10% highlight clipping flags glare/overexposure

# Occlusion and surface artifact thresholds
BLACKHAT_KERNEL_SIZE = (9, 9)          # Elliptical structuring element for linear artifacts
BLACKHAT_INTENSITY_THRESH = 18         # Black-Hat residual intensity cutoff
SOBEL_EDGE_MAGNITUDE_THRESHOLD = 25.0  # Heuristic gradient magnitude cutoff on 3x3 CV_32F Sobel
MIN_ARTIFACT_ASPECT_RATIO = 2.5        # Exclude round pores and compact globules (AR < 2.5)
MAX_OCCLUSION_RATIO = 0.20             # > 20% surface artifact coverage flags occlusion

# Framing and lesion sizing thresholds
MIN_LESION_AREA_RATIO = 0.005          # Exactly 0.5% (minimum contour candidate filter)
WARN_LESION_AREA_RATIO = 0.010         # Exactly 1.0% (framing warning threshold)
MAX_LESION_AREA_RATIO = 0.650          # Exactly 65.0% (maximum candidate contour filter)
MAX_BBOX_COVERAGE = 0.700              # Exactly 70.0% (maximum bounding box coverage filter)
MAX_CENTER_DISTANCE_RATIO = 0.45       # Normalized centroid distance > 0.45 flags off-center lesion
MIN_CONTOUR_SUPPORT_PIXELS = 100       # Minimum pixels required for valid candidate ROI
MIN_ANNULUS_SUPPORT_PIXELS = 100       # Minimum pixels required for valid skin annulus

# Local visibility thresholds
MIN_LOCAL_CONTRAST = 10.0              # Mean luminance difference < 10 flags low visibility

# -----------------------------------------------------------------------------
# Module 11 Phase 11.3 Three-Tier Quality Gate Thresholds
# -----------------------------------------------------------------------------
# Extreme defect thresholds defining "Poor Quality" (gate rejection)
MIN_PREDICTION_SHARPNESS = 35.0         # Sharpness < 35.0 -> Severe blur
MIN_PREDICTION_BRIGHTNESS = 30.0        # Mean brightness < 30.0 -> Severe underexposure
MAX_PREDICTION_BRIGHTNESS = 230.0       # Mean brightness > 230.0 -> Severe overexposure
MAX_PREDICTION_SHADOW_CLIPPING = 0.30   # > 30% shadow clipping -> Extreme shadow loss
MAX_PREDICTION_HIGHLIGHT_CLIPPING = 0.20 # > 20% highlight clipping -> Extreme glare
MAX_PREDICTION_OCCLUSION_RATIO = 0.35   # > 35% artifact coverage -> Extreme occlusion
MIN_ACCEPTABLE_LOCAL_CONTRAST = 5.0    # Local contrast < 5.0 -> Indistinguishable lesion
MIN_PREDICTION_STD = 8.0                # Global luma std < 8.0 -> Blank canvas / uniform field
MIN_PREDICTION_DIMENSION_PX = 224       # Dimension < 224px in width or height


def _error_result(msg: str) -> Dict[str, Any]:
    """
    Returns a standardized dictionary for invalid or unparseable image inputs.
    Preserves sharpness=0.0 and brightness=0.0 as legacy float fallbacks for
    Pydantic ImageUploadResponse compatibility; uncomputable new metrics return None.
    """
    return {
        "error": msg,
        "width": 0,
        "height": 0,
        "sharpness": 0.0,
        "brightness": 0.0,
        "contrast": None,
        "focus_score": None,
        "shadow_clipping_ratio": None,
        "highlight_clipping_ratio": None,
        "occlusion_ratio": None,
        "hair_artifact_ratio": None,
        "marker_artifact_ratio": None,
        "lesion_area_ratio": None,
        "non_lesion_area_ratio": None,
        "local_contrast": None,
        "center_distance_ratio": None,
        "underexposure_status": "unavailable",
        "overexposure_status": "unavailable",
        "occlusion_status": "unavailable",
        "framing_status": "unavailable",
        "visibility_status": "unavailable",
        "quality_status": "Error assessing image quality",
        "quality_tier": "Poor Quality",
        "quality_gate_passed": False,
        "lesion_candidate_detected": False,
        "warnings": [msg],
        "quality_warnings": [msg],
    }


def _compute_clipping_metrics(gray: np.ndarray) -> Dict[str, Any]:
    """
    Computes sensor histogram floor (shadow) and ceiling (highlight) clipping ratios.
    """
    total_pixels = gray.size
    if total_pixels == 0:
        return {
            "shadow_clipping_ratio": None,
            "highlight_clipping_ratio": None,
            "underexposure_status": "unavailable",
            "overexposure_status": "unavailable",
        }

    shadow_pixels = int(np.count_nonzero(gray <= SHADOW_FLOOR_THRESHOLD))
    highlight_pixels = int(np.count_nonzero(gray >= HIGHLIGHT_CEILING_THRESHOLD))

    shadow_ratio = float(shadow_pixels / total_pixels)
    highlight_ratio = float(highlight_pixels / total_pixels)

    underexposure_status = (
        "underexposed" if shadow_ratio > MAX_SHADOW_CLIPPING_RATIO else "normal"
    )
    overexposure_status = (
        "overexposed" if highlight_ratio > MAX_HIGHLIGHT_CLIPPING_RATIO else "normal"
    )

    return {
        "shadow_clipping_ratio": round(shadow_ratio, 4),
        "highlight_clipping_ratio": round(highlight_ratio, 4),
        "underexposure_status": underexposure_status,
        "overexposure_status": overexposure_status,
    }


def _compute_occlusion_metrics(
    gray: np.ndarray,
    rgb: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Evaluates potential occlusion by hair strands, linear surface artifacts,
    and saturated non-skin chromatic markers.
    """
    total_pixels = gray.size
    if total_pixels == 0:
        return {
            "occlusion_ratio": None,
            "hair_artifact_ratio": None,
            "marker_artifact_ratio": None,
            "occlusion_status": "unavailable",
        }

    # 1. Morphological Black-Hat filter
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, BLACKHAT_KERNEL_SIZE)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k9)
    mask_bh = bh > BLACKHAT_INTENSITY_THRESH

    # 2. Spatial Sobel gradient verification
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    mag = cv2.magnitude(sobel_x, sobel_y)
    mask_edge = mag > SOBEL_EDGE_MAGNITUDE_THRESHOLD

    mask_candidate = (mask_bh & mask_edge).astype(np.uint8)

    # 3. Connected-Component Geometric Filtering (cv2.minAreaRect for rotation-invariance)
    hair_mask = np.zeros_like(gray, dtype=np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_candidate, connectivity=8
    )

    for i in range(1, num_labels):
        area_i = stats[i, cv2.CC_STAT_AREA]
        if area_i < 12:
            continue

        pts = np.column_stack(np.where(labels == i))[:, ::-1].astype(np.float32)
        if len(pts) < 5:
            continue

        rect = cv2.minAreaRect(pts)
        box_w, box_h = rect[1]
        l_max = max(box_w, box_h)
        l_min = max(0.5, min(box_w, box_h))
        aspect_ratio = l_max / l_min
        thickness_est = float(area_i) / max(1.0, l_max)

        # Retain thin elongated curvilinear strokes; exclude compact globules and thick folds
        is_curvilinear = (
            (aspect_ratio >= MIN_ARTIFACT_ASPECT_RATIO and l_min <= 8.0)
            or (thickness_est <= 4.0 and area_i >= 25)
        )
        if is_curvilinear:
            hair_mask[labels == i] = 1

    # 4. Saturated non-skin chromatic marker detection (in HSV)
    marker_mask = np.zeros_like(gray, dtype=np.uint8)
    if rgb is not None and rgb.ndim == 3 and rgb.shape[2] == 3:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]

        # Normal skin corridor: H in [0, 28] or [165, 179]
        is_skin_corridor = (h <= 28) | (h >= 165)

        # Foreign marker criteria:
        # a) Non-skin colored ink (cyan, blue, purple, green): H in [35, 155], S >= 60, V >= 40
        is_colored_marker = (~is_skin_corridor) & (h >= 35) & (h <= 155) & (s >= 60) & (v >= 40)
        # b) Dark high-saturation non-skin ink: S >= 70, V < 40, non-skin hue
        is_dark_marker = (~is_skin_corridor) & (s >= 70) & (v < 40)

        marker_mask[(is_colored_marker | is_dark_marker)] = 1

    # 5. Non-double-counted bitwise OR union
    combined_mask = hair_mask | marker_mask
    hair_pixels = int(np.count_nonzero(hair_mask))
    marker_pixels = int(np.count_nonzero(marker_mask))
    combined_pixels = int(np.count_nonzero(combined_mask))

    hair_ratio = float(hair_pixels / total_pixels)
    marker_ratio = float(marker_pixels / total_pixels)
    occlusion_ratio = float(combined_pixels / total_pixels)

    occlusion_status = (
        "occluded" if occlusion_ratio > MAX_OCCLUSION_RATIO else "clear"
    )

    return {
        "occlusion_ratio": round(occlusion_ratio, 4),
        "hair_artifact_ratio": round(hair_ratio, 4),
        "marker_artifact_ratio": round(marker_ratio, 4),
        "occlusion_status": occlusion_status,
    }


def _evaluate_contour_candidate(
    contour: np.ndarray,
    total_area: float,
    width: int,
    height: int,
) -> Optional[Dict[str, Any]]:
    """
    Evaluates a single contour against area thresholds, bounding box coverage,
    and border touch rules. Returns candidate dictionary if valid, None if rejected.
    """
    area = cv2.contourArea(contour)
    if area < total_area * MIN_LESION_AREA_RATIO or area > total_area * MAX_LESION_AREA_RATIO:
        return None

    bx, by, bw, bh = cv2.boundingRect(contour)
    bbox_area = float(bw * bh)
    bbox_cov = bbox_area / total_area

    if bbox_cov > MAX_BBOX_COVERAGE:
        return None

    border_touch_count = (
        (by <= 1) + ((by + bh) >= height - 1) +
        (bx <= 1) + ((bx + bw) >= width - 1)
    )
    if border_touch_count >= 3:
        return None

    center_x = width / 2.0
    center_y = height / 2.0
    max_dist = math.hypot(center_x, center_y)

    moments = cv2.moments(contour)
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
    else:
        cx = bx + bw / 2.0
        cy = by + bh / 2.0

    dist_from_center = math.hypot(cx - center_x, cy - center_y)
    center_factor = max(0.2, 1.0 - (dist_from_center / max_dist)) if max_dist > 0 else 1.0
    border_penalty = 0.7 if border_touch_count > 0 else 1.0

    score = area * center_factor * border_penalty

    return {
        "contour": contour,
        "area": area,
        "area_ratio": area / total_area,
        "bbox": (bx, by, bw, bh),
        "bbox_cov": bbox_cov,
        "cx": cx,
        "cy": cy,
        "dist_from_center": dist_from_center,
        "center_dist_ratio": dist_from_center / max_dist if max_dist > 0 else 0.0,
        "score": score,
    }


def _compute_framing_and_visibility(gray: np.ndarray) -> Dict[str, Any]:
    """
    Evaluates candidate lesion framing, non-lesion field ratio, and local lesion-to-skin contrast.
    """
    height, width = gray.shape[:2]
    total_area = float(width * height)
    if total_area <= 0 or width <= 0 or height <= 0:
        return {
            "lesion_area_ratio": None,
            "non_lesion_area_ratio": None,
            "local_contrast": None,
            "center_distance_ratio": None,
            "framing_status": "indeterminate",
            "visibility_status": "indeterminate",
            "candidate_detected": False,
        }

    # Reject images with virtually no contrast or texture variance
    pixel_std = float(np.std(gray))
    if pixel_std < 8.0:
        return {
            "lesion_area_ratio": None,
            "non_lesion_area_ratio": None,
            "local_contrast": None,
            "center_distance_ratio": None,
            "framing_status": "indeterminate",
            "visibility_status": "indeterminate",
            "candidate_detected": False,
        }

    # Illumination compensation via large Gaussian blur
    kernel_size = max(31, (min(width, height) // 5) | 1)
    bg_estimate = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)

    diff_dark = cv2.subtract(bg_estimate, gray)
    diff_light = cv2.subtract(gray, bg_estimate)

    max_dist = math.hypot(width / 2.0, height / 2.0)
    structuring_elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    valid_candidates = []

    for diff_channel in [diff_dark, diff_light]:
        if np.std(diff_channel) < 4.0:
            continue

        _, thresh = cv2.threshold(
            diff_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        closed_mask = cv2.morphologyEx(
            thresh, cv2.MORPH_CLOSE, structuring_elem, iterations=2
        )
        opened_mask = cv2.morphologyEx(
            closed_mask, cv2.MORPH_OPEN, structuring_elem, iterations=1
        )

        contours, _ = cv2.findContours(
            opened_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            cand = _evaluate_contour_candidate(contour, total_area, width, height)
            if cand is not None:
                valid_candidates.append(cand)

    if not valid_candidates:
        return {
            "lesion_area_ratio": None,
            "non_lesion_area_ratio": None,
            "local_contrast": None,
            "center_distance_ratio": None,
            "framing_status": "indeterminate",
            "visibility_status": "indeterminate",
            "candidate_detected": False,
        }

    # Select best candidate by score
    best = max(valid_candidates, key=lambda c: c["score"])
    best_contour = best["contour"]
    area_ratio = best["area_ratio"]
    center_dist_ratio = best["center_dist_ratio"]

    # Framing status determination
    if area_ratio < WARN_LESION_AREA_RATIO:
        framing_status = "excessive_non_lesion_field"
    elif center_dist_ratio > MAX_CENTER_DISTANCE_RATIO:
        framing_status = "off_center"
    else:
        framing_status = "normal"

    # Local visibility measurement via surrounding skin annulus
    lesion_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(lesion_mask, [best_contour], -1, 255, -1)

    kernel_annulus = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dilated_mask = cv2.dilate(lesion_mask, kernel_annulus)
    annulus_mask = cv2.subtract(dilated_mask, lesion_mask)

    lesion_support = int(np.count_nonzero(lesion_mask))
    annulus_support = int(np.count_nonzero(annulus_mask))

    if (
        lesion_support < MIN_CONTOUR_SUPPORT_PIXELS
        or annulus_support < MIN_ANNULUS_SUPPORT_PIXELS
    ):
        local_contrast = None
        visibility_status = "indeterminate"
    else:
        mean_lesion = float(np.mean(gray[lesion_mask > 0]))
        mean_annulus = float(np.mean(gray[annulus_mask > 0]))
        local_contrast = abs(mean_lesion - mean_annulus)
        visibility_status = (
            "low_visibility" if local_contrast < MIN_LOCAL_CONTRAST else "good_visibility"
        )

    return {
        "lesion_area_ratio": round(area_ratio, 4),
        "non_lesion_area_ratio": round(1.0 - area_ratio, 4),
        "local_contrast": round(local_contrast, 2) if local_contrast is not None else None,
        "center_distance_ratio": round(center_dist_ratio, 4),
        "framing_status": framing_status,
        "visibility_status": visibility_status,
        "candidate_detected": True,
    }


def _classify_three_tier_quality(
    width: int,
    height: int,
    sharpness: float,
    brightness: float,
    contrast: float,
    shadow_clipping_ratio: Optional[float],
    highlight_clipping_ratio: Optional[float],
    occlusion_ratio: Optional[float],
    local_contrast: Optional[float],
    framing_status: str,
    visibility_status: str,
    warnings: list[str],
) -> tuple[str, bool]:
    """
    Classifies image into exactly one of three quality tiers:
    - 'Poor Quality': Has severe optical or photographic defects (fails quality gate).
    - 'Good Quality': Passes all checks with 0 warnings, normal framing, and good visibility.
    - 'Acceptable Quality': Passes basic checks but has minor warnings or non-critical flaws (passes quality gate with advisory).

    Returns:
        (quality_tier, quality_gate_passed)
    """
    # 1. Severe defects triggering "Poor Quality" rejection
    if (
        width < MIN_PREDICTION_DIMENSION_PX
        or height < MIN_PREDICTION_DIMENSION_PX
        or sharpness < MIN_PREDICTION_SHARPNESS
        or brightness < MIN_PREDICTION_BRIGHTNESS
        or brightness > MAX_PREDICTION_BRIGHTNESS
        or (shadow_clipping_ratio is not None and shadow_clipping_ratio > MAX_PREDICTION_SHADOW_CLIPPING)
        or (highlight_clipping_ratio is not None and highlight_clipping_ratio > MAX_PREDICTION_HIGHLIGHT_CLIPPING)
        or (occlusion_ratio is not None and occlusion_ratio > MAX_PREDICTION_OCCLUSION_RATIO)
        or contrast < MIN_PREDICTION_STD
        or (local_contrast is not None and local_contrast < MIN_ACCEPTABLE_LOCAL_CONTRAST)
    ):
        return "Poor Quality", False

    # 2. "Good Quality": Clean capture with 0 warnings, normal framing, and good visibility
    if (
        len(warnings) == 0
        and framing_status == "normal"
        and visibility_status == "good_visibility"
    ):
        return "Good Quality", True

    # 3. "Acceptable Quality": Passes gate with minor warnings, non-critical artifacts, or indeterminate framing
    return "Acceptable Quality", True


def evaluate_image_quality(
    image_path: Optional[Union[str, Path]] = None,
    image_array: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Evaluates optical and technical quality parameters of a skin photograph.

    Args:
        image_path: Path to an image file on disk.
        image_array: Pre-loaded 3-channel RGB NumPy array (H x W x 3).

    Returns:
        Dict containing:
            - width (int): Image width in pixels.
            - height (int): Image height in pixels.
            - sharpness (float): Variance of the Laplacian operator.
            - brightness (float): Mean grayscale intensity [0, 255].
            - contrast (float): Standard deviation of grayscale pixel intensities.
            - focus_score (float): Normalized heuristic focus quality score [0, 100].
            - shadow_clipping_ratio (Optional[float]): Fraction of pixels <= 12.
            - highlight_clipping_ratio (Optional[float]): Fraction of pixels >= 245.
            - occlusion_ratio (Optional[float]): Surface artifact area fraction.
            - hair_artifact_ratio (Optional[float]): Hair artifact fraction.
            - marker_artifact_ratio (Optional[float]): Saturated foreign marker fraction.
            - lesion_area_ratio (Optional[float]): Candidate lesion area fraction.
            - non_lesion_area_ratio (Optional[float]): Non-lesion frame area fraction.
            - local_contrast (Optional[float]): Lesion-to-skin mean luma difference.
            - center_distance_ratio (Optional[float]): Normalized centroid distance.
            - underexposure_status (str): "normal" | "underexposed" | "unavailable".
            - overexposure_status (str): "normal" | "overexposed" | "unavailable".
            - occlusion_status (str): "clear" | "occluded" | "unavailable".
            - framing_status (str): "normal" | "excessive_non_lesion_field" | "off_center" | "indeterminate".
            - visibility_status (str): "good_visibility" | "low_visibility" | "indeterminate".
            - quality_status (str): "Passed basic checks" | "Needs review".
            - warnings (List[str]): Explanatory human-readable warning messages.
            - quality_warnings (List[str]): Alias for warnings.
    """
    # 1. Input acquisition & format standardization
    if image_array is not None:
        image = np.asarray(image_array)
        if image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
            return _error_result("Invalid image array")

        rgb_image = image.astype(np.uint8)
        try:
            gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        except Exception:
            return _error_result("Failed to convert image array to grayscale")

    elif image_path is not None:
        p = Path(image_path)
        if not p.is_file():
            return _error_result("Image not found")

        bgr_image = cv2.imread(str(p))
        if bgr_image is None or bgr_image.size == 0:
            return _error_result("Invalid image")

        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

    else:
        return _error_result("No image provided")

    # 2. Dimensions & Resolution
    height, width = gray.shape[:2]
    if width <= 0 or height <= 0:
        return _error_result("Image has invalid zero dimensions")

    # 3. Sharpness / Blur measurement (Laplacian variance)
    laplacian_val = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(np.var(laplacian_val)) if laplacian_val.size > 0 else 0.0

    # 4. Brightness measurement (Mean grayscale intensity)
    brightness = float(np.mean(gray)) if gray.size > 0 else 0.0

    # 5. Contrast measurement (Standard deviation of grayscale values)
    contrast = float(np.std(gray)) if gray.size > 0 else 0.0

    # 6. Normalized Focus Score [0.0, 100.0]
    safe_sharpness = max(0.0, sharpness)
    focus_score = float(np.clip(100.0 * (1.0 - np.exp(-safe_sharpness / 250.0)), 0.0, 100.0))

    # 7. Additive Module 11 Quality Metrics
    clipping = _compute_clipping_metrics(gray)
    occlusion = _compute_occlusion_metrics(gray, rgb_image)
    framing = _compute_framing_and_visibility(gray)

    # 8. Quality status & heuristic warnings assembly
    warnings = []

    # Resolution warning
    if width < 224 or height < 224:
        warnings.append("Image resolution is low")

    # Blur warning
    if sharpness < 100.0:
        warnings.append("Image may be blurry")

    # Ambient lighting warnings
    if brightness < 50.0:
        warnings.append("Image may be too dark")
    elif brightness > 200.0:
        warnings.append("Image may be too bright")

    # Global contrast warning
    if contrast < 15.0:
        warnings.append("Image has low contrast")

    # Sensor dynamic range clipping warnings
    if clipping["underexposure_status"] == "underexposed":
        warnings.append("Image appears underexposed with crushed shadows (loss of dark detail)")
    if clipping["overexposure_status"] == "overexposed":
        warnings.append("Image exhibits highlight clipping or specular glare")

    # Occlusion warning
    if occlusion["occlusion_status"] == "occluded":
        warnings.append("Image exhibits potential occlusion by hair or linear surface artifacts")

    # Framing warnings
    if framing["framing_status"] == "excessive_non_lesion_field":
        warnings.append("Candidate lesion occupies less than 1% of frame (excessive non-lesion field); capture closer to lesion")
    elif framing["framing_status"] == "off_center":
        warnings.append(
            f"Candidate lesion is off-center (distance ratio: {framing['center_distance_ratio']} > 0.45); center the lesion in frame"
        )

    # Local visibility warning
    if framing["visibility_status"] == "low_visibility":
        warnings.append("Lesion visibility is low: faint contrast between lesion and surrounding skin")

    # Preserve strict two-tier status contract
    quality_status = "Needs review" if warnings else "Passed basic checks"

    # Module 11 Phase 11.3: Three-Tier Quality Gate and Lesion Candidate Detection
    lesion_candidate_detected = bool(framing.get("candidate_detected", False))
    quality_tier, quality_gate_passed = _classify_three_tier_quality(
        width=width,
        height=height,
        sharpness=sharpness,
        brightness=brightness,
        contrast=contrast,
        shadow_clipping_ratio=clipping["shadow_clipping_ratio"],
        highlight_clipping_ratio=clipping["highlight_clipping_ratio"],
        occlusion_ratio=occlusion["occlusion_ratio"],
        local_contrast=framing["local_contrast"],
        framing_status=framing["framing_status"],
        visibility_status=framing["visibility_status"],
        warnings=warnings,
    )

    return {
        "width": width,
        "height": height,
        "sharpness": round(sharpness, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "focus_score": round(focus_score, 2),
        "shadow_clipping_ratio": clipping["shadow_clipping_ratio"],
        "highlight_clipping_ratio": clipping["highlight_clipping_ratio"],
        "occlusion_ratio": occlusion["occlusion_ratio"],
        "hair_artifact_ratio": occlusion["hair_artifact_ratio"],
        "marker_artifact_ratio": occlusion["marker_artifact_ratio"],
        "lesion_area_ratio": framing["lesion_area_ratio"],
        "non_lesion_area_ratio": framing["non_lesion_area_ratio"],
        "local_contrast": framing["local_contrast"],
        "center_distance_ratio": framing["center_distance_ratio"],
        "underexposure_status": clipping["underexposure_status"],
        "overexposure_status": clipping["overexposure_status"],
        "occlusion_status": occlusion["occlusion_status"],
        "framing_status": framing["framing_status"],
        "visibility_status": framing["visibility_status"],
        "quality_status": quality_status,
        "quality_tier": quality_tier,
        "quality_gate_passed": quality_gate_passed,
        "lesion_candidate_detected": lesion_candidate_detected,
        "warnings": warnings,
        "quality_warnings": warnings,
    }


if __name__ == "__main__":
    test_image = input("Enter image path: ")
    result = evaluate_image_quality(image_path=test_image)

    print("\nImage Quality Report")
    print("--------------------")

    for key, value in result.items():
        print(f"{key}: {value}")
