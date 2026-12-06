"""
Image Quality Assessment for DermAI mobile skin lesion photos.

Implements objective photographic measurements:
1. Resolution: Pixel dimensions, short-side check, and megapixels.
2. Brightness & Illumination: Mean perceptual luminance (ITU-R BT.601) and
   shadow/underexposure detection.
3. Specular Glare / Flash Saturation: Clipped specular highlights detection
   common with smartphone flash on skin lesions.
4. Contrast: Standard deviation of luminance (RMS contrast).
5. Focus / Blur Detection: Variance of the discrete Laplacian operator
   (Pech-Pacheco et al. / standard CV metric). Evaluated on a scale-standardized
   canvas to provide resolution-invariant blur detection.

All thresholds are configurable via the QualityThresholds dataclass.
Checks produce preliminary photographic warnings and recommendations, but do
not block uploads and have not been medically validated.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

QUALITY_DISCLAIMER = (
    "These image quality checks evaluate technical photographic properties "
    "(focus, illumination, contrast, and resolution). They are heuristic "
    "preliminary indicators and do not confirm lesion visibility, diagnostic "
    "adequacy, or the presence or absence of skin disease."
)

ISSUE_GUIDANCE = {
    "resolution": {
        "severity": "Low",
        "why_it_matters": "Fine image detail may be lost.",
        "suggested_action": "Move closer while keeping the image in focus, or use a higher-resolution camera.",
    },
    "brightness": {
        "severity": "High",
        "why_it_matters": "Very dark or bright pixels can hide skin texture and color.",
        "suggested_action": "Use even, diffuse lighting; avoid direct flash and shadows.",
    },
    "glare": {
        "severity": "Medium",
        "why_it_matters": "Bright reflections can obscure surface detail.",
        "suggested_action": "Turn off direct flash and change the camera angle or lighting.",
    },
    "contrast": {
        "severity": "Medium",
        "why_it_matters": "Low tonal variation can make image details harder to distinguish.",
        "suggested_action": "Use even lighting and reposition the camera to reduce shadows and reflections.",
    },
    "blur": {
        "severity": "High",
        "why_it_matters": "Out-of-focus or motion-blurred images lose fine detail.",
        "suggested_action": "Hold the phone steady and tap the lesion center on screen to autofocus before taking the photo.",
    },
}


def _get_quality_category(checks: dict[str, Any]) -> dict[str, Any]:
    """
    Categorize technical photographic quality using existing issue severity.

    These categories are preliminary workflow guidance, not clinical ratings.
    """
    failed_checks = [
        name for name, check in checks.items()
        if not check["passed"]
    ]

    high_severity_failures = [
        name for name in failed_checks
        if ISSUE_GUIDANCE[name]["severity"] == "High"
    ]

    medium_severity_failures = [
        name for name in failed_checks
        if ISSUE_GUIDANCE[name]["severity"] == "Medium"
    ]

    if high_severity_failures:
        category = "Poor"
        explanation = (
            "One or more high-priority technical quality issues need attention."
        )
    elif medium_severity_failures:
        category = "Acceptable"
        explanation = (
            "The image passed high-priority checks but has technical issues "
            "that should be reviewed."
        )
    elif failed_checks:
        category = "Acceptable"
        explanation = (
            "The image has minor technical quality issues that should be reviewed."
        )
    else:
        category = "Good"
        explanation = (
            "All configured technical photographic quality checks passed."
        )

    return {
        "category": category,
        "failed_checks": failed_checks,
        "explanation": explanation,
        "assessment_type": "preliminary_technical_quality",
    }



@dataclass
class QualityThresholds:
    """Configurable quality thresholds with documented default limits."""

    min_short_side_px: int = 256
    min_brightness: float = 40.0
    max_brightness: float = 220.0
    min_contrast_std: float = 15.0
    min_laplacian_variance: float = 12.0
    max_specular_glare_ratio: float = 0.08
    max_shadow_clip_ratio: float = 0.15
    analysis_max_side: int = 512


DEFAULT_THRESHOLDS = QualityThresholds()


def _check_result(
    name: str,
    passed: bool,
    value: Any,
    thresholds: dict[str, Any],
    message: str,
) -> dict[str, Any]:
    return {
        "name": name,
        "passed": passed,
        "value": value,
        "thresholds": thresholds,
        "message": message,
    }


def compute_laplacian_variance(
    grayscale: Image.Image,
    target_max_side: int = 512,
) -> float:
    """
    Compute scale-standardized variance of the discrete 2D Laplacian operator.

    A sharp image with high-frequency edge content yields a high Laplacian
    variance. A blurry, out-of-focus, or motion-degraded image yields a low
    Laplacian variance. Standardizing the maximum evaluation side ensures the
    threshold is comparable across different camera sensor resolutions.
    """
    scaled = grayscale.copy()
    scaled.thumbnail((target_max_side, target_max_side), Image.Resampling.LANCZOS)
    arr = np.asarray(scaled, dtype=np.float32)

    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0

    # 4-neighbor discrete Laplacian: delta I = I(x+1, y) + I(x-1, y) + I(x, y+1) + I(x, y-1) - 4*I(x,y)
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return float(np.var(lap))


def assess_image_quality(
    image: Image.Image,
    thresholds: QualityThresholds | None = None,
) -> dict[str, Any]:
    """
    Assess blur, brightness, contrast, glare, and resolution of an input image.

    Expects an RGB or grayscale PIL Image (post EXIF orientation correction).
    Never raises an exception — returns an informative warning payload if
    corrupt data is encountered so user uploads are not blocked.
    """
    cfg = thresholds or DEFAULT_THRESHOLDS

    try:
        width, height = image.size
        short_side = min(width, height)
        megapixels = round((width * height) / 1_000_000.0, 2)
        aspect_ratio = f"{round(width / max(1, height), 2)}:1"

        # --- 1. Resolution Assessment ---
        resolution_ok = short_side >= cfg.min_short_side_px
        if resolution_ok:
            resolution_msg = (
                f"Resolution {width}×{height} px ({megapixels} MP) meets the "
                f"recommended {cfg.min_short_side_px} px short-side threshold."
            )
        else:
            resolution_msg = (
                f"Image may be too low resolution ({width}×{height} px). "
                f"A short side of at least {cfg.min_short_side_px} px is recommended "
                "to capture fine dermatological lesion patterns."
            )

        # Grayscale conversion for luminance and texture calculations
        grayscale = image.convert("L")
        gray_arr = np.asarray(grayscale, dtype=np.float32)

        # --- 2. Brightness & Exposure Assessment ---
        mean_brightness = float(np.mean(gray_arr))
        shadow_clip_ratio = float(np.mean(gray_arr < 15.0))

        too_dark = (
            mean_brightness < cfg.min_brightness
            or shadow_clip_ratio > cfg.max_shadow_clip_ratio
        )
        too_bright = mean_brightness > cfg.max_brightness
        brightness_ok = not too_dark and not too_bright

        if too_dark:
            brightness_msg = (
                f"Image appears underexposed (average luminance {mean_brightness:.1f} / 255; "
                f"shadow clipping: {shadow_clip_ratio * 100:.1f}%)."
            )
        elif too_bright:
            brightness_msg = (
                f"Image appears overexposed (average luminance {mean_brightness:.1f} / 255; "
                f"maximum threshold is {cfg.max_brightness})."
            )
        else:
            brightness_msg = (
                f"Luminance {mean_brightness:.1f} / 255 is within the acceptable "
                f"range ({cfg.min_brightness}–{cfg.max_brightness})."
            )

        # --- 3. Specular Glare / Flash Saturation ---
        glare_ratio = float(np.mean(gray_arr > 245.0))
        glare_ok = glare_ratio <= cfg.max_specular_glare_ratio

        if glare_ok:
            glare_msg = (
                f"Specular highlight ratio {glare_ratio * 100:.1f}% is acceptable "
                f"(threshold <= {cfg.max_specular_glare_ratio * 100:.0f}%)."
            )
        else:
            glare_msg = (
                f"Specular flash glare detected on {glare_ratio * 100:.1f}% of image. "
                "Direct flash reflections can obscure lesion surface texture."
            )

        # --- 4. Contrast Assessment (RMS Contrast / Luminance Std Dev) ---
        contrast_std = float(np.std(gray_arr))
        contrast_ok = contrast_std >= cfg.min_contrast_std

        if contrast_ok:
            contrast_msg = (
                f"Image contrast score {contrast_std:.1f} is acceptable "
                f"(minimum threshold is {cfg.min_contrast_std})."
            )
        else:
            contrast_msg = (
                f"Low image contrast detected (score {contrast_std:.1f}; "
                f"minimum recommended is {cfg.min_contrast_std})."
            )

        # --- 5. Blur & Focus Assessment (Laplacian Variance) ---
        laplacian_var = compute_laplacian_variance(
            grayscale, target_max_side=cfg.analysis_max_side
        )
        blur_ok = laplacian_var >= cfg.min_laplacian_variance

        if blur_ok:
            blur_msg = (
                f"Sharpness score {laplacian_var:.1f} meets the in-focus "
                f"Laplacian variance threshold ({cfg.min_laplacian_variance})."
            )
        else:
            blur_msg = (
                f"Image appears blurry or out of focus (sharpness score {laplacian_var:.1f}; "
                f"the recommended minimum is {cfg.min_laplacian_variance})."
            )

        checks = {
            "resolution": _check_result(
                "resolution",
                resolution_ok,
                {
                    "width": width,
                    "height": height,
                    "megapixels": megapixels,
                    "aspect_ratio": aspect_ratio,
                },
                {"min_short_side_px": cfg.min_short_side_px},
                resolution_msg,
            ),
            "brightness": _check_result(
                "brightness",
                brightness_ok,
                round(mean_brightness, 1),
                {
                    "min": cfg.min_brightness,
                    "max": cfg.max_brightness,
                    "shadow_clip_percent": round(shadow_clip_ratio * 100, 1),
                },
                brightness_msg,
            ),
            "glare": _check_result(
                "glare",
                glare_ok,
                round(glare_ratio * 100, 1),
                {"max_percent": cfg.max_specular_glare_ratio * 100},
                glare_msg,
            ),
            "contrast": _check_result(
                "contrast",
                contrast_ok,
                round(contrast_std, 1),
                {"min_std": cfg.min_contrast_std},
                contrast_msg,
            ),
            "blur": _check_result(
                "blur",
                blur_ok,
                round(laplacian_var, 1),
                {"min_laplacian_variance": cfg.min_laplacian_variance},
                blur_msg,
            ),
        }

        warnings = [
            check["message"] for check in checks.values() if not check["passed"]
        ]
        status = "ok" if not warnings else "warning"
        quality_category = _get_quality_category(checks)

        # Translate measurable failures into reviewable, actionable feedback.
        # Severity is a workflow hint, not a clinical assessment.
        issues = []
        for key, check in checks.items():
            if check["passed"]:
                continue
            issues.append({
                "check": key,
                "problem": check["message"],
                **ISSUE_GUIDANCE[key],
                "decision": "Retake recommended; you may continue after review.",
                "measured": True,
            })

        # Actionable recommendations based on failing checks
        recommendations = []
        if not blur_ok:
            recommendations.append(ISSUE_GUIDANCE["blur"]["suggested_action"])
        if too_dark:
            recommendations.append(ISSUE_GUIDANCE["brightness"]["suggested_action"])
        if not glare_ok:
            recommendations.append(ISSUE_GUIDANCE["glare"]["suggested_action"])
        if not contrast_ok:
            recommendations.append(ISSUE_GUIDANCE["contrast"]["suggested_action"])
        if not resolution_ok:
            recommendations.append(ISSUE_GUIDANCE["resolution"]["suggested_action"])

        return {
            "status": status,
            "quality_category": quality_category,
            "checks": checks,
            "warnings": warnings,
            "recommendations": recommendations,
            "issues": issues,
            "approximate_assessments": {
                "lesion_visibility": "not_assessed",
                "background_interference": "not_assessed",
            },
            "disclaimer": QUALITY_DISCLAIMER,
        }

    except Exception:
        # Quality assessment must never raise or abort an upload
        return {
            "status": "warning",
            "checks": {},
            "warnings": [
                "Image quality metrics could not be computed for this payload."
            ],
            "recommendations": [
                "Verify that the uploaded file is a valid standard JPEG, PNG, or WebP photo."
            ],
            "disclaimer": QUALITY_DISCLAIMER,
        }
