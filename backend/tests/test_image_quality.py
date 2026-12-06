"""
Unit tests for DermAI Image Quality Assessment module.

Tests actual measurements:
- Laplacian variance focus/blur detection
- Perceptual luminance underexposure and overexposure
- Specular glare / flash saturation
- RMS contrast
- Resolution and Megapixel reporting
- Configurable threshold overrides
- Robust non-raising error handling
"""

import numpy as np
import json
from PIL import Image, ImageFilter
from pathlib import Path

from app.core.image_quality import (
    ISSUE_GUIDANCE,
    QualityThresholds,
    assess_image_quality,
    compute_laplacian_variance,
)


def _create_sharp_test_image(size: tuple[int, int] = (400, 400)) -> Image.Image:
    """Creates a high-contrast patterned image with sharp edges and moderate illumination."""
    arr = np.full((size[1], size[0]), 128, dtype=np.uint8)
    # Add high-contrast geometric shapes with crisp edges
    arr[50:150, 50:150] = 40
    arr[200:320, 200:320] = 210
    arr[100:300, 100:140] = 80
    return Image.fromarray(arr, mode="L").convert("RGB")


def test_sharp_image_passes_quality_checks():
    image = _create_sharp_test_image()
    result = assess_image_quality(image)

    assert result["status"] == "ok"
    assert len(result["warnings"]) == 0
    assert result["checks"]["resolution"]["passed"] is True
    assert result["checks"]["brightness"]["passed"] is True
    assert result["checks"]["contrast"]["passed"] is True
    assert result["checks"]["blur"]["passed"] is True
    assert result["checks"]["glare"]["passed"] is True
    assert result["quality_category"]["category"] == "Good"
    assert "disclaimer" in result


def test_blurred_image_triggers_blur_warning():
    sharp = _create_sharp_test_image()
    # Apply heavy Gaussian blur to destroy high-frequency edge content
    blurred = sharp.filter(ImageFilter.GaussianBlur(radius=8))

    sharp_var = compute_laplacian_variance(sharp.convert("L"))
    blurry_var = compute_laplacian_variance(blurred.convert("L"))

    # Verified Laplacian drop
    assert blurry_var < sharp_var
    assert blurry_var < 10.0

    result = assess_image_quality(blurred)
    assert result["checks"]["blur"]["passed"] is False
    assert any("blurry" in w.lower() for w in result["warnings"])
    assert any("autofocus" in r.lower() for r in result["recommendations"])
    assert result["quality_category"]["category"] == "Poor"


def test_underexposed_image_triggers_brightness_warning():
    # Very dark image (mean luminance < 20)
    arr = np.full((300, 300), 15, dtype=np.uint8)
    dark_img = Image.fromarray(arr, mode="L").convert("RGB")

    result = assess_image_quality(dark_img)
    assert result["checks"]["brightness"]["passed"] is False
    assert any("underexposed" in w.lower() for w in result["warnings"])


def test_overexposed_image_triggers_brightness_warning():
    # Washed out image (mean luminance > 230)
    arr = np.full((300, 300), 240, dtype=np.uint8)
    bright_img = Image.fromarray(arr, mode="L").convert("RGB")

    result = assess_image_quality(bright_img)
    assert result["checks"]["brightness"]["passed"] is False
    assert any("overexposed" in w.lower() for w in result["warnings"])


def test_specular_glare_detection():
    # Image with a large specular reflection patch (>15% of pixels at max saturation 255)
    arr = np.full((300, 300), 120, dtype=np.uint8)
    arr[50:180, 50:180] = 255  # Saturated flash reflection hotspot
    glare_img = Image.fromarray(arr, mode="L").convert("RGB")

    result = assess_image_quality(glare_img)
    assert result["checks"]["glare"]["passed"] is False
    assert any("glare" in w.lower() for w in result["warnings"])
    assert any("flash" in r.lower() for r in result["recommendations"])


def test_low_contrast_image_triggers_warning():
    # Nearly flat, low-contrast image (std dev < 5)
    arr = np.full((300, 300), 128, dtype=np.uint8)
    arr[100:200, 100:200] = 130
    flat_img = Image.fromarray(arr, mode="L").convert("RGB")

    result = assess_image_quality(flat_img)
    assert result["checks"]["contrast"]["passed"] is False
    assert any("low image contrast" in w.lower() for w in result["warnings"])


def test_low_resolution_image_triggers_warning():
    # 128x128 image (below 256px short side)
    small_img = Image.new("RGB", (128, 128))
    pixels = small_img.load()

    for y in range(128):
        for x in range(128):
            value = 80 if (x // 8 + y // 8) % 2 == 0 else 160
            pixels[x, y] = (value, value, value)

    result = assess_image_quality(small_img)

    assert result["checks"]["resolution"]["passed"] is False
    assert any("low resolution" in w.lower() for w in result["warnings"])
    assert result["quality_category"]["category"] == "Acceptable"
def test_configurable_thresholds_override():
    # Image with short side 300px passes default 256px, but fails custom 500px threshold
    image = Image.new("RGB", (300, 300), color="gray")

    custom_thresholds = QualityThresholds(min_short_side_px=500)
    result = assess_image_quality(image, thresholds=custom_thresholds)

    assert result["checks"]["resolution"]["passed"] is False
    assert result["checks"]["resolution"]["thresholds"]["min_short_side_px"] == 500


def test_disclaimer_is_always_present():
    image = _create_sharp_test_image()
    result = assess_image_quality(image)
    assert "disclaimer" in result
    assert "preliminary indicators" in result["disclaimer"].lower()


def test_quality_failures_include_actionable_severity_and_avoid_lesion_claims():
    dark_img = Image.new("RGB", (300, 300), color=(10, 10, 10))
    result = assess_image_quality(dark_img)

    issue = next(item for item in result["issues"] if item["check"] == "brightness")
    assert issue["severity"] == "High"
    assert issue["measured"] is True
    assert issue["why_it_matters"]
    assert issue["suggested_action"]
    assert "Retake" in issue["decision"]
    assert result["approximate_assessments"]["lesion_visibility"] == "not_assessed"
    assert result["approximate_assessments"]["background_interference"] == "not_assessed"


def test_frontend_and_backend_quality_feedback_contracts_match():
    feedback_path = Path(__file__).resolve().parents[2] / "frontend" / "src" / "imageQualityFeedback.json"
    frontend_guidance = json.loads(feedback_path.read_text(encoding="utf-8"))

    assert frontend_guidance == ISSUE_GUIDANCE
    assert set(frontend_guidance) == {"resolution", "brightness", "glare", "contrast", "blur"}


def test_blur_warning_uses_clear_spacing_and_complete_sentence():
    image = _create_sharp_test_image().filter(ImageFilter.GaussianBlur(radius=8))
    result = assess_image_quality(image)
    message = result["checks"]["blur"]["message"]

    assert "the recommended minimum is" in message
    assert "threshold>=" not in message
    assert message.endswith(".")
