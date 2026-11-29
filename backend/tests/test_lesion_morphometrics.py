"""
backend/tests/test_lesion_morphometrics.py

Tests for DermAI Module 5 Phase 2: Dermatological Morphometrics & ABCDE Feature Extraction.
Verifies:
  - Perfectly circular synthetic lesions (known radius, area, diameter, circularity ~ 1.0)
  - Symmetrical vs. asymmetrical shapes (circle vs. asymmetric teardrop/egg)
  - Regular vs. irregular boundaries (smooth ellipse vs. jagged star/notched contour)
  - Uniform-color vs. variegated multi-color lesions
  - Distinct dermatological color groups (white, red, light brown, dark brown, blue-gray, black)
  - Diameter calculations using known synthetic calipers (Max/Min Feret, equivalent diameter)
  - Physical millimeter conversion with calibration factors
  - Empty, full-frame, and very small mask reliability rejection
  - Invalid mask values and dimension mismatches
  - Non-square image dimension preservation
  - Numerical stability and finite outputs (no NaNs, Infs, or zero-division exceptions)
  - Evolution analysis unavailable baseline state
  - Longitudinal evolution comparison with percentage deltas
  - Original image and mask immutability (zero mutation of caller data)
  - End-to-end adapter integration with SkinLesionSegmenter.segment()
  - Qualitative verification on real PAD-UFES-20 test split images without claiming clinical ground truth
"""

from pathlib import Path
import math
import cv2
import numpy as np
import pytest
from PIL import Image

from lesion_morphometrics import (
    LesionMorphometrics,
    classify_dermatological_color,
    MORPHOMETRICS_DISCLAIMER,
    MEASUREMENT_UNITS,
)
from segmentation import SkinLesionSegmenter


# -----------------------------------------------------------------------------
# Test Helpers
# -----------------------------------------------------------------------------

def _create_synthetic_lesion_and_mask(
    width: int = 240,
    height: int = 240,
    center: tuple = (120, 120),
    radius: int = 35,
    lesion_rgb: tuple = (60, 30, 20),
    skin_rgb: tuple = (210, 180, 160),
) -> tuple:
    """Create a synthetic RGB image and corresponding binary mask."""
    img = np.full((height, width, 3), skin_rgb, dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)

    cv2.circle(img, center, radius, lesion_rgb, -1)
    cv2.circle(mask, center, radius, 255, -1)

    return img, mask


def _create_asymmetric_lesion_and_mask(width: int = 260, height: int = 260) -> tuple:
    """Create an asymmetric teardrop/egg-shaped lesion."""
    img = np.full((height, width, 3), (210, 180, 160), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)

    # Large circle on left + connecting polygon + small circle on right
    cv2.circle(img, (90, 130), 45, (50, 25, 20), -1)
    cv2.circle(mask, (90, 130), 45, 255, -1)

    pts = np.array([[90, 85], [170, 115], [170, 145], [90, 175]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (50, 25, 20))
    cv2.fillPoly(mask, [pts], 255)

    cv2.circle(img, (170, 130), 18, (50, 25, 20), -1)
    cv2.circle(mask, (170, 130), 18, 255, -1)

    return img, mask


def _create_jagged_star_lesion_and_mask(width: int = 240, height: int = 240) -> tuple:
    """Create an irregular, jagged, notched lesion with high border irregularity."""
    img = np.full((height, width, 3), (210, 180, 160), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)

    # 8-point star with deep notches
    cx, cy = width // 2, height // 2
    pts = []
    for i in range(16):
        angle = i * (2.0 * math.pi / 16)
        r = 50 if (i % 2 == 0) else 22
        x = int(cx + r * math.cos(angle))
        y = int(cy + r * math.sin(angle))
        pts.append([x, y])

    poly = np.array(pts, dtype=np.int32)
    cv2.fillPoly(img, [poly], (70, 35, 25))
    cv2.fillPoly(mask, [poly], 255)

    return img, mask


# -----------------------------------------------------------------------------
# 1. Perfectly Circular Synthetic Lesions (Known Ground Truth)
# -----------------------------------------------------------------------------

def test_circular_synthetic_lesion_morphometrics():
    """Verify morphometrics on a known circular synthetic lesion (radius = 35 px)."""
    radius = 35
    img, mask = _create_synthetic_lesion_and_mask(radius=radius)
    engine = LesionMorphometrics()

    result = engine.analyze(img, mask)

    assert result["status"] == "success"
    assert result["disclaimer"] == MORPHOMETRICS_DISCLAIMER
    assert result["units"] == MEASUREMENT_UNITS

    # A: Asymmetry verification (circle is highly symmetric)
    asym = result["asymmetry"]
    assert asym["horizontal_asymmetry"] < 0.05
    assert asym["vertical_asymmetry"] < 0.05
    assert asym["overall_asymmetry_score"] < 0.05
    assert abs(asym["centroid"]["x"] - 120.0) < 1.0
    assert abs(asym["centroid"]["y"] - 120.0) < 1.0

    # B: Border verification (circle has circularity close to 1.0, solidity close to 1.0)
    border = result["border"]
    expected_area = math.pi * (radius ** 2)
    assert abs(border["area_px"] - expected_area) / expected_area < 0.05
    assert 0.85 <= border["circularity"] <= 1.00
    assert 0.95 <= border["solidity"] <= 1.00
    assert border["border_irregularity_score"] < 0.15

    # D: Diameter verification (known diameter = 2 * radius = 70 px)
    diam = result["diameter"]
    assert abs(diam["max_feret_diameter_px"] - 70.0) < 2.0
    assert abs(diam["min_feret_diameter_px"] - 70.0) < 3.0
    assert abs(diam["equivalent_circular_diameter_px"] - 70.0) < 2.0
    assert diam["max_feret_diameter_mm"] is None


# -----------------------------------------------------------------------------
# 2. Symmetrical vs. Asymmetrical Shapes
# -----------------------------------------------------------------------------

def test_asymmetrical_shape_scores_higher_asymmetry():
    """Verify that an asymmetric egg/teardrop shape yields significantly higher asymmetry than a circle."""
    circ_img, circ_mask = _create_synthetic_lesion_and_mask(radius=40)
    asym_img, asym_mask = _create_asymmetric_lesion_and_mask()

    engine = LesionMorphometrics()
    res_circ = engine.analyze(circ_img, circ_mask)
    res_asym = engine.analyze(asym_img, asym_mask)

    circ_score = res_circ["asymmetry"]["overall_asymmetry_score"]
    asym_score = res_asym["asymmetry"]["overall_asymmetry_score"]

    assert asym_score > circ_score * 5
    assert asym_score > 0.10  # Distinct asymmetry detected
    assert res_asym["asymmetry"]["horizontal_asymmetry"] > 0.18
    assert res_asym["asymmetry"]["principal_minor_asymmetry"] > 0.18


# -----------------------------------------------------------------------------
# 3. Regular vs. Irregular Boundaries (Border Analysis)
# -----------------------------------------------------------------------------

def test_jagged_star_border_irregularity():
    """Verify that a deeply notched star contour yields high border irregularity and low circularity/solidity."""
    circ_img, circ_mask = _create_synthetic_lesion_and_mask(radius=40)
    star_img, star_mask = _create_jagged_star_lesion_and_mask()

    engine = LesionMorphometrics()
    res_circ = engine.analyze(circ_img, circ_mask)
    res_star = engine.analyze(star_img, star_mask)

    border_circ = res_circ["border"]
    border_star = res_star["border"]

    # Star has deep concavities, so solidity and circularity drop dramatically
    assert border_star["solidity"] < border_circ["solidity"]
    assert border_star["solidity"] < 0.75
    assert border_star["circularity"] < 0.60
    assert border_star["border_irregularity_score"] > border_circ["border_irregularity_score"]
    assert border_star["border_irregularity_score"] > 0.30


# -----------------------------------------------------------------------------
# 4. Color Variation & Dermatological Color Groups
# -----------------------------------------------------------------------------

def test_uniform_color_lesion_has_minimal_variation():
    """Verify that a solid, uniform-color lesion has near-zero color variance and 1 color group."""
    img, mask = _create_synthetic_lesion_and_mask(lesion_rgb=(40, 20, 15))
    engine = LesionMorphometrics()

    result = engine.analyze(img, mask)
    color = result["color"]

    # Standard deviation should be exactly 0 for uniform solid color
    assert color["std_rgb"] == [0.0, 0.0, 0.0]
    assert color["color_variation_score"] == 0.0
    assert color["color_group_count"] == 1
    assert "dark_brown" in color["detected_color_groups"] or "black" in color["detected_color_groups"]


def test_variegated_multi_color_lesion():
    """Verify that a lesion with multiple distinct color zones detects multiple color groups and high variation."""
    img, mask = _create_synthetic_lesion_and_mask(radius=50)

    # Subdivide lesion into 3 distinct color zones:
    # 1. Very dark black zone
    cv2.circle(img, (110, 110), 20, (15, 15, 15), -1)
    # 2. Erythematous red zone
    cv2.circle(img, (135, 110), 16, (190, 40, 35), -1)
    # 3. Light tan / brown zone
    cv2.circle(img, (120, 140), 18, (160, 115, 75), -1)

    engine = LesionMorphometrics()
    result = engine.analyze(img, mask)
    color = result["color"]

    assert color["color_variation_score"] > 0.08
    assert color["color_group_count"] >= 2
    assert any(g in color["detected_color_groups"] for g in ["black", "red", "light_brown", "dark_brown"])


def test_individual_color_classifier():
    """Verify standalone dermatological color classifier across standard reference colors."""
    # Black
    assert classify_dermatological_color(0, 0, 20, 20, 20, 20) == "black"
    # White
    assert classify_dermatological_color(0, 10, 220, 220, 220, 220) == "white"
    # Red
    assert classify_dermatological_color(0, 180, 200, 200, 30, 30) == "red"
    # Dark brown
    assert classify_dermatological_color(18, 120, 70, 70, 45, 25) == "dark_brown"
    # Light brown
    assert classify_dermatological_color(18, 100, 170, 170, 130, 80) == "light_brown"
    # Blue-Gray
    assert classify_dermatological_color(110, 80, 120, 80, 100, 130) == "blue_gray"


# -----------------------------------------------------------------------------
# 5. Diameter Measurements & Physical Scale Calibration
# -----------------------------------------------------------------------------

def test_diameter_calibration_to_millimeters():
    """Verify reporting physical millimeters when pixels_per_mm is supplied."""
    radius = 40  # Diameter = 80 pixels
    img, mask = _create_synthetic_lesion_and_mask(radius=radius)

    # 10 pixels per mm -> 80 px / 10 = 8.0 mm
    engine = LesionMorphometrics()
    result = engine.analyze(img, mask, pixels_per_mm=10.0)

    diam = result["diameter"]
    assert diam["pixels_per_mm"] == 10.0
    assert abs(diam["max_feret_diameter_px"] - 80.0) < 2.0
    assert abs(diam["max_feret_diameter_mm"] - 8.0) < 0.2
    assert "calibrated at 10.00 px/mm" in diam["calibration_note"]


# -----------------------------------------------------------------------------
# 6. Unreliable, Empty, and Full-Frame Mask Handling
# -----------------------------------------------------------------------------

def test_empty_mask_returns_unreliable():
    """Verify that an all-zero binary mask safely returns status='unreliable_mask' without raising."""
    img = np.full((100, 100, 3), 150, dtype=np.uint8)
    empty_mask = np.zeros((100, 100), dtype=np.uint8)

    engine = LesionMorphometrics()
    result = engine.analyze(img, empty_mask)

    assert result["status"] == "unreliable_mask"
    assert result["asymmetry"] is None
    assert result["border"] is None
    assert result["color"] is None
    assert result["diameter"] is None
    assert result["evolution"]["status"] == "unavailable"
    assert "zero foreground" in result["message"].lower()


def test_tiny_mask_below_threshold_returns_unreliable():
    """Verify that a mask with only 5 pixels is safely rejected as too small for stable morphometrics."""
    img = np.full((100, 100, 3), 150, dtype=np.uint8)
    tiny_mask = np.zeros((100, 100), dtype=np.uint8)
    tiny_mask[50:52, 50:52] = 255  # 4 pixels

    engine = LesionMorphometrics(min_lesion_pixels=16)
    result = engine.analyze(img, tiny_mask)

    assert result["status"] == "unreliable_mask"
    assert "too small" in result["message"].lower()


def test_full_frame_overflow_mask_returns_unreliable():
    """Verify that a mask filling >90% of the image frame is safely rejected."""
    img = np.full((100, 100, 3), 150, dtype=np.uint8)
    full_mask = np.full((100, 100), 255, dtype=np.uint8)

    engine = LesionMorphometrics(max_mask_coverage=0.90)
    result = engine.analyze(img, full_mask)

    assert result["status"] == "unreliable_mask"
    assert "virtually the entire frame" in result["message"].lower()


def test_image_mask_dimension_mismatch_raises():
    """Verify that incompatible image and mask dimensions raise ValueError."""
    img = np.full((100, 120, 3), 150, dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)

    engine = LesionMorphometrics()
    with pytest.raises(ValueError, match="dimensions"):
        engine.analyze(img, mask)


# -----------------------------------------------------------------------------
# 7. Non-Square Dimensions & Aspect Ratio
# -----------------------------------------------------------------------------

def test_non_square_image_morphometrics():
    """Verify that rectangular images (e.g. 300x200) execute without error and preserve coordinates."""
    img, mask = _create_synthetic_lesion_and_mask(width=300, height=200, center=(150, 100), radius=30)
    engine = LesionMorphometrics()

    result = engine.analyze(img, mask)

    assert result["status"] == "success"
    assert result["diameter"]["bounding_box"]["x"] < 300
    assert result["diameter"]["bounding_box"]["y"] < 200
    assert result["asymmetry"]["centroid"]["x"] > 0
    assert result["asymmetry"]["centroid"]["y"] > 0


# -----------------------------------------------------------------------------
# 8. Numerical Stability & Finite Outputs
# -----------------------------------------------------------------------------

def test_all_numerical_outputs_are_strictly_finite():
    """Verify that every numeric field in the output dictionary is finite (no NaN or Inf)."""
    img, mask = _create_synthetic_lesion_and_mask()
    engine = LesionMorphometrics()

    result = engine.analyze(img, mask, pixels_per_mm=12.5)

    def _check_finite(val, path=""):
        if isinstance(val, (int, float, np.integer, np.floating)):
            assert math.isfinite(val), f"Non-finite value found at {path}: {val}"
        elif isinstance(val, dict):
            for k, v in val.items():
                _check_finite(v, f"{path}.{k}")
        elif isinstance(val, list):
            for idx, item in enumerate(val):
                _check_finite(item, f"{path}[{idx}]")

    _check_finite(result)


# -----------------------------------------------------------------------------
# 9. Evolution Analysis & Longitudinal Comparison
# -----------------------------------------------------------------------------

def test_evolution_baseline_unavailable_state():
    """Verify that omitting previous measurements returns evolution_status='unavailable'."""
    img, mask = _create_synthetic_lesion_and_mask()
    engine = LesionMorphometrics()

    result = engine.analyze(img, mask, previous_measurements=None)

    assert result["evolution"]["status"] == "unavailable"
    assert result["evolution"]["comparison"] is None
    assert "baseline" in result["evolution"]["message"].lower()


def test_evolution_longitudinal_comparison():
    """Verify percentage delta calculations when previous measurements are provided."""
    img, mask = _create_synthetic_lesion_and_mask(radius=40)  # Area ~ 5026 px, Diam ~ 80 px
    engine = LesionMorphometrics()

    # Create mock historical baseline where lesion was smaller (Area = 4000 px, Diam = 71 px)
    previous_baseline = {
        "border": {"area_px": 4000, "circularity": 0.88},
        "diameter": {"max_feret_diameter_px": 71.0},
        "asymmetry": {"overall_asymmetry_score": 0.03},
        "color": {
            "color_variation_score": 0.05,
            "detected_color_groups": ["dark_brown"],
        },
    }

    result = engine.analyze(img, mask, previous_measurements=previous_baseline)

    assert result["evolution"]["status"] == "compared"
    comp = result["evolution"]["comparison"]
    assert comp is not None

    # Lesion grew: delta_area > 0 and pct_area_change > 0
    assert comp["area_change_px"] > 0
    assert comp["area_change_percent"] > 0
    assert comp["max_diameter_change_px"] > 0
    assert comp["max_diameter_change_percent"] > 0
    assert "standardization_warning" in comp


# -----------------------------------------------------------------------------
# 10. Original Image & Mask Immutability
# -----------------------------------------------------------------------------

def test_original_image_and_mask_immutability():
    """Verify that caller's NumPy arrays are NEVER modified in place."""
    img, mask = _create_synthetic_lesion_and_mask()
    img_copy = img.copy()
    mask_copy = mask.copy()

    engine = LesionMorphometrics()
    _ = engine.analyze(img, mask)

    assert np.array_equal(img, img_copy), "Caller's image array was modified!"
    assert np.array_equal(mask, mask_copy), "Caller's mask array was modified!"


# -----------------------------------------------------------------------------
# 11. End-to-End Adapter with SkinLesionSegmenter
# -----------------------------------------------------------------------------

def test_analyze_segmentation_result_adapter():
    """Verify seamless ingestion of SkinLesionSegmenter.segment() output dictionary."""
    img, _ = _create_synthetic_lesion_and_mask(radius=35)
    segmenter = SkinLesionSegmenter(enable_grabcut=False)
    seg_res = segmenter.segment(img)

    engine = LesionMorphometrics()
    result = engine.analyze_segmentation_result(img, seg_res)

    assert result["status"] == "success"
    assert result["border"]["area_px"] > 0
    assert result["diameter"]["max_feret_diameter_px"] > 0
    assert result["asymmetry"]["overall_asymmetry_score"] < 0.10


# -----------------------------------------------------------------------------
# 12. Qualitative Real Dataset Split Check
# -----------------------------------------------------------------------------

def test_qualitative_real_dataset_test_split():
    """
    Qualitative evaluation on real held-out PAD-UFES-20 test split images.
    Verifies that real images produce valid, finite morphometric outputs
    without throwing exceptions.
    """
    test_dir = Path(__file__).resolve().parents[2] / "dataset" / "processed" / "images" / "test"
    test_files = list(test_dir.glob("*.jpg"))

    if not test_files:
        pytest.skip("Test split images directory not found on disk.")

    segmenter = SkinLesionSegmenter(enable_grabcut=False)
    engine = LesionMorphometrics()

    for sample_path in test_files[:4]:
        seg_res = segmenter.segment(sample_path)
        if seg_res["status"] == "success":
            result = engine.analyze_segmentation_result(sample_path, seg_res)

            assert result["status"] in ("success", "unreliable_mask")
            assert result["disclaimer"] == MORPHOMETRICS_DISCLAIMER

            if result["status"] == "success":
                assert result["border"]["area_px"] > 0
                assert result["diameter"]["max_feret_diameter_px"] > 0
                assert 0.0 <= result["asymmetry"]["overall_asymmetry_score"] <= 1.0
                assert 0.0 <= result["border"]["circularity"] <= 1.0
                assert 0.0 <= result["color"]["color_variation_score"] <= 1.0
