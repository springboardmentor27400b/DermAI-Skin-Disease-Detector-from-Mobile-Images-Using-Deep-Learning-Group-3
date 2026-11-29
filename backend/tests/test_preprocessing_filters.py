"""
DermAI Module 4 - Phase 2 Preprocessing Optical Filtering Test Suite
=====================================================================
Evaluates:
1. Synthetic dark hair-like streak detection.
2. Binary hair mask generation properties (shape, dtype, binary values).
3. Conservative Telea inpainting on hair structures.
4. Lesion boundary and pigmentation preservation.
5. Clean image stability (hair-free image remains unchanged).
6. CLAHE luminance contrast enhancement on low-contrast images.
7. Strict preservation of CIELAB a* and b* chrominance channels.
8. Output validity (shape, uint8 range, finite values).
9. Independent filter toggling (hair removal only, CLAHE only, both, neither).
10. Input validation and error handling on invalid filter parameters.
11. Non-destructive copying (original inputs never modified in-place).
12. Legacy preprocessing compatibility (default configuration matches Phase 1).

Medical & Experimental Notice:
    These unit tests evaluate mathematical and computational image processing properties
    using synthetic geometric patterns. They verify algorithmic correctness, non-destructiveness,
    and parameter stability. They do NOT constitute clinical validation or histological proof
    of lesion boundary precision on human biological tissue.
"""

import io
from pathlib import Path
import cv2
import numpy as np
import pytest
from PIL import Image

from preprocessing import (
    SkinImagePreprocessor,
    DermAIPreprocessingEngine,
    get_default_preprocessor,
)


# Helper: creates a synthetic skin patch (224x224) with a central pigmented lesion
def create_synthetic_skin_lesion(
    size=(224, 224),
    skin_color=(215, 185, 145),
    lesion_color=(95, 50, 40),
    lesion_radius=40,
):
    arr = np.full((size[1], size[0], 3), skin_color, dtype=np.uint8)
    center = (size[0] // 2, size[1] // 2)
    cv2.circle(arr, center, lesion_radius, lesion_color, thickness=-1)
    return arr


# -----------------------------------------------------------------------------
# 1. Hair Detection & Mask Generation Tests
# -----------------------------------------------------------------------------

def test_synthetic_dark_hair_streak_detection():
    """Dark hair streak on skin tone must be detected with positive hair pixels."""
    img = create_synthetic_skin_lesion()
    # Draw a thin dark hair-like line (thickness=2)
    cv2.line(img, (20, 20), (200, 180), (35, 20, 15), thickness=2)

    preprocessor = SkinImagePreprocessor()
    mask, meta = preprocessor.generate_hair_mask(img, kernel_size=9, threshold=25)

    assert meta["hair_detected"] is True
    assert meta["hair_pixels"] > 100
    assert 0.0 < meta["coverage"] < 0.15


def test_hair_mask_generation_properties():
    """Generated hair mask must be a 2D uint8 array strictly containing 0 or 255."""
    img = create_synthetic_skin_lesion()
    cv2.line(img, (30, 10), (190, 210), (20, 15, 10), thickness=2)

    preprocessor = SkinImagePreprocessor()
    mask, meta = preprocessor.generate_hair_mask(img)

    assert isinstance(mask, np.ndarray)
    assert mask.shape == (224, 224)
    assert mask.dtype == np.uint8
    unique_vals = set(np.unique(mask))
    assert unique_vals.issubset({0, 255})
    assert 255 in unique_vals  # Hair detected


def test_hair_reduction_inpaints_streak():
    """Hair reduction replaces dark hair streak pixels with surrounding skin/lesion color."""
    clean_skin = create_synthetic_skin_lesion()
    hairy_img = clean_skin.copy()
    hair_color = (20, 15, 10)
    cv2.line(hairy_img, (40, 40), (180, 40), hair_color, thickness=2)

    # Hair pixel intensity before inpainting is very dark (~20)
    assert np.all(hairy_img[40, 100] == hair_color)

    preprocessor = SkinImagePreprocessor(enable_hair_removal=True, inpaint_radius=2)
    cleaned, meta = preprocessor.remove_hair(hairy_img)

    assert meta["applied"] is True
    assert meta["hair_detected"] is True
    # After inpainting, pixel should be restored to light skin tone (~215, 185, 145)
    cleaned_val = cleaned[40, 100].astype(int)
    skin_val = np.array(clean_skin[40, 100], dtype=int)
    # Distance to original skin color should be small (< 30 intensity levels)
    assert np.linalg.norm(cleaned_val - skin_val) < 30.0


def test_preservation_of_central_lesion():
    """Lesion tissue away from hair streak must remain completely untouched (zero diff)."""
    clean_lesion = create_synthetic_skin_lesion(lesion_radius=45)
    hairy_img = clean_lesion.copy()
    # Draw hair strictly across top-left corner, away from center (112, 112)
    cv2.line(hairy_img, (10, 10), (70, 30), (25, 15, 10), thickness=2)

    preprocessor = SkinImagePreprocessor(enable_hair_removal=True)
    cleaned, meta = preprocessor.remove_hair(hairy_img)

    assert meta["applied"] is True

    # Center of lesion at (112, 112) and (112, 90) must be 100% identical
    center_diff = np.abs(cleaned[112, 112].astype(int) - clean_lesion[112, 112].astype(int))
    assert np.all(center_diff == 0)

    off_center_diff = np.abs(cleaned[90, 112].astype(int) - clean_lesion[90, 112].astype(int))
    assert np.all(off_center_diff == 0)


def test_image_without_hair_remains_unchanged():
    """A clean image with no hair must not trigger false inpainting."""
    clean_img = create_synthetic_skin_lesion()
    preprocessor = SkinImagePreprocessor(enable_hair_removal=True)

    cleaned, meta = preprocessor.remove_hair(clean_img)

    assert meta["applied"] is False
    assert meta["hair_detected"] is False
    assert meta["reason"] == "no_hair_detected"
    assert np.array_equal(clean_img, cleaned)


def test_hair_removal_aborts_on_excessive_coverage():
    """If hair mask exceeds safety coverage limit (e.g. 15%), inpainting is aborted to protect lesion."""
    # Create dark image simulating an image mostly covered by dark texture
    dark_grid = np.zeros((100, 100, 3), dtype=np.uint8)
    for y in range(0, 100, 4):
        cv2.line(dark_grid, (0, y), (100, y), (255, 255, 255), 1)

    preprocessor = SkinImagePreprocessor(
        enable_hair_removal=True,
        hair_max_coverage=0.05,  # Strict 5% limit
        hair_threshold=10,
    )
    result, meta = preprocessor.remove_hair(dark_grid)

    assert meta["applied"] is False
    assert meta["hair_detected"] is True
    assert meta["reason"] == "coverage_exceeded_safety_limit"
    assert np.array_equal(dark_grid, result)


# -----------------------------------------------------------------------------
# 2. CLAHE Contrast Enhancement Tests
# -----------------------------------------------------------------------------

def test_clahe_enhances_low_contrast_image():
    """CLAHE on low-contrast image increases standard deviation of luminance channel."""
    # Low-contrast image: mean 128, very narrow std ~4.0
    np.random.seed(42)
    low_contrast = np.clip(np.random.normal(128, 4, (120, 120, 3)), 0, 255).astype(np.uint8)

    preprocessor = SkinImagePreprocessor(enable_clahe=True, clahe_clip_limit=2.0)
    enhanced, meta = preprocessor.apply_clahe(low_contrast)

    assert meta["applied"] is True
    assert meta["enhanced_luminance_std"] > meta["original_luminance_std"]


def test_clahe_preserves_chrominance_channels():
    """CLAHE must strictly preserve the CIELAB a* and b* channels without chromatic drift."""
    img = create_synthetic_skin_lesion()
    preprocessor = SkinImagePreprocessor(enable_clahe=True)

    # Convert original to CIELAB
    orig_lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    orig_l, orig_a, orig_b = cv2.split(orig_lab)

    enhanced, meta = preprocessor.apply_clahe(img)
    enhanced_lab = cv2.cvtColor(enhanced, cv2.COLOR_RGB2LAB)
    enh_l, enh_a, enh_b = cv2.split(enhanced_lab)

    assert meta["chrominance_preserved"] is True
    # a* and b* must be identical before and after
    assert np.array_equal(orig_a, enh_a)
    assert np.array_equal(orig_b, enh_b)
    # L* must reflect contrast equalization
    assert not np.array_equal(orig_l, enh_l)


def test_clahe_output_dimensions_and_value_ranges():
    """CLAHE output must maintain exact dimensions and stay within [0, 255] uint8."""
    img = Image.new("RGB", (320, 240), color=(140, 100, 80))
    preprocessor = SkinImagePreprocessor(enable_clahe=True)

    enhanced_pil, meta = preprocessor.apply_clahe(img)

    assert isinstance(enhanced_pil, Image.Image)
    assert enhanced_pil.size == (320, 240)
    arr = np.array(enhanced_pil)
    assert arr.dtype == np.uint8
    assert arr.shape == (240, 320, 3)
    assert np.all(arr >= 0) and np.all(arr <= 255)


# -----------------------------------------------------------------------------
# 3. Pipeline Integration & Independent Filter Toggling Tests
# -----------------------------------------------------------------------------

def test_independent_filter_toggling():
    """Hair removal and CLAHE can be enabled/disabled independently in pipeline."""
    img = create_synthetic_skin_lesion()
    cv2.line(img, (20, 20), (180, 180), (15, 10, 5), thickness=2)

    # 1. Baseline: both disabled (default)
    p_none = SkinImagePreprocessor(enable_hair_removal=False, enable_clahe=False)
    _, m_none = p_none.preprocess_image(img)
    assert "hair_removal" not in m_none
    assert "clahe" not in m_none

    # 2. Hair removal only
    p_hair = SkinImagePreprocessor(enable_hair_removal=True, enable_clahe=False)
    _, m_hair = p_hair.preprocess_image(img)
    assert "hair_removal" in m_hair
    assert m_hair["hair_removal"]["applied"] is True
    assert "clahe" not in m_hair

    # 3. CLAHE only
    p_clahe = SkinImagePreprocessor(enable_hair_removal=False, enable_clahe=True)
    _, m_clahe = p_clahe.preprocess_image(img)
    assert "hair_removal" not in m_clahe
    assert "clahe" in m_clahe
    assert m_clahe["clahe"]["applied"] is True

    # 4. Both filters enabled
    p_both = SkinImagePreprocessor(enable_hair_removal=True, enable_clahe=True)
    _, m_both = p_both.preprocess_image(img)
    assert "hair_removal" in m_both
    assert "clahe" in m_both
    assert m_both["hair_removal"]["applied"] is True
    assert m_both["clahe"]["applied"] is True


def test_per_call_filter_overrides():
    """Caller can dynamically toggle filters per method call without altering instance defaults."""
    preprocessor = SkinImagePreprocessor(enable_hair_removal=False, enable_clahe=False)
    img = create_synthetic_skin_lesion()
    cv2.line(img, (20, 20), (180, 180), (15, 10, 5), thickness=2)

    # Instance default has no filters
    _, m1 = preprocessor.preprocess_image(img)
    assert "hair_removal" not in m1

    # Override for single call
    _, m2 = preprocessor.preprocess_image(img, enable_hair_removal=True, enable_clahe=True)
    assert "hair_removal" in m2
    assert "clahe" in m2

    # Subsequent call reverts to instance defaults
    _, m3 = preprocessor.preprocess_image(img)
    assert "hair_removal" not in m3


# -----------------------------------------------------------------------------
# 4. Input Immutability & Parameter Validation Tests
# -----------------------------------------------------------------------------

def test_original_input_image_remains_unchanged():
    """All filtering operations must operate on copies and never mutate input buffers."""
    orig_np = create_synthetic_skin_lesion()
    cv2.line(orig_np, (20, 20), (180, 180), (15, 10, 5), thickness=2)
    np_copy = orig_np.copy()

    preprocessor = SkinImagePreprocessor(enable_hair_removal=True, enable_clahe=True)
    preprocessor.remove_hair(orig_np)
    preprocessor.apply_clahe(orig_np)
    preprocessor.preprocess_image(orig_np)

    # Input array must remain strictly byte-for-byte identical
    assert np.array_equal(orig_np, np_copy)


def test_invalid_filter_parameters_raise_informative_errors():
    """Invalid parameter configurations must raise ValueError with informative messages."""
    preprocessor = SkinImagePreprocessor()
    img = create_synthetic_skin_lesion()

    # Non-positive CLAHE clip limit
    with pytest.raises(ValueError, match="clip_limit must be positive"):
        preprocessor.apply_clahe(img, clip_limit=0.0)

    with pytest.raises(ValueError, match="clip_limit must be positive"):
        preprocessor.apply_clahe(img, clip_limit=-1.5)

    # Invalid CLAHE tile grid size
    with pytest.raises(ValueError, match="tile_grid_size must be a tuple"):
        preprocessor.apply_clahe(img, tile_grid_size=(0, 8))

    with pytest.raises(ValueError, match="tile_grid_size must be a tuple"):
        preprocessor.apply_clahe(img, tile_grid_size=8)  # Not a tuple

    # Unsupported input type
    with pytest.raises(TypeError, match="Unsupported"):
        preprocessor.remove_hair(12345)

    with pytest.raises(TypeError, match="Unsupported"):
        preprocessor.apply_clahe("not_an_image")


# -----------------------------------------------------------------------------
# 5. Legacy Preprocessing Compatibility Verification
# -----------------------------------------------------------------------------

def test_legacy_preprocessing_compatibility():
    """
    When filters are disabled (default), preprocess_image with mode='direct_resize'
    produces identical output to standard PIL direct resize, ensuring zero regression
    for ResNet-18 model weights.
    """
    img = create_synthetic_skin_lesion(size=(400, 300))
    pil_img = Image.fromarray(img)

    preprocessor = SkinImagePreprocessor(mode="direct_resize")
    result_img, meta = preprocessor.preprocess_image(pil_img)

    assert result_img.size == (224, 224)
    expected_direct = pil_img.resize((224, 224), resample=Image.Resampling.BILINEAR)
    assert np.array_equal(np.array(result_img), np.array(expected_direct))
    assert meta["padding"] == {"left": 0, "top": 0, "right": 0, "bottom": 0}

