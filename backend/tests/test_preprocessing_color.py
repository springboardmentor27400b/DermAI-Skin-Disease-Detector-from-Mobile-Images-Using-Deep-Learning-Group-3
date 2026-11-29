"""
DermAI Module 4 - Phase 3 Color Constancy & Lighting Normalization Test Suite
=============================================================================
Evaluates:
1. Synthetic images with color casts (reddish, bluish, yellowish).
2. Gray World color constancy (p=1 Minkowski norm).
3. Shades of Gray color constancy (p-norm Minkowski, p=6).
4. Max-RGB (White Patch / L_infinity norm).
5. CIELAB L* luminance lighting normalization (gamma & percentile stretch).
6. Chrominance preservation during lighting normalization.
7. Output dimensions, RGB format, and valid range ([0, 255] uint8, finite float32).
8. Input immutability (original arrays and PIL Images never modified in-place).
9. Edge cases & safety guards (all-black, all-white, flat luminance, near-zero channel energy).
10. Parameter validation and explicit exception raising.
11. Disabled-by-default behavior (matches Phase 1 and Phase 2 baselines).
12. Multi-filter pipeline combinations (hair removal + color constancy + lighting + CLAHE).

Medical & Experimental Notice:
    These unit tests evaluate mathematical illuminant estimation, channel scaling,
    and luminance curve transformations on synthetic test patterns. They verify
    algorithmic stability, non-destructiveness, and parameter bounds. They do NOT
    constitute clinical validation or real-world evidence of diagnostic skin-tone
    preservation across human patient populations.
"""

import numpy as np
import pytest
from PIL import Image
import torch

from preprocessing import (
    SkinImagePreprocessor,
    DermAIPreprocessingEngine,
    get_default_preprocessor,
)


# Helper: creates a synthetic skin patch with an optional color cast
def create_synthetic_skin_patch(
    size=(224, 224),
    base_color=(200, 160, 130),
    cast=(0, 0, 0),
):
    arr = np.full((size[1], size[0], 3), base_color, dtype=np.int32)
    arr[:, :, 0] += cast[0]
    arr[:, :, 1] += cast[1]
    arr[:, :, 2] += cast[2]
    return np.clip(arr, 0, 255).astype(np.uint8)


# -----------------------------------------------------------------------------
# 1. Color Cast Reduction Tests (Gray World, Shades of Gray, Max-RGB)
# -----------------------------------------------------------------------------

def test_gray_world_red_cast_reduction():
    """Gray World reduces significant red color cast on synthetic skin tone."""
    # Strong reddish cast: R is much higher than G and B
    red_biased = create_synthetic_skin_patch(base_color=(220, 120, 100))
    preprocessor = SkinImagePreprocessor(enable_color_constancy=True, color_constancy_method="gray_world")

    orig_diff = abs(int(np.mean(red_biased[:, :, 0])) - int(np.mean(red_biased[:, :, 1])))

    corrected, meta = preprocessor.apply_color_constancy(red_biased)

    assert meta["applied"] is True
    assert meta["method"] == "gray_world"
    assert meta["scaling_factors"][0] < 1.0  # Red attenuated
    assert meta["scaling_factors"][1] > 1.0  # Green boosted
    assert meta["scaling_factors"][2] > 1.0  # Blue boosted

    corrected_diff = abs(int(np.mean(corrected[:, :, 0])) - int(np.mean(corrected[:, :, 1])))
    assert corrected_diff < orig_diff
    assert corrected_diff < 5  # Channels converged close to gray balance


def test_gray_world_blue_cast_reduction():
    """Gray World reduces blue color cast from cold flash illumination."""
    blue_biased = create_synthetic_skin_patch(base_color=(110, 140, 220))
    preprocessor = SkinImagePreprocessor(enable_color_constancy=True, color_constancy_method="gray_world")

    orig_diff = abs(int(np.mean(blue_biased[:, :, 2])) - int(np.mean(blue_biased[:, :, 0])))

    corrected, meta = preprocessor.apply_color_constancy(blue_biased)

    assert meta["applied"] is True
    assert meta["scaling_factors"][2] < 1.0  # Blue attenuated
    assert meta["scaling_factors"][0] > 1.0  # Red boosted

    corrected_diff = abs(int(np.mean(corrected[:, :, 2])) - int(np.mean(corrected[:, :, 0])))
    assert corrected_diff < orig_diff
    assert corrected_diff < 5


def test_shades_of_gray_p_norm():
    """Shades of Gray (p=6) estimates Minkowski norm illuminant and balances cast."""
    yellow_biased = create_synthetic_skin_patch(base_color=(220, 200, 90))
    preprocessor = SkinImagePreprocessor(
        enable_color_constancy=True,
        color_constancy_method="shades_of_gray",
        color_constancy_power=6.0,
    )

    corrected, meta = preprocessor.apply_color_constancy(yellow_biased)

    assert meta["applied"] is True
    assert meta["method"] == "shades_of_gray"
    assert meta["power"] == 6.0
    assert meta["scaling_factors"][2] > 1.0  # Blue boosted to balance yellow

    orig_diff = abs(int(np.mean(yellow_biased[:, :, 0])) - int(np.mean(yellow_biased[:, :, 2])))
    corrected_diff = abs(int(np.mean(corrected[:, :, 0])) - int(np.mean(corrected[:, :, 2])))
    assert corrected_diff < orig_diff


def test_max_rgb_color_constancy():
    """Max-RGB White Patch scales channels relative to peak channel intensities."""
    # Create image with varying channel maxima
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    arr[:, :, 0] = 240
    arr[:, :, 1] = 160
    arr[:, :, 2] = 120

    preprocessor = SkinImagePreprocessor()
    corrected, meta = preprocessor.apply_color_constancy(arr, method="max_rgb")

    assert meta["applied"] is True
    assert meta["method"] == "max_rgb"
    assert meta["estimated_illuminant"] == [240.0, 160.0, 120.0]
    assert meta["scaling_factors"][0] < meta["scaling_factors"][1] < meta["scaling_factors"][2]


# -----------------------------------------------------------------------------
# 2. Lighting Normalization Tests (Luminance Gamma & Percentile Stretch)
# -----------------------------------------------------------------------------

def test_lighting_gamma_normalizes_underexposed_image():
    """Lighting gamma correction brightens dark image toward target luminance."""
    # Dark skin patch (mean luminance ~ 40)
    dark_skin = create_synthetic_skin_patch(base_color=(50, 40, 35))
    preprocessor = SkinImagePreprocessor(
        enable_lighting_normalization=True,
        lighting_method="gamma",
        lighting_target_luminance=128.0,
    )

    adjusted, meta = preprocessor.normalize_lighting(dark_skin)

    assert meta["applied"] is True
    assert meta["method"] == "gamma"
    assert meta["normalized_mean_luminance"] > meta["original_mean_luminance"]
    assert meta["gamma"] < 1.0  # Gamma < 1 lifts shadows / boosts brightness
    assert meta["chrominance_preserved"] is True


def test_lighting_percentile_stretch():
    """Percentile stretch expands luminance span while preserving chrominance."""
    # Moderate contrast patch with gradient
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    for i in range(100):
        arr[i, :, :] = (50 + i, 40 + i, 30 + i)

    preprocessor = SkinImagePreprocessor()
    adjusted, meta = preprocessor.normalize_lighting(arr, method="percentile")

    assert meta["applied"] is True
    assert meta["method"] == "percentile"
    assert meta["chrominance_preserved"] is True
    assert meta["finite_check"] is True


# -----------------------------------------------------------------------------
# 3. Output Dimensions, RGB Format & Value Ranges
# -----------------------------------------------------------------------------

def test_dimensions_and_valid_ranges_array():
    """Color constancy preserves output dimensions (224x224x3) and uint8 range."""
    img = create_synthetic_skin_patch(size=(300, 200))
    preprocessor = SkinImagePreprocessor(
        target_size=(224, 224),
        enable_color_constancy=True,
        enable_lighting_normalization=True,
    )

    arr, meta = preprocessor.preprocess_array(img)

    assert isinstance(arr, np.ndarray)
    assert arr.shape == (224, 224, 3)
    assert arr.dtype == np.uint8
    assert np.all(arr >= 0)
    assert np.all(arr <= 255)
    assert "color_constancy" in meta
    assert "lighting_normalization" in meta


def test_dimensions_and_valid_ranges_tensor():
    """Tensor pipeline with color constancy produces finite PyTorch tensor (1, 3, 224, 224)."""
    img = Image.new("RGB", (320, 240), color=(180, 140, 120))
    preprocessor = SkinImagePreprocessor(
        target_size=(224, 224),
        enable_color_constancy=True,
        color_constancy_method="shades_of_gray",
    )

    tensor, meta = preprocessor.preprocess_tensor(img)

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32
    assert bool(torch.isfinite(tensor).all())


# -----------------------------------------------------------------------------
# 4. Input Immutability Tests
# -----------------------------------------------------------------------------

def test_input_immutability_numpy():
    """Original NumPy input is never mutated by color constancy or lighting operations."""
    original = create_synthetic_skin_patch(base_color=(210, 150, 110))
    snapshot = original.copy()

    preprocessor = SkinImagePreprocessor(
        enable_color_constancy=True,
        enable_lighting_normalization=True,
    )
    _ = preprocessor.apply_color_constancy(original)
    _ = preprocessor.normalize_lighting(original)
    _, _ = preprocessor.preprocess_image(original)

    assert np.array_equal(original, snapshot)


def test_input_immutability_pil():
    """Original PIL Image is never mutated."""
    img = Image.new("RGB", (100, 100), color=(180, 140, 100))
    pixel_before = img.getpixel((50, 50))

    preprocessor = SkinImagePreprocessor(enable_color_constancy=True)
    out, _ = preprocessor.preprocess_image(img)

    assert img.getpixel((50, 50)) == pixel_before
    assert out is not img


# -----------------------------------------------------------------------------
# 5. Edge Cases & Safety Guards
# -----------------------------------------------------------------------------

def test_all_black_image_safety_guard():
    """All-black image safely aborts color constancy without division by zero."""
    black_arr = np.zeros((100, 100, 3), dtype=np.uint8)
    preprocessor = SkinImagePreprocessor()

    out, meta = preprocessor.apply_color_constancy(black_arr)

    assert meta["applied"] is False
    assert meta["reason"] == "degenerate_channel_illuminant"
    assert np.array_equal(out, black_arr)


def test_flat_luminance_lighting_guard():
    """Flat luminance image (std < 1.0) safely aborts percentile lighting normalization."""
    flat_arr = np.full((100, 100, 3), 120, dtype=np.uint8)
    preprocessor = SkinImagePreprocessor()

    out, meta = preprocessor.normalize_lighting(flat_arr, method="percentile")

    assert meta["applied"] is False
    assert meta["reason"] == "contrast_span_too_narrow"
    assert np.array_equal(out, flat_arr)


def test_near_zero_luminance_lighting_guard():
    """Near-black luminance image (mean < 5.0) safely aborts gamma lighting normalization."""
    near_black = np.full((100, 100, 3), 2, dtype=np.uint8)
    preprocessor = SkinImagePreprocessor()

    out, meta = preprocessor.normalize_lighting(near_black, method="gamma")

    assert meta["applied"] is False
    assert meta["reason"] == "degenerate_luminance"
    assert np.array_equal(out, near_black)


def test_all_white_image_stability():
    """All-white image produces balanced unity scaling and finite results."""
    white_arr = np.full((100, 100, 3), 255, dtype=np.uint8)
    preprocessor = SkinImagePreprocessor()

    out, meta = preprocessor.apply_color_constancy(white_arr)

    assert meta["applied"] is True
    assert meta["scaling_factors"] == [1.0, 1.0, 1.0]
    assert np.array_equal(out, white_arr)


# -----------------------------------------------------------------------------
# 6. Parameter Validation Tests
# -----------------------------------------------------------------------------

def test_invalid_parameters_raise_errors():
    """Invalid constructor and method arguments raise appropriate ValueErrors."""
    with pytest.raises(ValueError, match="Unsupported color constancy method"):
        SkinImagePreprocessor(color_constancy_method="invalid_algo")

    with pytest.raises(ValueError, match="color_constancy_power must be positive"):
        SkinImagePreprocessor(color_constancy_power=-2.0)

    with pytest.raises(ValueError, match="Unsupported lighting method"):
        SkinImagePreprocessor(lighting_method="unknown_curve")

    with pytest.raises(ValueError, match="lighting_target_luminance must be between"):
        SkinImagePreprocessor(lighting_target_luminance=350.0)

    preprocessor = SkinImagePreprocessor()
    with pytest.raises(ValueError, match="Unsupported color constancy method"):
        preprocessor.estimate_illuminant(np.zeros((10, 10, 3), dtype=np.uint8), method="fake_method")


# -----------------------------------------------------------------------------
# 7. Disabled-by-Default Behavior
# -----------------------------------------------------------------------------

def test_disabled_by_default_preserves_baseline():
    """Default SkinImagePreprocessor has color constancy and lighting disabled."""
    preprocessor = SkinImagePreprocessor()
    assert preprocessor.enable_color_constancy is False
    assert preprocessor.enable_lighting_normalization is False

    img = create_synthetic_skin_patch(base_color=(200, 150, 120))
    _, meta = preprocessor.preprocess_image(img)

    assert "color_constancy" not in meta
    assert "lighting_normalization" not in meta


# -----------------------------------------------------------------------------
# 8. Combinatorial Multi-Filter Pipeline Tests
# -----------------------------------------------------------------------------

def test_all_optical_filters_combined():
    """Hair reduction + Color Constancy + Lighting + CLAHE execute in concert."""
    # Synthetic image with a hair line, yellow cast, and dark lesion
    img = create_synthetic_skin_patch(base_color=(190, 175, 80))
    # Add dark hair line
    img[50:52, :, :] = (15, 15, 15)

    preprocessor = SkinImagePreprocessor(
        target_size=(224, 224),
        enable_hair_removal=True,
        enable_color_constancy=True,
        color_constancy_method="gray_world",
        enable_lighting_normalization=True,
        enable_clahe=True,
    )

    out_arr, meta = preprocessor.preprocess_array(img)

    assert out_arr.shape == (224, 224, 3)
    assert out_arr.dtype == np.uint8
    assert "hair_removal" in meta
    assert "color_constancy" in meta
    assert "lighting_normalization" in meta
    assert "clahe" in meta
    assert np.all(np.isfinite(out_arr))


def test_independent_filter_toggling():
    """Color constancy can be enabled while CLAHE and hair removal remain disabled."""
    img = create_synthetic_skin_patch()
    preprocessor = SkinImagePreprocessor(enable_color_constancy=True)

    _, meta = preprocessor.preprocess_image(img)

    assert "color_constancy" in meta
    assert "hair_removal" not in meta
    assert "clahe" not in meta
    assert "lighting_normalization" not in meta


def test_method_level_runtime_override():
    """Per-call arguments override constructor settings dynamically."""
    preprocessor = SkinImagePreprocessor(enable_color_constancy=False)

    # Constructor has it disabled, but runtime override enables it
    _, meta = preprocessor.preprocess_image(
        create_synthetic_skin_patch(),
        enable_color_constancy=True,
        color_constancy_method="shades_of_gray",
    )

    assert "color_constancy" in meta
    assert meta["color_constancy"]["method"] == "shades_of_gray"
