"""
backend/tests/test_segmentation.py

Tests for DermAI Module 5 Phase 1: Core Segmentation Engine & Binary Mask Generation.
Verifies:
  - Synthetic lesion segmentation (illumination-compensated morphological thresholding)
  - Optional GrabCut boundary refinement
  - Strict binary mask guarantee {0, 255} and dimension preservation
  - Uniform, low-contrast, and blank image rejection
  - Invalid, empty, and malformed input handling
  - Border lesion penalization and sprawling frame suppression
  - PNG base64 encoding and decoding round-trip integrity
  - Input image immutability (zero caller mutation)
  - Multiple input formats (Path, string, PIL Image, NumPy array)
  - Lesion ROI extraction helper
  - Qualitative validation on real PAD-UFES-20 test split images without claiming ground truth
"""

from pathlib import Path
import cv2
import numpy as np
import pytest
from PIL import Image

from segmentation import (
    SkinLesionSegmenter,
    encode_mask_to_base64,
    decode_base64_to_mask,
    overlay_mask_on_image,
    SEGMENTATION_METHOD_MORPHOLOGICAL,
    SEGMENTATION_METHOD_GRABCUT,
    SEGMENTATION_DISCLAIMER,
)


def _make_synthetic_lesion_image(
    width: int = 240,
    height: int = 240,
    center: tuple = (120, 120),
    radius: int = 35,
    skin_color: tuple = (210, 180, 160),
    lesion_color: tuple = (60, 30, 20),
) -> np.ndarray:
    """Helper to generate a clean synthetic skin lesion image."""
    img = np.full((height, width, 3), skin_color, dtype=np.uint8)
    cv2.circle(img, center, radius, lesion_color, -1)
    return img


# -----------------------------------------------------------------------------
# 1. Initialization and Parameter Validation
# -----------------------------------------------------------------------------

def test_segmenter_initialization_defaults():
    """Verify segmenter default parameters and conservative defaults."""
    segmenter = SkinLesionSegmenter()
    assert segmenter.enable_grabcut is False  # GrabCut disabled by default
    assert segmenter.grabcut_iterations == 5
    assert segmenter.max_processing_dim == 512
    assert segmenter.min_area_ratio == 0.005
    assert segmenter.max_area_ratio == 0.65
    assert segmenter.max_bbox_coverage == 0.70
    assert segmenter.min_contrast_std == 8.0
    assert segmenter.fallback_on_grabcut_failure is True


def test_segmenter_initialization_invalid_parameters():
    """Verify that invalid initialization parameters raise ValueError."""
    with pytest.raises(ValueError, match="grabcut_iterations"):
        SkinLesionSegmenter(grabcut_iterations=0)

    with pytest.raises(ValueError, match="Area ratios"):
        SkinLesionSegmenter(min_area_ratio=0.8, max_area_ratio=0.2)

    with pytest.raises(ValueError, match="max_bbox_coverage"):
        SkinLesionSegmenter(max_bbox_coverage=0.0)


# -----------------------------------------------------------------------------
# 2. Synthetic Lesion Segmentation (Morphological Thresholding)
# -----------------------------------------------------------------------------

def test_synthetic_lesion_morphological_segmentation():
    """Verify segmentation of a clear focal lesion using morphological thresholding."""
    img = _make_synthetic_lesion_image(240, 240, radius=35)
    segmenter = SkinLesionSegmenter(enable_grabcut=False)

    result = segmenter.segment(img, return_base64=True)

    assert result["status"] == "success"
    assert result["method"] == SEGMENTATION_METHOD_MORPHOLOGICAL
    assert result["disclaimer"] == SEGMENTATION_DISCLAIMER
    assert "not a clinically validated" in result["disclaimer"].lower()

    # Binary mask validation
    mask = result["binary_mask"]
    assert isinstance(mask, np.ndarray)
    assert mask.shape == (240, 240)
    assert mask.dtype == np.uint8
    unique_vals = set(np.unique(mask))
    assert unique_vals.issubset({0, 255})
    assert 255 in unique_vals  # Must have segmented foreground

    # Bounding box assertions
    bbox = result["bounding_box"]
    assert bbox is not None
    assert 70 <= bbox["x"] <= 95
    assert 70 <= bbox["y"] <= 95
    assert 60 <= bbox["width"] <= 85
    assert 60 <= bbox["height"] <= 85

    norm = bbox["normalized"]
    assert 0.0 <= norm["x"] <= 1.0
    assert 0.0 <= norm["y"] <= 1.0
    assert 0.0 < norm["width"] <= 1.0
    assert 0.0 < norm["height"] <= 1.0

    # Area and coverage
    assert 0.04 <= result["lesion_area_ratio"] <= 0.15
    assert 0.05 <= result["bounding_box_coverage"] <= 0.20
    assert 0.7 <= result["aspect_ratio"] <= 1.3
    assert 0.3 <= result["extent"] <= 1.0

    # GrabCut status
    assert result["grabcut_applied"] is False
    assert result["grabcut_status"] == "disabled"

    # Base64 strings
    assert result["mask_base64"] is not None
    assert result["mask_base64"].startswith("data:image/png;base64,")
    assert result["overlay_base64"] is not None
    assert result["overlay_base64"].startswith("data:image/jpeg;base64,")


# -----------------------------------------------------------------------------
# 3. Synthetic Lesion with GrabCut Refinement
# -----------------------------------------------------------------------------

def test_synthetic_lesion_grabcut_refinement():
    """Verify that optional GrabCut refinement converges cleanly on synthetic lesion."""
    radius = 35
    img = _make_synthetic_lesion_image(240, 240, radius=radius)
    segmenter = SkinLesionSegmenter(enable_grabcut=True, grabcut_iterations=5)

    result = segmenter.segment(img)

    assert result["status"] == "success"
    assert result["method"] == SEGMENTATION_METHOD_GRABCUT
    assert result["grabcut_applied"] is True
    assert result["grabcut_status"] == "applied"

    # Binary mask validation
    mask = result["binary_mask"]
    assert set(np.unique(mask)).issubset({0, 255})

    # Non-zero pixels should be close to circle area pi * r^2 ~ 3848
    expected_area = np.pi * (radius ** 2)
    actual_pixels = result["lesion_area_pixels"]
    assert abs(actual_pixels - expected_area) / expected_area < 0.10


# -----------------------------------------------------------------------------
# 4. Uniform and Low-Contrast Rejection
# -----------------------------------------------------------------------------

def test_uniform_blank_image_returns_no_lesion():
    """Verify that a uniform solid-color image safely reports no lesion detected."""
    blank = np.full((224, 224, 3), 190, dtype=np.uint8)
    segmenter = SkinLesionSegmenter()

    result = segmenter.segment(blank)

    assert result["status"] == "no_reliable_lesion_detected"
    assert result["bounding_box"] is None
    assert result["contour_points"] is None
    assert result["lesion_area_pixels"] == 0
    assert result["lesion_area_ratio"] == 0.0
    assert result["bounding_box_coverage"] == 0.0

    # Mask must be all-zeros array of matching dimensions
    mask = result["binary_mask"]
    assert mask.shape == (224, 224)
    assert np.count_nonzero(mask) == 0
    assert "insufficient contrast" in result["message"].lower()


def test_subtle_noise_image_without_lesion():
    """Verify that low-contrast noise images do not hallucinate false lesions."""
    np.random.seed(42)
    noise = np.random.normal(128, 2, (200, 200, 3)).astype(np.uint8)
    segmenter = SkinLesionSegmenter()

    result = segmenter.segment(noise)

    assert result["status"] == "no_reliable_lesion_detected"
    assert result["bounding_box"] is None
    assert np.count_nonzero(result["binary_mask"]) == 0


# -----------------------------------------------------------------------------
# 5. Input Validation & Error Handling
# -----------------------------------------------------------------------------

def test_missing_image_file_raises():
    """Verify that a non-existent file path raises FileNotFoundError."""
    segmenter = SkinLesionSegmenter()
    with pytest.raises(FileNotFoundError):
        segmenter.segment("non_existent_image_12345.jpg")


def test_empty_numpy_array_raises():
    """Verify that an empty array raises ValueError."""
    segmenter = SkinLesionSegmenter()
    with pytest.raises(ValueError, match="empty"):
        segmenter.segment(np.array([], dtype=np.uint8))


def test_invalid_array_dimensions_raise():
    """Verify that 2D grayscale or 4D tensor arrays raise ValueError."""
    segmenter = SkinLesionSegmenter()
    with pytest.raises(ValueError, match="3-channel RGB"):
        segmenter.segment(np.full((100, 100), 128, dtype=np.uint8))


def test_too_small_image_raises():
    """Verify that images smaller than 16x16 pixels raise ValueError."""
    segmenter = SkinLesionSegmenter()
    with pytest.raises(ValueError, match="too small"):
        segmenter.segment(np.full((10, 10, 3), 128, dtype=np.uint8))


def test_unsupported_input_type_raises():
    """Verify that unsupported input types raise TypeError."""
    segmenter = SkinLesionSegmenter()
    with pytest.raises(TypeError, match="Unsupported image input type"):
        segmenter.segment(12345)


# -----------------------------------------------------------------------------
# 6. Border Lesion & Aspect Ratio Preservation
# -----------------------------------------------------------------------------

def test_non_square_image_dimensions_preserved():
    """Verify that non-square dimensions (e.g. 320x200) are strictly preserved in the mask."""
    # 320 wide x 200 high
    img = _make_synthetic_lesion_image(width=320, height=200, center=(160, 100), radius=30)
    segmenter = SkinLesionSegmenter()

    result = segmenter.segment(img)

    assert result["status"] == "success"
    assert result["mask_dimensions"] == {"width": 320, "height": 200}
    assert result["binary_mask"].shape == (200, 320)  # (H, W)


def test_sprawling_frame_border_rejected():
    """Verify that regions spanning the full frame border are rejected as non-lesions."""
    # Create dark border filling almost entire image
    img = np.full((200, 200, 3), (210, 180, 160), dtype=np.uint8)
    cv2.rectangle(img, (2, 2), (198, 198), (50, 30, 20), -1)

    segmenter = SkinLesionSegmenter(max_bbox_coverage=0.70)
    result = segmenter.segment(img)

    # Must safely reject frame-spanning contours
    assert result["status"] == "no_reliable_lesion_detected"
    assert result["bounding_box"] is None


# -----------------------------------------------------------------------------
# 7. GrabCut Fallback on Edge Cases
# -----------------------------------------------------------------------------

def test_grabcut_fallback_to_morphological_on_degeneration():
    """Verify that GrabCut cleanly falls back to morphological mask if it fails or collapses."""
    img = _make_synthetic_lesion_image(200, 200, radius=25)
    segmenter = SkinLesionSegmenter(
        enable_grabcut=True,
        grabcut_iterations=1,
        fallback_on_grabcut_failure=True,
    )

    # Monkey-patch _apply_grabcut to simulate a failure
    def mock_failed_grabcut(*args, **kwargs):
        return None, "simulated_grabcut_failure"

    segmenter._apply_grabcut = mock_failed_grabcut

    result = segmenter.segment(img)

    # Should fall back to morphological candidate with explicit status
    assert result["status"] == "success"
    assert result["method"] == SEGMENTATION_METHOD_MORPHOLOGICAL
    assert result["grabcut_applied"] is False
    assert "fallback_to_morphological" in result["grabcut_status"]
    assert np.count_nonzero(result["binary_mask"]) > 0


def test_grabcut_strict_failure_mode():
    """Verify that fallback_on_grabcut_failure=False returns status='failed'."""
    img = _make_synthetic_lesion_image(200, 200, radius=25)
    segmenter = SkinLesionSegmenter(
        enable_grabcut=True,
        fallback_on_grabcut_failure=False,
    )

    def mock_failed_grabcut(*args, **kwargs):
        return None, "mock_internal_error"

    segmenter._apply_grabcut = mock_failed_grabcut

    result = segmenter.segment(img)
    assert result["status"] == "failed"
    assert result["grabcut_status"] == "mock_internal_error"


# -----------------------------------------------------------------------------
# 8. Base64 Encoding & Decoding Utilities
# -----------------------------------------------------------------------------

def test_base64_mask_roundtrip():
    """Verify lossless round-trip encoding and decoding of binary masks."""
    original_mask = np.zeros((100, 120), dtype=np.uint8)
    cv2.circle(original_mask, (60, 50), 25, 255, -1)

    # Encode to PNG base64
    b64_str = encode_mask_to_base64(original_mask)
    assert b64_str.startswith("data:image/png;base64,")

    # Decode back to mask
    decoded_mask = decode_base64_to_mask(b64_str)

    assert decoded_mask.shape == original_mask.shape
    assert decoded_mask.dtype == np.uint8
    assert np.array_equal(original_mask, decoded_mask)
    assert set(np.unique(decoded_mask)).issubset({0, 255})


def test_encode_mask_invalid_inputs():
    """Verify error handling on invalid mask encode inputs."""
    with pytest.raises(TypeError):
        encode_mask_to_base64("not_an_array")

    with pytest.raises(ValueError):
        encode_mask_to_base64(np.zeros((10, 10, 3), dtype=np.uint8))  # 3D instead of 2D


def test_decode_base64_invalid_inputs():
    """Verify error handling on invalid base64 decode inputs."""
    with pytest.raises(TypeError):
        decode_base64_to_mask(12345)

    with pytest.raises(ValueError):
        decode_base64_to_mask("data:image/png;base64,invalid_garbage_base64!!!")


def test_overlay_mask_on_image():
    """Verify alpha blending of binary mask on RGB image."""
    img = np.full((100, 100, 3), 150, dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 20:80] = 255

    overlay = overlay_mask_on_image(img, mask, alpha=0.5, color=(0, 255, 0))

    assert overlay.shape == (100, 100, 3)
    assert overlay.dtype == np.uint8
    # Background outside mask should remain unchanged
    assert np.array_equal(overlay[5, 5], img[5, 5])
    # Foreground inside mask should be blended with green
    assert not np.array_equal(overlay[50, 50], img[50, 50])


# -----------------------------------------------------------------------------
# 9. Original Image Immutability
# -----------------------------------------------------------------------------

def test_original_image_immutability():
    """Verify that caller's NumPy array is NEVER mutated in place."""
    img = _make_synthetic_lesion_image(200, 200, radius=30)
    img_copy = img.copy()

    segmenter = SkinLesionSegmenter(enable_grabcut=True)
    _ = segmenter.segment(img)
    _ = segmenter.extract_roi(img)

    assert np.array_equal(img, img_copy), "Original image array was mutated in place!"


# -----------------------------------------------------------------------------
# 10. Multiple Supported Input Formats
# -----------------------------------------------------------------------------

def test_supported_input_formats(tmp_path):
    """Verify interchangeability of PIL Image, file path, and NumPy array."""
    img_arr = _make_synthetic_lesion_image(200, 200, radius=30)
    pil_img = Image.fromarray(img_arr)

    # Save to disk
    file_path = tmp_path / "test_lesion.png"
    pil_img.save(file_path)

    segmenter = SkinLesionSegmenter(enable_grabcut=False)

    res_arr = segmenter.segment(img_arr)
    res_pil = segmenter.segment(pil_img)
    res_path = segmenter.segment(file_path)
    res_str = segmenter.segment(str(file_path))

    assert res_arr["status"] == "success"
    assert res_pil["status"] == "success"
    assert res_path["status"] == "success"
    assert res_str["status"] == "success"

    # Verify identical binary masks
    assert np.array_equal(res_arr["binary_mask"], res_pil["binary_mask"])
    assert np.array_equal(res_arr["binary_mask"], res_path["binary_mask"])


# -----------------------------------------------------------------------------
# 11. Lesion ROI Extraction Helper
# -----------------------------------------------------------------------------

def test_extract_roi_helper():
    """Verify lesion bounding box cropping and optional target resizing."""
    img = _make_synthetic_lesion_image(240, 240, radius=35)
    segmenter = SkinLesionSegmenter()

    roi = segmenter.extract_roi(img, padding_ratio=0.15)
    assert roi is not None
    assert roi.ndim == 3 and roi.shape[2] == 3
    assert roi.shape[0] < 240 and roi.shape[1] < 240

    # Test with target_size
    resized_roi = segmenter.extract_roi(img, target_size=(128, 128))
    assert resized_roi is not None
    assert resized_roi.shape == (128, 128, 3)

    # Uniform image should return None
    blank = np.full((100, 100, 3), 180, dtype=np.uint8)
    assert segmenter.extract_roi(blank) is None


# -----------------------------------------------------------------------------
# 12. Qualitative Real Dataset Split Check
# -----------------------------------------------------------------------------

def test_qualitative_real_dataset_test_split():
    """
    Qualitative evaluation on real held-out PAD-UFES-20 test split images.
    NOTE: As established in the Phase 0 audit, PAD-UFES-20 contains no ground-truth
    segmentation masks, so no quantitative Dice/IoU accuracy is claimed.
    """
    test_dir = Path(__file__).resolve().parents[2] / "dataset" / "processed" / "images" / "test"
    test_files = list(test_dir.glob("*.jpg"))

    if not test_files:
        pytest.skip("Test split images directory not found on disk.")

    segmenter = SkinLesionSegmenter(enable_grabcut=False)

    for sample_path in test_files[:5]:
        result = segmenter.segment(sample_path)

        assert result["status"] in ("success", "no_reliable_lesion_detected")
        assert result["mask_dimensions"] == {"width": 224, "height": 224}
        assert result["disclaimer"] == SEGMENTATION_DISCLAIMER

        mask = result["binary_mask"]
        assert mask.shape == (224, 224)
        assert set(np.unique(mask)).issubset({0, 255})

        if result["status"] == "success":
            bbox = result["bounding_box"]
            assert bbox is not None
            assert 0 <= bbox["x"] < 224
            assert 0 <= bbox["y"] < 224
            assert bbox["x"] + bbox["width"] <= 224
            assert bbox["y"] + bbox["height"] <= 224
            assert result["bounding_box_coverage"] <= 0.70

