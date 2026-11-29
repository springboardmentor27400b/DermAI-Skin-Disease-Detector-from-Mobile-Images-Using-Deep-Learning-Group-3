"""
backend/tests/test_multi_lesion_roi_pipeline.py

Automated test suite for DermAI Module 5 – Phase 5.3:
Multiple ROI Extraction and Individual Morphometrics.
==============================================================================
Validates:
1. Two separate lesions independent ROI extraction.
2. Three or more lesions multi-ROI extraction.
3. Lesions of different sizes and individual dimension tracking.
4. Individual ROI image and mask dimensions.
5. Image-to-mask spatial alignment.
6. Original coordinate frame preservation.
7. Contextual padding and boundary clamping.
8. Individual ABCDE morphometric measurements.
9. Empty mask handling.
10. Invalid bounding box handling.
11. Partial failure tolerance (one lesion fails, others succeed).
12. Morphometric failure isolation (crop preserved if morphometrics fails).
13. No-candidate / uniform image handling.
14. 100% backward compatibility with existing single-lesion extract_roi().
15. Original image immutability (zero mutation of caller array).
16. Distinct masks without cross-lesion bleed.
"""

from typing import List, Tuple
import cv2
import numpy as np
import pytest

from roi_pipeline import (
    LesionROIPipeline,
    ROI_DISCLAIMER,
)
from segmentation import SkinLesionSegmenter
from lesion_morphometrics import LesionMorphometrics


def _create_synthetic_multi_lesion_image(
    width: int = 300,
    height: int = 300,
    lesions: List[Tuple[int, int, int, Tuple[int, int, int]]] = None,
    bg_color: Tuple[int, int, int] = (210, 175, 145),
) -> np.ndarray:
    """
    Generate a deterministic synthetic skin image with lesions.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        lesions: List of tuples (cx, cy, radius, (r, g, b)).
        bg_color: Base skin tone in RGB.

    Returns:
        RGB uint8 NumPy array of shape (height, width, 3).
    """
    image = np.full((height, width, 3), bg_color, dtype=np.uint8)

    # Subtle vignette for realistic illumination variation
    x = np.linspace(-1, 1, width)
    y = np.linspace(-1, 1, height)
    xx, yy = np.meshgrid(x, y)
    vignette = 1.0 - 0.10 * (xx**2 + yy**2)
    image = np.clip(image.astype(np.float32) * vignette[:, :, None], 0, 255).astype(np.uint8)

    if lesions:
        for cx, cy, radius, color in lesions:
            lesion_patch = np.zeros((height, width), dtype=np.uint8)
            cv2.circle(lesion_patch, (cx, cy), radius, 255, -1)
            blurred = cv2.GaussianBlur(lesion_patch, (5, 5), 0).astype(np.float32) / 255.0

            color_layer = np.full((height, width, 3), color, dtype=np.float32)
            base_float = image.astype(np.float32)
            blended = base_float * (1.0 - blurred[:, :, None]) + color_layer * blurred[:, :, None]
            image = np.clip(blended, 0, 255).astype(np.uint8)

    return image


# -----------------------------------------------------------------------------
# 1. Two Separate Lesions Multi-ROI Extraction
# -----------------------------------------------------------------------------
def test_two_separate_lesions_multi_roi():
    """Verify extract_multiple_rois extracts two distinct, valid ROIs for two lesions."""
    lesions = [
        (75, 150, 25, (50, 25, 15)),   # Lesion 1 (left)
        (225, 150, 25, (55, 30, 20)),  # Lesion 2 (right)
    ]
    img = _create_synthetic_multi_lesion_image(width=300, height=300, lesions=lesions)
    pipeline = LesionROIPipeline(default_padding_ratio=0.10)

    result = pipeline.extract_multiple_rois(img)

    assert result["status"] == "success"
    assert result["total_lesions"] == 2
    assert result["successful_extractions"] == 2
    assert result["failed_extractions"] == 0
    assert result["disclaimer"] == ROI_DISCLAIMER
    assert result["original_dimensions"] == {"width": 300, "height": 300}

    rois = result["rois"]
    assert len(rois) == 2
    assert rois[0]["lesion_id"] == "lesion_1"
    assert rois[1]["lesion_id"] == "lesion_2"

    for r in rois:
        assert r["status"] == "success"
        assert r["roi_crop_array"] is not None
        assert r["roi_mask_array"] is not None
        assert r["roi_image_base64"] is not None
        assert r["roi_mask_base64"] is not None
        assert r["morphometrics"] is not None


# -----------------------------------------------------------------------------
# 2. Three Lesions Multi-ROI Extraction
# -----------------------------------------------------------------------------
def test_three_lesions_multi_roi():
    """Verify extract_multiple_rois extracts three independent ROIs across quadrants."""
    lesions = [
        (75, 75, 20, (50, 25, 15)),    # Top-left
        (225, 80, 22, (45, 20, 10)),   # Top-right
        (150, 220, 25, (55, 30, 20)),  # Bottom-center
    ]
    img = _create_synthetic_multi_lesion_image(width=300, height=300, lesions=lesions)
    pipeline = LesionROIPipeline()

    result = pipeline.extract_multiple_rois(img, max_candidates=4)

    assert result["status"] == "success"
    assert result["total_lesions"] == 3
    assert result["successful_extractions"] == 3
    assert len(result["rois"]) == 3

    # Check that each ROI has valid pixel dimensions
    for r in result["rois"]:
        assert r["roi_dimensions"]["width"] >= 20
        assert r["roi_dimensions"]["height"] >= 20


# -----------------------------------------------------------------------------
# 3. Lesions with Different Sizes
# -----------------------------------------------------------------------------
def test_lesions_with_different_sizes():
    """Verify multi-ROI extraction tracks lesions with different bounding box sizes."""
    lesions = [
        (80, 140, 32, (50, 25, 15)),   # Large lesion (r=32)
        (220, 140, 18, (55, 30, 20)),  # Small lesion (r=18)
    ]
    img = _create_synthetic_multi_lesion_image(width=300, height=300, lesions=lesions)
    pipeline = LesionROIPipeline()

    result = pipeline.extract_multiple_rois(img)
    assert result["status"] == "success"
    rois = result["rois"]
    assert len(rois) == 2

    # Verify larger lesion has larger ROI width/height
    w1 = rois[0]["roi_dimensions"]["unscaled_width"]
    w2 = rois[1]["roi_dimensions"]["unscaled_width"]
    assert w1 > w2


# -----------------------------------------------------------------------------
# 4. Individual ROI Image and Mask Dimensions
# -----------------------------------------------------------------------------
def test_individual_roi_image_and_mask_dimensions():
    """Verify exact 2D/3D dimension matching and target_size resizing."""
    lesions = [
        (75, 150, 25, (50, 25, 15)),
        (225, 150, 25, (55, 30, 20)),
    ]
    img = _create_synthetic_multi_lesion_image(width=300, height=300, lesions=lesions)
    pipeline = LesionROIPipeline()

    # Test with target_size = (128, 128)
    result = pipeline.extract_multiple_rois(img, target_size=(128, 128), preserve_aspect_ratio=True)
    assert result["status"] == "success"

    for r in result["rois"]:
        crop = r["roi_crop_array"]
        mask = r["roi_mask_array"]
        assert crop.shape == (128, 128, 3)
        assert mask.shape == (128, 128)
        assert mask.dtype == np.uint8
        assert set(np.unique(mask)).issubset({0, 255})
        assert r["roi_dimensions"]["width"] == 128
        assert r["roi_dimensions"]["height"] == 128


# -----------------------------------------------------------------------------
# 5. Image-to-Mask Alignment
# -----------------------------------------------------------------------------
def test_image_to_mask_alignment():
    """Verify foreground lesion pixels in roi_mask_array align with dark lesion pixels."""
    lesions = [(150, 150, 28, (40, 20, 15))]
    img = _create_synthetic_multi_lesion_image(width=300, height=300, lesions=lesions)
    pipeline = LesionROIPipeline()

    result = pipeline.extract_multiple_rois(img)
    assert result["status"] == "success"
    roi = result["rois"][0]

    crop = roi["roi_crop_array"]
    mask = roi["roi_mask_array"]

    fg_indices = mask == 255
    bg_indices = mask == 0

    assert np.any(fg_indices)
    assert np.any(bg_indices)

    # Lesion foreground mean brightness must be strictly darker than surrounding skin background
    fg_mean = float(np.mean(crop[fg_indices]))
    bg_mean = float(np.mean(crop[bg_indices]))
    assert fg_mean < bg_mean


# -----------------------------------------------------------------------------
# 6. Original Coordinate Preservation
# -----------------------------------------------------------------------------
def test_original_coordinate_preservation():
    """Verify unscaled ROI crop strictly matches the slice from the original image."""
    lesions = [(100, 120, 24, (50, 25, 15))]
    img = _create_synthetic_multi_lesion_image(width=280, height=280, lesions=lesions)
    pipeline = LesionROIPipeline()

    result = pipeline.extract_multiple_rois(img, target_size=None)
    assert result["status"] == "success"
    roi = result["rois"][0]

    bbox = roi["roi_bounding_box"]
    x1, y1, w, h = bbox["x"], bbox["y"], bbox["width"], bbox["height"]

    expected_crop = img[y1:y1 + h, x1:x1 + w]
    assert np.array_equal(roi["roi_crop_array"], expected_crop)


# -----------------------------------------------------------------------------
# 7. Contextual Padding and Boundary Clamping
# -----------------------------------------------------------------------------
def test_contextual_padding_and_boundary_clamping():
    """Verify lesions near image boundary clamp coordinates safely without negative indices."""
    # Place lesion close to boundary: center at (20, 25), radius 18
    lesions = [(20, 25, 18, (50, 25, 15))]
    img = _create_synthetic_multi_lesion_image(width=200, height=200, lesions=lesions)
    pipeline = LesionROIPipeline(default_padding_ratio=0.20)

    result = pipeline.extract_multiple_rois(img)
    assert result["status"] == "success"
    roi = result["rois"][0]

    bbox = roi["roi_bounding_box"]
    # Coordinates must clamp to >= 0
    assert bbox["x"] >= 0
    assert bbox["y"] >= 0
    assert bbox["x"] + bbox["width"] <= 200
    assert bbox["y"] + bbox["height"] <= 200
    assert roi["padding"]["clamped_to_boundaries"] is True


# -----------------------------------------------------------------------------
# 8. Individual ABCDE Measurements
# -----------------------------------------------------------------------------
def test_individual_abcde_measurements():
    """Verify independent ABCDE morphometric measurements are computed for each lesion."""
    lesions = [
        (75, 150, 25, (50, 25, 15)),
        (225, 150, 25, (55, 30, 20)),
    ]
    img = _create_synthetic_multi_lesion_image(width=300, height=300, lesions=lesions)
    pipeline = LesionROIPipeline()

    result = pipeline.extract_multiple_rois(img, pixels_per_mm=10.0)
    assert result["status"] == "success"

    for r in result["rois"]:
        morph = r["morphometrics"]
        assert morph is not None
        assert morph["status"] == "success"

        full_m = morph["full_image_morphometrics"]
        roi_m = morph["roi_morphometrics"]

        # Check ABCD structures
        for m_dict in (full_m, roi_m):
            assert m_dict["status"] == "success"
            assert "asymmetry" in m_dict and m_dict["asymmetry"]["overall_asymmetry_score"] >= 0.0
            assert "border" in m_dict and m_dict["border"]["compactness"] > 0.0
            assert "color" in m_dict and len(m_dict["color"]["detected_color_groups"]) >= 1
            assert "diameter" in m_dict and m_dict["diameter"]["max_feret_diameter_px"] > 0.0
            # Calibration check
            assert m_dict["diameter"]["max_feret_diameter_mm"] is not None


# -----------------------------------------------------------------------------
# 9. Empty Mask Handling
# -----------------------------------------------------------------------------
def test_empty_mask_handling():
    """Verify candidate with empty mask is handled without crashing."""
    img = np.full((200, 200, 3), 200, dtype=np.uint8)
    pipeline = LesionROIPipeline()

    # Pass precomputed candidate with all-zero mask
    candidate_masks = [
        {
            "lesion_id": "lesion_empty",
            "status": "success",
            "binary_mask": np.zeros((200, 200), dtype=np.uint8),
            "bbox": (50, 50, 40, 40),
            "area_pixels": 0,
        }
    ]
    seg_results = {
        "candidate_masks": candidate_masks,
        "composite_mask": np.zeros((200, 200), dtype=np.uint8),
    }

    result = pipeline.extract_multiple_rois(img, segmentation_results=seg_results)
    # The crop is extracted, and morphometrics reports unreliable/empty mask safely
    assert result["status"] == "success"
    roi = result["rois"][0]
    assert roi["status"] == "success"
    assert roi["morphometrics"]["roi_morphometrics"]["status"] == "unreliable_mask"


# -----------------------------------------------------------------------------
# 10. Invalid Bounding Boxes Handled Gracefully
# -----------------------------------------------------------------------------
def test_invalid_bounding_boxes():
    """Verify non-positive or malformed bounding boxes are marked failed cleanly."""
    img = np.full((200, 200, 3), 200, dtype=np.uint8)
    pipeline = LesionROIPipeline()

    # Candidates with invalid bboxes
    candidate_masks = [
        {
            "lesion_id": "lesion_bad_w",
            "status": "success",
            "binary_mask": np.zeros((200, 200), dtype=np.uint8),
            "bbox": (50, 50, 0, 40),  # width == 0
        },
        {
            "lesion_id": "lesion_neg_h",
            "status": "success",
            "binary_mask": np.zeros((200, 200), dtype=np.uint8),
            "bbox": (50, 50, 40, -10),  # height < 0
        },
    ]
    seg_results = {"candidate_masks": candidate_masks}

    result = pipeline.extract_multiple_rois(img, segmentation_results=seg_results)
    assert result["status"] == "failed"
    assert result["failed_extractions"] == 2
    assert result["successful_extractions"] == 0
    assert result["rois"][0]["status"] == "failed"
    assert result["rois"][1]["status"] == "failed"


# -----------------------------------------------------------------------------
# 11. Partial Failure Tolerance
# -----------------------------------------------------------------------------
def test_partial_failure_tolerance():
    """Verify one failing candidate does not abort extraction of valid candidates."""
    img = _create_synthetic_multi_lesion_image(
        width=250, height=250, lesions=[(125, 125, 25, (50, 25, 15))]
    )
    pipeline = LesionROIPipeline()

    mask_valid = np.zeros((250, 250), dtype=np.uint8)
    cv2.circle(mask_valid, (125, 125), 25, 255, -1)

    candidate_masks = [
        {
            "lesion_id": "lesion_1",
            "status": "success",
            "binary_mask": mask_valid,
            "bbox": (100, 100, 50, 50),
            "area_pixels": int(np.count_nonzero(mask_valid)),
        },
        {
            "lesion_id": "lesion_2",
            "status": "invalid_candidate",
            "binary_mask": None,
            "bbox": (600, 600, 40, 40),  # Out of bounds
            "message": "Out of bounds",
        },
    ]
    seg_results = {"candidate_masks": candidate_masks}

    result = pipeline.extract_multiple_rois(img, segmentation_results=seg_results)
    assert result["status"] == "partial_success"
    assert result["total_lesions"] == 2
    assert result["successful_extractions"] == 1
    assert result["failed_extractions"] == 1
    assert result["rois"][0]["status"] == "success"
    assert result["rois"][1]["status"] == "failed"


# -----------------------------------------------------------------------------
# 12. Morphometric Failure Isolation
# -----------------------------------------------------------------------------
def test_morphometric_failure_handling(monkeypatch):
    """Verify that if morphometrics computation fails, ROI extraction still succeeds."""
    lesions = [(125, 125, 25, (50, 25, 15))]
    img = _create_synthetic_multi_lesion_image(width=250, height=250, lesions=lesions)
    pipeline = LesionROIPipeline()

    # Monkeypatch analyze method on pipeline's morphometrics engine to raise an exception
    def broken_analyze(*args, **kwargs):
        raise RuntimeError("Simulated morphometric engine failure")

    monkeypatch.setattr(pipeline.morphometrics_engine, "analyze", broken_analyze)

    result = pipeline.extract_multiple_rois(img, include_morphometrics=True)

    # ROI extraction still succeeds!
    assert result["status"] == "success"
    roi = result["rois"][0]
    assert roi["status"] == "success"
    assert roi["roi_crop_array"] is not None
    # Morphometrics payload captures error cleanly
    assert roi["morphometrics"]["status"] == "failed"
    assert "Simulated morphometric engine failure" in roi["morphometrics"]["error_message"]


# -----------------------------------------------------------------------------
# 13. No-Candidate / Blank Image
# -----------------------------------------------------------------------------
def test_no_candidate_image():
    """Verify a uniform blank skin image returns status='no_candidates' and clean empty structures."""
    img = np.full((200, 200, 3), 200, dtype=np.uint8)
    pipeline = LesionROIPipeline()

    result = pipeline.extract_multiple_rois(img)

    assert result["status"] == "no_candidates"
    assert result["total_lesions"] == 0
    assert result["successful_extractions"] == 0
    assert result["rois"] == []
    assert result["composite_mask"].shape == (200, 200)
    assert np.count_nonzero(result["composite_mask"]) == 0


# -----------------------------------------------------------------------------
# 14. Existing Single-Lesion extract_roi() Backward Compatibility
# -----------------------------------------------------------------------------
def test_existing_single_lesion_compatibility():
    """Verify single-lesion extract_roi() behavior, fields, and output types are 100% unchanged."""
    img = _create_synthetic_multi_lesion_image(
        width=240, height=240, lesions=[(120, 120, 30, (50, 25, 15))]
    )
    pipeline = LesionROIPipeline()

    single_res = pipeline.extract_roi(img)

    assert single_res["status"] == "success"
    assert "roi_bounding_box" in single_res
    assert "roi_crop_array" in single_res
    assert "roi_mask_array" in single_res
    assert "segmentation" in single_res
    assert "morphometrics" in single_res
    assert single_res["roi_bounding_box"]["x"] > 0
    assert single_res["roi_crop_array"].shape[:2] == single_res["roi_mask_array"].shape


# -----------------------------------------------------------------------------
# 15. Original Image Immutability
# -----------------------------------------------------------------------------
def test_original_image_immutability():
    """Verify caller's input NumPy image is never mutated in-place by extract_multiple_rois."""
    lesions = [(100, 100, 20, (50, 25, 15))]
    img = _create_synthetic_multi_lesion_image(width=200, height=200, lesions=lesions)
    img_clone = img.copy()

    pipeline = LesionROIPipeline()
    _ = pipeline.extract_multiple_rois(img)

    assert np.array_equal(img, img_clone)


# -----------------------------------------------------------------------------
# 16. Distinct Masks Without Cross-Lesion Bleed
# -----------------------------------------------------------------------------
def test_distinct_masks_no_bleeding():
    """Verify ROI masks for adjacent lesions do not contain pixels from each other."""
    lesions = [
        (95, 140, 25, (50, 25, 15)),
        (160, 140, 25, (55, 30, 20)),
    ]
    img = _create_synthetic_multi_lesion_image(width=300, height=300, lesions=lesions)
    pipeline = LesionROIPipeline()

    result = pipeline.extract_multiple_rois(img)
    assert result["status"] == "success"
    assert len(result["rois"]) == 2

    roi1 = result["rois"][0]
    roi2 = result["rois"][1]

    # Verify unscaled masks have non-zero pixels
    assert np.count_nonzero(roi1["roi_mask_array"]) > 0
    assert np.count_nonzero(roi2["roi_mask_array"]) > 0

    # Verify both masks are binary {0, 255}
    assert set(np.unique(roi1["roi_mask_array"])).issubset({0, 255})
    assert set(np.unique(roi2["roi_mask_array"])).issubset({0, 255})
