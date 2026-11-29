"""
backend/tests/test_multi_lesion_masks.py

Automated test suite for DermAI Module 5 – Phase 5.2:
Multiple Binary Mask Generation & Composite Mask Engine.
==============================================================================
Validates:
1. Independent binary mask generation for individual candidates.
2. Multiple candidate mask generation with ID preservation.
3. Composite binary union mask generation and overlap handling.
4. Correct binary values {0, 255} and exact dimension matching.
5. Adjacent candidate separation without mask bleed.
6. Error handling for invalid/empty bounding boxes and out-of-bounds candidates.
7. Partial failure tolerance (one candidate fails, others succeed).
8. GrabCut refinement and graceful fallback behavior.
9. Immutability of input images and candidate masks.
10. Overlay visualization utility.
11. 100% backward compatibility with existing single-lesion segment() method.
"""

from typing import List, Tuple
import cv2
import numpy as np
import pytest

from segmentation import (
    SkinLesionSegmenter,
    SEGMENTATION_METHOD_MORPHOLOGICAL,
    SEGMENTATION_METHOD_GRABCUT,
)


def _create_synthetic_multi_lesion_image(
    width: int = 300,
    height: int = 300,
    lesions: List[Tuple[int, int, int, Tuple[int, int, int]]] = None,
    bg_color: Tuple[int, int, int] = (210, 175, 145),
) -> np.ndarray:
    """
    Generate a deterministic synthetic skin image with optional dark/erythematous lesions.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        lesions: List of tuples (cx, cy, radius, (r, g, b)).
        bg_color: Base skin tone in RGB.

    Returns:
        RGB uint8 NumPy array of shape (height, width, 3).
    """
    image = np.full((height, width, 3), bg_color, dtype=np.uint8)

    # Deterministic subtle gradient to simulate illumination variation
    x = np.linspace(-1, 1, width)
    y = np.linspace(-1, 1, height)
    xx, yy = np.meshgrid(x, y)
    vignette = 1.0 - 0.12 * (xx**2 + yy**2)
    image = np.clip(image.astype(np.float32) * vignette[:, :, None], 0, 255).astype(np.uint8)

    if lesions:
        for cx, cy, radius, color in lesions:
            # Draw circular/elliptical lesion with slight Gaussian boundary roll-off
            lesion_patch = np.zeros((height, width), dtype=np.uint8)
            cv2.circle(lesion_patch, (cx, cy), radius, 255, -1)
            blurred_mask = cv2.GaussianBlur(lesion_patch, (5, 5), 0).astype(np.float32) / 255.0

            color_layer = np.full((height, width, 3), color, dtype=np.float32)
            base_float = image.astype(np.float32)
            blended = base_float * (1.0 - blurred_mask[:, :, None]) + color_layer * blurred_mask[:, :, None]
            image = np.clip(blended, 0, 255).astype(np.uint8)

    return image


# -----------------------------------------------------------------------------
# 1. Single Candidate Independent Mask Generation
# -----------------------------------------------------------------------------
def test_single_candidate_independent_mask():
    """Verify generate_candidate_mask generates a valid binary mask with {0, 255} values."""
    img = _create_synthetic_multi_lesion_image(
        width=250, height=250, lesions=[(125, 125, 30, (50, 25, 15))]
    )
    segmenter = SkinLesionSegmenter()

    det = segmenter.detect_candidates(img)
    assert det["status"] == "success"
    assert len(det["candidates"]) >= 1

    cand = det["candidates"][0]
    res = segmenter.generate_candidate_mask(img, cand)

    assert res["status"] == "success"
    assert res["lesion_id"] == cand["lesion_id"]
    assert res["mask_dimensions"] == {"width": 250, "height": 250}

    mask = res["binary_mask"]
    assert isinstance(mask, np.ndarray)
    assert mask.shape == (250, 250)
    assert mask.dtype == np.uint8

    # Strict binary guarantee: only 0 and 255
    unique_vals = set(np.unique(mask))
    assert unique_vals.issubset({0, 255})
    assert 255 in unique_vals  # Has foreground pixels

    assert res["area_pixels"] > 0
    assert 0.0 < res["area_ratio"] < 1.0


# -----------------------------------------------------------------------------
# 2. Candidate Mask with Raw Bounding Box Tuple
# -----------------------------------------------------------------------------
def test_candidate_mask_with_raw_bbox_tuple():
    """Verify generate_candidate_mask accepts a raw (x, y, w, h) bounding box tuple directly."""
    img = _create_synthetic_multi_lesion_image(
        width=250, height=250, lesions=[(125, 125, 25, (50, 25, 15))]
    )
    segmenter = SkinLesionSegmenter()

    # Pass raw bounding box without pre-existing contour
    raw_bbox = (100, 100, 50, 50)
    res = segmenter.generate_candidate_mask(img, raw_bbox)

    assert res["status"] == "success"
    mask = res["binary_mask"]
    assert mask.shape == (250, 250)
    assert set(np.unique(mask)).issubset({0, 255})
    assert res["area_pixels"] > 0

    # Mask must be localized inside or closely around the bounding box
    bx, by, bw, bh = raw_bbox
    outside_mask = mask.copy()
    outside_mask[max(0, by - 4):min(250, by + bh + 4), max(0, bx - 4):min(250, bx + bw + 4)] = 0
    assert np.count_nonzero(outside_mask) == 0


# -----------------------------------------------------------------------------
# 3. Two Separated Lesions: Independent Masks & Non-Bleeding
# -----------------------------------------------------------------------------
def test_two_separate_lesions_independent_and_composite():
    """Verify that two separate lesions generate distinct independent masks and a clean union."""
    lesions = [
        (70, 140, 24, (45, 20, 10)),   # Left lesion
        (220, 140, 24, (55, 30, 20)),  # Right lesion
    ]
    img = _create_synthetic_multi_lesion_image(width=300, height=300, lesions=lesions)
    segmenter = SkinLesionSegmenter()

    result = segmenter.generate_all_masks(img)
    assert result["status"] == "success"
    assert result["total_candidates"] == 2
    assert result["successful_masks"] == 2
    assert result["failed_masks"] == 0

    cand_masks = result["candidate_masks"]
    assert len(cand_masks) == 2

    m1 = cand_masks[0]["binary_mask"]
    m2 = cand_masks[1]["binary_mask"]

    # Both masks are 300x300 uint8 binary
    assert m1.shape == (300, 300)
    assert m2.shape == (300, 300)

    # Independent masks must not overlap since lesions are well-separated
    overlap = cv2.bitwise_and(m1, m2)
    assert np.count_nonzero(overlap) == 0

    # Composite mask must be the exact binary union
    composite = result["composite_mask"]
    expected_union = cv2.bitwise_or(m1, m2)
    assert np.array_equal(composite, expected_union)
    assert set(np.unique(composite)).issubset({0, 255})


# -----------------------------------------------------------------------------
# 4. Three Lesions in Different Quadrants
# -----------------------------------------------------------------------------
def test_three_lesions_multi_mask_composite():
    """Verify generate_all_masks correctly handles 3 lesions in different regions."""
    lesions = [
        (75, 75, 20, (50, 25, 15)),    # Top-left
        (225, 80, 22, (45, 20, 10)),   # Top-right
        (150, 220, 25, (55, 30, 20)),  # Bottom-center
    ]
    img = _create_synthetic_multi_lesion_image(width=300, height=300, lesions=lesions)
    segmenter = SkinLesionSegmenter()

    result = segmenter.generate_all_masks(img, max_candidates=4)
    assert result["status"] == "success"
    assert result["successful_masks"] == 3

    composite = result["composite_mask"]
    assert composite.shape == (300, 300)

    # Verify each candidate mask is present in the composite
    for cand in result["candidate_masks"]:
        cm = cand["binary_mask"]
        assert cand["status"] == "success"
        assert cand["area_pixels"] > 0
        # Check that cm is a subset of composite (cm AND composite == cm)
        assert np.array_equal(cv2.bitwise_and(cm, composite), cm)


# -----------------------------------------------------------------------------
# 5. Adjacent Lesions Masks Remain Independent
# -----------------------------------------------------------------------------
def test_adjacent_lesions_masks_remain_distinct():
    """Verify adjacent lesions produce independent masks without leaking across boundaries."""
    lesions = [
        (95, 140, 25, (50, 25, 15)),
        (160, 140, 25, (55, 30, 20)),
    ]
    img = _create_synthetic_multi_lesion_image(width=300, height=300, lesions=lesions)
    segmenter = SkinLesionSegmenter()

    det = segmenter.detect_candidates(img)
    assert det["total_candidates"] == 2

    cand1 = det["candidates"][0]
    cand2 = det["candidates"][1]

    mask1 = segmenter.generate_candidate_mask(img, cand1)["binary_mask"]
    mask2 = segmenter.generate_candidate_mask(img, cand2)["binary_mask"]

    # Verify mask1 does not contain candidate 2 centroid
    cx2, cy2 = int(cand2["centroid"][0]), int(cand2["centroid"][1])
    assert mask1[cy2, cx2] == 0

    # Verify mask2 does not contain candidate 1 centroid
    cx1, cy1 = int(cand1["centroid"][0]), int(cand1["centroid"][1])
    assert mask2[cy1, cx1] == 0


# -----------------------------------------------------------------------------
# 6. Overlapping Masks Composite Union (No Overflow)
# -----------------------------------------------------------------------------
def test_overlapping_masks_composite_union():
    """Verify generate_composite_mask handles overlapping masks correctly with binary union."""
    segmenter = SkinLesionSegmenter()

    # Create two overlapping test masks
    mask_a = np.zeros((100, 100), dtype=np.uint8)
    mask_b = np.zeros((100, 100), dtype=np.uint8)

    cv2.circle(mask_a, (45, 50), 20, 255, -1)
    cv2.circle(mask_b, (55, 50), 20, 255, -1)

    composite = segmenter.generate_composite_mask([mask_a, mask_b], image_shape=(100, 100))

    assert composite.shape == (100, 100)
    assert composite.dtype == np.uint8
    assert set(np.unique(composite)).issubset({0, 255})

    # Exact union area formula: Area(A U B) = Area(A) + Area(B) - Area(A n B)
    area_a = np.count_nonzero(mask_a)
    area_b = np.count_nonzero(mask_b)
    area_inter = np.count_nonzero(cv2.bitwise_and(mask_a, mask_b))
    expected_union_area = area_a + area_b - area_inter

    assert np.count_nonzero(composite) == expected_union_area


# -----------------------------------------------------------------------------
# 7. Candidate ID and Metadata Preservation
# -----------------------------------------------------------------------------
def test_candidate_ids_and_metadata_preserved():
    """Verify lesion IDs ('lesion_1', 'lesion_2', etc.) and bounding boxes are preserved."""
    lesions = [
        (80, 140, 25, (50, 25, 15)),
        (220, 140, 25, (55, 30, 20)),
    ]
    img = _create_synthetic_multi_lesion_image(width=300, height=300, lesions=lesions)
    segmenter = SkinLesionSegmenter()

    result = segmenter.generate_all_masks(img)
    cand_masks = result["candidate_masks"]

    for idx, cm in enumerate(cand_masks, start=1):
        assert cm["lesion_id"] == f"lesion_{idx}"
        assert cm["status"] == "success"
        assert len(cm["bbox"]) == 4
        assert cm["area_pixels"] > 0
        assert cm["mask_dimensions"] == {"width": 300, "height": 300}


# -----------------------------------------------------------------------------
# 8. GrabCut Refinement and Fallback on Failure
# -----------------------------------------------------------------------------
def test_grabcut_refinement_in_candidate_mask():
    """Verify generate_candidate_mask executes GrabCut and falls back gracefully."""
    img = _create_synthetic_multi_lesion_image(
        width=200, height=200, lesions=[(100, 100, 25, (50, 25, 15))]
    )
    segmenter = SkinLesionSegmenter(enable_grabcut=True)

    det = segmenter.detect_candidates(img)
    cand = det["candidates"][0]

    res = segmenter.generate_candidate_mask(img, cand, enable_grabcut=True, grabcut_iterations=2)
    assert res["status"] == "success"
    # GrabCut was attempted and either applied or gracefully fell back
    assert res["grabcut_status"] in ("applied", "fallback_to_morphological") or "fallback" in res["grabcut_status"]
    assert set(np.unique(res["binary_mask"])).issubset({0, 255})


# -----------------------------------------------------------------------------
# 9. Invalid Bounding Boxes Handled Gracefully
# -----------------------------------------------------------------------------
def test_invalid_bounding_boxes_handled_gracefully():
    """Verify non-positive dimensions and invalid structures return clear failure info."""
    img = np.full((100, 100, 3), 200, dtype=np.uint8)
    segmenter = SkinLesionSegmenter()

    # Zero width
    res_zero_w = segmenter.generate_candidate_mask(img, (20, 20, 0, 30))
    assert res_zero_w["status"] == "invalid_candidate"
    assert res_zero_w["area_pixels"] == 0
    assert np.count_nonzero(res_zero_w["binary_mask"]) == 0

    # Negative height
    res_neg_h = segmenter.generate_candidate_mask(img, (20, 20, 30, -5))
    assert res_neg_h["status"] == "invalid_candidate"

    # Completely unsupported type
    res_bad_type = segmenter.generate_candidate_mask(img, "invalid_candidate_format")  # type: ignore
    assert res_bad_type["status"] == "invalid_candidate"


# -----------------------------------------------------------------------------
# 10. Out-of-Bounds Candidates Handled Gracefully
# -----------------------------------------------------------------------------
def test_out_of_bounds_candidate_handled_gracefully():
    """Verify candidate bounding box completely outside image bounds returns invalid_candidate."""
    img = np.full((100, 100, 3), 200, dtype=np.uint8)
    segmenter = SkinLesionSegmenter()

    # Candidate at (300, 300) on a (100, 100) image
    res = segmenter.generate_candidate_mask(img, (300, 300, 40, 40))
    assert res["status"] == "invalid_candidate"
    assert res["grabcut_status"] == "out_of_bounds"
    assert np.count_nonzero(res["binary_mask"]) == 0


# -----------------------------------------------------------------------------
# 11. Partial Failure Tolerance in generate_all_masks
# -----------------------------------------------------------------------------
def test_partial_failure_tolerance():
    """Verify generate_all_masks continues if one candidate fails and succeeds on valid ones."""
    img = _create_synthetic_multi_lesion_image(
        width=250, height=250, lesions=[(125, 125, 25, (50, 25, 15))]
    )
    segmenter = SkinLesionSegmenter()

    # Pass 1 valid candidate and 1 invalid candidate
    candidates = [
        {"lesion_id": "lesion_1", "bbox": (100, 100, 50, 50)},
        {"lesion_id": "lesion_2", "bbox": (500, 500, 40, 40)},  # Out of bounds
    ]

    result = segmenter.generate_all_masks(img, candidates=candidates)
    assert result["status"] == "partial_success"
    assert result["total_candidates"] == 2
    assert result["successful_masks"] == 1
    assert result["failed_masks"] == 1

    # Composite mask must contain the successful candidate
    assert np.count_nonzero(result["composite_mask"]) > 0


# -----------------------------------------------------------------------------
# 12. Empty Candidate List Handling
# -----------------------------------------------------------------------------
def test_empty_candidate_list_returns_zero_composite():
    """Verify passing empty candidate list returns clean no_candidates status and zero composite."""
    img = np.full((120, 120, 3), 200, dtype=np.uint8)
    segmenter = SkinLesionSegmenter()

    result = segmenter.generate_all_masks(img, candidates=[])
    assert result["status"] == "no_candidates"
    assert result["total_candidates"] == 0
    assert result["successful_masks"] == 0
    assert result["candidate_masks"] == []
    assert result["composite_mask"].shape == (120, 120)
    assert np.count_nonzero(result["composite_mask"]) == 0


# -----------------------------------------------------------------------------
# 13. Uniform Skin Image (No Candidates Detected)
# -----------------------------------------------------------------------------
def test_uniform_skin_image_no_candidates():
    """Verify generate_all_masks on a blank uniform image returns no_candidates."""
    img = np.full((200, 200, 3), 200, dtype=np.uint8)
    segmenter = SkinLesionSegmenter()

    result = segmenter.generate_all_masks(img)
    assert result["status"] == "no_candidates"
    assert result["total_candidates"] == 0
    assert np.count_nonzero(result["composite_mask"]) == 0


# -----------------------------------------------------------------------------
# 14. Composite Mask Dimension Mismatch Raises ValueError
# -----------------------------------------------------------------------------
def test_composite_mask_dimension_mismatch_raises():
    """Verify generate_composite_mask raises ValueError on conflicting mask dimensions."""
    segmenter = SkinLesionSegmenter()
    mask_1 = np.zeros((100, 100), dtype=np.uint8)
    mask_2 = np.zeros((120, 120), dtype=np.uint8)

    with pytest.raises(ValueError, match="Mask dimension mismatch"):
        segmenter.generate_composite_mask([mask_1, mask_2])


# -----------------------------------------------------------------------------
# 15. Immutability of Original Image and Masks
# -----------------------------------------------------------------------------
def test_original_image_and_masks_immutability():
    """Verify input image and individual masks are never modified in-place."""
    img = _create_synthetic_multi_lesion_image(
        width=200, height=200, lesions=[(100, 100, 20, (50, 25, 15))]
    )
    img_copy = img.copy()

    segmenter = SkinLesionSegmenter()
    res = segmenter.generate_all_masks(img)

    # Image not modified by generate_all_masks
    assert np.array_equal(img, img_copy)

    # Test overlay immutability
    overlay = segmenter.overlay_composite_mask(img, res)
    assert np.array_equal(img, img_copy)
    assert not np.array_equal(overlay, img)  # Overlay is modified copy

    # Test individual mask immutability during composite union
    m1 = res["candidate_masks"][0]["binary_mask"].copy()
    _ = segmenter.generate_composite_mask([res["candidate_masks"][0]["binary_mask"]])
    assert np.array_equal(m1, res["candidate_masks"][0]["binary_mask"])


# -----------------------------------------------------------------------------
# 16. Visualization Overlay Utility
# -----------------------------------------------------------------------------
def test_overlay_composite_mask_visualization():
    """Verify overlay_composite_mask creates an annotated RGB image with boxes and labels."""
    lesions = [
        (80, 140, 25, (50, 25, 15)),
        (220, 140, 25, (55, 30, 20)),
    ]
    img = _create_synthetic_multi_lesion_image(width=300, height=300, lesions=lesions)
    segmenter = SkinLesionSegmenter()

    result = segmenter.generate_all_masks(img)
    overlay = segmenter.overlay_composite_mask(img, result, draw_boxes=True, draw_labels=True)

    assert isinstance(overlay, np.ndarray)
    assert overlay.shape == (300, 300, 3)
    assert overlay.dtype == np.uint8
    # Overlay should differ from original image (annotations drawn)
    assert not np.array_equal(overlay, img)


# -----------------------------------------------------------------------------
# 17. Backward Compatibility: Existing Single-Lesion segment() Preserved
# -----------------------------------------------------------------------------
def test_existing_single_lesion_segment_untouched():
    """Verify that existing segment() remains 100% functional and backward compatible."""
    img = _create_synthetic_multi_lesion_image(
        width=250, height=250, lesions=[(125, 125, 25, (50, 25, 15))]
    )
    segmenter = SkinLesionSegmenter()

    single_res = segmenter.segment(img)
    assert single_res["status"] == "success"
    assert single_res["method"] == SEGMENTATION_METHOD_MORPHOLOGICAL
    assert single_res["binary_mask"].shape == (250, 250)
    assert single_res["bounding_box"] is not None
    assert single_res["bounding_box"]["x"] > 0
    assert single_res["lesion_area_pixels"] > 0
    assert "mask_base64" in single_res
    assert "overlay_base64" in single_res

