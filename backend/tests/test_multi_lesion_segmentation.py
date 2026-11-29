"""
backend/tests/test_multi_lesion_segmentation.py

Tests for DermAI Module 5 - Phase 5.1: Multi-Candidate Lesion Detection Engine.
Verifies:
  1. Three separated synthetic lesions detection
  2. Lesions of different sizes and ranking by score
  3. Peripheral lesion detection without unfair distance suppression
  4. Duplicate candidate suppression via NMS
  5. Overlapping candidates deduplication
  6. Touching/adjacent candidates separation
  7. Hair-like elongated artifact rejection
  8. Tiny noise dot rejection
  9. Uniform no-lesion image handling
  10. Maximum candidate limiting and clamping (range 1 to 10)
  11. Deterministic and stable lesion IDs (lesion_1, lesion_2...)
  12. Existing single-lesion segment() backward compatibility
  13. Candidate geometry and normalized coordinate validity
"""

import numpy as np
import cv2
import pytest

from segmentation import SkinLesionSegmenter


def _create_multi_lesion_synthetic_image(
    width: int = 320,
    height: int = 320,
    lesions: list = None,
    skin_color: tuple = (210, 185, 165),
) -> np.ndarray:
    """
    Helper to generate a clean synthetic skin image with specified lesion circles.
    lesions is a list of tuples: (center_x, center_y, radius, color)
    """
    img = np.full((height, width, 3), skin_color, dtype=np.uint8)
    if lesions:
        for cx, cy, r, color in lesions:
            cv2.circle(img, (cx, cy), r, color, -1)
    return img


# -----------------------------------------------------------------------------
# 1. Three Separated Synthetic Lesions
# -----------------------------------------------------------------------------
def test_three_separated_synthetic_lesions():
    """Verify that multiple clearly separated lesions in one image are all detected."""
    lesions = [
        (80, 80, 24, (50, 25, 15)),      # Upper-left lesion
        (240, 85, 22, (55, 30, 20)),     # Upper-right lesion
        (160, 230, 26, (45, 20, 10)),    # Lower-center lesion
    ]
    img = _create_multi_lesion_synthetic_image(width=320, height=320, lesions=lesions)

    segmenter = SkinLesionSegmenter()
    result = segmenter.detect_candidates(img, max_candidates=5)

    assert result["status"] == "success"
    assert result["total_candidates"] == 3
    assert len(result["candidates"]) == 3

    lesion_ids = [c["lesion_id"] for c in result["candidates"]]
    assert lesion_ids == ["lesion_1", "lesion_2", "lesion_3"]
    assert result["candidates"][0]["is_primary"] is True
    assert result["candidates"][1]["is_primary"] is False
    assert result["candidates"][2]["is_primary"] is False


# -----------------------------------------------------------------------------
# 2. Lesions of Different Sizes and Score Ranking
# -----------------------------------------------------------------------------
def test_lesions_of_different_sizes_ranking():
    """Verify that lesions of varying sizes are correctly detected and ranked by clinical score."""
    lesions = [
        (80, 80, 16, (50, 25, 15)),      # Small lesion (radius 16)
        (220, 220, 38, (45, 20, 10)),    # Large lesion (radius 38)
        (220, 80, 24, (55, 30, 20)),     # Medium lesion (radius 24)
    ]
    img = _create_multi_lesion_synthetic_image(width=320, height=320, lesions=lesions)

    segmenter = SkinLesionSegmenter()
    result = segmenter.detect_candidates(img, max_candidates=5)

    assert result["status"] == "success"
    assert result["total_candidates"] == 3

    # Primary candidate must be the largest lesion due to significantly higher area and contrast
    primary = result["candidates"][0]
    assert primary["is_primary"] is True
    assert primary["area_pixels"] > result["candidates"][1]["area_pixels"]
    assert primary["area_pixels"] > result["candidates"][2]["area_pixels"]

    # Verify descending score order
    scores = [c["score"] for c in result["candidates"]]
    assert scores == sorted(scores, reverse=True)


# -----------------------------------------------------------------------------
# 3. Peripheral Lesion Detection
# -----------------------------------------------------------------------------
def test_peripheral_lesion_detection():
    """Verify that a genuine lesion near image periphery is detected and not discarded."""
    # Place a single prominent lesion near the upper-left periphery (45, 45)
    lesions = [
        (45, 45, 24, (50, 25, 15)),
    ]
    img = _create_multi_lesion_synthetic_image(width=300, height=300, lesions=lesions)

    segmenter = SkinLesionSegmenter()
    result = segmenter.detect_candidates(img)

    assert result["status"] == "success"
    assert result["total_candidates"] >= 1
    found_peripheral = any(
        abs(c["centroid"][0] - 45) < 10 and abs(c["centroid"][1] - 45) < 10
        for c in result["candidates"]
    )
    assert found_peripheral is True


# -----------------------------------------------------------------------------
# 4. Duplicate Candidate Suppression via NMS
# -----------------------------------------------------------------------------
def test_duplicate_candidate_suppression():
    """Verify that _apply_nms_deduplication eliminates duplicate overlapping boxes."""
    segmenter = SkinLesionSegmenter()

    # Two bounding boxes that overlap with high IoU
    candidates = [
        {"bbox": (100, 100, 50, 50), "score": 2500.0, "channel": "dark"},
        {"bbox": (102, 101, 49, 49), "score": 2200.0, "channel": "light"},  # Duplicate
        {"bbox": (220, 220, 40, 40), "score": 1600.0, "channel": "dark"},  # Separate
    ]

    deduped = segmenter._apply_nms_deduplication(candidates, iou_threshold=0.35)
    assert len(deduped) == 2
    assert deduped[0]["score"] == 2500.0  # Kept stronger duplicate
    assert deduped[1]["score"] == 1600.0  # Kept independent box


# -----------------------------------------------------------------------------
# 5. Overlapping Candidates Deduplication on Synthetic Image
# -----------------------------------------------------------------------------
def test_overlapping_candidates_nms():
    """Verify that two heavily overlapping circles are treated as one lesion, not two duplicates."""
    # Two overlapping circles at center (140, 140) and (150, 145)
    lesions = [
        (140, 140, 30, (50, 25, 15)),
        (150, 145, 28, (45, 20, 10)),
    ]
    img = _create_multi_lesion_synthetic_image(width=300, height=300, lesions=lesions)

    segmenter = SkinLesionSegmenter()
    result = segmenter.detect_candidates(img)

    assert result["status"] == "success"
    # Should be deduplicated into 1 composite/primary lesion candidate
    assert result["total_candidates"] == 1


# -----------------------------------------------------------------------------
# 6. Touching Candidates Preserved Separately
# -----------------------------------------------------------------------------
def test_touching_candidates_separated():
    """Verify that separate adjacent lesions that touch but do not overlap significantly are both preserved."""
    # Two circles placed adjacent to each other: (95, 140, r=25) and (160, 140, r=25)
    # Centers 65 px apart, radii sum 50 px -> gap of 15 px (adjacent, non-overlapping)
    lesions = [
        (95, 140, 25, (50, 25, 15)),
        (160, 140, 25, (55, 30, 20)),
    ]
    img = _create_multi_lesion_synthetic_image(width=300, height=300, lesions=lesions)

    segmenter = SkinLesionSegmenter()
    result = segmenter.detect_candidates(img)

    assert result["status"] == "success"
    assert result["total_candidates"] == 2


# -----------------------------------------------------------------------------
# 7. Hair-like Elongated Artifact Rejection
# -----------------------------------------------------------------------------
def test_hair_like_artifact_rejection():
    """Verify that narrow elongated hair lines or scratches are rejected as artifacts."""
    # 1 genuine circular lesion + 1 narrow hair line
    lesions = [
        (160, 160, 28, (50, 25, 15)),
    ]
    img = _create_multi_lesion_synthetic_image(width=300, height=300, lesions=lesions)

    # Draw dark hair line: 2 pixels wide, 140 pixels long
    cv2.line(img, (50, 30), (50, 170), (30, 20, 10), 2)

    segmenter = SkinLesionSegmenter()
    result = segmenter.detect_candidates(img)

    assert result["status"] == "success"
    # Hair line must be rejected; only genuine lesion is returned
    assert result["total_candidates"] == 1
    assert result["candidates"][0]["bbox"][2] >= 20  # Width is round, not 2px hair


# -----------------------------------------------------------------------------
# 8. Tiny Noise Dots Rejection
# -----------------------------------------------------------------------------
def test_tiny_noise_rejection():
    """Verify that tiny specks / sensor noise dots are rejected by area filters."""
    # 1 genuine lesion + several tiny specks (r = 2 px)
    lesions = [
        (160, 160, 28, (50, 25, 15)),
        (40, 40, 2, (30, 15, 10)),
        (220, 60, 2, (30, 15, 10)),
        (80, 240, 3, (30, 15, 10)),
    ]
    img = _create_multi_lesion_synthetic_image(width=300, height=300, lesions=lesions)

    segmenter = SkinLesionSegmenter()
    result = segmenter.detect_candidates(img)

    assert result["status"] == "success"
    # All tiny dots rejected; exactly 1 genuine lesion detected
    assert result["total_candidates"] == 1


# -----------------------------------------------------------------------------
# 9. Uniform No-Lesion Image
# -----------------------------------------------------------------------------
def test_uniform_no_lesion_image():
    """Verify that a uniform skin image with no lesions returns clean no_candidates_detected status."""
    img = _create_multi_lesion_synthetic_image(width=240, height=240, lesions=[])

    segmenter = SkinLesionSegmenter()
    result = segmenter.detect_candidates(img)

    assert result["status"] == "no_candidates_detected"
    assert result["total_candidates"] == 0
    assert result["candidates"] == []


# -----------------------------------------------------------------------------
# 10. Maximum Candidate Limiting and Clamping
# -----------------------------------------------------------------------------
def test_maximum_candidate_limit():
    """Verify that max_candidates limit is strictly enforced and clamped in [1, 10]."""
    # 5 distinct lesions
    lesions = [
        (60, 60, 20, (50, 25, 15)),
        (200, 60, 20, (50, 25, 15)),
        (60, 200, 20, (50, 25, 15)),
        (200, 200, 20, (50, 25, 15)),
        (130, 130, 22, (45, 20, 10)),
    ]
    img = _create_multi_lesion_synthetic_image(width=280, height=280, lesions=lesions)

    segmenter = SkinLesionSegmenter()

    # Limit to 2 candidates
    res_limited = segmenter.detect_candidates(img, max_candidates=2)
    assert res_limited["total_candidates"] == 2
    assert len(res_limited["candidates"]) == 2

    # Requesting 25 candidates must clamp to maximum allowed (10)
    res_clamped = segmenter.detect_candidates(img, max_candidates=25)
    assert res_clamped["total_candidates"] <= 10


# -----------------------------------------------------------------------------
# 11. Stable and Deterministic Lesion IDs
# -----------------------------------------------------------------------------
def test_stable_lesion_ids():
    """Verify that lesion IDs are deterministic, 1-indexed, and consistent across repeated runs."""
    lesions = [
        (80, 80, 25, (50, 25, 15)),
        (220, 220, 25, (50, 25, 15)),
    ]
    img = _create_multi_lesion_synthetic_image(width=300, height=300, lesions=lesions)

    segmenter = SkinLesionSegmenter()
    run1 = segmenter.detect_candidates(img)
    run2 = segmenter.detect_candidates(img)

    assert run1["total_candidates"] == run2["total_candidates"] == 2
    for c1, c2 in zip(run1["candidates"], run2["candidates"]):
        assert c1["lesion_id"] == c2["lesion_id"]
        assert c1["bbox"] == c2["bbox"]
        assert c1["score"] == c2["score"]

    assert run1["candidates"][0]["lesion_id"] == "lesion_1"
    assert run1["candidates"][1]["lesion_id"] == "lesion_2"
    assert run1["candidates"][0]["index"] == 1
    assert run1["candidates"][1]["index"] == 2


# -----------------------------------------------------------------------------
# 12. Existing Single-Lesion Compatibility
# -----------------------------------------------------------------------------
def test_existing_single_lesion_compatibility():
    """Verify that segment() behavior and return structure remain 100% backward compatible."""
    lesions = [
        (90, 90, 24, (50, 25, 15)),
        (210, 210, 28, (45, 20, 10)),
    ]
    img = _create_multi_lesion_synthetic_image(width=300, height=300, lesions=lesions)

    segmenter = SkinLesionSegmenter()
    seg_res = segmenter.segment(img)

    # Legacy contract verification
    assert seg_res["status"] == "success"
    assert "binary_mask" in seg_res
    assert seg_res["binary_mask"].shape == (300, 300)
    assert "bounding_box" in seg_res
    assert "x" in seg_res["bounding_box"]
    assert "y" in seg_res["bounding_box"]
    assert "width" in seg_res["bounding_box"]
    assert "height" in seg_res["bounding_box"]
    assert "normalized" in seg_res["bounding_box"]
    assert "lesion_area_pixels" in seg_res
    assert "lesion_area_ratio" in seg_res
    assert "aspect_ratio" in seg_res
    assert "disclaimer" in seg_res
    assert set(np.unique(seg_res["binary_mask"])).issubset({0, 255})


# -----------------------------------------------------------------------------
# 13. Candidate Geometry and Normalized Coordinate Validity
# -----------------------------------------------------------------------------
def test_binary_candidate_geometry_validity():
    """Verify that all candidate bounding boxes and normalized coordinates are mathematically valid."""
    lesions = [
        (70, 70, 20, (50, 25, 15)),
        (180, 180, 22, (55, 30, 20)),
    ]
    width, height = 260, 260
    img = _create_multi_lesion_synthetic_image(width=width, height=height, lesions=lesions)

    segmenter = SkinLesionSegmenter()
    result = segmenter.detect_candidates(img)

    assert result["status"] == "success"
    for cand in result["candidates"]:
        bx, by, bw, bh = cand["bbox"]
        assert 0 <= bx < width
        assert 0 <= by < height
        assert bw > 0 and bh > 0
        assert bx + bw <= width
        assert by + bh <= height

        nb = cand["normalized_bbox"]
        assert 0.0 <= nb["x"] <= 1.0
        assert 0.0 <= nb["y"] <= 1.0
        assert 0.0 < nb["width"] <= 1.0
        assert 0.0 < nb["height"] <= 1.0

        cx, cy = cand["centroid"]
        assert 0 <= cx <= width
        assert 0 <= cy <= height
        assert cand["area_pixels"] > 0
        assert 0.0 < cand["area_ratio"] < 1.0
