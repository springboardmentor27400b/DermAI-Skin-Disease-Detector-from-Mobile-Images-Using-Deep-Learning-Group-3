"""
Tests for DermAI OpenCV Lesion ROI Localization (Module 5 Phase A).
"""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from lesion_detector import (
    detect_lesion_roi,
    LOCALIZATION_METHOD,
    LOCALIZATION_DISCLAIMER,
)


def test_detect_lesion_on_synthetic_focal_lesion():
    """Verify localization on a clear synthetic skin lesion."""
    # Create a light skin background (210, 180, 160) with a dark central lesion (60, 30, 20)
    img_arr = np.full((240, 240, 3), (210, 180, 160), dtype=np.uint8)
    # Circle center at (120, 120), radius 35
    cv2.circle(img_arr, (120, 120), 35, (60, 30, 20), -1)

    result = detect_lesion_roi(img_arr, return_overlay=True)

    assert result["status"] == "contour_detected"
    assert result["method"] == LOCALIZATION_METHOD
    assert "not a medically validated" in result["disclaimer"].lower()

    # Bounding box assertions
    bbox = result["bounding_box"]
    assert bbox is not None
    assert 70 <= bbox["x"] <= 95
    assert 70 <= bbox["y"] <= 95
    assert 60 <= bbox["width"] <= 85
    assert 60 <= bbox["height"] <= 85

    # Normalized coordinates
    norm = bbox["normalized"]
    assert 0.0 <= norm["x"] <= 1.0
    assert 0.0 <= norm["y"] <= 1.0
    assert 0.0 < norm["width"] <= 1.0
    assert 0.0 < norm["height"] <= 1.0
    assert round(bbox["x"] / 240.0, 4) == norm["x"]
    assert round(bbox["y"] / 240.0, 4) == norm["y"]
    assert round(bbox["width"] / 240.0, 4) == norm["width"]
    assert round(bbox["height"] / 240.0, 4) == norm["height"]

    # Area ratio & Bounding box coverage
    assert 0.03 <= result["lesion_area_ratio"] <= 0.15
    assert 0.05 <= result["bounding_box_coverage"] <= 0.20
    assert result["bounding_box_coverage"] <= 0.70  # Never full frame
    assert 0.7 <= result["aspect_ratio"] <= 1.3

    # Extent
    assert 0.3 <= result["extent"] <= 1.0

    # Contour points
    assert result["contour_points"] is not None
    assert len(result["contour_points"]) >= 3

    # Overlay image
    assert result["overlay_image_base64"] is not None
    assert result["overlay_image_base64"].startswith("data:image/jpeg;base64,")


def test_detect_lesion_on_blank_uniform_image():
    """Verify that uniform blank images return no_reliable_contour_detected."""
    blank = np.full((224, 224, 3), 190, dtype=np.uint8)

    result = detect_lesion_roi(blank)

    assert result["status"] == "no_reliable_contour_detected"
    assert result["bounding_box"] is None
    assert result["contour_points"] is None
    assert result["lesion_area_ratio"] == 0.0
    assert result["bounding_box_coverage"] == 0.0
    assert result["overlay_image_base64"] is None
    assert "insufficient contrast" in result["message"].lower()
    assert result["disclaimer"] == LOCALIZATION_DISCLAIMER


def test_detect_lesion_on_subtle_noise_image():
    """Verify behavior on low-contrast noisy images without distinct focal lesions."""
    np.random.seed(42)
    noise = np.random.normal(128, 2, (200, 200, 3)).astype(np.uint8)

    result = detect_lesion_roi(noise)

    # Should safely report no contour detected
    assert result["status"] == "no_reliable_contour_detected"
    assert result["bounding_box"] is None
    assert result["lesion_area_ratio"] == 0.0


def test_detect_lesion_pil_image_input():
    """Verify that PIL Image instances are handled interchangeably."""
    img_arr = np.full((200, 200, 3), (220, 190, 170), dtype=np.uint8)
    cv2.circle(img_arr, (100, 100), 30, (50, 25, 20), -1)

    pil_img = Image.fromarray(img_arr)
    result = detect_lesion_roi(pil_img, return_overlay=False)

    assert result["status"] == "contour_detected"
    assert result["bounding_box"] is not None
    assert result["bounding_box_coverage"] <= 0.70
    assert result["overlay_image_base64"] is None


def test_detect_lesion_on_real_dataset_test_image():
    """Verify localization on actual PAD-UFES-20 held-out test split images."""
    test_dir = Path(__file__).resolve().parents[2] / "dataset" / "processed" / "images" / "test"
    test_files = list(test_dir.glob("*.jpg"))

    if not test_files:
        return

    # Evaluate multiple real test images to confirm bounds and non-full-frame coverage
    for sample_path in test_files[:5]:
        result = detect_lesion_roi(sample_path, return_overlay=True)

        assert result["method"] == LOCALIZATION_METHOD
        assert result["disclaimer"] == LOCALIZATION_DISCLAIMER
        assert result["image_dimensions"] == {"width": 224, "height": 224}
        assert result["status"] in ("contour_detected", "no_reliable_contour_detected")

        if result["status"] == "contour_detected":
            bbox = result["bounding_box"]
            assert bbox is not None
            # Coordinates strictly within bounds
            assert 0 <= bbox["x"] < 224
            assert 0 <= bbox["y"] < 224
            assert 0 < bbox["width"] <= 224
            assert 0 < bbox["height"] <= 224
            assert bbox["x"] + bbox["width"] <= 224
            assert bbox["y"] + bbox["height"] <= 224

            # Normalized coordinate consistency
            norm = bbox["normalized"]
            assert 0.0 <= norm["x"] <= 1.0
            assert 0.0 <= norm["y"] <= 1.0
            assert 0.0 < norm["width"] <= 1.0
            assert 0.0 < norm["height"] <= 1.0
            assert norm["x"] + norm["width"] <= 1.0001
            assert norm["y"] + norm["height"] <= 1.0001

            # Bounding box coverage must never exceed max threshold
            assert result["bounding_box_coverage"] <= 0.70
            assert result["overlay_image_base64"] is not None
