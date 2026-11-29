"""
Tests for DermAI Grad-CAM Explainability (Module 5 Phase B).
"""

from pathlib import Path
import cv2
import numpy as np
import pytest
from PIL import Image

from explainability import (
    explain_skin_image,
    GradCAMExplainer,
    EXPLAINABILITY_METHOD,
    EXPLAINABILITY_DISCLAIMER,
)


def test_gradcam_generation_synthetic_image():
    """Verify Grad-CAM heatmap and overlay generation on a synthetic image."""
    img_arr = np.full((224, 224, 3), (210, 180, 160), dtype=np.uint8)
    cv2.circle(img_arr, (112, 112), 35, (60, 30, 20), -1)

    result = explain_skin_image(img_arr)

    assert result["status"] == "success"
    assert result["method"] == EXPLAINABILITY_METHOD
    assert result["layer_name"] == "layer4"

    # Predicted and target class checks
    valid_classes = {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    assert result["predicted_class"] in valid_classes
    assert result["target_class"] == result["predicted_class"]
    assert 0.0 <= result["confidence"] <= 100.0
    assert 0.0 <= result["target_class_probability"] <= 100.0

    # Dimensions check
    assert result["heatmap_dimensions"] == {"width": 224, "height": 224}

    # Overlay & heatmap base64 strings
    assert result["overlay_image_base64"] is not None
    assert result["overlay_image_base64"].startswith("data:image/jpeg;base64,")
    assert result["raw_heatmap_base64"] is not None
    assert result["raw_heatmap_base64"].startswith("data:image/jpeg;base64,")

    # Safety disclaimer verification
    assert "visual explanation only" in result["disclaimer"].lower()
    assert "not a verified clinical lesion boundary" in result["disclaimer"].lower()


def test_gradcam_specific_target_class():
    """Verify explaining a specific designated target class (e.g. MEL)."""
    img_arr = np.full((224, 224, 3), (200, 180, 160), dtype=np.uint8)
    cv2.circle(img_arr, (112, 112), 40, (50, 25, 20), -1)

    result = explain_skin_image(img_arr, target_class="MEL")

    assert result["status"] == "success"
    assert result["target_class"] == "MEL"
    assert 0.0 <= result["target_class_probability"] <= 100.0
    assert result["overlay_image_base64"] is not None


def test_gradcam_invalid_target_class():
    """Verify that requesting an invalid diagnosis code raises ValueError."""
    img_arr = np.full((224, 224, 3), 150, dtype=np.uint8)

    with pytest.raises(ValueError, match="not recognized"):
        explain_skin_image(img_arr, target_class="INVALID_CLASS")


def test_gradcam_output_dimensions_match_non_square_image():
    """Verify that heatmap and overlay preserve non-square input dimensions."""
    # 320 wide x 240 high
    non_square = np.full((240, 320, 3), (210, 180, 160), dtype=np.uint8)
    cv2.circle(non_square, (160, 120), 40, (50, 30, 20), -1)

    result = explain_skin_image(non_square)

    assert result["status"] == "success"
    assert result["heatmap_dimensions"] == {"width": 320, "height": 240}

    # If attention bounding box was generated, it must be within [0, 320] and [0, 240]
    bbox = result["attention_bounding_box"]
    if bbox is not None:
        assert 0 <= bbox["x"] < 320
        assert 0 <= bbox["y"] < 240
        assert bbox["x"] + bbox["width"] <= 320
        assert bbox["y"] + bbox["height"] <= 240


def test_gradcam_error_handling_invalid_inputs():
    """Verify graceful error handling for missing files and malformed arrays."""
    with pytest.raises(FileNotFoundError):
        explain_skin_image("non_existent_image_path_12345.jpg")

    with pytest.raises(ValueError):
        explain_skin_image(np.full((100, 100), 50, dtype=np.uint8))  # 2D instead of 3D


def test_gradcam_on_real_dataset_test_image(tmp_path):
    """
    Verify Grad-CAM execution from a file path using a deterministic synthetic
    photo saved to pytest tmp_path (ensuring complete dataset isolation).
    """
    sample_img_path = tmp_path / "synthetic_test_image.jpg"
    img_arr = np.full((224, 224, 3), (210, 180, 160), dtype=np.uint8)
    cv2.circle(img_arr, (112, 112), 35, (60, 30, 20), -1)
    pil_img = Image.fromarray(img_arr)
    pil_img.save(sample_img_path, format="JPEG", quality=95)

    result = explain_skin_image(sample_img_path)

    assert result["status"] == "success"
    assert result["method"] == EXPLAINABILITY_METHOD
    assert result["layer_name"] == "layer4"
    assert result["heatmap_dimensions"] == {"width": 224, "height": 224}
    assert result["overlay_image_base64"] is not None
    assert result["raw_heatmap_base64"] is not None

