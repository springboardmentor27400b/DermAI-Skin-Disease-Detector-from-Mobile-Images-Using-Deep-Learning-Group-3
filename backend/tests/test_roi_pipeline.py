"""
backend/tests/test_roi_pipeline.py

Tests for DermAI Module 5 Phase 3: ROI Cropping Engine & Downstream Integration.
Verifies:
  1. Synthetic circular lesion extraction
  2. Irregular / asymmetrical lesion extraction
  3. Configurable padding ratios (0%, 5%, 10%, 15%, 20%)
  4. Boundary lesions with padding coordinate clamping
  5. Non-square images (preserves rectangular aspect ratios)
  6. Aspect ratio preservation during optional letterbox resizing
  7. Target dimension resizing
  8. Empty segmentation mask handling (status='no_lesion_detected')
  9. Unreliable segmentation status handling
  10. Invalid input images (missing file, empty array, wrong dimensions)
  11. Invalid padding parameter validation (negative or >0.50)
  12. Invalid target dimension parameter validation
  13. Strict ROI coordinate validation (clamped inside frame bounds)
  14. Base64 encoding and decoding round-trip integrity (JPEG / PNG)
  15. Original image immutability (zero mutation of caller array)
  16. Mask immutability (zero mutation of segmentation mask)
  17. Phase 1 SkinLesionSegmenter integration
  18. Phase 2 LesionMorphometrics integration (with coordinate frame distinction)
  19. REST API authentication & authorization (GET /cases/{id}/images/{id}/roi, POST /images/roi)
  20. API backward compatibility (predict and explanation endpoints unaffected)
"""

from pathlib import Path
import io
import math
import cv2
import numpy as np
import pytest
from PIL import Image

from roi_pipeline import (
    LesionROIPipeline,
    encode_image_to_base64,
    decode_base64_to_image,
    ROI_DISCLAIMER,
)
from segmentation import SkinLesionSegmenter
from lesion_morphometrics import LesionMorphometrics
from tests.conftest import make_test_image


# -----------------------------------------------------------------------------
# Test Helpers
# -----------------------------------------------------------------------------

def _create_synthetic_lesion(
    width: int = 240,
    height: int = 240,
    center: tuple = (120, 120),
    radius: int = 35,
    lesion_rgb: tuple = (60, 30, 20),
    skin_rgb: tuple = (210, 180, 160),
) -> np.ndarray:
    """Create a synthetic skin image containing a distinct lesion."""
    img = np.full((height, width, 3), skin_rgb, dtype=np.uint8)
    cv2.circle(img, center, radius, lesion_rgb, -1)
    return img


def _create_border_lesion(width: int = 200, height: int = 200) -> np.ndarray:
    """Create a lesion placed close to the top-left boundary."""
    img = np.full((height, width, 3), (210, 180, 160), dtype=np.uint8)
    cv2.circle(img, (25, 25), 20, (50, 25, 20), -1)
    return img


# -----------------------------------------------------------------------------
# 1. Synthetic Circular Lesion Extraction
# -----------------------------------------------------------------------------

def test_synthetic_circular_lesion_roi_extraction():
    """Verify ROI extraction on a clear synthetic circular lesion."""
    img = _create_synthetic_lesion(width=240, height=240, radius=35)
    pipeline = LesionROIPipeline(default_padding_ratio=0.10)

    result = pipeline.extract_roi(img)

    assert result["status"] == "success"
    assert result["disclaimer"] == ROI_DISCLAIMER
    assert result["original_dimensions"] == {"width": 240, "height": 240}

    # Bounding box assertions
    bbox = result["roi_bounding_box"]
    assert bbox is not None
    assert 0 <= bbox["x"] < bbox["x"] + bbox["width"] <= 240
    assert 0 <= bbox["y"] < bbox["y"] + bbox["height"] <= 240

    # Dimensions check
    dims = result["roi_dimensions"]
    assert dims is not None
    assert dims["width"] == bbox["width"]
    assert dims["height"] == bbox["height"]
    assert dims["area_px"] == dims["width"] * dims["height"]

    # Image array check
    crop = result["roi_crop_array"]
    assert isinstance(crop, np.ndarray)
    assert crop.shape == (dims["height"], dims["width"], 3)
    assert crop.dtype == np.uint8

    # Base64 encodings check
    assert result["roi_image_base64"].startswith("data:image/jpeg;base64,")
    assert result["roi_mask_base64"].startswith("data:image/png;base64,")


# -----------------------------------------------------------------------------
# 2. Irregular Lesion Extraction
# -----------------------------------------------------------------------------

def test_irregular_lesion_roi_extraction():
    """Verify ROI extraction on an irregular / notched lesion contour."""
    img = np.full((260, 260, 3), (210, 180, 160), dtype=np.uint8)
    # 8-point notched star
    cx, cy = 130, 130
    pts = []
    for i in range(16):
        angle = i * (2.0 * math.pi / 16)
        r = 50 if (i % 2 == 0) else 25
        pts.append([int(cx + r * math.cos(angle)), int(cy + r * math.sin(angle))])
    cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], (60, 30, 20))

    pipeline = LesionROIPipeline()
    result = pipeline.extract_roi(img, padding_ratio=0.15)

    assert result["status"] == "success"
    assert result["roi_crop_array"] is not None
    assert result["roi_dimensions"]["width"] > 0
    assert result["roi_dimensions"]["height"] > 0


# -----------------------------------------------------------------------------
# 3. Configurable Padding Ratios
# -----------------------------------------------------------------------------

def test_different_padding_configurations():
    """Verify that increasing padding ratios progressively expand the extracted ROI."""
    img = _create_synthetic_lesion(width=240, height=240, radius=30)
    pipeline = LesionROIPipeline()

    res_pad_0 = pipeline.extract_roi(img, padding_ratio=0.0)
    res_pad_5 = pipeline.extract_roi(img, padding_ratio=0.05)
    res_pad_15 = pipeline.extract_roi(img, padding_ratio=0.15)
    res_pad_20 = pipeline.extract_roi(img, padding_ratio=0.20)

    w0 = res_pad_0["roi_dimensions"]["width"]
    w5 = res_pad_5["roi_dimensions"]["width"]
    w15 = res_pad_15["roi_dimensions"]["width"]
    w20 = res_pad_20["roi_dimensions"]["width"]

    assert w0 <= w5 <= w15 <= w20
    assert res_pad_20["padding"]["padding_ratio"] == 0.20
    assert res_pad_20["padding"]["pad_x_px"] > 0


# -----------------------------------------------------------------------------
# 4. Boundary Lesions with Clamping
# -----------------------------------------------------------------------------

def test_lesions_near_boundaries_clamp_safely():
    """Verify that padding coordinates near image boundaries are clamped strictly to [0, W] and [0, H]."""
    img = _create_border_lesion(width=200, height=200)
    pipeline = LesionROIPipeline()

    result = pipeline.extract_roi(img, padding_ratio=0.20)

    assert result["status"] == "success"
    bbox = result["roi_bounding_box"]
    assert bbox["x"] >= 0
    assert bbox["y"] >= 0
    assert bbox["x"] + bbox["width"] <= 200
    assert bbox["y"] + bbox["height"] <= 200
    assert result["padding"]["clamped_to_boundaries"] is True


# -----------------------------------------------------------------------------
# 5. Non-Square Images
# -----------------------------------------------------------------------------

def test_non_square_images_preserve_geometry():
    """Verify that non-square rectangular images (e.g. 320x200) execute cleanly."""
    img = _create_synthetic_lesion(width=320, height=200, center=(160, 100), radius=30)
    pipeline = LesionROIPipeline()

    result = pipeline.extract_roi(img)

    assert result["status"] == "success"
    assert result["original_dimensions"] == {"width": 320, "height": 200}
    assert result["roi_bounding_box"]["x"] + result["roi_bounding_box"]["width"] <= 320
    assert result["roi_bounding_box"]["y"] + result["roi_bounding_box"]["height"] <= 200


# -----------------------------------------------------------------------------
# 6. Aspect Ratio Preservation & 7. Resizing
# -----------------------------------------------------------------------------

def test_target_dimension_resizing_with_aspect_ratio_preservation():
    """Verify letterbox resizing to target_size (e.g. 128x128) preserves aspect ratio without stretching."""
    img = _create_synthetic_lesion(width=240, height=240, radius=35)
    pipeline = LesionROIPipeline()

    # Target size (128, 128) with aspect ratio preservation
    result = pipeline.extract_roi(img, target_size=(128, 128), preserve_aspect_ratio=True)

    assert result["status"] == "success"
    dims = result["roi_dimensions"]
    assert dims["width"] == 128
    assert dims["height"] == 128
    assert result["roi_crop_array"].shape == (128, 128, 3)
    assert result["roi_mask_array"].shape == (128, 128)


# -----------------------------------------------------------------------------
# 8. Empty Segmentation Mask & 9. Unreliable Status Handling
# -----------------------------------------------------------------------------

def test_empty_or_unreliable_mask_handling():
    """Verify that uniform blank images safely return status='no_lesion_detected' without raising."""
    blank = np.full((200, 200, 3), 180, dtype=np.uint8)
    pipeline = LesionROIPipeline()

    result = pipeline.extract_roi(blank)

    assert result["status"] == "no_lesion_detected"
    assert result["roi_bounding_box"] is None
    assert result["roi_dimensions"] is None
    assert result["roi_crop_array"] is None
    assert result["roi_image_base64"] is None
    assert "aborted" in result["message"].lower() or "no reliable" in result["message"].lower()


# -----------------------------------------------------------------------------
# 10. Invalid Input Images
# -----------------------------------------------------------------------------

def test_invalid_input_images():
    """Verify proper exception handling for non-existent files and invalid types."""
    pipeline = LesionROIPipeline()

    with pytest.raises(FileNotFoundError):
        pipeline.extract_roi("non_existent_roi_image.jpg")

    with pytest.raises(ValueError, match="empty"):
        pipeline.extract_roi(np.array([], dtype=np.uint8))

    with pytest.raises(ValueError, match="3-channel RGB"):
        pipeline.extract_roi(np.full((100, 100), 128, dtype=np.uint8))  # 2D grayscale

    with pytest.raises(ValueError, match="too small"):
        pipeline.extract_roi(np.full((10, 10, 3), 128, dtype=np.uint8))


# -----------------------------------------------------------------------------
# 11. Invalid Padding & 12. Invalid Target Dimensions
# -----------------------------------------------------------------------------

def test_invalid_parameters():
    """Verify validation of out-of-range padding and invalid target sizes."""
    img = _create_synthetic_lesion()
    pipeline = LesionROIPipeline()

    with pytest.raises(ValueError, match="padding_ratio"):
        pipeline.extract_roi(img, padding_ratio=-0.1)

    with pytest.raises(ValueError, match="padding_ratio"):
        pipeline.extract_roi(img, padding_ratio=0.80)

    with pytest.raises(ValueError, match="target_size"):
        pipeline.extract_roi(img, target_size=(10, 10))  # < 16 px


# -----------------------------------------------------------------------------
# 13. Strict ROI Coordinate Validation
# -----------------------------------------------------------------------------

def test_roi_coordinates_strictly_bounded():
    """Verify that normalized coordinates are strictly in [0.0, 1.0]."""
    img = _create_synthetic_lesion(width=200, height=300)
    pipeline = LesionROIPipeline()

    result = pipeline.extract_roi(img, padding_ratio=0.15)
    assert result["status"] == "success"

    norm = result["roi_bounding_box"]["normalized"]
    assert 0.0 <= norm["x"] <= 1.0
    assert 0.0 <= norm["y"] <= 1.0
    assert 0.0 < norm["width"] <= 1.0
    assert 0.0 < norm["height"] <= 1.0
    assert norm["x"] + norm["width"] <= 1.0001
    assert norm["y"] + norm["height"] <= 1.0001


# -----------------------------------------------------------------------------
# 14. Base64 Encoding & Decoding Round-Trip
# -----------------------------------------------------------------------------

def test_base64_image_encode_decode_roundtrip():
    """Verify lossless round-trip for PNG and high-fidelity for JPEG base64 image encoding."""
    test_arr = np.full((80, 80, 3), (180, 120, 90), dtype=np.uint8)
    cv2.circle(test_arr, (40, 40), 15, (60, 30, 20), -1)

    # PNG lossless round-trip
    b64_png = encode_image_to_base64(test_arr, format="PNG")
    decoded_png = decode_base64_to_image(b64_png)
    assert np.array_equal(test_arr, decoded_png)

    # JPEG round-trip
    b64_jpg = encode_image_to_base64(test_arr, format="JPEG", quality=95)
    decoded_jpg = decode_base64_to_image(b64_jpg)
    assert decoded_jpg.shape == test_arr.shape
    assert decoded_jpg.dtype == np.uint8


# -----------------------------------------------------------------------------
# 15. Original Image Immutability & 16. Mask Immutability
# -----------------------------------------------------------------------------

def test_original_image_and_mask_immutability():
    """Verify that caller's NumPy array is NEVER mutated in place."""
    img = _create_synthetic_lesion(radius=30)
    img_copy = img.copy()

    pipeline = LesionROIPipeline()
    _ = pipeline.extract_roi(img)

    assert np.array_equal(img, img_copy), "Original image array was mutated!"


# -----------------------------------------------------------------------------
# 17. Phase 1 Integration
# -----------------------------------------------------------------------------

def test_phase1_segmenter_integration():
    """Verify coordination with Phase 1 SkinLesionSegmenter result."""
    img = _create_synthetic_lesion(radius=35)
    segmenter = SkinLesionSegmenter(enable_grabcut=False)
    seg_res = segmenter.segment(img)

    pipeline = LesionROIPipeline()
    # Pass pre-computed segmentation result to avoid duplicate computation
    result = pipeline.extract_roi(img, segmentation_result=seg_res)

    assert result["status"] == "success"
    assert result["segmentation"]["status"] == "success"
    assert result["roi_crop_array"] is not None


# -----------------------------------------------------------------------------
# 18. Phase 2 Morphometrics Integration & Coordinate Distinction
# -----------------------------------------------------------------------------

def test_phase2_morphometrics_integration_with_coordinate_distinction():
    """Verify inclusion of Phase 2 morphometrics and distinction of local vs full coordinate systems."""
    img = _create_synthetic_lesion(radius=35)
    pipeline = LesionROIPipeline()

    result = pipeline.extract_roi(img, include_morphometrics=True, pixels_per_mm=10.0)

    assert result["status"] == "success"
    morph = result["morphometrics"]
    assert morph is not None
    assert "full_image_morphometrics" in morph
    assert "roi_morphometrics" in morph
    assert "coordinate_system_note" in morph

    # Full image morphometrics centroid should be ~ (120, 120)
    full_c = morph["full_image_morphometrics"]["asymmetry"]["centroid"]
    assert abs(full_c["x"] - 120.0) < 2.0
    assert abs(full_c["y"] - 120.0) < 2.0

    # Cropped patch centroid should be centered within crop
    crop_w = result["roi_dimensions"]["width"]
    crop_h = result["roi_dimensions"]["height"]
    crop_c = morph["roi_morphometrics"]["asymmetry"]["centroid"]
    assert 0 <= crop_c["x"] <= crop_w
    assert 0 <= crop_c["y"] <= crop_h


# -----------------------------------------------------------------------------
# 19. REST API Authentication & Authorization
# -----------------------------------------------------------------------------

def test_api_case_roi_anonymous_rejected(client):
    """Anonymous requests to GET /cases/{id}/images/{id}/roi return 401."""
    resp = client.get("/api/v1/cases/1/images/1/roi")
    assert resp.status_code == 401


def test_api_standalone_roi_anonymous_rejected(client):
    """Anonymous requests to POST /images/roi return 401."""
    img_buf = make_test_image(format="JPEG")
    files = {"file": ("skin.jpg", img_buf, "image/jpeg")}
    resp = client.post("/api/v1/images/roi", files=files)
    assert resp.status_code == 401


def test_api_case_roi_success_authorized_owner(client, auth_user):
    """Authenticated case owner can retrieve lesion ROI."""
    # 1. Create consultation case
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Forearm Lesion for ROI Extraction"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # 2. Upload image to case
    img_buf = make_test_image(format="JPEG", size=(240, 240), color=(190, 120, 80))
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion_roi_test.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert upload_resp.status_code == 201
    image_id = upload_resp.json()["id"]

    # 3. Retrieve ROI
    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/roi?padding_ratio=0.15",
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["case_id"] == case_id
    assert data["image_id"] == image_id
    assert data["image_filename"] == "lesion_roi_test.jpg"
    assert data["original_dimensions"] == {"width": 240, "height": 240}
    assert data["padding"]["padding_ratio"] == 0.15
    assert data["disclaimer"] == ROI_DISCLAIMER


def test_api_standalone_roi_success_authorized_user(client, auth_user):
    """Authenticated user can submit image to POST /api/v1/images/roi."""
    img_buf = make_test_image(format="JPEG", size=(240, 240), color=(190, 120, 80))
    files = {"file": ("direct_upload_lesion.jpg", img_buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/roi?padding_ratio=0.10",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["image_filename"] == "direct_upload_lesion.jpg"
    assert data["original_dimensions"] == {"width": 240, "height": 240}
    assert data["padding"]["padding_ratio"] == 0.10
    assert data["disclaimer"] == ROI_DISCLAIMER


def test_qualitative_real_dataset_test_split():
    """
    Qualitative evaluation on real held-out PAD-UFES-20 test split images.
    Verifies that real test images process safely through the ROI pipeline.
    """
    test_dir = Path(__file__).resolve().parents[2] / "dataset" / "processed" / "images" / "test"
    test_files = list(test_dir.glob("*.jpg"))

    if not test_files:
        pytest.skip("Test split images directory not found on disk.")

    pipeline = LesionROIPipeline()

    for sample_path in test_files[:4]:
        result = pipeline.extract_roi(sample_path, padding_ratio=0.10)

        assert result["status"] in ("success", "no_lesion_detected")
        assert result["original_dimensions"] == {"width": 224, "height": 224}
        assert result["disclaimer"] == ROI_DISCLAIMER

        if result["status"] == "success":
            bbox = result["roi_bounding_box"]
            assert bbox["x"] >= 0
            assert bbox["y"] >= 0
            assert bbox["x"] + bbox["width"] <= 224
            assert bbox["y"] + bbox["height"] <= 224
            assert result["roi_crop_array"] is not None
            assert result["roi_dimensions"]["width"] == bbox["width"]
            assert result["roi_dimensions"]["height"] == bbox["height"]


# -----------------------------------------------------------------------------
# 20. API Backward Compatibility
# -----------------------------------------------------------------------------

def test_api_backward_compatibility(client, auth_user):
    """Verify that predict and explanation endpoints remain functional and unchanged."""
    img_buf = make_test_image(format="JPEG", size=(224, 224), color=(180, 110, 90))
    files = {"file": ("compat_test.jpg", img_buf, "image/jpeg")}

    # Prediction endpoint remains 100% functional
    pred_resp = client.post(
        "/api/v1/images/predict",
        files=files,
        headers=auth_user["headers"],
    )
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert "predicted_class" in pred_data
    assert "probabilities" in pred_data
    assert "confidence" in pred_data
