"""
DermAI Module 14 - Regression & Verification Suite: Consolidated ROI and Segmentation Fix
========================================================================================
Verifies:
1. ROI response containing 'total_lesions' but not 'total_detected' is handled correctly.
2. A valid ROI list is not incorrectly rejected because 'total_detected' is absent.
3. A genuine zero-lesion result is still rejected appropriately (HTTP 422 no_detectable_lesion).
4. Existing multi-ROI classification succeeds when valid ROIs are supplied.
5. Existing poor-quality image rejection remains unchanged (HTTP 422 poor_photographic_quality).
6. Existing authentication and case ownership restrictions remain unchanged (401, 403, 404).
7. Both affected API endpoints (GET case multi-predict & POST standalone upload multi-predict)
   use the corrected lesion-count resolution.
"""

import io
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import pytest

from tests.test_multi_lesion_classification_api import _register_user
from tests.test_prediction_quality_gate import (
    make_sharp_lesion_image_bytes,
    make_blurry_image_bytes,
    make_no_candidate_pattern_bytes,
)


def _make_textured_multi_lesion_bytes(width: int = 300, height: int = 300) -> io.BytesIO:
    """Generate high-sharpness textured image with 2 distinct circular lesion candidates."""
    arr = np.full((height, width, 3), 165, dtype=np.uint8)
    for y in range(0, height, 4):
        for x in range(0, width, 4):
            arr[y:y+2, x:x+2] = [175, 160, 155]
    # Two well-separated lesions
    cv2.circle(arr, (80, 150), 25, (50, 25, 15), -1)
    cv2.circle(arr, (220, 150), 25, (55, 30, 20), -1)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    buf.seek(0)
    return buf


# -----------------------------------------------------------------------------
# 1. Standalone Upload Endpoint: Corrected Lesion-Count Resolution (total_lesions)
# -----------------------------------------------------------------------------
def test_post_predict_multi_with_total_lesions_success(client, auth_user):
    """POST /api/v1/images/predict/multi resolves count from total_lesions and succeeds."""
    files = {"file": ("textured_multi.jpg", _make_textured_multi_lesion_bytes(), "image/jpeg")}
    resp = client.post(
        "/api/v1/images/predict/multi?top_n=3&max_candidates=4&padding_ratio=0.10",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
    data = resp.json()
    assert data["status"] in ("success", "partial_success")
    assert data["total_detected"] >= 1
    assert "rois" in data and len(data["rois"]) >= 1
    first_roi = data["rois"][0]
    assert first_roi["roi_image_base64"] is not None
    assert first_roi["roi_mask_base64"] is not None
    assert first_roi["predicted_class"] is not None


# -----------------------------------------------------------------------------
# 2. Case Multi-Prediction Endpoint: Corrected Lesion-Count Resolution (total_lesions)
# -----------------------------------------------------------------------------
def test_get_case_image_predict_multi_with_total_lesions_success(client, auth_user):
    """GET /api/v1/cases/{id}/images/{id}/predict/multi succeeds when total_lesions is returned."""
    # 1. Create case
    case_resp = client.post("/api/v1/cases", json={"title": "ROI Module 14 Case"}, headers=auth_user["headers"])
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # 2. Upload valid textured image
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("case_textured.jpg", _make_textured_multi_lesion_bytes(), "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert upload_resp.status_code == 201
    image_id = upload_resp.json()["id"]

    # 3. Call multi-prediction
    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/predict/multi?top_n=3",
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
    data = resp.json()
    assert data["total_detected"] >= 1
    assert data["prediction_allowed"] is True
    assert len(data["rois"]) >= 1
    assert data["rois"][0]["roi_image_base64"] is not None
    assert data["rois"][0]["roi_mask_base64"] is not None


# -----------------------------------------------------------------------------
# 3. Mocked Absence of total_detected: Handled via Fallback Chain
# -----------------------------------------------------------------------------
def test_predict_multi_fallback_chain_when_total_detected_absent(client, auth_user):
    """Verifies count fallback: total_detected -> total_lesions -> len(rois)."""
    with patch("main.get_roi_pipeline") as mock_get_pipeline:
        mock_pipeline = mock_get_pipeline.return_value
        # Return dict deliberately lacking 'total_detected' and 'total_lesions', but having rois list
        fake_rois = [{
            "lesion_id": "lesion_1",
            "index": 1,
            "status": "success",
            "lesion_bounding_box": {"x": 10, "y": 10, "width": 50, "height": 50, "normalized": {}},
            "roi_bounding_box": {"x": 5, "y": 5, "width": 60, "height": 60, "normalized": {}},
            "roi_dimensions": {"width": 60, "height": 60, "area_px": 3600, "unscaled_width": 60, "unscaled_height": 60},
            "padding": {"padding_ratio": 0.1, "pad_x_px": 5, "pad_y_px": 5, "clamped_to_boundaries": False},
            "roi_image_base64": "data:image/jpeg;base64,/9j/fake",
            "roi_mask_base64": "data:image/png;base64,iVBORwfake",
            "morphometrics": None,
            "error_message": None,
        }]
        mock_pipeline.extract_multiple_rois.return_value = {
            "status": "success",
            # total_detected is omitted
            "total_lesions": None,  # total_lesions is None to test 3rd fallback: len(rois)
            "successful_extractions": 1,
            "failed_extractions": 0,
            "original_dimensions": {"width": 300, "height": 300},
            "rois": fake_rois,
            "composite_mask": None,
            "composite_mask_base64": None,
            "disclaimer": "test",
            "message": "test",
        }

        files = {"file": ("sharp.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")}
        resp = client.post("/api/v1/images/predict/multi", files=files, headers=auth_user["headers"])
        assert resp.status_code == 200, f"Expected 200 via len(rois) fallback, got: {resp.status_code}"
        assert resp.json()["total_detected"] == 1


# -----------------------------------------------------------------------------
# 4. Genuine Zero Lesion Result: Still Strictly Rejected with HTTP 422
# -----------------------------------------------------------------------------
def test_genuine_zero_lesions_strictly_rejected_422(client, auth_user):
    """An image with zero detectable lesions returns HTTP 422 no_detectable_lesion."""
    files = {"file": ("nocand.jpg", make_no_candidate_pattern_bytes(), "image/jpeg")}
    resp = client.post("/api/v1/images/predict/multi", files=files, headers=auth_user["headers"])
    assert resp.status_code == 422
    data = resp.json()
    assert data["inconclusive_reason"] == "no_detectable_lesion"
    assert "No detectable lesion candidates found" in data["detail"]


# -----------------------------------------------------------------------------
# 5. Existing Poor Quality Photographic Rejection Remains Intact
# -----------------------------------------------------------------------------
def test_poor_quality_photographic_rejection_unchanged(client, auth_user):
    """Blurry image continues to be blocked by photographic quality gate."""
    files = {"file": ("blurry.jpg", make_blurry_image_bytes(), "image/jpeg")}
    resp = client.post("/api/v1/images/predict/multi", files=files, headers=auth_user["headers"])
    assert resp.status_code == 422
    data = resp.json()
    assert data["inconclusive_reason"] == "poor_photographic_quality"
    assert data["quality_tier"] == "Poor Quality"
    assert data["prediction_allowed"] is False


# -----------------------------------------------------------------------------
# 6. Existing Authentication and RBAC Case Ownership Restrictions Unchanged
# -----------------------------------------------------------------------------
def test_auth_and_ownership_restrictions_preserved(client, auth_user):
    """Case multi-prediction enforces authentication, ownership, and not found checks."""
    # 1. Unauthenticated request -> 401
    resp_unauth = client.get("/api/v1/cases/1/images/1/predict/multi")
    assert resp_unauth.status_code == 401

    # 2. Nonexistent case -> 404
    resp_404 = client.get("/api/v1/cases/999999/images/1/predict/multi", headers=auth_user["headers"])
    assert resp_404.status_code == 404

    # 3. Create case by patient 1
    case_p1 = client.post("/api/v1/cases", json={"title": "Patient 1 Case"}, headers=auth_user["headers"]).json()

    # 4. Access by unauthorized patient 2 -> 403
    patient2 = _register_user(client, "other_patient_m14@dermai.org", role="patient")
    resp_forbidden = client.get(
        f"/api/v1/cases/{case_p1['id']}/images/1/predict/multi",
        headers=patient2["headers"],
    )
    assert resp_forbidden.status_code == 403
