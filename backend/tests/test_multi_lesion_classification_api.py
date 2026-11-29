"""
backend/tests/test_multi_lesion_classification_api.py

Automated integration test suite for DermAI Module 6 – Phase 6.2.2:
Multi-Lesion Classification API & Pydantic Integration.
==============================================================================
Validates:
1. Successful multi-ROI classification via upload (POST /api/v1/images/predict/multi).
2. Successful case image multi-ROI classification (GET /api/v1/cases/{id}/images/{id}/predict/multi).
3. Independent candidate classification per ROI (candidate 1 and candidate 2 have distinct differential results).
4. Candidate ID and index mapping (lesion_id, index, is_primary).
5. Complete six-class PAD-UFES-20 probabilities per classified ROI.
6. Top-N differential predictions ranking per ROI (N=3, N=6).
7. Clinical metadata per ROI (predicted_class, disease_name, disease_category, risk_level, confidence).
8. Risk stratification per ROI (overall_risk_level, risk_distribution, clinical_risk_note).
9. Composite mask base64 decodability and geometric consistency.
10. Individual ABCDE morphometrics preservation per ROI.
11. Partial extraction failure handling (failed extraction -> classification skipped, overall partial_success).
12. Partial inference failure handling (inference exception isolated to single ROI, overall partial_success).
13. Zero candidates handling (uniform image -> 200 with no_candidates, 0 model calls).
14. All extractions failed handling (returns 200 with status failed, classification skipped, 0 model calls).
15. Non-existent case ID returns 404 Not Found.
16. Non-existent image ID returns 404 Not Found.
17. Cross-case image mismatch returns 404 Not Found.
18. Path traversal attempt in stored case image returns 403 Forbidden.
19. Missing auth token (anonymous request) returns 401 Unauthorized for both endpoints.
20. Unauthorized patient access to another patient's case returns 403 Forbidden.
21. Clinician RBAC: unverified/unassigned returns 403; assigned verified clinician returns 200.
22. Parameter bounds validation returns 422 (top_n, max_candidates, padding_ratio).
23. Single-image prediction backward compatibility (POST /api/v1/images/predict continues working).
"""

import io
from typing import List, Tuple
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from predict import DISEASE_METADATA, PREDICTION_DISCLAIMER
from segmentation import decode_base64_to_mask


# -----------------------------------------------------------------------------
# Test Helpers
# -----------------------------------------------------------------------------

def _make_multi_lesion_image_buffer(
    width: int = 300,
    height: int = 300,
    lesions: List[Tuple[int, int, int, Tuple[int, int, int]]] = None,
    format: str = "JPEG",
) -> io.BytesIO:
    """Generate an in-memory JPEG or PNG buffer for a synthetic multi-lesion image."""
    img = np.full((height, width, 3), (210, 175, 145), dtype=np.uint8)

    # Vignette background gradient
    x = np.linspace(-1, 1, width)
    y = np.linspace(-1, 1, height)
    xx, yy = np.meshgrid(x, y)
    vignette = 1.0 - 0.10 * (xx**2 + yy**2)
    img = np.clip(img.astype(np.float32) * vignette[:, :, None], 0, 255).astype(np.uint8)

    if lesions:
        for cx, cy, radius, color in lesions:
            patch_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.circle(patch_mask, (cx, cy), radius, 255, -1)
            blurred = cv2.GaussianBlur(patch_mask, (5, 5), 0).astype(np.float32) / 255.0
            color_layer = np.full((height, width, 3), color, dtype=np.float32)
            blended = img.astype(np.float32) * (1.0 - blurred[:, :, None]) + color_layer * blurred[:, :, None]
            img = np.clip(blended, 0, 255).astype(np.uint8)

    ext = ".jpg" if format.upper() == "JPEG" else ".png"
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(ext, bgr)
    assert ok
    return io.BytesIO(buf.tobytes())


def _register_user(client, email: str, role: str = "patient") -> dict:
    password = "SecurePassword123!"
    reg = client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": role})
    assert reg.status_code == 201
    log = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert log.status_code == 200
    token = log.json()["access_token"]
    return {
        "id": reg.json()["id"],
        "email": email,
        "role": role,
        "token": token,
        "headers": {"Authorization": f"Bearer {token}"},
    }


# -----------------------------------------------------------------------------
# 1. Successful Multi-ROI Classification via Upload (POST /api/v1/images/predict/multi)
# -----------------------------------------------------------------------------
def test_post_predict_multi_success(client, auth_user):
    """Authenticated user submits mobile image and receives multi-ROI classification."""
    lesions = [
        (80, 150, 25, (50, 25, 15)),
        (220, 150, 25, (55, 30, 20)),
    ]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("multi_skin.jpg", buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/predict/multi?top_n=3&max_candidates=4&padding_ratio=0.10",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["status"] in ("success", "partial_success")
    assert data["total_detected"] == 2
    assert data["successful_extractions"] == 2
    assert data["successful_classifications"] == 2
    assert len(data["rois"]) == 2
    assert data["composite_mask_base64"] is not None
    assert data["disclaimer"] == PREDICTION_DISCLAIMER
    assert "Multi-lesion classification completed." in data["message"] or "Successfully classified" in data["message"]


# -----------------------------------------------------------------------------
# 2. Successful Case Image Multi-ROI Classification (GET /api/v1/cases/{id}/images/{id}/predict/multi)
# -----------------------------------------------------------------------------
def test_get_case_image_predict_multi_success(client, auth_user):
    """Case owner accesses multi-ROI classification for an uploaded case image."""
    # Create case
    case_resp = client.post("/api/v1/cases", json={"title": "Multi-Lesion Case"}, headers=auth_user["headers"])
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # Upload image to case
    lesions = [
        (80, 150, 25, (50, 25, 15)),
        (220, 150, 25, (55, 30, 20)),
    ]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("case_lesions.jpg", buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert upload_resp.status_code == 201
    image_id = upload_resp.json()["id"]

    # Request multi-lesion prediction
    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/predict/multi?top_n=3",
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["case_id"] == case_id
    assert data["image_id"] == image_id
    assert data["image_url"] == f"/api/v1/cases/{case_id}/images/{image_id}/file"
    assert data["status"] in ("success", "partial_success")
    assert data["successful_classifications"] == 2
    assert len(data["rois"]) == 2


# -----------------------------------------------------------------------------
# 3. Independent Candidate Classification per ROI
# -----------------------------------------------------------------------------
def test_independent_candidate_classifications(client, auth_user):
    """Verify each candidate has its own independent prediction object and flat fields."""
    lesions = [
        (80, 150, 25, (50, 25, 15)),
        (220, 150, 25, (55, 30, 20)),
    ]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("independent.jpg", buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/predict/multi?top_n=3",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    rois = resp.json()["rois"]
    assert len(rois) == 2

    for r in rois:
        assert r["classification_status"] == "success"
        assert r["extraction_status"] == "success"
        # Check nested prediction object
        pred = r["prediction"]
        assert pred is not None
        assert pred["classification_status"] == "success"
        assert pred["predicted_class"] in DISEASE_METADATA
        assert pred["confidence"] > 0.0
        assert pred["probabilities"] is not None
        assert pred["top_predictions"] is not None
        assert pred["risk_stratification"] is not None
        # Check flat fields mirror nested prediction
        assert r["predicted_class"] == pred["predicted_class"]
        assert r["disease_name"] == pred["disease_name"]
        assert r["confidence"] == pred["confidence"]


# -----------------------------------------------------------------------------
# 4. Candidate ID and Index Mapping
# -----------------------------------------------------------------------------
def test_candidate_id_and_index_mapping(client, auth_user):
    """Verify lesion IDs, indices, and is_primary flag mapping."""
    lesions = [
        (80, 150, 25, (50, 25, 15)),
        (220, 150, 25, (55, 30, 20)),
    ]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("ids.jpg", buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/predict/multi",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    rois = resp.json()["rois"]

    assert rois[0]["lesion_id"] == "lesion_1"
    assert rois[0]["index"] == 1
    assert rois[0]["is_primary"] is True

    assert rois[1]["lesion_id"] == "lesion_2"
    assert rois[1]["index"] == 2
    assert rois[1]["is_primary"] is False


# -----------------------------------------------------------------------------
# 5. Complete Six-Class PAD-UFES-20 Probabilities per ROI
# -----------------------------------------------------------------------------
def test_complete_six_class_probabilities_per_roi(client, auth_user):
    """Verify all 6 PAD-UFES-20 classes are present and sum to ~100% per ROI."""
    lesions = [(150, 150, 30, (50, 25, 15))]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("probs.jpg", buf, "image/jpeg")}

    resp = client.post("/api/v1/images/predict/multi", files=files, headers=auth_user["headers"])
    assert resp.status_code == 200
    roi = resp.json()["rois"][0]

    expected_classes = {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    probs = roi["probabilities"]
    assert set(probs.keys()) == expected_classes
    assert "Normal" not in probs

    total = sum(probs.values())
    assert 99.0 <= total <= 101.0, f"Probabilities sum {total} is outside expected range"


# -----------------------------------------------------------------------------
# 6. Top-N Differential Predictions Ranking per ROI (N=3 and N=6)
# -----------------------------------------------------------------------------
def test_top_n_differential_ranking_per_roi(client, auth_user):
    """Verify top_n=3 and top_n=6 return descending differential predictions."""
    lesions = [(150, 150, 30, (50, 25, 15))]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)

    # Test top_n=3
    files3 = {"file": ("top3.jpg", buf, "image/jpeg")}
    resp3 = client.post("/api/v1/images/predict/multi?top_n=3", files=files3, headers=auth_user["headers"])
    assert resp3.status_code == 200
    top3 = resp3.json()["rois"][0]["top_predictions"]
    assert len(top3) == 3
    for i in range(len(top3) - 1):
        assert top3[i]["probability"] >= top3[i + 1]["probability"]
    assert [p["rank"] for p in top3] == [1, 2, 3]

    # Test top_n=6
    buf.seek(0)
    files6 = {"file": ("top6.jpg", buf, "image/jpeg")}
    resp6 = client.post("/api/v1/images/predict/multi?top_n=6", files=files6, headers=auth_user["headers"])
    assert resp6.status_code == 200
    top6 = resp6.json()["rois"][0]["top_predictions"]
    assert len(top6) == 6
    assert [p["rank"] for p in top6] == [1, 2, 3, 4, 5, 6]


# -----------------------------------------------------------------------------
# 7. Clinical Metadata per ROI
# -----------------------------------------------------------------------------
def test_clinical_metadata_in_each_roi(client, auth_user):
    """Verify disease_name, disease_category, and risk_level match metadata."""
    lesions = [(150, 150, 30, (50, 25, 15))]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("meta.jpg", buf, "image/jpeg")}

    resp = client.post("/api/v1/images/predict/multi", files=files, headers=auth_user["headers"])
    assert resp.status_code == 200
    roi = resp.json()["rois"][0]

    predicted_class = roi["predicted_class"]
    meta = DISEASE_METADATA[predicted_class]
    assert roi["disease_name"] == meta["name"]
    assert roi["disease_category"] == meta["category"]
    assert roi["risk_level"] == meta["risk_level"]


# -----------------------------------------------------------------------------
# 8. Risk Stratification per ROI
# -----------------------------------------------------------------------------
def test_risk_stratification_per_roi(client, auth_user):
    """Verify clinical risk stratification breakdown distinguishing confidence from risk."""
    lesions = [(150, 150, 30, (50, 25, 15))]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("risk.jpg", buf, "image/jpeg")}

    resp = client.post("/api/v1/images/predict/multi", files=files, headers=auth_user["headers"])
    assert resp.status_code == 200
    rs = resp.json()["rois"][0]["risk_stratification"]
    assert rs is not None
    assert rs["overall_risk_level"] in ("high", "moderate", "low")
    dist = rs["risk_distribution"]
    assert "malignant" in dist
    assert "pre_malignant" in dist
    assert "benign" in dist
    assert isinstance(rs["clinical_risk_note"], str) and len(rs["clinical_risk_note"]) > 0


# -----------------------------------------------------------------------------
# 9. Composite Mask Base64 Decodability and Geometry
# -----------------------------------------------------------------------------
def test_composite_mask_decodable_base64(client, auth_user):
    """Verify composite mask decodes to a binary mask matching dimensions."""
    lesions = [
        (80, 150, 25, (50, 25, 15)),
        (220, 150, 25, (55, 30, 20)),
    ]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("mask.jpg", buf, "image/jpeg")}

    resp = client.post("/api/v1/images/predict/multi", files=files, headers=auth_user["headers"])
    assert resp.status_code == 200
    b64 = resp.json()["composite_mask_base64"]
    assert b64 is not None

    decoded = decode_base64_to_mask(b64)
    assert decoded.shape == (300, 300)
    assert set(np.unique(decoded)).issubset({0, 255})
    assert np.count_nonzero(decoded) > 0


# -----------------------------------------------------------------------------
# 10. Individual ABCDE Morphometrics Preservation
# -----------------------------------------------------------------------------
def test_individual_morphometrics_preserved(client, auth_user):
    """Verify include_morphometrics=true preserves ABCDE morphometrics."""
    lesions = [(150, 150, 30, (50, 25, 15))]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("morph.jpg", buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/predict/multi?include_morphometrics=true&pixels_per_mm=10.0",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    morph = resp.json()["rois"][0]["morphometrics"]
    assert morph is not None
    assert morph["status"] == "success"
    assert "full_image_morphometrics" in morph


# -----------------------------------------------------------------------------
# 11. Partial Extraction Failure Handling
# -----------------------------------------------------------------------------
def test_partial_extraction_failure_skipped_classification(client, auth_user):
    """Failed extraction on one candidate sets classification_status to skipped without failing others."""
    # Mock extract_multiple_rois to return 1 success and 1 failed candidate
    fake_crop = np.full((64, 64, 3), 128, dtype=np.uint8)
    mock_pipeline_res = {
        "status": "partial_success",
        "total_lesions": 2,
        "successful_extractions": 1,
        "failed_extractions": 1,
        "original_dimensions": {"width": 300, "height": 300},
        "composite_mask": None,
        "composite_mask_base64": None,
        "rois": [
            {
                "lesion_id": "lesion_1",
                "index": 1,
                "is_primary": True,
                "status": "success",
                "roi_crop_array": fake_crop,
                "roi_image_base64": "data:image/jpeg;base64,mock",
                "lesion_bounding_box": {"x": 10, "y": 10, "width": 50, "height": 50, "normalized": {}},
                "roi_bounding_box": {"x": 5, "y": 5, "width": 60, "height": 60, "normalized": {}},
                "roi_dimensions": {"width": 60, "height": 60, "area_px": 3600, "unscaled_width": 60, "unscaled_height": 60},
                "padding": {"padding_ratio": 0.1, "pad_x_px": 5, "pad_y_px": 5, "clamped_to_boundaries": False},
                "morphometrics": None,
                "error_message": None,
            },
            {
                "lesion_id": "lesion_2",
                "index": 2,
                "is_primary": False,
                "status": "failed",
                "roi_crop_array": None,
                "roi_image_base64": None,
                "lesion_bounding_box": None,
                "roi_bounding_box": None,
                "roi_dimensions": None,
                "padding": None,
                "morphometrics": None,
                "error_message": "Lesion area below minimum threshold.",
            },
        ],
    }

    buf = _make_multi_lesion_image_buffer()
    files = {"file": ("mock.jpg", buf, "image/jpeg")}

    with patch("main.get_roi_pipeline") as mock_get_pipe:
        mock_pipe = mock_get_pipe.return_value
        mock_pipe.extract_multiple_rois.return_value = mock_pipeline_res

        resp = client.post("/api/v1/images/predict/multi", files=files, headers=auth_user["headers"])
        assert resp.status_code == 200
        data = resp.json()

        assert data["status"] == "partial_success"
        assert data["successful_classifications"] == 1
        assert data["skipped_classifications"] == 1
        rois = data["rois"]
        assert rois[0]["classification_status"] == "success"
        assert rois[1]["extraction_status"] == "failed"
        assert rois[1]["classification_status"] == "skipped"
        assert rois[1]["prediction"] is None
        assert "Extraction failed" in rois[1]["classification_error"]


# -----------------------------------------------------------------------------
# 12. Partial Inference Failure Handling (Error Isolation)
# -----------------------------------------------------------------------------
def test_partial_inference_failure_error_isolation(client, auth_user):
    """Inference exception on one ROI is isolated and does not abort other candidates."""
    lesions = [
        (80, 150, 25, (50, 25, 15)),
        (220, 150, 25, (55, 30, 20)),
    ]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("isolation.jpg", buf, "image/jpeg")}

    from predict import predict_roi_crop as original_predict_roi_crop
    call_count = 0

    def mock_predict_roi_crop(crop, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("Simulated inference failure on candidate 2")
        return original_predict_roi_crop(crop, **kwargs)

    with patch("predict.predict_roi_crop", side_effect=mock_predict_roi_crop):
        resp = client.post("/api/v1/images/predict/multi", files=files, headers=auth_user["headers"])
        assert resp.status_code == 200
        data = resp.json()

        assert data["status"] == "partial_success"
        assert data["successful_classifications"] == 1
        assert data["failed_classifications"] == 1
        rois = data["rois"]
        assert rois[0]["classification_status"] == "success"
        assert rois[1]["classification_status"] == "failed"
        assert "RuntimeError" in rois[1]["classification_error"]
        assert rois[1]["prediction"] is None


# -----------------------------------------------------------------------------
# 13. Zero Candidates Handling (Blank Image)
# -----------------------------------------------------------------------------
def test_zero_candidates_no_model_calls(client, auth_user):
    """Uniform image with 0 detected candidates returns 200 no_candidates with 0 model calls."""
    buf = _make_multi_lesion_image_buffer(width=200, height=200, lesions=[])
    files = {"file": ("blank.jpg", buf, "image/jpeg")}

    with patch("predict.predict_roi_crop") as mock_crop_pred, patch("predict.load_model") as mock_load_model:
        resp = client.post("/api/v1/images/predict/multi", files=files, headers=auth_user["headers"])
        assert resp.status_code == 200
        data = resp.json()

        assert data["status"] == "no_candidates"
        assert data["total_detected"] == 0
        assert data["successful_classifications"] == 0
        assert data["rois"] == []
        mock_crop_pred.assert_not_called()
        mock_load_model.assert_not_called()


# -----------------------------------------------------------------------------
# 14. All Extractions Failed Handling
# -----------------------------------------------------------------------------
def test_all_extractions_failed_skipped_classification(client, auth_user):
    """When all extractions fail, returns status failed with 0 model calls."""
    mock_pipeline_res = {
        "status": "failed",
        "total_lesions": 2,
        "successful_extractions": 0,
        "failed_extractions": 2,
        "original_dimensions": {"width": 300, "height": 300},
        "composite_mask": None,
        "composite_mask_base64": None,
        "rois": [
            {
                "lesion_id": "lesion_1",
                "index": 1,
                "is_primary": True,
                "status": "failed",
                "roi_crop_array": None,
                "roi_image_base64": None,
                "error_message": "Failed 1",
            },
            {
                "lesion_id": "lesion_2",
                "index": 2,
                "is_primary": False,
                "status": "failed",
                "roi_crop_array": None,
                "roi_image_base64": None,
                "error_message": "Failed 2",
            },
        ],
    }

    buf = _make_multi_lesion_image_buffer()
    files = {"file": ("all_fail.jpg", buf, "image/jpeg")}

    with patch("main.get_roi_pipeline") as mock_get_pipe, patch("predict.predict_roi_crop") as mock_pred:
        mock_pipe = mock_get_pipe.return_value
        mock_pipe.extract_multiple_rois.return_value = mock_pipeline_res

        resp = client.post("/api/v1/images/predict/multi", files=files, headers=auth_user["headers"])
        assert resp.status_code == 200
        data = resp.json()

        assert data["status"] == "failed"
        assert data["successful_classifications"] == 0
        assert data["skipped_classifications"] == 2
        mock_pred.assert_not_called()


# -----------------------------------------------------------------------------
# 15. Non-Existent Case ID Returns 404
# -----------------------------------------------------------------------------
def test_missing_case_returns_404(client, auth_user):
    """Non-existent case ID returns 404 Not Found."""
    resp = client.get("/api/v1/cases/99999/images/1/predict/multi", headers=auth_user["headers"])
    assert resp.status_code == 404
    assert "Case not found" in resp.json()["detail"]


# -----------------------------------------------------------------------------
# 16. Non-Existent Image ID Returns 404
# -----------------------------------------------------------------------------
def test_missing_image_returns_404(client, auth_user):
    """Non-existent image ID for an existing case returns 404 Not Found."""
    case_resp = client.post("/api/v1/cases", json={"title": "Empty Case"}, headers=auth_user["headers"])
    case_id = case_resp.json()["id"]

    resp = client.get(f"/api/v1/cases/{case_id}/images/88888/predict/multi", headers=auth_user["headers"])
    assert resp.status_code == 404
    assert "Image not found" in resp.json()["detail"]


# -----------------------------------------------------------------------------
# 17. Cross-Case Image Mismatch Returns 404
# -----------------------------------------------------------------------------
def test_cross_case_image_mismatch_returns_404(client, auth_user):
    """Requesting Image 2 under Case 1 when Image 2 belongs to Case 2 returns 404."""
    # Case 1
    c1 = client.post("/api/v1/cases", json={"title": "Case 1"}, headers=auth_user["headers"]).json()["id"]
    # Case 2
    c2 = client.post("/api/v1/cases", json={"title": "Case 2"}, headers=auth_user["headers"]).json()["id"]

    buf = _make_multi_lesion_image_buffer()
    img2 = client.post(
        f"/api/v1/cases/{c2}/images",
        files={"file": ("c2_img.jpg", buf, "image/jpeg")},
        headers=auth_user["headers"],
    ).json()["id"]

    # Cross-case request: Case 1 with Image 2
    resp = client.get(f"/api/v1/cases/{c1}/images/{img2}/predict/multi", headers=auth_user["headers"])
    assert resp.status_code == 404
    assert "Image not found for this case" in resp.json()["detail"]


# -----------------------------------------------------------------------------
# 18. Path Traversal Attempt Returns 403 Forbidden
# -----------------------------------------------------------------------------
def test_path_traversal_returns_403(client, auth_user):
    """Case image record with malicious file_path is rejected with 403 Forbidden."""
    from database import get_db
    from models import UploadedImage

    case_resp = client.post("/api/v1/cases", json={"title": "Traversal Case"}, headers=auth_user["headers"])
    case_id = case_resp.json()["id"]

    buf = _make_multi_lesion_image_buffer()
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("legit.jpg", buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    image_id = upload_resp.json()["id"]

    # Inject malicious path traversal into DB record
    get_db_override = client.app.dependency_overrides[get_db]
    db = next(get_db_override())
    img_record = db.query(UploadedImage).filter(UploadedImage.id == image_id).first()
    img_record.file_path = "../../etc/shadow"
    db.commit()

    resp = client.get(f"/api/v1/cases/{case_id}/images/{image_id}/predict/multi", headers=auth_user["headers"])
    assert resp.status_code == 403
    assert "traversal" in resp.json()["detail"].lower()


# -----------------------------------------------------------------------------
# 19. Unauthenticated Requests Return 401 Unauthorized
# -----------------------------------------------------------------------------
def test_unauthenticated_requests_return_401(client):
    """Anonymous requests to both multi-prediction endpoints return 401."""
    buf = _make_multi_lesion_image_buffer()
    files = {"file": ("anon.jpg", buf, "image/jpeg")}

    resp_post = client.post("/api/v1/images/predict/multi", files=files)
    assert resp_post.status_code == 401

    resp_get = client.get("/api/v1/cases/1/images/1/predict/multi")
    assert resp_get.status_code == 401


# -----------------------------------------------------------------------------
# 20. Unauthorized Patient Access Returns 403 Forbidden
# -----------------------------------------------------------------------------
def test_unauthorized_patient_access_returns_403(client, auth_user):
    """Patient B cannot access Patient A's case multi-prediction."""
    case_resp = client.post("/api/v1/cases", json={"title": "Patient A Private"}, headers=auth_user["headers"])
    case_id = case_resp.json()["id"]

    buf = _make_multi_lesion_image_buffer()
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("a_img.jpg", buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    image_id = upload_resp.json()["id"]

    patient_b = _register_user(client, email="other.patient@dermai.org", role="patient")
    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/predict/multi",
        headers=patient_b["headers"],
    )
    assert resp.status_code == 403
    assert "permission" in resp.json()["detail"].lower()


# -----------------------------------------------------------------------------
# 21. Clinician RBAC Access Control
# -----------------------------------------------------------------------------
def test_clinician_rbac_access_control(client, auth_user):
    """Unverified or unassigned clinician is rejected; assigned verified clinician is authorized."""
    from database import get_db
    from models import Case, User

    # 1. Patient creates case and uploads image
    case_resp = client.post("/api/v1/cases", json={"title": "Clinician RBAC Case"}, headers=auth_user["headers"])
    case_id = case_resp.json()["id"]

    buf = _make_multi_lesion_image_buffer()
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("doc_test.jpg", buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    image_id = upload_resp.json()["id"]

    # 2. Register clinician (initially unverified)
    clinician = _register_user(client, email="doc.derm@hospital.org", role="clinician")

    # Unverified clinician attempt -> 403
    resp_unverified = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/predict/multi",
        headers=clinician["headers"],
    )
    assert resp_unverified.status_code == 403
    assert "verification is pending" in resp_unverified.json()["detail"].lower()

    # 3. Verify clinician in test DB, but DO NOT assign to case yet
    get_db_override = client.app.dependency_overrides[get_db]
    db = next(get_db_override())
    c_user = db.query(User).filter(User.id == clinician["id"]).first()
    c_user.verification_status = "verified"
    db.commit()

    # Verified but unassigned -> 403
    resp_unassigned = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/predict/multi",
        headers=clinician["headers"],
    )
    assert resp_unassigned.status_code == 403
    assert "not assigned" in resp_unassigned.json()["detail"].lower()

    # 4. Assign clinician to case
    case_obj = db.query(Case).filter(Case.id == case_id).first()
    case_obj.assigned_clinician_id = clinician["id"]
    db.commit()

    # Assigned and verified clinician -> 200 OK
    resp_assigned = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/predict/multi",
        headers=clinician["headers"],
    )
    assert resp_assigned.status_code == 200
    assert resp_assigned.json()["case_id"] == case_id


# -----------------------------------------------------------------------------
# 22. Parameter Bounds Validation Returns 422
# -----------------------------------------------------------------------------
def test_parameter_bounds_validation_422(client, auth_user):
    """Invalid parameter bounds are rejected with 422 Unprocessable Entity."""
    buf = _make_multi_lesion_image_buffer()

    # top_n < 1
    files1 = {"file": ("test.jpg", buf, "image/jpeg")}
    assert client.post("/api/v1/images/predict/multi?top_n=0", files=files1, headers=auth_user["headers"]).status_code == 422

    # top_n > 6
    buf.seek(0)
    files2 = {"file": ("test.jpg", buf, "image/jpeg")}
    assert client.post("/api/v1/images/predict/multi?top_n=7", files=files2, headers=auth_user["headers"]).status_code == 422

    # max_candidates < 1
    buf.seek(0)
    files3 = {"file": ("test.jpg", buf, "image/jpeg")}
    assert client.post("/api/v1/images/predict/multi?max_candidates=0", files=files3, headers=auth_user["headers"]).status_code == 422

    # max_candidates > 10
    buf.seek(0)
    files4 = {"file": ("test.jpg", buf, "image/jpeg")}
    assert client.post("/api/v1/images/predict/multi?max_candidates=15", files=files4, headers=auth_user["headers"]).status_code == 422

    # padding_ratio < 0.0
    buf.seek(0)
    files5 = {"file": ("test.jpg", buf, "image/jpeg")}
    assert client.post("/api/v1/images/predict/multi?padding_ratio=-0.1", files=files5, headers=auth_user["headers"]).status_code == 422

    # padding_ratio > 0.50
    buf.seek(0)
    files6 = {"file": ("test.jpg", buf, "image/jpeg")}
    assert client.post("/api/v1/images/predict/multi?padding_ratio=0.8", files=files6, headers=auth_user["headers"]).status_code == 422


# -----------------------------------------------------------------------------
# 23. Single-Image Prediction Backward Compatibility
# -----------------------------------------------------------------------------
def test_single_image_prediction_backward_compatibility(client, auth_user):
    """Verify legacy single-image predict endpoint continues working without regression."""
    buf = _make_multi_lesion_image_buffer(width=224, height=224, lesions=[(112, 112, 30, (50, 25, 15))])
    files = {"file": ("single.jpg", buf, "image/jpeg")}

    resp = client.post("/api/v1/images/predict?top_n=3", files=files, headers=auth_user["headers"])
    assert resp.status_code == 200
    data = resp.json()

    assert "predicted_class" in data
    assert "confidence" in data
    assert "probabilities" in data
    assert "top_predictions" in data
    assert "risk_stratification" in data
    assert len(data["top_predictions"]) == 3

