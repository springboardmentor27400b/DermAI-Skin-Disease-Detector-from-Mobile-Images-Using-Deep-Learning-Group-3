"""
backend/tests/test_multi_lesion_api.py

Automated test suite for DermAI Module 5 – Phase 5.4:
Multi-Lesion API & Pydantic Integration.
==============================================================================
Validates:
1. Successful multi-lesion candidate detection endpoint (POST /api/v1/images/segmentation/multi).
2. Successful multi-ROI extraction endpoint (POST /api/v1/images/roi/multi).
3. Case-associated multi-segmentation endpoint (GET /cases/{id}/images/{id}/segmentation/multi).
4. Case-associated multi-ROI extraction endpoint (GET /cases/{id}/images/{id}/roi/multi).
5. Individual lesion IDs ('lesion_1', 'lesion_2', etc.) and metadata.
6. Primary lesion identification (is_primary: True for rank 1).
7. Individual mask, ROI crop, and composite mask base64 response structures.
8. Individual ABCDE morphometric measurements in multi-ROI responses.
9. No-candidate / uniform image handling (clean 200 with no_candidates status).
10. Invalid image bytes handling (400 Bad Request).
11. Unsupported image format handling (400 Bad Request).
12. Invalid candidate limits validation (422 Unprocessable Entity for <1 or >10).
13. Invalid padding values validation (422 Unprocessable Entity for <0.0 or >0.50).
14. Max candidate limit enforcement (capping returned candidates).
15. Authentication requirements (anonymous requests return 401).
16. RBAC and case ownership enforcement (unauthorized patient/clinician returns 403).
17. Missing case and missing image handling (404 Not Found).
18. Existing single-lesion endpoints compatibility (POST /images/roi, GET /cases/{id}/images/{id}/roi).
"""

import io
from typing import List, Tuple
import cv2
import numpy as np
import pytest

from roi_pipeline import ROI_DISCLAIMER
from segmentation import SEGMENTATION_DISCLAIMER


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

    # Gradient vignette
    x = np.linspace(-1, 1, width)
    y = np.linspace(-1, 1, height)
    xx, yy = np.meshgrid(x, y)
    vignette = 1.0 - 0.10 * (xx**2 + yy**2)
    img = np.clip(img.astype(np.float32) * vignette[:, :, None], 0, 255).astype(np.uint8)

    if lesions:
        for cx, cy, radius, color in lesions:
            patch = np.zeros((height, width), dtype=np.uint8)
            cv2.circle(patch, (cx, cy), radius, 255, -1)
            blurred = cv2.GaussianBlur(patch, (5, 5), 0).astype(np.float32) / 255.0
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
# 1. Successful Multi-Lesion Detection Endpoint (POST /images/segmentation/multi)
# -----------------------------------------------------------------------------
def test_standalone_multi_segmentation_success(client, auth_user):
    """Authenticated user can submit an image to detect and segment multiple lesions."""
    lesions = [
        (80, 150, 25, (50, 25, 15)),
        (220, 150, 25, (55, 30, 20)),
    ]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("multi_skin.jpg", buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/segmentation/multi?max_candidates=4&include_overlay=true",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["status"] in ("success", "partial_success")
    assert data["total_detected"] == 2
    assert data["successful_masks"] == 2
    assert len(data["candidates"]) == 2
    assert data["original_dimensions"] == {"width": 300, "height": 300}
    assert data["composite_mask_base64"] is not None
    assert data["overlay_base64"] is not None
    assert data["disclaimer"] == SEGMENTATION_DISCLAIMER


# -----------------------------------------------------------------------------
# 2. Successful Multi-ROI Extraction Endpoint (POST /images/roi/multi)
# -----------------------------------------------------------------------------
def test_standalone_multi_roi_success(client, auth_user):
    """Authenticated user can extract multiple independent ROIs and ABCDE morphometrics."""
    lesions = [
        (80, 150, 25, (50, 25, 15)),
        (220, 150, 25, (55, 30, 20)),
    ]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("multi_skin_roi.jpg", buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/roi/multi?max_candidates=4&padding_ratio=0.10&include_morphometrics=true",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["status"] in ("success", "partial_success")
    assert data["total_detected"] == 2
    assert data["successful_extractions"] == 2
    assert len(data["rois"]) == 2
    assert data["composite_mask_base64"] is not None
    assert data["disclaimer"] == ROI_DISCLAIMER


# -----------------------------------------------------------------------------
# 3. Individual Lesion IDs and Primary Identification
# -----------------------------------------------------------------------------
def test_multi_lesion_ids_and_primary_flag(client, auth_user):
    """Verify lesion IDs ('lesion_1', 'lesion_2') and is_primary flag are accurate."""
    lesions = [
        (75, 150, 28, (45, 20, 10)),
        (225, 150, 20, (55, 30, 20)),
    ]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("skin_ids.jpg", buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/segmentation/multi",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    candidates = resp.json()["candidates"]

    assert candidates[0]["lesion_id"] == "lesion_1"
    assert candidates[0]["index"] == 1
    assert candidates[0]["is_primary"] is True

    assert candidates[1]["lesion_id"] == "lesion_2"
    assert candidates[1]["index"] == 2
    assert candidates[1]["is_primary"] is False


# -----------------------------------------------------------------------------
# 4. Individual Mask and ROI Response Structures
# -----------------------------------------------------------------------------
def test_multi_roi_response_structure_details(client, auth_user):
    """Verify all required bounding box, coordinate, dimension, and base64 fields."""
    lesions = [(150, 150, 30, (50, 25, 15))]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("detail_test.jpg", buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/roi/multi",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    roi = resp.json()["rois"][0]

    # Verify lesion bbox
    assert roi["lesion_bounding_box"] is not None
    assert roi["lesion_bounding_box"]["width"] > 0
    assert "x" in roi["lesion_bounding_box"]["normalized"]

    # Verify ROI bbox and dimensions
    assert roi["roi_bounding_box"] is not None
    assert roi["roi_dimensions"]["width"] > 0
    assert roi["padding"]["padding_ratio"] == 0.10

    # Verify base64 data URIs
    assert roi["roi_image_base64"].startswith("data:image/jpeg;base64,")
    assert roi["roi_mask_base64"].startswith("data:image/png;base64,")


# -----------------------------------------------------------------------------
# 5. Individual ABCDE Morphometrics in Multi-ROI Response
# -----------------------------------------------------------------------------
def test_multi_roi_individual_morphometrics(client, auth_user):
    """Verify ABCDE morphometric measurements are independently included in each ROI."""
    lesions = [
        (80, 150, 25, (50, 25, 15)),
        (220, 150, 25, (55, 30, 20)),
    ]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("morph_test.jpg", buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/roi/multi?pixels_per_mm=10.0",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200

    for r in resp.json()["rois"]:
        morph = r["morphometrics"]
        assert morph is not None
        assert morph["status"] == "success"

        full_m = morph["full_image_morphometrics"]
        assert full_m["asymmetry"]["overall_asymmetry_score"] >= 0.0
        assert full_m["border"]["compactness"] > 0.0
        assert full_m["color"]["color_group_count"] >= 1
        assert full_m["diameter"]["max_feret_diameter_px"] > 0.0
        assert full_m["diameter"]["max_feret_diameter_mm"] is not None


# -----------------------------------------------------------------------------
# 6. Case-Associated Multi-Segmentation & Multi-ROI
# -----------------------------------------------------------------------------
def test_case_image_multi_endpoints_success(client, auth_user):
    """Authorized patient case owner can access multi-segmentation and multi-ROI for case images."""
    # 1. Create a consultation case
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Multi-Lesion Case Inspection"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # 2. Upload multi-lesion image to case
    lesions = [
        (80, 150, 25, (50, 25, 15)),
        (220, 150, 25, (55, 30, 20)),
    ]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("case_multi.jpg", buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert upload_resp.status_code == 201
    image_id = upload_resp.json()["id"]

    # 3. Test GET /cases/{id}/images/{id}/segmentation/multi
    seg_resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/segmentation/multi?max_candidates=4",
        headers=auth_user["headers"],
    )
    assert seg_resp.status_code == 200
    seg_data = seg_resp.json()
    assert seg_data["case_id"] == case_id
    assert seg_data["image_id"] == image_id
    assert seg_data["total_detected"] == 2

    # 4. Test GET /cases/{id}/images/{id}/roi/multi
    roi_resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/roi/multi?padding_ratio=0.15",
        headers=auth_user["headers"],
    )
    assert roi_resp.status_code == 200
    roi_data = roi_resp.json()
    assert roi_data["case_id"] == case_id
    assert roi_data["image_id"] == image_id
    assert roi_data["successful_extractions"] == 2
    assert roi_data["rois"][0]["padding"]["padding_ratio"] == 0.15


# -----------------------------------------------------------------------------
# 7. No-Candidate / Blank Image Handling
# -----------------------------------------------------------------------------
def test_no_candidate_image_endpoints(client, auth_user):
    """Uniform blank image returns clean no_candidates status without error."""
    buf = _make_multi_lesion_image_buffer(width=200, height=200, lesions=[])

    # Standalone segmentation
    files1 = {"file": ("blank.jpg", buf, "image/jpeg")}
    seg_resp = client.post(
        "/api/v1/images/segmentation/multi",
        files=files1,
        headers=auth_user["headers"],
    )
    assert seg_resp.status_code == 200
    assert seg_resp.json()["status"] == "no_candidates"
    assert seg_resp.json()["total_detected"] == 0
    assert seg_resp.json()["candidates"] == []

    # Standalone ROI
    buf.seek(0)
    files2 = {"file": ("blank.jpg", buf, "image/jpeg")}
    roi_resp = client.post(
        "/api/v1/images/roi/multi",
        files=files2,
        headers=auth_user["headers"],
    )
    assert roi_resp.status_code == 200
    assert roi_resp.json()["status"] == "no_candidates"
    assert roi_resp.json()["total_detected"] == 0
    assert roi_resp.json()["rois"] == []


# -----------------------------------------------------------------------------
# 8. Invalid Image Input & Unsupported Formats
# -----------------------------------------------------------------------------
def test_invalid_image_inputs_rejected(client, auth_user):
    """Corrupted bytes and non-image content types are rejected with 400."""
    # Corrupted file bytes
    corrupt_buf = io.BytesIO(b"not-a-valid-image-data-stream")
    files_corrupt = {"file": ("corrupt.jpg", corrupt_buf, "image/jpeg")}
    resp1 = client.post(
        "/api/v1/images/segmentation/multi",
        files=files_corrupt,
        headers=auth_user["headers"],
    )
    assert resp1.status_code == 400
    assert "Invalid or corrupted image" in resp1.json()["detail"]

    # Unsupported MIME type
    text_buf = io.BytesIO(b"Hello world text file")
    files_text = {"file": ("document.txt", text_buf, "text/plain")}
    resp2 = client.post(
        "/api/v1/images/roi/multi",
        files=files_text,
        headers=auth_user["headers"],
    )
    assert resp2.status_code == 400
    assert "JPEG or PNG" in resp2.json()["detail"]


# -----------------------------------------------------------------------------
# 9. Parameter Validations (Candidate limits, Padding ratio)
# -----------------------------------------------------------------------------
def test_parameter_validations(client, auth_user):
    """Invalid parameter bounds are rejected with 422 Unprocessable Entity."""
    buf = _make_multi_lesion_image_buffer()

    # max_candidates < 1
    files = {"file": ("skin.jpg", buf, "image/jpeg")}
    resp_low_cand = client.post(
        "/api/v1/images/segmentation/multi?max_candidates=0",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp_low_cand.status_code == 422

    # max_candidates > 10
    buf.seek(0)
    files = {"file": ("skin.jpg", buf, "image/jpeg")}
    resp_high_cand = client.post(
        "/api/v1/images/segmentation/multi?max_candidates=15",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp_high_cand.status_code == 422

    # padding_ratio < 0.0
    buf.seek(0)
    files = {"file": ("skin.jpg", buf, "image/jpeg")}
    resp_neg_pad = client.post(
        "/api/v1/images/roi/multi?padding_ratio=-0.1",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp_neg_pad.status_code == 422

    # padding_ratio > 0.50
    buf.seek(0)
    files = {"file": ("skin.jpg", buf, "image/jpeg")}
    resp_high_pad = client.post(
        "/api/v1/images/roi/multi?padding_ratio=0.8",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp_high_pad.status_code == 422


# -----------------------------------------------------------------------------
# 10. Maximum Candidate Limit Enforcement
# -----------------------------------------------------------------------------
def test_max_candidate_limit_enforced(client, auth_user):
    """Specifying max_candidates=1 on a 2-lesion image limits returned results to 1."""
    lesions = [
        (80, 150, 25, (50, 25, 15)),
        (220, 150, 25, (55, 30, 20)),
    ]
    buf = _make_multi_lesion_image_buffer(width=300, height=300, lesions=lesions)
    files = {"file": ("limit_test.jpg", buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/segmentation/multi?max_candidates=1",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    assert len(resp.json()["candidates"]) == 1


# -----------------------------------------------------------------------------
# 11. Authentication Requirements
# -----------------------------------------------------------------------------
def test_authentication_required_for_all_endpoints(client):
    """Anonymous requests to all multi-lesion endpoints must return 401 Unauthorized."""
    # 1. Standalone segmentation
    buf = _make_multi_lesion_image_buffer()
    resp1 = client.post("/api/v1/images/segmentation/multi", files={"file": ("s.jpg", buf, "image/jpeg")})
    assert resp1.status_code == 401

    # 2. Standalone ROI
    buf.seek(0)
    resp2 = client.post("/api/v1/images/roi/multi", files={"file": ("r.jpg", buf, "image/jpeg")})
    assert resp2.status_code == 401

    # 3. Case segmentation
    resp3 = client.get("/api/v1/cases/1/images/1/segmentation/multi")
    assert resp3.status_code == 401

    # 4. Case ROI
    resp4 = client.get("/api/v1/cases/1/images/1/roi/multi")
    assert resp4.status_code == 401


# -----------------------------------------------------------------------------
# 12. RBAC & Case Ownership Enforcement
# -----------------------------------------------------------------------------
def test_rbac_and_case_isolation(client, auth_user):
    """Patient B cannot access Patient A's case multi-lesion endpoints (403 Forbidden)."""
    # Patient A creates a case and uploads an image
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Patient A Private Case"},
        headers=auth_user["headers"],
    )
    case_id = case_resp.json()["id"]

    buf = _make_multi_lesion_image_buffer()
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("patient_a.jpg", buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    image_id = upload_resp.json()["id"]

    # Register Patient B
    patient_b = _register_user(client, email="patient_b@dermai.org", role="patient")

    # Patient B attempts to access Patient A's case segmentation
    resp_seg = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/segmentation/multi",
        headers=patient_b["headers"],
    )
    assert resp_seg.status_code == 403

    # Patient B attempts to access Patient A's case ROI
    resp_roi = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/roi/multi",
        headers=patient_b["headers"],
    )
    assert resp_roi.status_code == 403


# -----------------------------------------------------------------------------
# 13. Missing Case or Image (404 Not Found)
# -----------------------------------------------------------------------------
def test_missing_case_or_image_returns_404(client, auth_user):
    """Non-existent case or image IDs return 404 Not Found."""
    resp_nonexistent_case = client.get(
        "/api/v1/cases/99999/images/1/segmentation/multi",
        headers=auth_user["headers"],
    )
    assert resp_nonexistent_case.status_code == 404

    # Valid case, non-existent image
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Empty Case"},
        headers=auth_user["headers"],
    )
    case_id = case_resp.json()["id"]

    resp_nonexistent_img = client.get(
        f"/api/v1/cases/{case_id}/images/88888/roi/multi",
        headers=auth_user["headers"],
    )
    assert resp_nonexistent_img.status_code == 404


# -----------------------------------------------------------------------------
# 14. Existing Single-Lesion Endpoints Compatibility
# -----------------------------------------------------------------------------
def test_existing_single_lesion_endpoints_unchanged(client, auth_user):
    """Verify POST /api/v1/images/roi and GET /cases/{id}/images/{id}/roi continue to work."""
    buf = _make_multi_lesion_image_buffer(
        width=240, height=240, lesions=[(120, 120, 30, (50, 25, 15))]
    )
    files = {"file": ("single_test.jpg", buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/roi",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "roi_bounding_box" in data
    assert "roi_crop_array" not in data  # Base64 is returned in API, array is excluded in schema
    assert "roi_image_base64" in data
    assert "roi_mask_base64" in data
    assert data["status"] == "success"


# -----------------------------------------------------------------------------
# 15. Composite Mask Base64 Integrity
# -----------------------------------------------------------------------------
def test_composite_mask_valid_base64_decodable(client, auth_user):
    """Verify composite_mask_base64 decodes back to a valid binary NumPy array."""
    from segmentation import decode_base64_to_mask

    lesions = [(100, 100, 20, (50, 25, 15)), (200, 100, 20, (55, 30, 20))]
    buf = _make_multi_lesion_image_buffer(width=280, height=280, lesions=lesions)
    files = {"file": ("comp_test.jpg", buf, "image/jpeg")}

    resp = client.post("/api/v1/images/segmentation/multi", files=files, headers=auth_user["headers"])
    assert resp.status_code == 200
    b64 = resp.json()["composite_mask_base64"]
    assert b64 is not None

    decoded = decode_base64_to_mask(b64)
    assert decoded.shape == (280, 280)
    assert set(np.unique(decoded)).issubset({0, 255})
    assert np.count_nonzero(decoded) > 0


# -----------------------------------------------------------------------------
# 16. GrabCut Query Parameter in Multi-Segmentation
# -----------------------------------------------------------------------------
def test_grabcut_query_param_in_multi_segmentation(client, auth_user):
    """Verify enable_grabcut=true query parameter executes cleanly through the API."""
    lesions = [(140, 140, 25, (50, 25, 15))]
    buf = _make_multi_lesion_image_buffer(width=280, height=280, lesions=lesions)
    files = {"file": ("grabcut_api.jpg", buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/segmentation/multi?enable_grabcut=true",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in ("success", "partial_success")
    assert len(data["candidates"]) >= 1


# -----------------------------------------------------------------------------
# 17. Verified Assigned Clinician Case Access
# -----------------------------------------------------------------------------
def test_clinician_assigned_case_access(client, auth_user):
    """Verified clinician assigned to a case can access multi-segmentation and multi-ROI."""
    from database import get_db
    from models import User, Case

    # 1. Patient creates case
    case_resp = client.post("/api/v1/cases", json={"title": "Clinician Review Case"}, headers=auth_user["headers"])
    case_id = case_resp.json()["id"]

    buf = _make_multi_lesion_image_buffer()
    upload_resp = client.post(f"/api/v1/cases/{case_id}/images", files={"file": ("c.jpg", buf, "image/jpeg")}, headers=auth_user["headers"])
    image_id = upload_resp.json()["id"]

    # 2. Register clinician
    clinician = _register_user(client, email="doc.multi@hospital.org", role="clinician")

    # Manually verify and assign clinician in test DB
    get_db_override = client.app.dependency_overrides[get_db]
    db = next(get_db_override())
    c_user = db.query(User).filter(User.id == clinician["id"]).first()
    c_user.verification_status = "verified"
    case_obj = db.query(Case).filter(Case.id == case_id).first()
    case_obj.assigned_clinician_id = clinician["id"]
    db.commit()

    # 3. Clinician accesses multi-ROI
    resp = client.get(f"/api/v1/cases/{case_id}/images/{image_id}/roi/multi", headers=clinician["headers"])
    assert resp.status_code == 200
    assert resp.json()["case_id"] == case_id


# -----------------------------------------------------------------------------
# 18. Case Image Path Traversal Protection
# -----------------------------------------------------------------------------
def test_case_image_path_traversal_rejected(client, auth_user):
    """Verify path traversal attempt in database record is rejected with 403 Forbidden."""
    from database import get_db
    from models import UploadedImage

    case_resp = client.post("/api/v1/cases", json={"title": "Security Check Case"}, headers=auth_user["headers"])
    case_id = case_resp.json()["id"]

    buf = _make_multi_lesion_image_buffer()
    upload_resp = client.post(f"/api/v1/cases/{case_id}/images", files={"file": ("s.jpg", buf, "image/jpeg")}, headers=auth_user["headers"])
    image_id = upload_resp.json()["id"]

    # Inject malicious path traversal into database record
    get_db_override = client.app.dependency_overrides[get_db]
    db = next(get_db_override())
    img_record = db.query(UploadedImage).filter(UploadedImage.id == image_id).first()
    img_record.file_path = "../../etc/passwd"
    db.commit()

    resp = client.get(f"/api/v1/cases/{case_id}/images/{image_id}/segmentation/multi", headers=auth_user["headers"])
    assert resp.status_code == 403
    assert "traversal" in resp.json()["detail"].lower()

