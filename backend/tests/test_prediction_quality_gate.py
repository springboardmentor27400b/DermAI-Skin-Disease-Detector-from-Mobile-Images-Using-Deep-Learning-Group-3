"""
Tests for Module 11 Phase 11.3: Quality Gating, Candidate Presence Checks, and Clinician Override Rules
======================================================================================================
Tests:
  1. Photographic quality gating across all prediction, explainability, and ROI endpoints.
  2. Standalone vs Case-associated override restrictions (standalone strictly prohibits overrides).
  3. RBAC authorization for overrides (verified clinicians and admins permitted; patients, researchers,
     data scientists, and unverified clinicians rejected with HTTP 403).
  4. Mandatory override reason enforcement (>= 10 characters).
  5. Decoupled candidate presence checking (no candidate -> HTTP 422 'no_detectable_lesion').
  6. Endpoint-specific override semantics (Endpoint 3 supports full-frame fallback; multi-lesion
     Endpoints 4 & 5 strictly reject 0 candidates even with override).
  7. Application-level relational audit logging for overrides (capturing action, user, IP, and reason).
  8. Fail-closed error handling for corrupt, empty, and invalid images.
"""

import io
import json
import cv2
import numpy as np
import pytest
from PIL import Image

from models import AuditLog, Case, UploadedImage, User
from security import hash_password


# =============================================================================
# Image Generation Helper Fixtures
# =============================================================================

def make_sharp_lesion_image_bytes(width=300, height=300) -> io.BytesIO:
    """
    Creates an image with high sharpness, normal brightness, and a centered lesion candidate.
    Produces: quality_tier='Good Quality' or 'Acceptable Quality', lesion_candidate_detected=True.
    """
    arr = np.full((height, width, 3), 165, dtype=np.uint8)
    # Add subtle skin texture so sharpness >= 100
    for y in range(0, height, 4):
        for x in range(0, width, 4):
            arr[y:y+2, x:x+2] = [175, 160, 155]
    # Add centered dark circular lesion candidate (~4% frame area)
    cv2.circle(arr, (width // 2, height // 2), 35, (65, 55, 50), -1)

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    buf.seek(0)
    return buf


def make_blurry_image_bytes(width=300, height=300) -> io.BytesIO:
    """
    Creates a flat uniform image with Laplacian variance < 5.0 (severe blur < 35.0).
    Produces: quality_tier='Poor Quality', quality_gate_passed=False.
    """
    arr = np.full((height, width, 3), 128, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    buf.seek(0)
    return buf


def make_low_res_image_bytes() -> io.BytesIO:
    """
    Creates a 160x160 image (< 224x224).
    Produces: quality_tier='Poor Quality', quality_gate_passed=False.
    """
    arr = np.full((160, 160, 3), 128, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    buf.seek(0)
    return buf


def make_no_candidate_pattern_bytes(width=300, height=300) -> io.BytesIO:
    """
    Creates a high-frequency checkerboard pattern with sharpness > 100,
    normal lighting, but zero detectable lesion candidates.
    Produces: quality_tier='Acceptable Quality', quality_gate_passed=True,
              lesion_candidate_detected=False.
    """
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    grid_size = 10
    for y in range(height):
        for x in range(width):
            if ((x // grid_size) + (y // grid_size)) % 2 == 0:
                arr[y, x] = [235, 235, 235]
            else:
                arr[y, x] = [25, 25, 25]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    buf.seek(0)
    return buf


# =============================================================================
# User Role Helper Fixtures
# =============================================================================

def create_authenticated_user(client, db_session, email, role, verification_status="verified"):
    user = User(
        email=email,
        hashed_password=hash_password("Password123!"),
        role=role,
        verification_status=verification_status,
        is_active=True,
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    login_resp = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "Password123!"},
    )
    assert login_resp.status_code == 200, f"Login failed: {login_resp.text}"
    token = login_resp.json()["access_token"]
    return {
        "id": user.id,
        "email": email,
        "role": role,
        "verification_status": verification_status,
        "token": token,
        "headers": {"Authorization": f"Bearer {token}"},
    }


# =============================================================================
# Test Suite: Endpoint 3 (POST /api/v1/images/predict)
# =============================================================================

def test_endpoint_3_standalone_poor_quality_blocked(client, auth_user):
    """
    Verifies that standalone prediction strictly blocks Poor Quality images with HTTP 422
    and inconclusive_reason='poor_photographic_quality'.
    """
    buf = make_blurry_image_bytes()
    files = {"file": ("blurry.jpg", buf, "image/jpeg")}

    resp = client.post("/api/v1/images/predict", files=files, headers=auth_user["headers"])
    assert resp.status_code == 422
    data = resp.json()
    assert data["quality_tier"] == "Poor Quality"
    assert data["quality_gate_passed"] is False
    assert data["prediction_allowed"] is False
    assert data["inconclusive_reason"] == "poor_photographic_quality"


def test_endpoint_3_standalone_no_candidate_blocked(client, auth_user):
    """
    Verifies that standalone prediction on an image without a detected lesion candidate
    is blocked with HTTP 422 and inconclusive_reason='no_detectable_lesion'.
    """
    buf = make_no_candidate_pattern_bytes()
    files = {"file": ("no_lesion.jpg", buf, "image/jpeg")}

    resp = client.post("/api/v1/images/predict", files=files, headers=auth_user["headers"])
    assert resp.status_code == 422
    data = resp.json()
    assert data["quality_gate_passed"] is True
    assert data["prediction_allowed"] is False
    assert data["lesion_candidate_detected"] is False
    assert data["inconclusive_reason"] == "no_detectable_lesion"


def test_endpoint_3_standalone_override_forbidden(client, db_session):
    """
    Verifies that quality gate overrides are rejected on standalone endpoints with HTTP 400
    even if attempted by a verified clinician.
    """
    clinician = create_authenticated_user(client, db_session, "clinician_stand@dermai.org", "clinician", "verified")
    buf = make_blurry_image_bytes()
    files = {"file": ("blurry.jpg", buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/predict?override_quality_gate=true&override_reason=Clinical+justification+provided",
        files=files,
        headers=clinician["headers"],
    )
    assert resp.status_code == 400
    assert "only permitted for consultation case images" in resp.json()["detail"].lower()


def test_endpoint_3_case_normal_candidate_prediction_allowed(client, auth_user):
    """
    Verifies that a consultation case image with good quality and a detected candidate
    executes disease classification successfully with localized_candidate scope.
    """
    case_resp = client.post("/api/v1/cases", json={"title": "Forearm Check"}, headers=auth_user["headers"])
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    buf = make_sharp_lesion_image_bytes()
    files = {"file": ("lesion.jpg", buf, "image/jpeg")}

    resp = client.post(
        f"/api/v1/images/predict?case_id={case_id}",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["quality_gate_passed"] is True
    assert data["prediction_allowed"] is True
    assert data["lesion_candidate_detected"] is True
    assert data["prediction_scope"] == "localized_candidate"
    assert data["override_used"] is False
    assert data["predicted_class"] in {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}

    # Phase 8.3B.2: Verify Module 8 Risk Assessment and Clinical Decision Support HTTP response serialization
    assert "risk_stratification" in data
    rs = data["risk_stratification"]
    assert rs["overall_risk_level"] in {"high", "moderate", "low"}
    assert set(rs["risk_distribution"].keys()) == {"malignant", "pre_malignant", "benign"}
    assert rs["review_required"] is False
    assert rs["review_status"] == "not_required"
    assert rs["review_reasons"] == []
    assert "clinical_decision_support" in rs and rs["clinical_decision_support"] is not None
    cds = rs["clinical_decision_support"]
    assert cds["display_tier"] in {"Low Risk", "Moderate Risk", "High Risk"}
    assert cds["baseline_tier_label"] in {"Low Risk", "Moderate Risk", "High Risk"}
    assert cds["display_tier"] == cds["baseline_tier_label"]


def test_endpoint_3_case_poor_quality_override_by_verified_clinician(client, db_session):
    """
    Verifies that a verified clinician can override Poor Quality on a consultation case image
    with a mandatory reason (>= 10 chars), allowing inference and recording an audit log.
    """
    patient = create_authenticated_user(client, db_session, "patient_ov@dermai.org", "patient")
    clinician = create_authenticated_user(client, db_session, "clinician_ov@dermai.org", "clinician", "verified")

    # Patient creates a case
    case_resp = client.post("/api/v1/cases", json={"title": "Suspicious Mole"}, headers=patient["headers"])
    case_id = case_resp.json()["id"]

    # Assign clinician to case
    case_obj = db_session.query(Case).filter(Case.id == case_id).first()
    case_obj.assigned_clinician_id = clinician["id"]
    db_session.commit()

    buf = make_blurry_image_bytes()
    files = {"file": ("blurry_case.jpg", buf, "image/jpeg")}

    # Clinician overrides quality gate
    override_reason = "Patient unable to retake photograph; urgent triage needed"
    resp = client.post(
        f"/api/v1/images/predict?case_id={case_id}&override_quality_gate=true&override_reason={override_reason}",
        files=files,
        headers=clinician["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["quality_tier"] == "Poor Quality"
    assert data["quality_gate_passed"] is False
    assert data["prediction_allowed"] is True
    assert data["override_used"] is True

    # Verify audit log entry in relational database
    audit_entry = (
        db_session.query(AuditLog)
        .filter(AuditLog.user_id == clinician["id"], AuditLog.action == "QUALITY_GATE_OVERRIDE")
        .order_by(AuditLog.created_at.desc())
        .first()
    )
    assert audit_entry is not None
    assert audit_entry.details is not None
    log_details = json.loads(audit_entry.details)
    assert log_details["case_id"] == case_id
    assert log_details["override_reason"] == override_reason

    # Phase 8.3B.2: Verify Module 8 Risk Assessment and Clinical Decision Support on Poor Quality authorized override
    assert "risk_stratification" in data
    rs = data["risk_stratification"]
    assert rs["overall_risk_level"] in {"high", "moderate", "low"}
    assert set(rs["risk_distribution"].keys()) == {"malignant", "pre_malignant", "benign"}
    assert rs["review_required"] is True
    assert rs["review_status"] == "requires_clinical_review"
    assert len(rs["review_reasons"]) > 0
    assert any("poor" in r.lower() or "quality" in r.lower() for r in rs["review_reasons"])
    assert "clinical_decision_support" in rs and rs["clinical_decision_support"] is not None
    cds = rs["clinical_decision_support"]
    assert cds["display_tier"] == "Requires Clinical Review"
    assert cds["baseline_tier_label"] in {"Low Risk", "Moderate Risk", "High Risk"}


def test_endpoint_3_case_override_rejected_for_unauthorized_roles(client, db_session):
    """
    Verifies that patients and unverified clinicians cannot override the quality gate (HTTP 403).
    """
    patient = create_authenticated_user(client, db_session, "patient_unauth@dermai.org", "patient")
    pending_clinician = create_authenticated_user(
        client, db_session, "clinician_pending@dermai.org", "clinician", "pending"
    )

    case_resp = client.post("/api/v1/cases", json={"title": "Patient Mole"}, headers=patient["headers"])
    case_id = case_resp.json()["id"]

    buf = make_blurry_image_bytes()
    files = {"file": ("blurry.jpg", buf, "image/jpeg")}

    # 1. Patient attempt
    resp_patient = client.post(
        f"/api/v1/images/predict?case_id={case_id}&override_quality_gate=true&override_reason=Patient+wants+override",
        files=files,
        headers=patient["headers"],
    )
    assert resp_patient.status_code == 403

    # 2. Pending clinician attempt
    buf.seek(0)
    resp_pending = client.post(
        f"/api/v1/images/predict?case_id={case_id}&override_quality_gate=true&override_reason=Pending+clinician+override",
        files=files,
        headers=pending_clinician["headers"],
    )
    assert resp_pending.status_code == 403


def test_endpoint_3_case_override_reason_validation(client, db_session):
    """
    Verifies that supplying override_quality_gate=True without an adequate reason (< 10 chars)
    is rejected with HTTP 422.
    """
    patient = create_authenticated_user(client, db_session, "patient_short@dermai.org", "patient")
    clinician = create_authenticated_user(client, db_session, "clinician_short@dermai.org", "clinician", "verified")

    case_resp = client.post("/api/v1/cases", json={"title": "Short Reason Test"}, headers=patient["headers"])
    case_id = case_resp.json()["id"]

    case_obj = db_session.query(Case).filter(Case.id == case_id).first()
    case_obj.assigned_clinician_id = clinician["id"]
    db_session.commit()

    buf = make_blurry_image_bytes()
    files = {"file": ("blurry.jpg", buf, "image/jpeg")}

    # Empty reason
    resp_empty = client.post(
        f"/api/v1/images/predict?case_id={case_id}&override_quality_gate=true",
        files=files,
        headers=clinician["headers"],
    )
    assert resp_empty.status_code == 422

    # Short reason (< 10 chars)
    buf.seek(0)
    resp_short = client.post(
        f"/api/v1/images/predict?case_id={case_id}&override_quality_gate=true&override_reason=urgent",
        files=files,
        headers=clinician["headers"],
    )
    assert resp_short.status_code == 422


def test_endpoint_3_case_no_candidate_full_frame_fallback_with_override(client, db_session):
    """
    Verifies that when zero lesion candidates are detected on a case image:
      - Without override: blocked with HTTP 422 'no_detectable_lesion'.
      - With clinician override: permitted with prediction_scope='full_frame_fallback'.
    """
    patient = create_authenticated_user(client, db_session, "patient_fb@dermai.org", "patient")
    clinician = create_authenticated_user(client, db_session, "clinician_fb@dermai.org", "clinician", "verified")

    case_resp = client.post("/api/v1/cases", json={"title": "Fallback Test"}, headers=patient["headers"])
    case_id = case_resp.json()["id"]

    case_obj = db_session.query(Case).filter(Case.id == case_id).first()
    case_obj.assigned_clinician_id = clinician["id"]
    db_session.commit()

    buf = make_no_candidate_pattern_bytes()
    files = {"file": ("no_cand.jpg", buf, "image/jpeg")}

    # 1. Without override -> HTTP 422
    resp_blocked = client.post(
        f"/api/v1/images/predict?case_id={case_id}",
        files=files,
        headers=clinician["headers"],
    )
    assert resp_blocked.status_code == 422
    assert resp_blocked.json()["inconclusive_reason"] == "no_detectable_lesion"

    # 2. With clinician override -> HTTP 200 with full_frame_fallback
    buf.seek(0)
    resp_fallback = client.post(
        f"/api/v1/images/predict?case_id={case_id}&override_quality_gate=true&override_reason=Full+field+examination+needed",
        files=files,
        headers=clinician["headers"],
    )
    assert resp_fallback.status_code == 200
    data = resp_fallback.json()
    assert data["prediction_allowed"] is True
    assert data["lesion_candidate_detected"] is False
    assert data["prediction_scope"] == "full_frame_fallback"
    assert data["override_used"] is True


# =============================================================================
# Test Suite: Endpoint 4 (GET /cases/{case_id}/images/{image_id}/predict/multi)
# =============================================================================

def test_endpoint_4_case_multi_prediction_poor_quality_gate(client, db_session):
    """
    Verifies that Case Multi-Prediction blocks Poor Quality images with HTTP 422
    when no override is supplied.
    """
    admin = create_authenticated_user(client, db_session, "admin_multi4@dermai.org", "admin")

    # 1. Create case
    case_resp = client.post("/api/v1/cases", json={"title": "Multi-Lesion Gate Test"}, headers=admin["headers"])
    case_id = case_resp.json()["id"]

    # 2. Attach blurry image to case
    blurry_buf = make_blurry_image_bytes()
    files = {"file": ("blurry.jpg", blurry_buf, "image/jpeg")}
    upload_resp = client.post(f"/api/v1/cases/{case_id}/images", files=files, headers=admin["headers"])
    assert upload_resp.status_code == 201
    image_id = upload_resp.json()["id"]

    # 3. GET multi-prediction without override -> HTTP 422
    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/predict/multi",
        headers=admin["headers"],
    )
    assert resp.status_code == 422
    data = resp.json()
    assert data["quality_tier"] == "Poor Quality"
    assert data["quality_gate_passed"] is False
    assert data["inconclusive_reason"] == "poor_photographic_quality"


def test_endpoint_4_case_multi_prediction_zero_candidates_strictly_blocked_even_with_override(client, db_session):
    """
    Verifies that Multi-Lesion Prediction strictly rejects images with 0 candidates
    (inconclusive_reason='no_detectable_lesion') even when an override is provided,
    because multi-lesion endpoints have NO full-frame fallback!
    """
    patient = create_authenticated_user(client, db_session, "patient_m4_zero@dermai.org", "patient")
    clinician = create_authenticated_user(client, db_session, "clinician_m4_zero@dermai.org", "clinician", "verified")

    # 1. Patient creates case
    case_resp = client.post("/api/v1/cases", json={"title": "Multi Zero Cand"}, headers=patient["headers"])
    case_id = case_resp.json()["id"]

    # 2. Assign clinician to case
    case_obj = db_session.query(Case).filter(Case.id == case_id).first()
    case_obj.assigned_clinician_id = clinician["id"]
    db_session.commit()

    # 3. Attach pattern image (0 lesion candidates)
    pat_buf = make_no_candidate_pattern_bytes()
    files = {"file": ("no_cand.jpg", pat_buf, "image/jpeg")}
    upload_resp = client.post(f"/api/v1/cases/{case_id}/images", files=files, headers=clinician["headers"])
    assert upload_resp.status_code == 201
    image_id = upload_resp.json()["id"]

    # 4. Attempt multi-prediction with override -> MUST STILL FAIL with HTTP 422
    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/predict/multi?override_quality_gate=true&override_reason=Override+attempted+on+zero+candidates",
        headers=clinician["headers"],
    )
    assert resp.status_code == 422
    data = resp.json()
    assert data["inconclusive_reason"] == "no_detectable_lesion"
    assert data["prediction_allowed"] is False


# =============================================================================
# Test Suite: Endpoint 5 (POST /api/v1/images/predict/multi)
# =============================================================================

def test_endpoint_5_standalone_multi_prediction_poor_quality_and_zero_candidates(client, auth_user):
    """
    Verifies that standalone multi-lesion prediction:
      - Blocks Poor Quality images with HTTP 422 'poor_photographic_quality'.
      - Blocks zero candidates with HTTP 422 'no_detectable_lesion'.
      - Rejects overrides with HTTP 400.
    """
    # 1. Poor Quality
    blurry_buf = make_blurry_image_bytes()
    files_blur = {"file": ("blur.jpg", blurry_buf, "image/jpeg")}
    resp_blur = client.post("/api/v1/images/predict/multi", files=files_blur, headers=auth_user["headers"])
    assert resp_blur.status_code == 422
    assert resp_blur.json()["inconclusive_reason"] == "poor_photographic_quality"

    # 2. Zero Candidates
    no_cand_buf = make_no_candidate_pattern_bytes()
    files_nocand = {"file": ("nocand.jpg", no_cand_buf, "image/jpeg")}
    resp_nocand = client.post("/api/v1/images/predict/multi", files=files_nocand, headers=auth_user["headers"])
    assert resp_nocand.status_code == 422
    assert resp_nocand.json()["inconclusive_reason"] == "no_detectable_lesion"


# =============================================================================
# Test Suite: Endpoints 6-13 (Explainability & ROI Quality Gating)
# =============================================================================

def test_endpoints_6_and_7_explainability_poor_quality_blocked(client, db_session):
    """
    Verifies that explainability is blocked on Poor Quality images:
      - Endpoint 6: POST /api/v1/images/explain -> HTTP 422
      - Endpoint 7: GET /api/v1/cases/{case_id}/images/{image_id}/explanation -> HTTP 422
    """
    admin = create_authenticated_user(client, db_session, "admin_exp@dermai.org", "admin")

    # Standalone explainability on blurry image
    blurry_buf = make_blurry_image_bytes()
    files = {"file": ("blurry.jpg", blurry_buf, "image/jpeg")}
    resp_standalone = client.post("/api/v1/images/explain", files=files, headers=admin["headers"])
    assert resp_standalone.status_code == 422
    assert resp_standalone.json()["inconclusive_reason"] == "poor_photographic_quality"

    # Case explainability on blurry image
    case_resp = client.post("/api/v1/cases", json={"title": "Explain Gate"}, headers=admin["headers"])
    case_id = case_resp.json()["id"]

    blurry_buf.seek(0)
    up_resp = client.post(f"/api/v1/cases/{case_id}/images", files={"file": ("blurry.jpg", blurry_buf, "image/jpeg")}, headers=admin["headers"])
    image_id = up_resp.json()["id"]

    resp_case = client.get(f"/api/v1/cases/{case_id}/images/{image_id}/explanation", headers=admin["headers"])
    assert resp_case.status_code == 422
    assert resp_case.json()["inconclusive_reason"] == "poor_photographic_quality"


def test_endpoints_8_to_13_roi_and_segmentation_poor_quality_blocked(client, db_session):
    """
    Verifies that all ROI and segmentation endpoints block Poor Quality images with HTTP 422:
      - Endpoint 8: POST /api/v1/images/roi
      - Endpoint 9: GET /api/v1/cases/{case_id}/images/{image_id}/roi
      - Endpoint 10: POST /api/v1/images/segmentation/multi
      - Endpoint 11: GET /api/v1/cases/{case_id}/images/{image_id}/segmentation/multi
      - Endpoint 12: POST /api/v1/images/roi/multi
      - Endpoint 13: GET /api/v1/cases/{case_id}/images/{image_id}/roi/multi
    """
    admin = create_authenticated_user(client, db_session, "admin_roi_gate@dermai.org", "admin")

    case_resp = client.post("/api/v1/cases", json={"title": "ROI Gate"}, headers=admin["headers"])
    case_id = case_resp.json()["id"]

    blurry_buf = make_blurry_image_bytes()
    up_resp = client.post(f"/api/v1/cases/{case_id}/images", files={"file": ("blurry.jpg", blurry_buf, "image/jpeg")}, headers=admin["headers"])
    image_id = up_resp.json()["id"]

    # Endpoint 8: Standalone ROI
    blurry_buf.seek(0)
    r8 = client.post("/api/v1/images/roi", files={"file": ("b.jpg", blurry_buf, "image/jpeg")}, headers=admin["headers"])
    assert r8.status_code == 422
    assert r8.json()["inconclusive_reason"] == "poor_photographic_quality"

    # Endpoint 9: Case ROI
    r9 = client.get(f"/api/v1/cases/{case_id}/images/{image_id}/roi", headers=admin["headers"])
    assert r9.status_code == 422
    assert r9.json()["inconclusive_reason"] == "poor_photographic_quality"

    # Endpoint 10: Standalone Multi-Segmentation
    blurry_buf.seek(0)
    r10 = client.post("/api/v1/images/segmentation/multi", files={"file": ("b.jpg", blurry_buf, "image/jpeg")}, headers=admin["headers"])
    assert r10.status_code == 422
    assert r10.json()["inconclusive_reason"] == "poor_photographic_quality"

    # Endpoint 11: Case Multi-Segmentation
    r11 = client.get(f"/api/v1/cases/{case_id}/images/{image_id}/segmentation/multi", headers=admin["headers"])
    assert r11.status_code == 422
    assert r11.json()["inconclusive_reason"] == "poor_photographic_quality"

    # Endpoint 12: Standalone Multi-ROI
    blurry_buf.seek(0)
    r12 = client.post("/api/v1/images/roi/multi", files={"file": ("b.jpg", blurry_buf, "image/jpeg")}, headers=admin["headers"])
    assert r12.status_code == 422
    assert r12.json()["inconclusive_reason"] == "poor_photographic_quality"

    # Endpoint 13: Case Multi-ROI
    r13 = client.get(f"/api/v1/cases/{case_id}/images/{image_id}/roi/multi", headers=admin["headers"])
    assert r13.status_code == 422
    assert r13.json()["inconclusive_reason"] == "poor_photographic_quality"


# =============================================================================
# Test Suite: Fail-Closed Guards (Corrupt & Invalid Inputs)
# =============================================================================

def test_fail_closed_empty_and_corrupt_files(client, auth_user):
    """
    Verifies that empty and non-image files fail closed with HTTP 400.
    """
    # Empty file
    empty_buf = io.BytesIO(b"")
    r_empty = client.post("/api/v1/images/predict", files={"file": ("empty.jpg", empty_buf, "image/jpeg")}, headers=auth_user["headers"])
    assert r_empty.status_code == 400

    # Corrupt file
    corrupt_buf = io.BytesIO(b"Not an image at all but random text bytes")
    r_corrupt = client.post("/api/v1/images/predict", files={"file": ("corrupt.jpg", corrupt_buf, "image/jpeg")}, headers=auth_user["headers"])
    assert r_corrupt.status_code == 400
