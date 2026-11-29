"""
Tests for DermAI Explanation API Endpoints (Module 5 Phase C).
Verifies:
  - GET  /api/v1/cases/{case_id}/images/{image_id}/explanation
  - POST /api/v1/images/explain
  - Strict RBAC and case ownership enforcement (multi-tenant privacy)
  - Integration of OpenCV localization and Grad-CAM heatmaps
  - Error handling for missing cases, missing images, and invalid disease targets
"""

import io
from tests.conftest import make_test_image


def _register_user(client, email, password="SecurePassword123!"):
    reg_resp = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert reg_resp.status_code == 201
    login_resp = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]
    return {
        "id": reg_resp.json()["id"],
        "email": email,
        "token": token,
        "headers": {"Authorization": f"Bearer {token}"},
    }


def test_case_explanation_anonymous_rejected(client):
    """Anonymous requests to case image explanation are rejected with 401."""
    resp = client.get("/api/v1/cases/1/images/1/explanation")
    assert resp.status_code == 401


def test_standalone_explain_anonymous_rejected(client):
    """Anonymous requests to standalone image explanation are rejected with 401."""
    img_buf = make_test_image(format="JPEG")
    files = {"file": ("skin.jpg", img_buf, "image/jpeg")}
    resp = client.post("/api/v1/images/explain", files=files)
    assert resp.status_code == 401


def test_case_explanation_success_owner_patient(client, auth_user):
    """
    Verifies that an authenticated patient can retrieve an explanation
    for an image attached to their consultation case.
    """
    # 1. Create a consultation case
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Pigmented Macule on Neck"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # 2. Upload an image to the case
    img_buf = make_test_image(format="JPEG", size=(250, 250), color=(180, 110, 80))
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert upload_resp.status_code == 201
    image_id = upload_resp.json()["id"]

    # 3. Request explanation for the case image
    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation",
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["case_id"] == case_id
    assert data["image_id"] == image_id
    assert data["image_filename"] == "lesion.jpg"
    assert data["image_url"] == f"/api/v1/cases/{case_id}/images/{image_id}/file"
    assert "predicted_class" in data
    assert "confidence" in data

    # OpenCV Localization structure
    loc = data["localization"]
    assert "status" in loc
    assert loc["method"] == "OpenCV Illumination-Compensated Morphological ROI Detection"
    assert "disclaimer" in loc
    assert loc["image_dimensions"] == {"width": 250, "height": 250}

    # Grad-CAM structure
    gcam = data["gradcam"]
    assert gcam["status"] == "success"
    assert gcam["method"] == "Gradient-weighted Class Activation Mapping (Grad-CAM)"
    assert gcam["layer_name"] == "layer4"
    assert gcam["overlay_image_base64"] is not None
    assert gcam["overlay_image_base64"].startswith("data:image/jpeg;base64,")
    assert gcam["raw_heatmap_base64"] is not None
    assert "disclaimer" in gcam


def test_case_explanation_rbac_patient_forbidden_on_other_case(client, auth_user):
    """
    Multi-tenant isolation: Patient 2 must not be able to access the
    explanation for an image belonging to Patient 1.
    """
    # Patient 1 creates case and uploads image
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Patient 1 Private Lesion"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    img_buf = make_test_image(format="JPEG", size=(224, 224), color=(140, 90, 70))
    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert up_resp.status_code == 201
    image_id = up_resp.json()["id"]

    # Patient 2 registers
    patient2 = _register_user(client, "patient2.test@dermai.org")

    # Patient 2 attempts to fetch explanation for Patient 1's case image
    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation",
        headers=patient2["headers"],
    )
    assert resp.status_code == 403
    assert "Access forbidden" in resp.json()["detail"]


def test_case_explanation_nonexistent_case(client, auth_user):
    """Requests for explanations on non-existent cases return 404."""
    resp = client.get(
        "/api/v1/cases/99999/images/1/explanation",
        headers=auth_user["headers"],
    )
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Case not found"


def test_case_explanation_nonexistent_image(client, auth_user):
    """Requests for non-existent images on an existing case return 404."""
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Case without image"},
        headers=auth_user["headers"],
    )
    case_id = case_resp.json()["id"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/99999/explanation",
        headers=auth_user["headers"],
    )
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Image not found for this case"


def test_case_explanation_specific_target_class(client, auth_user):
    """
    Verifies that a user can request an explanation for a designated
    target class (e.g. MEL).
    """
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Suspicious Nevus Consultation"},
        headers=auth_user["headers"],
    )
    case_id = case_resp.json()["id"]

    img_buf = make_test_image(format="JPEG", size=(224, 224), color=(130, 85, 65))
    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("nevus.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    image_id = up_resp.json()["id"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation?target_class=MEL",
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["gradcam"]["target_class"] == "MEL"


def test_case_explanation_invalid_target_class(client, auth_user):
    """Unrecognized target class codes return 400 Bad Request."""
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Test Case"},
        headers=auth_user["headers"],
    )
    case_id = case_resp.json()["id"]

    img_buf = make_test_image(format="JPEG", size=(224, 224))
    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    image_id = up_resp.json()["id"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation?target_class=UNKNOWN_CODE",
        headers=auth_user["headers"],
    )
    assert resp.status_code == 400
    assert "not recognized" in resp.json()["detail"]


def test_standalone_image_explain_endpoint(client, auth_user):
    """
    Verifies the standalone POST /api/v1/images/explain endpoint for
    direct preprocessing and evaluation without case attachment.
    """
    img_buf = make_test_image(format="JPEG", size=(224, 224), color=(170, 110, 80))
    files = {"file": ("direct_upload.jpg", img_buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/explain",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["case_id"] is None
    assert data["image_id"] is None
    assert data["image_filename"] == "direct_upload.jpg"
    assert data["localization"]["status"] in ("contour_detected", "no_reliable_contour_detected")
    assert data["gradcam"]["status"] == "success"
    assert data["gradcam"]["overlay_image_base64"] is not None


def test_standalone_image_explain_invalid_file_type(client, auth_user):
    """Uploading a non-image file returns 400 Bad Request."""
    files = {"file": ("notes.txt", io.BytesIO(b"clinical notes"), "text/plain")}
    resp = client.post(
        "/api/v1/images/explain",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 400
    assert "JPEG or PNG" in resp.json()["detail"]

