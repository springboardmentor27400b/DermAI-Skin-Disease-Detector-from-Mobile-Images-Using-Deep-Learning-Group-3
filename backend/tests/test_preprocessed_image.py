"""
Unit and integration tests for Module 14 Phase 14.1: Preprocessed Image Visualization.
Tests the endpoint: GET /api/v1/cases/{case_id}/images/{image_id}/processed
and its alias /preprocessed.
"""

import base64
import io
from PIL import Image
import pytest

from tests.conftest import make_test_image
from models import Case, UploadedImage, User


@pytest.fixture
def test_case_with_image(client, auth_user, db_session, tmp_path):
    """
    Creates a case and uploads an image for testing.
    """
    # Create case
    case_resp = client.post(
        "/api/v1/cases",
        headers=auth_user["headers"],
        json={
            "title": "Suspected Forearm Lesion",
            "patient_name": "Test Patient",
            "patient_age": 45,
            "patient_gender": "Female",
            "clinical_notes": "Lesion on left forearm.",
        },
    )
    assert case_resp.status_code == 201, case_resp.text
    case_data = case_resp.json()
    case_id = case_data["id"]

    # Generate a realistic test skin photograph with gradient texture
    img_w, img_h = 320, 240
    test_img = Image.new("RGB", (img_w, img_h), color=(180, 120, 90))
    # Add varying pixel pattern to ensure photographic realism
    pixels = test_img.load()
    for x in range(img_w):
        for y in range(img_h):
            pixels[x, y] = (
                min(255, 170 + (x % 30) - (y % 20)),
                min(255, 110 + (y % 25)),
                min(255, 80 + ((x + y) % 35)),
            )

    buf = io.BytesIO()
    test_img.save(buf, format="JPEG")
    buf.seek(0)

    # Upload image to case
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        headers=auth_user["headers"],
        files={"file": ("test_lesion.jpg", buf, "image/jpeg")},
        data={"image_source": "gallery_upload"},
    )
    assert upload_resp.status_code == 201, upload_resp.text
    image_data = upload_resp.json()
    image_id = image_data["id"]

    return {
        "case_id": case_id,
        "image_id": image_id,
        "user": auth_user,
    }


def test_get_preprocessed_image_success(client, test_case_with_image):
    """Test retrieving the standardized 224x224 preprocessed model input image stream."""
    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    headers = test_case_with_image["user"]["headers"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/processed",
        headers=headers,
    )

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert "max-age=3600" in resp.headers.get("cache-control", "")

    # Open image with PIL to verify exact standardized resolution
    processed_img = Image.open(io.BytesIO(resp.content))
    assert processed_img.size == (224, 224)
    assert processed_img.mode == "RGB"


def test_get_preprocessed_image_json_format(client, test_case_with_image):
    """Test retrieving the 224x224 preprocessed image as base64 with metadata."""
    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    headers = test_case_with_image["user"]["headers"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/processed?format=json",
        headers=headers,
    )

    assert resp.status_code == 200
    data = resp.json()

    assert data["status"] == "success"
    assert data["case_id"] == case_id
    assert data["image_id"] == image_id
    assert data["processed_dimensions"] == {"width": 224, "height": 224}
    assert data["mode"] == "direct_resize"
    assert data["target_size"] == [224, 224]
    assert data["resample"] == "bilinear"
    assert data["channels"] == 3
    assert data["color_space"] == "RGB"
    assert data["normalization"]["mean"] == [0.485, 0.456, 0.406]
    assert data["normalization"]["std"] == [0.229, 0.224, 0.225]
    assert data["model_target"] == "ResNet-18"
    assert "data:image/png;base64," in data["processed_image_base64"]

    # Verify base64 decoded image content
    raw_b64 = data["processed_image_base64"].split(",", 1)[1]
    decoded_bytes = base64.b64decode(raw_b64)
    img_from_b64 = Image.open(io.BytesIO(decoded_bytes))
    assert img_from_b64.size == (224, 224)
    assert img_from_b64.mode == "RGB"


def test_get_preprocessed_image_alias(client, test_case_with_image):
    """Test retrieving preprocessed image via the /preprocessed alias."""
    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    headers = test_case_with_image["user"]["headers"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/preprocessed",
        headers=headers,
    )

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    img = Image.open(io.BytesIO(resp.content))
    assert img.size == (224, 224)


def test_get_preprocessed_image_token_query_param(client, test_case_with_image):
    """Test retrieving preprocessed image via token query param (for <img> tags)."""
    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    token = test_case_with_image["user"]["token"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/processed?token={token}"
    )

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    img = Image.open(io.BytesIO(resp.content))
    assert img.size == (224, 224)


def test_get_preprocessed_image_unauthorized(client, test_case_with_image):
    """Test that unauthorized requests are rejected with 401."""
    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/processed"
    )
    assert resp.status_code == 401


def test_get_preprocessed_image_not_found(client, test_case_with_image):
    """Test that requests for non-existent case or image return 404."""
    headers = test_case_with_image["user"]["headers"]

    # Non-existent case
    resp1 = client.get(
        "/api/v1/cases/999999/images/1/processed",
        headers=headers,
    )
    assert resp1.status_code == 404

    # Non-existent image
    case_id = test_case_with_image["case_id"]
    resp2 = client.get(
        f"/api/v1/cases/{case_id}/images/999999/processed",
        headers=headers,
    )
    assert resp2.status_code == 404


def test_get_preprocessed_image_cross_tenant_isolation(client, test_case_with_image):
    """Test that another unassigned user cannot access this case's preprocessed image."""
    # Register and login user B (patient role)
    client.post(
        "/api/v1/auth/register",
        json={"email": "unauthorized.user@dermai.org", "password": "SecurePassword123!"},
    )
    login_resp = client.post(
        "/api/v1/auth/login",
        json={"email": "unauthorized.user@dermai.org", "password": "SecurePassword123!"},
    )
    user_b_token = login_resp.json()["access_token"]
    user_b_headers = {"Authorization": f"Bearer {user_b_token}"}

    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/processed",
        headers=user_b_headers,
    )
    assert resp.status_code in (403, 404)
