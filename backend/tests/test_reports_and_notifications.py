"""
Tests for Module 15 (Report Generation: PDF, JSON, CSV),
Module 17 (Notification & Alert System),
and Module 18 (Model Registry & Versioning).
"""

import io
from PIL import Image
import pytest
from unittest.mock import patch, MagicMock


def _make_synthetic_jpeg_bytes(width: int = 224, height: int = 224) -> io.BytesIO:
    pil_img = Image.new("RGB", (width, height), color=(200, 150, 130))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=95)
    buf.seek(0)
    return buf


@pytest.fixture
def test_case_with_image(client, auth_user):
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Test Clinical Case", "patient_age": 45},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    img_buf = _make_synthetic_jpeg_bytes(224, 224)
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("test_lesion.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert upload_resp.status_code == 201
    image_id = upload_resp.json()["id"]

    return {
        "case_id": case_id,
        "image_id": image_id,
        "headers": auth_user["headers"],
        "user_id": auth_user["id"],
    }


def test_case_report_json(client, test_case_with_image):
    """GET /api/v1/cases/{case_id}/reports/json returns structured clinical report."""
    case_id = test_case_with_image["case_id"]
    headers = test_case_with_image["headers"]

    resp = client.get(f"/api/v1/cases/{case_id}/reports/json", headers=headers)
    assert resp.status_code == 200
    data = resp.json()

    assert data["report_type"] == "DermAI Clinical Decision-Support Report"
    assert "NOTICE: DermAI is an academic research prototype" in data["disclaimer"]
    assert data["case"]["id"] == case_id
    assert "images" in data
    assert "predictions" in data


def test_case_report_csv(client, test_case_with_image):
    """GET /api/v1/cases/{case_id}/reports/csv returns CSV report with disclaimers."""
    case_id = test_case_with_image["case_id"]
    headers = test_case_with_image["headers"]

    resp = client.get(f"/api/v1/cases/{case_id}/reports/csv", headers=headers)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/csv")
    csv_text = resp.text

    assert "# DermAI Clinical Decision-Support Report" in csv_text
    assert "Regulatory Notice" in csv_text
    assert "CASE METADATA" in csv_text
    assert "PREDICTIONS & DIFFERENTIAL COMPARISON" in csv_text


def test_case_report_pdf(client, test_case_with_image):
    """GET /api/v1/cases/{case_id}/reports/pdf returns valid PDF 1.4 binary stream."""
    case_id = test_case_with_image["case_id"]
    headers = test_case_with_image["headers"]

    resp = client.get(f"/api/v1/cases/{case_id}/reports/pdf", headers=headers)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.content.startswith(b"%PDF-1.4")
    assert b"%%EOF" in resp.content


def test_user_notifications(client, test_case_with_image):
    """GET /api/v1/notifications returns real-time clinical notifications."""
    headers = test_case_with_image["headers"]

    resp = client.get("/api/v1/notifications", headers=headers)
    assert resp.status_code == 200
    data = resp.json()

    assert "total" in data
    assert "unread_count" in data
    assert "notifications" in data
    assert isinstance(data["notifications"], list)


def test_ml_models_registry(client, auth_user):
    """GET /api/v1/ml/models returns active production champion and rollback models."""
    headers = auth_user["headers"]

    # Temporarily grant data_scientist role
    from database import SessionLocal
    from models import User
    db = client.db_session_factory()
    try:
        user = db.query(User).filter(User.id == auth_user["id"]).first()
        user.role = "data_scientist"
        db.commit()
    finally:
        db.close()

    resp = client.get("/api/v1/ml/models", headers=headers)
    assert resp.status_code == 200
    data = resp.json()

    assert "production_champion" in data
    assert data["production_champion"]["version"] == "1.0.0-resnet18-baseline"
    assert data["production_champion"]["status"] == "active_in_production"
    assert "rollback_models" in data
    assert len(data["rollback_models"]) >= 1
    assert "candidate_architectures" in data
