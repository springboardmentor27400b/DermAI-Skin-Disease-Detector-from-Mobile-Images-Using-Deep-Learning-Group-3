
from app.models.user import User

from tests.conftest import auth_header, create_user, png_bytes


def test_localization_requires_authentication(client):
    response = client.post(
        "/images/localize",
        files={
            "file": (
                "test.png",
                png_bytes(),
                "image/png",
            )
        },
    )

    assert response.status_code in (401, 403)


def test_localization_rejects_invalid_image(client, db_session):
    create_user(
        db_session,
        email="localization-patient@example.com",
        role="patient",
    )
    headers = auth_header(client, "localization-patient@example.com")

    response = client.post(
        "/images/localize",
        headers=headers,
        files={
            "file": (
                "invalid.png",
                b"this is not a valid image",
                "image/png",
            )
        },
    )

    assert response.status_code == 400
    assert "detail" in response.json()



def test_localization_returns_result_for_valid_image(client, db_session):
    create_user(
        db_session,
        email="localization-valid@example.com",
        role="patient",
    )
    headers = auth_header(client, "localization-valid@example.com")

    response = client.post(
        "/images/localize",
        headers=headers,
        files={
            "file": (
                "test.png",
                png_bytes(width=320, height=240),
                "image/png",
            )
        },
    )

    assert response.status_code == 200, response.text

    result = response.json()
    assert result["localization_image_url"].startswith("/images/assets/")
    assert result["image_dimensions"] == {"width": 512, "height": 512}
    assert result["status"] == "experimental_not_medically_validated"
    assert result["proposed_region"]["width"] > 0
    assert result["proposed_region"]["height"] > 0
    assert "warning" in result


def test_roi_mask_requires_authentication(client):
    response = client.post(
        "/images/roi-mask",
        files={"file": ("test.png", png_bytes(), "image/png")},
    )

    assert response.status_code in (401, 403)


def test_roi_mask_rejects_invalid_image(client, db_session):
    create_user(db_session, email="roi-invalid@example.com", role="patient")
    headers = auth_header(client, "roi-invalid@example.com")

    response = client.post(
        "/images/roi-mask",
        headers=headers,
        files={"file": ("invalid.png", b"not an image", "image/png")},
    )

    assert response.status_code == 400
    assert "detail" in response.json()


def test_roi_mask_returns_experimental_previews_for_authenticated_user(
    client, db_session
):
    create_user(db_session, email="roi-valid@example.com", role="patient")
    headers = auth_header(client, "roi-valid@example.com")

    response = client.post(
        "/images/roi-mask",
        headers=headers,
        files={
            "file": (
                "test.png",
                png_bytes(width=320, height=240),
                "image/png",
            )
        },
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["roi_image_url"].startswith("/images/assets/")
    assert result["mask_image_url"].startswith("/images/assets/")
    assert result["roi_dimensions"] == result["mask_dimensions"]
    assert result["status"] == "experimental_not_medically_validated"
    assert result["warning"]


def test_prediction_returns_actionable_error_when_checkpoint_is_missing(
    client, db_session, monkeypatch, tmp_path
):
    create_user(db_session, email="prediction-patient@example.com", role="patient")
    headers = auth_header(client, "prediction-patient@example.com")
    monkeypatch.setenv("DERMAI_MODEL_PATH", str(tmp_path / "missing.pt"))

    response = client.post(
        "/images/predict",
        headers=headers,
        files={"file": ("test.png", png_bytes(width=320, height=240), "image/png")},
    )

    assert response.status_code == 503
    assert "Train a model" in response.json()["detail"]


def test_prediction_survives_optional_grad_cam_failure_and_serves_success_image(
    monkeypatch, tmp_path
):
    import sys
    from types import ModuleType

    from app.routers import images
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    monkeypatch.setattr(images.storage, "PROCESSED_DIR", processed_dir)
    inference_stub = ModuleType("backend.ml.inference")
    inference_stub.grad_cam_image_bytes = lambda *_args: (_ for _ in ()).throw(
        RuntimeError("Grad-CAM failure")
    )
    monkeypatch.setitem(sys.modules, "backend.ml.inference", inference_stub)

    result = {"predicted_class": "BCC"}
    images._add_optional_explanation(result, png_bytes(), loaded_model=object())
    assert result["predicted_class"] == "BCC"
    assert result["explainability_image_url"] is None
    assert result["explainability_warning"]

    inference_stub.grad_cam_image_bytes = lambda *_args: (png_bytes(), "BCC")
    successful = {"predicted_class": "BCC"}
    images._add_optional_explanation(successful, png_bytes(), loaded_model=object())
    url = successful["explainability_image_url"]
    assert url.startswith("/processed-images/")
    assert (processed_dir / url.rsplit("/", 1)[-1]).read_bytes() == png_bytes()
