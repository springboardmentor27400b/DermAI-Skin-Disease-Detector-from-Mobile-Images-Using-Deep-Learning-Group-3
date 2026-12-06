from app.core import storage

from tests.conftest import auth_header, create_user, png_bytes


def _use_temporary_segmentation_storage(monkeypatch, tmp_path):
    result_dir = tmp_path / "segmentation-runs"
    result_dir.mkdir()
    monkeypatch.setattr(storage, "SEGMENTATION_DIR", result_dir)
    return result_dir


def test_standalone_segmentation_requires_auth_and_restricts_roles(client, db_session):
    unauthenticated = client.post(
        "/images/segment",
        files={"file": ("skin.png", png_bytes(), "image/png")},
    )
    assert unauthenticated.status_code in (401, 403)

    create_user(db_session, "segment-researcher@example.com", "researcher")
    headers = auth_header(client, "segment-researcher@example.com")
    forbidden = client.post(
        "/images/segment",
        headers=headers,
        files={"file": ("skin.png", png_bytes(), "image/png")},
    )
    assert forbidden.status_code == 403


def test_standalone_segmentation_rejects_corrupt_files(client, db_session):
    create_user(db_session, "segment-invalid@example.com", "patient")
    headers = auth_header(client, "segment-invalid@example.com")
    response = client.post(
        "/images/segment",
        headers=headers,
        files={"file": ("broken.png", b"not an image", "image/png")},
    )
    assert response.status_code == 400
    assert "Invalid or unreadable image" in response.json()["detail"]


def test_standalone_segmentation_returns_owned_retrievable_result(
    client, db_session, monkeypatch, tmp_path
):
    result_dir = _use_temporary_segmentation_storage(monkeypatch, tmp_path)
    monkeypatch.setenv("DERMAI_SEGMENTATION_MODEL_PATH", str(tmp_path / "not-present.pt"))
    patient = create_user(db_session, "segment-standalone@example.com", "patient")
    headers = auth_header(client, patient.email)
    response = client.post(
        "/images/segment",
        headers=headers,
        files={"file": ("skin.png", png_bytes(), "image/png")},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["mode"] == "heuristic"
    assert result["candidate_count"] == 0
    assert (result_dir / result["run_id"] / "result.json").is_file()

    retrieved = client.get(f"/images/segmentations/{result['run_id']}", headers=headers)
    assert retrieved.status_code == 200
    assert retrieved.json()["run_id"] == result["run_id"]
    artifact = client.get(
        f"/images/segmentations/{result['run_id']}/artifacts/skin_mask",
        headers=headers,
    )
    assert artifact.status_code == 200
    assert artifact.content.startswith(b"\x89PNG")


def test_unexpected_optional_model_error_uses_labelled_heuristic_fallback(
    client, db_session, monkeypatch, tmp_path
):
    _use_temporary_segmentation_storage(monkeypatch, tmp_path)
    checkpoint = tmp_path / "configured-unet.pt"
    checkpoint.write_bytes(b"not loaded by this test")
    monkeypatch.setenv("DERMAI_SEGMENTATION_MODEL_PATH", str(checkpoint))

    def fail_checkpoint(_path):
        raise KeyError("internal checkpoint detail")

    monkeypatch.setattr("app.core.segmentation_service._load_model", fail_checkpoint)
    patient = create_user(db_session, "segment-fallback@example.com", "patient")
    response = client.post(
        "/images/segment",
        headers=auth_header(client, patient.email),
        files={"file": ("skin.png", png_bytes(), "image/png")},
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["mode"] == "heuristic"
    assert result["model"]["status"] == "model_unavailable_heuristic_fallback"
    assert "KeyError" in result["warning"]
    assert "internal checkpoint detail" not in result["warning"]


def test_case_segmentation_persists_result_against_the_correct_image(
    client, db_session, monkeypatch, tmp_path
):
    result_dir = _use_temporary_segmentation_storage(monkeypatch, tmp_path)
    monkeypatch.setenv("DERMAI_SEGMENTATION_MODEL_PATH", str(tmp_path / "not-present.pt"))
    patient = create_user(db_session, "segment-case@example.com", "patient")
    headers = auth_header(client, patient.email)
    case = client.post("/cases", headers=headers, json={})
    case_id = case.json()["id"]
    upload = client.post(
        f"/cases/{case_id}/images",
        headers=headers,
        files={"file": ("skin.png", png_bytes(), "image/png")},
    )
    assert upload.status_code == 201
    image_id = upload.json()["image_id"]

    segmented = client.post(
        f"/cases/{case_id}/images/{image_id}/segment",
        headers=headers,
    )
    assert segmented.status_code == 200, segmented.text
    result = segmented.json()
    assert result["run_id"]
    assert result["mode"] == "heuristic"
    assert result["source_image_url"].startswith("/images/segmentations/")
    assert (result_dir / result["run_id"] / "result.json").is_file()

    detail = client.get(f"/cases/{case_id}", headers=headers)
    assert detail.status_code == 200
    case_image = next(item for item in detail.json()["images"] if item["id"] == image_id)
    assert case_image["quality_assessment"]["segmentation_result"]["run_id"] == result["run_id"]

    retrieved = client.get(
        f"/cases/{case_id}/images/{image_id}/segmentation",
        headers=headers,
    )
    assert retrieved.status_code == 200
    assert retrieved.json()["run_id"] == result["run_id"]

    artifact = client.get(
        f"/images/segmentations/{result['run_id']}/artifacts/source",
        headers=headers,
    )
    assert artifact.status_code == 200
    assert artifact.headers["content-type"] == "image/png"


def test_another_patient_cannot_retrieve_case_segmentation(
    client, db_session, monkeypatch, tmp_path
):
    _use_temporary_segmentation_storage(monkeypatch, tmp_path)
    monkeypatch.setenv("DERMAI_SEGMENTATION_MODEL_PATH", str(tmp_path / "not-present.pt"))
    patient = create_user(db_session, "segment-owner@example.com", "patient")
    patient_headers = auth_header(client, patient.email)
    case_id = client.post("/cases", headers=patient_headers, json={}).json()["id"]
    upload = client.post(
        f"/cases/{case_id}/images",
        headers=patient_headers,
        files={"file": ("skin.png", png_bytes(), "image/png")},
    )
    image_id = upload.json()["image_id"]
    result = client.post(
        f"/cases/{case_id}/images/{image_id}/segment",
        headers=patient_headers,
    ).json()

    other = create_user(db_session, "segment-other@example.com", "patient")
    other_headers = auth_header(client, other.email)
    response = client.get(
        f"/images/segmentations/{result['run_id']}",
        headers=other_headers,
    )
    assert response.status_code == 403
