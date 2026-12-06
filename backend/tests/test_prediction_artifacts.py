from pathlib import Path, PurePosixPath

from app.models.analysis import AnalysisRecord
from app.models.case import Case, CaseImage
from app.models.user import User
from tests.conftest import auth_header, create_user


def _case_image(db_session, patient: User, suffix: str = "one"):
    case = Case(patient_id=patient.id)
    db_session.add(case)
    db_session.flush()
    image = CaseImage(
        case_id=case.id,
        original_filename=f"{suffix}.png",
        processed_filename=f"{suffix}-processed.png",
        processed_image_url=f"/processed-images/{suffix}-processed.png",
        original_width=320,
        original_height=320,
        image_source="upload",
    )
    db_session.add(image)
    db_session.flush()
    return case, image


def _analysis(db_session, case: Case, image: CaseImage, artifact_key: str):
    record = AnalysisRecord(
        case_id=case.id,
        image_id=image.id,
        status="completed",
        prediction_label="BCC",
        prediction_payload={"explainability_artifact_key": artifact_key},
        summary="Test analysis",
    )
    db_session.add(record)
    db_session.flush()
    return record


def test_compose_persists_the_application_storage_root():
    project_root = Path(__file__).resolve().parents[2]
    compose = (project_root / "compose.yaml").read_text(encoding="utf-8")
    app_storage = PurePosixPath("/app/app/core/storage.py").parents[2] / "storage"

    assert str(app_storage) == "/app/storage"
    assert f"derm_ai_storage:{app_storage}" in compose
    assert "derm_ai_storage:/app/app/storage" not in compose


def test_analysis_artifact_route_returns_the_exact_artifact_for_each_analysis(
    client, db_session, monkeypatch, tmp_path
):
    from app.core import storage

    patient = create_user(db_session, "artifact-owner@example.com", "patient")
    case, image = _case_image(db_session, patient)
    first_key = "a" * 32
    second_key = "b" * 32
    first = _analysis(db_session, case, image, first_key)
    second = _analysis(db_session, case, image, second_key)
    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    first_bytes = b"first-analysis-artifact"
    second_bytes = b"second-analysis-artifact"
    (prediction_dir / f"{first_key}.png").write_bytes(first_bytes)
    (prediction_dir / f"{second_key}.png").write_bytes(second_bytes)
    monkeypatch.setattr(storage, "PREDICTION_DIR", prediction_dir)
    headers = auth_header(client, patient.email)

    first_response = client.get(
        f"/cases/{case.id}/images/{image.id}/analyses/{first.id}/prediction-artifact",
        headers=headers,
    )
    second_response = client.get(
        f"/cases/{case.id}/images/{image.id}/analyses/{second.id}/prediction-artifact",
        headers=headers,
    )

    assert first_response.status_code == 200
    assert first_response.content == first_bytes
    assert second_response.status_code == 200
    assert second_response.content == second_bytes


def test_analysis_artifact_route_rejects_unauthorized_and_mismatched_ids(
    client, db_session, monkeypatch, tmp_path
):
    from app.core import storage

    patient = create_user(db_session, "artifact-owner-2@example.com", "patient")
    other_patient = create_user(db_session, "artifact-other@example.com", "patient")
    case, image = _case_image(db_session, patient, "authorized")
    other_case, other_image = _case_image(db_session, patient, "other")
    key = "c" * 32
    record = _analysis(db_session, case, image, key)
    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    (prediction_dir / f"{key}.png").write_bytes(b"artifact")
    monkeypatch.setattr(storage, "PREDICTION_DIR", prediction_dir)
    owner_headers = auth_header(client, patient.email)
    other_headers = auth_header(client, other_patient.email)

    exact_path = f"/cases/{case.id}/images/{image.id}/analyses/{record.id}/prediction-artifact"
    missing_token = client.get(exact_path)
    unauthorized = client.get(exact_path, headers=other_headers)
    wrong_case = client.get(
        f"/cases/{other_case.id}/images/{other_image.id}/analyses/{record.id}/prediction-artifact",
        headers=owner_headers,
    )
    wrong_image = client.get(
        f"/cases/{case.id}/images/{other_image.id}/analyses/{record.id}/prediction-artifact",
        headers=owner_headers,
    )

    assert missing_token.status_code == 401
    assert unauthorized.status_code == 403
    assert wrong_case.status_code == 404
    assert wrong_image.status_code == 404
    assert str(prediction_dir) not in unauthorized.text + wrong_case.text + wrong_image.text


def test_analysis_artifact_route_returns_safe_404_when_file_is_missing(
    client, db_session, monkeypatch, tmp_path
):
    from app.core import storage

    patient = create_user(db_session, "artifact-missing@example.com", "patient")
    case, image = _case_image(db_session, patient, "missing")
    record = _analysis(db_session, case, image, "d" * 32)
    prediction_dir = tmp_path / "empty-predictions"
    prediction_dir.mkdir()
    monkeypatch.setattr(storage, "PREDICTION_DIR", prediction_dir)

    response = client.get(
        f"/cases/{case.id}/images/{image.id}/analyses/{record.id}/prediction-artifact",
        headers=auth_header(client, patient.email),
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Prediction artifact not found."
    assert str(prediction_dir) not in response.text
