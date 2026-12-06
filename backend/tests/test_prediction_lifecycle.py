from sqlalchemy import func, select

from app.models.analysis import AnalysisRecord
from app.models.case import Case
from tests.conftest import auth_header, create_user, png_bytes


def test_case_prediction_failure_is_saved_and_retry_reuses_the_pending_record(
    client, db_session, monkeypatch, tmp_path
):
    from backend.ml import inference

    patient = create_user(db_session, "lifecycle-owner@example.com", "patient")
    headers = auth_header(client, patient.email)
    case_id = client.post("/cases", headers=headers, json={}).json()["id"]
    upload = client.post(
        f"/cases/{case_id}/images",
        headers=headers,
        files={"file": ("lesion.png", png_bytes(), "image/png")},
    )
    image_id = upload.json()["image_id"]
    checkpoint = tmp_path / "configured.pt"
    checkpoint.write_bytes(b"test checkpoint")
    monkeypatch.setenv("DERMAI_MODEL_PATH", str(checkpoint))

    def reject_legacy(_path):
        raise ValueError("Checkpoint has no experiment provenance.")

    monkeypatch.setattr("app.routers.images._load_inference_model", reject_legacy)
    failed = client.post(
        f"/cases/{case_id}/images/{image_id}/predict", headers=headers
    )
    assert failed.status_code == 503

    analysis = db_session.scalar(
        select(AnalysisRecord).where(
            AnalysisRecord.case_id == case_id,
            AnalysisRecord.image_id == image_id,
        )
    )
    assert analysis.status == "failed"
    assert analysis.prediction_label is None
    assert analysis.prediction_confidence is None
    assert analysis.prediction_payload is None
    assert "provenance" in analysis.summary.lower()
    case = db_session.get(Case, case_id)
    assert case.analysis_status == "failed"

    loaded = (None, None, None, None, {"model_version": "test-model"})
    monkeypatch.setattr("app.routers.images._load_inference_model", lambda _path: loaded)
    prediction_calls = []

    def fake_prediction(_image_bytes, _loaded, top_n=3):
        prediction_calls.append(top_n)
        class_scores = [
            ("BCC", 0.45), ("MEL", 0.25), ("NEV", 0.15),
            ("SCC", 0.08), ("ACK", 0.05), ("SEK", 0.02),
        ]
        predictions = [
            {"class": label, "probability": score, "score_percent": score * 100}
            for label, score in class_scores[:top_n]
        ]
        return {
            "predicted_class": predictions[0]["class"],
            "score": predictions[0]["probability"],
            "top_predictions": predictions,
            "model_name": "resnet18",
            "model_version": "test-model",
        }

    monkeypatch.setattr(inference, "predict_image_bytes", fake_prediction)
    monkeypatch.setattr("app.routers.cases._add_case_explanation", lambda *_args: None)

    completed = client.post(
        f"/cases/{case_id}/images/{image_id}/predict?top_n=1", headers=headers
    )
    assert completed.status_code == 200, completed.text
    db_session.refresh(analysis)
    assert analysis.status == "completed"
    assert len(analysis.prediction_payload["top_predictions"]) == 1
    assert analysis.model_version == "test-model"

    for top_n in (3, 6, 6):
        response = client.post(
            f"/cases/{case_id}/images/{image_id}/predict?top_n={top_n}", headers=headers
        )
        assert response.status_code == 200, response.text
        assert len(response.json()["top_predictions"]) == top_n
    assert prediction_calls == [1, 3, 6]
    history = client.get(f"/cases/{case_id}/analyses", headers=headers).json()
    assert {len(item["prediction_payload"]["top_predictions"]) for item in history} == {1, 3, 6}
    for item in history:
        report = client.get(
            f"/cases/{case_id}/analyses/{item['id']}/report", headers=headers
        ).json()
        assert report["top_predictions"] == item["prediction_payload"]["top_predictions"]
    for invalid_value in (0, 7):
        invalid_response = client.post(
            f"/cases/{case_id}/images/{image_id}/predict?top_n={invalid_value}", headers=headers
        )
        assert invalid_response.status_code == 422
    assert db_session.scalar(
        select(func.count()).select_from(AnalysisRecord).where(
            AnalysisRecord.case_id == case_id,
            AnalysisRecord.image_id == image_id,
        )
    ) == 3


def test_standalone_workbench_prediction_is_explicitly_not_saved_to_history(
    client, db_session, monkeypatch, tmp_path
):
    from app.core import storage
    from backend.ml import inference
    from app.models.user import User

    patient = create_user(db_session, "workbench-owner@example.com", "patient")
    headers = auth_header(client, patient.email)
    checkpoint = tmp_path / "configured.pt"
    checkpoint.write_bytes(b"test checkpoint")
    monkeypatch.setenv("DERMAI_MODEL_PATH", str(checkpoint))
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(exist_ok=True)
    (processed_dir / "canonical.png").write_bytes(png_bytes())
    monkeypatch.setattr(storage, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr("app.routers.images._load_inference_model", lambda _path: object())
    monkeypatch.setattr(
        "app.routers.images.preprocess_upload",
        lambda *_args: {
            "canonical_processed_image_url": "/processed-images/canonical.png",
            "quality_assessment": {},
            "preprocessing": {},
        },
    )
    monkeypatch.setattr(
        inference,
        "predict_image_bytes",
        lambda *_args, **_kwargs: {
            "predicted_class": "BCC",
            "score": 0.7,
            "top_predictions": [{"class": "BCC", "probability": 0.7}],
            "model_name": "resnet18",
            "model_version": "test-model",
        },
    )
    monkeypatch.setattr("app.routers.images._add_optional_explanation", lambda *_args: None)

    response = client.post(
        "/images/predict",
        headers=headers,
        files={"file": ("workbench.png", png_bytes(), "image/png")},
    )

    assert response.status_code == 200, response.text
    assert response.json()["prediction_scope"] == "standalone_workbench"
    assert response.json()["history_persistence"] == "not_saved"
    assert db_session.query(AnalysisRecord).count() == 0
    assert db_session.query(User).count() == 1
