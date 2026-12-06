"""Opt-in end-to-end check against an approved local dataset image/checkpoint."""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import time

import pytest
from pypdf import PdfReader
from sqlalchemy import select

from app.core import storage
from app.models.analysis import AnalysisRecord
from tests.conftest import auth_header, create_user


IMAGE_PATH = os.environ.get("DERMAI_REAL_INFERENCE_IMAGE")
pytestmark = pytest.mark.skipif(
    not IMAGE_PATH or not Path(IMAGE_PATH).is_file(),
    reason="Set DERMAI_REAL_INFERENCE_IMAGE to an approved local dataset image.",
)


def test_real_checkpoint_persists_top_n_gradcam_and_report_parity(
    client, db_session, monkeypatch, tmp_path
):
    from app.core.classifier_config import DEFAULT_MODEL_PATH
    from app.routers import images

    checkpoint = Path(os.environ.get("DERMAI_MODEL_PATH", DEFAULT_MODEL_PATH))
    if not checkpoint.is_file():
        pytest.skip("Local EfficientNet-B0 checkpoint is not present.")
    monkeypatch.setenv("DERMAI_MODEL_PATH", str(checkpoint))
    monkeypatch.setattr(storage, "PREDICTION_DIR", tmp_path / "private-predictions")
    images._load_inference_model_cached.cache_clear()
    evidence_dir = Path(os.environ.get("DERMAI_REPORT_EVIDENCE_DIR", tmp_path / "reports"))
    evidence_dir.mkdir(parents=True, exist_ok=True)

    image_path = Path(IMAGE_PATH)
    patient = create_user(db_session, "real-inference-owner@example.test", "patient")
    headers = auth_header(client, patient.email)
    case_id = client.post("/cases", headers=headers, json={"body_location": "Test image"}).json()["id"]
    uploaded = client.post(
        f"/cases/{case_id}/images",
        headers=headers,
        files={"file": (image_path.name, image_path.read_bytes(), "image/png")},
    )
    assert uploaded.status_code == 201, uploaded.text
    image_id = uploaded.json()["image_id"]

    result_by_n = {}
    inference_seconds = {}
    for top_n in (1, 3, 6):
        started = time.perf_counter()
        response = client.post(
            f"/cases/{case_id}/images/{image_id}/predict?top_n={top_n}", headers=headers
        )
        inference_seconds[top_n] = time.perf_counter() - started
        assert response.status_code == 200, response.text
        prediction = response.json()
        rows = prediction["top_predictions"]
        assert len(rows) == top_n
        probabilities = [row["probability"] for row in rows]
        assert probabilities == sorted(probabilities, reverse=True)
        if top_n == 6:
            assert sum(probabilities) == pytest.approx(1, abs=1e-6)
        result_by_n[top_n] = rows

    history = client.get(f"/cases/{case_id}/analyses", headers=headers).json()
    saved = db_session.scalars(
        select(AnalysisRecord).where(
            AnalysisRecord.case_id == case_id,
            AnalysisRecord.image_id == image_id,
        )
    ).all()
    assert len(saved) == 3
    loaded_model = images._load_inference_model(str(checkpoint.resolve()))
    assert loaded_model[2].type == "cpu"
    assert {len(record.prediction_payload["top_predictions"]) for record in saved} == {1, 3, 6}
    assert all(record.prediction_payload.get("explainability_artifact_key") for record in saved)
    assert all((tmp_path / "private-predictions" / f"{record.prediction_payload['explainability_artifact_key']}.png").is_file() for record in saved)

    for record in saved:
        n = len(record.prediction_payload["top_predictions"])
        json_response = client.get(
            f"/cases/{case_id}/analyses/{record.id}/report?format=json", headers=headers
        )
        csv_response = client.get(
            f"/cases/{case_id}/analyses/{record.id}/report?format=csv", headers=headers
        )
        pdf_response = client.get(
            f"/cases/{case_id}/analyses/{record.id}/report?format=pdf", headers=headers
        )
        json_report = json_response.json()
        csv_row = next(csv.DictReader(io.StringIO(csv_response.text)))
        assert json_report["top_predictions"] == record.prediction_payload["top_predictions"]
        assert json.loads(csv_row["top_predictions"]) == json_report["top_predictions"]
        assert json_report["predicted_condition"] == record.prediction_label
        assert json_report["confidence_score"] == pytest.approx(record.prediction_confidence)
        pdf_reader = PdfReader(io.BytesIO(pdf_response.content))
        pdf_text = " ".join(" ".join(page.extract_text().split()) for page in pdf_reader.pages)
        assert "Explainability preview" in pdf_text
        assert "Artifact available: True" in pdf_text
        assert any(page.images for page in pdf_reader.pages)
        assert all(row["class"] in pdf_text for row in json_report["top_predictions"])
        assert all(str(row["probability"]) in pdf_text for row in json_report["top_predictions"])
        positions = [pdf_text.index(row["class"]) for row in json_report["top_predictions"]]
        assert positions == sorted(positions)
        n = len(json_report["top_predictions"])
        (evidence_dir / f"top-{n}.json").write_bytes(json_response.content)
        (evidence_dir / f"top-{n}.csv").write_bytes(csv_response.content)
        (evidence_dir / f"top-{n}.pdf").write_bytes(pdf_response.content)

    print(json.dumps({
        "image": image_path.name,
        "checkpoint": checkpoint.name,
        "model_version": saved[0].model_version,
        "device": "cpu",
        "api_seconds_by_top_n": inference_seconds,
        "predictions_by_top_n": result_by_n,
        "history_entries": len(history),
        "gradcam_saved": all(record.prediction_payload.get("explainability_artifact_key") for record in saved),
        "report_formats": ["json", "csv", "pdf"],
        "report_evidence_dir": str(evidence_dir.resolve()),
    }, sort_keys=True))
