import csv
import io
import re

from pypdf import PdfReader

from app.models.analysis import AnalysisRecord
from app.models.case import Case, CaseImage
from tests.conftest import auth_header, create_user, png_bytes


def _pdf_text(content: bytes) -> tuple[str, PdfReader]:
    reader = PdfReader(io.BytesIO(content))
    text = " ".join(" ".join(page.extract_text().split()) for page in reader.pages)
    return re.sub(r"\s+", " ", text), reader


def _create_report_record(db_session, patient, *, status, summary, label=None, payload=None):
    case = Case(patient_id=patient.id, body_location="Forearm")
    db_session.add(case)
    db_session.flush()
    image = CaseImage(
        case_id=case.id,
        original_filename="report-image.png",
        processed_filename="report-image-processed.png",
        processed_image_url="/processed-images/report-image-processed.png",
        original_width=320,
        original_height=320,
        image_source="upload",
    )
    db_session.add(image)
    db_session.flush()
    record = AnalysisRecord(
        case_id=case.id,
        image_id=image.id,
        status=status,
        prediction_label=label,
        prediction_payload=payload,
        summary=summary,
    )
    db_session.add(record)
    db_session.commit()
    return case, image, record


def test_saved_analysis_exports_json_csv_and_pdf(client, db_session, tmp_path, monkeypatch):
    from app.core import storage
    from app.models.follow_up import CaseFollowUp

    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    (prediction_dir / f"{'a' * 32}.png").write_bytes(png_bytes())
    monkeypatch.setattr(storage, "PREDICTION_DIR", prediction_dir)
    patient = create_user(db_session, "report-owner@example.com", "patient")
    clinician = create_user(db_session, "report-clinician@example.com", "clinician")
    admin = create_user(db_session, "report-admin@example.com", "administrator")
    headers = auth_header(client, patient.email)
    case_id = client.post(
        "/cases", headers=headers,
        json={"body_location": "Forearm", "patient_notes": "Patient reports a recent color change."},
    ).json()["id"]
    note = client.post(
        f"/cases/{case_id}/notes", headers=headers,
        json={"content": "Patient observed a recent color change."},
    )
    assert note.status_code == 201
    assignment = client.post(
        f"/cases/{case_id}/assignments",
        headers=auth_header(client, admin.email),
        json={"clinician_id": clinician.id},
    )
    assert assignment.status_code == 201
    upload = client.post(
        f"/cases/{case_id}/images",
        headers=headers,
        files={"file": ("lesion.png", png_bytes(), "image/png")},
    )
    image_id = upload.json()["image_id"]
    analysis = AnalysisRecord(
        case_id=case_id,
        image_id=image_id,
        status="completed",
        model_version="saved-model-v1",
        prediction_label="BCC",
        prediction_confidence=0.72,
        prediction_payload={
            "model_name": "resnet18",
            "top_predictions": [
                {"class": "BCC", "probability": 0.72, "score_percent": 72.0},
                {"class": "MEL", "probability": 0.18, "score_percent": 18.0},
                {"class": "NEV", "probability": 0.10, "score_percent": 10.0},
            ],
            "warning": "Experimental model scores are uncalibrated and are not a diagnosis.",
            "explainability_artifact_key": "a" * 32,
        },
        summary="Saved experimental analysis.",
    )
    db_session.add(analysis)
    db_session.add(CaseFollowUp(
        case_id=case_id,
        created_by_id=clinician.id,
        request_id="00000000-0000-4000-8000-000000000009",
        status="scheduled",
        plan="Review the saved image at the next appointment.",
    ))
    db_session.commit()

    url = f"/cases/{case_id}/analyses/{analysis.id}/report"
    response = client.get(url, headers=headers)
    assert response.status_code == 200
    report = response.json()
    assert report["predicted_condition"] == "BCC"
    assert report["confidence_score"] == 0.72
    assert report["prediction_availability"] == "Prediction saved."
    assert report["top_predictions"] == analysis.prediction_payload["top_predictions"]
    assert report["model_name"] == "resnet18"
    assert "uncalibrated" in report["prediction_warning"]
    assert report["model_version"] == "saved-model-v1"
    assert report["body_location"] == "Forearm"
    assert report["patient_notes"] == "Patient reports a recent color change."
    assert report["clinical_notes"][0]["content"] == "Patient observed a recent color change."
    assert report["image"]["filename"] == "lesion.png"
    assert report["explainability"]["artifact_endpoint"] == (
        f"/cases/{case_id}/images/{image_id}/analyses/{analysis.id}/prediction-artifact"
    )
    assert report["analysis_date"] != "Not Available"
    assert report["risk_assessment"]["status"] == "unavailable"
    assert "validated severity labels" in report["risk_assessment"]["reason"]
    assert report["explainability"]["available"] is True
    assert report["follow_up_history"][0]["plan"] == "Review the saved image at the next appointment."
    assert "medical diagnosis" in report["disclaimer"]
    assert "storage" not in response.text.lower()

    csv_response = client.get(url, headers=headers, params={"format": "csv"})
    assert csv_response.status_code == 200
    rows = list(csv.DictReader(io.StringIO(csv_response.text)))
    assert len(rows) == 1
    assert rows[0]["predicted_condition"] == "BCC"
    assert rows[0]["prediction_availability"] == "Prediction saved."
    assert rows[0]["model_name"] == "resnet18"
    assert "uncalibrated" in rows[0]["prediction_warning"]
    assert rows[0]["image_filename"] == "lesion.png"
    assert '"class": "NEV"' in rows[0]["top_predictions"]
    assert "Patient observed" in rows[0]["clinical_notes"]
    assert '"status": "unavailable"' in rows[0]["risk_assessment"]
    assert "next appointment" in rows[0]["follow_up_history"]

    pdf_response = client.get(url, headers=headers, params={"format": "pdf"})
    assert pdf_response.status_code == 200
    pdf_text, pdf_reader = _pdf_text(pdf_response.content)
    assert "DermAI Analysis Report" in pdf_text
    assert any(page.images for page in pdf_reader.pages)
    assert "qualified healthcare professional" in pdf_text
    assert "Follow-up history" in pdf_text
    assert "Prediction availability: Prediction saved." in pdf_text
    assert "Model: resnet18" in pdf_text
    assert "Prediction warning: Experimental model scores are uncalibrated" in pdf_text
    assert "Patient observed" in pdf_text
    assert "color change." in pdf_text
    assert "NEV" in pdf_text
    assert pdf_response.headers["cache-control"] == "private, no-store"


def test_pending_failed_and_legacy_reports_are_explicit_and_consistent(
    client, db_session
):
    patient = create_user(db_session, "report-states@example.com", "patient")
    headers = auth_header(client, patient.email)
    records = [
        _create_report_record(
            db_session, patient, status="pending", summary="Analysis is pending."
        ),
        _create_report_record(
            db_session,
            patient,
            status="failed",
            summary="Analysis failed: configured classifier checkpoint is unavailable.",
        ),
        _create_report_record(
            db_session,
            patient,
            status="completed",
            summary="Prediction unavailable - model not trained",
            label="BCC",
        ),
    ]

    pending_case, _pending_image, pending = records[0]
    failed_case, _failed_image, failed = records[1]
    legacy_case, _legacy_image, legacy = records[2]
    expectations = [
        (pending_case, pending, "pending", "analysis is pending"),
        (failed_case, failed, "failed", "checkpoint is unavailable"),
        (legacy_case, legacy, "completed", "Prediction saved."),
    ]
    for case, record, expected_status, expected_message in expectations:
        base_url = f"/cases/{case.id}/analyses/{record.id}/report"
        json_report = client.get(base_url, headers=headers).json()
        csv_response = client.get(base_url, headers=headers, params={"format": "csv"})
        csv_row = next(csv.DictReader(io.StringIO(csv_response.text)))
        pdf_response = client.get(base_url, headers=headers, params={"format": "pdf"})

        assert json_report["analysis_status"] == expected_status
        assert expected_message.lower() in json_report["prediction_availability"].lower()
        assert csv_row["analysis_status"] == expected_status
        assert csv_row["prediction_availability"] == json_report["prediction_availability"]
        pdf_text, _reader = _pdf_text(pdf_response.content)
        assert json_report["prediction_availability"] in pdf_text
        assert pdf_response.status_code == 200

    legacy_report = client.get(
        f"/cases/{legacy_case.id}/analyses/{legacy.id}/report", headers=headers
    ).json()
    assert legacy_report["confidence_score"] == "Not Available"
    assert legacy_report["top_predictions"] == "Not Available"
    assert legacy_report["model_name"] == "Not Available"


def test_report_marks_missing_gradcam_artifact_unavailable(
    client, db_session, tmp_path, monkeypatch
):
    from app.core import storage

    patient = create_user(db_session, "report-no-gradcam@example.com", "patient")
    case, _image, record = _create_report_record(
        db_session,
        patient,
        status="completed",
        summary="Saved analysis.",
        label="BCC",
        payload={
            "model_name": "resnet18",
            "top_predictions": [{"class": "BCC", "probability": 0.7}],
            "explainability_artifact_key": "e" * 32,
        },
    )
    prediction_dir = tmp_path / "empty-predictions"
    prediction_dir.mkdir()
    monkeypatch.setattr(storage, "PREDICTION_DIR", prediction_dir)
    headers = auth_header(client, patient.email)
    base_url = f"/cases/{case.id}/analyses/{record.id}/report"

    report = client.get(base_url, headers=headers).json()
    csv_row = next(
        csv.DictReader(
            io.StringIO(client.get(base_url, headers=headers, params={"format": "csv"}).text)
        )
    )
    pdf = client.get(base_url, headers=headers, params={"format": "pdf"})

    assert report["explainability"]["available"] is False
    assert "unavailable" in report["explainability"]["description"].lower()
    assert "artifact_endpoint" not in report["explainability"]
    assert csv_row["explainability_available"] == "False"
    assert csv_row["explainability_artifact_endpoint"] == "Not Available"
    pdf_text, _reader = _pdf_text(pdf.content)
    assert "The saved Grad-CAM artifact is unavailable." in pdf_text


def test_report_access_requires_case_authorization_and_saved_analysis(client, db_session):
    owner = create_user(db_session, "report-owner2@example.com", "patient")
    other = create_user(db_session, "report-other@example.com", "patient")
    researcher = create_user(db_session, "report-researcher@example.com", "researcher")
    owner_headers = auth_header(client, owner.email)
    case_id = client.post("/cases", headers=owner_headers, json={}).json()["id"]
    upload = client.post(
        f"/cases/{case_id}/images",
        headers=owner_headers,
        files={"file": ("report-access.png", png_bytes(), "image/png")},
    )
    assert upload.status_code == 201
    analysis_id = client.get(f"/cases/{case_id}/analyses", headers=owner_headers).json()[0]["id"]
    url = f"/cases/{case_id}/analyses/{analysis_id}/report"

    assert client.get(url, headers=auth_header(client, other.email)).status_code == 403
    assert client.get(url, headers=auth_header(client, researcher.email)).status_code == 403
    assert client.get(f"/cases/{case_id}/analyses/999999/report", headers=owner_headers).status_code == 404
    assert client.get(url, headers=owner_headers, params={"format": "xml"}).status_code == 422


def test_report_generation_functions_without_http_client(db_session, tmp_path, monkeypatch):
    import json

    import pytest
    from fastapi import HTTPException

    from app.core import storage
    from app.models.user import User
    from app.routers.cases import export_case_analysis_report

    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    artifact_key = "b" * 32
    (prediction_dir / f"{artifact_key}.png").write_bytes(png_bytes())
    monkeypatch.setattr(storage, "PREDICTION_DIR", prediction_dir)

    patient = create_user(db_session, "report-direct-owner@example.com", "patient")
    case = Case(patient_id=patient.id, body_location="Forearm")
    db_session.add(case)
    db_session.flush()
    image = CaseImage(
        case_id=case.id,
        original_filename="source.png",
        processed_filename="canonical.png",
        processed_image_url="/processed-images/canonical.png",
        original_width=320,
        original_height=320,
        image_source="upload",
    )
    db_session.add(image)
    db_session.flush()
    analysis = AnalysisRecord(
        case_id=case.id,
        image_id=image.id,
        status="completed",
        model_version="saved-model-v1",
        prediction_label="BCC",
        prediction_confidence=0.72,
        prediction_payload={
            "top_predictions": [{"class": "BCC", "probability": 0.72}],
            "explainability_artifact_key": artifact_key,
        },
        summary="Saved experimental analysis.",
    )
    db_session.add(analysis)
    db_session.commit()

    json_response = export_case_analysis_report(case.id, analysis.id, "json", db_session, patient)
    report = json.loads(json_response.body)
    assert report["case_id"] == case.id
    assert report["predicted_condition"] == "BCC"
    assert report["explainability"]["available"] is True
    assert json_response.headers["cache-control"] == "private, no-store"

    csv_response = export_case_analysis_report(case.id, analysis.id, "csv", db_session, patient)
    csv_text = csv_response.body.decode("utf-8")
    assert "predicted_condition" in csv_text
    assert "BCC" in csv_text

    pdf_response = export_case_analysis_report(case.id, analysis.id, "pdf", db_session, patient)
    _text, reader = _pdf_text(pdf_response.body)
    assert any(page.images for page in reader.pages)
    pdf_text, _reader = _pdf_text(pdf_response.body)
    assert "qualified healthcare professional" in pdf_text

    researcher = User(role="researcher", full_name="Researcher", email="report-direct-researcher@example.com", hashed_password="unused")
    with pytest.raises(HTTPException) as denied:
        export_case_analysis_report(case.id, analysis.id, "json", db_session, researcher)
    assert denied.value.status_code == 403


def test_pdf_report_paginates_instead_of_dropping_saved_values():
    from app.routers.cases import _simple_pdf

    report_lines = ["DermAI Analysis Report"] + [f"Saved follow-up note {index}" for index in range(70)]
    report = _simple_pdf(report_lines)

    assert report.startswith(b"%PDF-")
    assert b"/Count 2" in report
    assert b"Saved follow-up note 69" in report

