from tests.conftest import auth_header, create_user, png_bytes


def test_saved_case_prediction_cache_is_invalidated_when_model_version_changes():
    from types import SimpleNamespace
    from app.routers.cases import _prediction_artifact_key, _saved_prediction_matches_model

    saved = SimpleNamespace(model_version="experiment-a:baseline_cnn:run-a")
    assert _saved_prediction_matches_model(saved, {"model_version": "experiment-a:baseline_cnn:run-a"})
    assert not _saved_prediction_matches_model(saved, {"model_version": "experiment-b:baseline_cnn:run-b"})
    assert not _saved_prediction_matches_model(saved, {})

    latest_without_explanation = SimpleNamespace(prediction_payload={"predicted_class": "MEL"})
    older_with_explanation = SimpleNamespace(
        prediction_payload={"explainability_artifact_key": "a" * 32}
    )
    assert _prediction_artifact_key(latest_without_explanation) is None
    assert _prediction_artifact_key(older_with_explanation) == "a" * 32


def test_failed_case_gradcam_write_removes_partial_artifact(monkeypatch, tmp_path):
    from pathlib import Path
    from types import SimpleNamespace
    from app.core import storage
    from app.routers import cases
    from backend.ml import inference

    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    monkeypatch.setattr(storage, "PREDICTION_DIR", prediction_dir)
    monkeypatch.setattr(cases, "uuid4", lambda: SimpleNamespace(hex="b" * 32))
    monkeypatch.setattr(inference, "grad_cam_image_bytes", lambda *_args: (b"synthetic-png", "BCC"))
    original_write_bytes = Path.write_bytes

    def partial_write_then_fail(path, content):
        if path.parent == prediction_dir:
            original_write_bytes(path, b"partial")
            raise OSError("synthetic disk failure")
        return original_write_bytes(path, content)

    monkeypatch.setattr(Path, "write_bytes", partial_write_then_fail)
    prediction = {}
    cases._add_case_explanation(prediction, b"synthetic-image-bytes", object(), 1, 2)

    assert list(prediction_dir.iterdir()) == []
    assert prediction["explainability_image_url"] is None
    assert "could not be generated" in prediction["explainability_warning"]


def test_failed_standalone_gradcam_write_removes_partial_artifact(monkeypatch, tmp_path):
    from pathlib import Path
    from types import SimpleNamespace
    from app.core import storage
    from app.routers import images
    from backend.ml import inference

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    monkeypatch.setattr(storage, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(images, "uuid4", lambda: SimpleNamespace(hex="c" * 32))
    monkeypatch.setattr(inference, "grad_cam_image_bytes", lambda *_args: (b"synthetic-png", "BCC"))
    original_write_bytes = Path.write_bytes

    def partial_write_then_fail(path, content):
        if path.parent == processed_dir:
            original_write_bytes(path, b"partial")
            raise OSError("synthetic disk failure")
        return original_write_bytes(path, content)

    monkeypatch.setattr(Path, "write_bytes", partial_write_then_fail)
    prediction = {}
    images._add_optional_explanation(prediction, b"synthetic-image-bytes", object())

    assert list(processed_dir.iterdir()) == []
    assert prediction["explainability_image_url"] is None


def test_unauthenticated_case_list_is_rejected(client):
    response = client.get("/cases")
    assert response.status_code == 401


def test_register_and_patient_can_create_and_list_own_case(client):
    register = client.post(
        "/auth/register",
        json={
            "full_name": "Ada Patient",
            "email": "ada@example.com",
            "password": "password12",
        },
    )
    assert register.status_code == 201
    assert register.json()["role"] == "patient"

    headers = auth_header(client, "ada@example.com")
    created = client.post(
        "/cases",
        headers=headers,
        json={
            "body_location": "left forearm",
            "image_source": "upload",
            "patient_notes": "Appeared last week",
        },
    )
    assert created.status_code == 201
    body = created.json()
    assert body["analysis_status"] == "pending"
    assert body["prediction_result"] is None
    assert body["model_version"] is None
    assert body["analyses"] == []

    listed = client.get("/cases", headers=headers)
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["items"][0]["id"] == body["id"]


def test_patient_cannot_view_another_patient_case(client, db_session):
    owner = create_user(db_session, "owner@example.com", "patient")
    stranger = create_user(db_session, "stranger@example.com", "patient")
    owner_headers = auth_header(client, owner.email)
    other_headers = auth_header(client, stranger.email)

    created = client.post(
        "/cases",
        headers=owner_headers,
        json={"body_location": "scalp"},
    )
    case_id = created.json()["id"]

    response = client.get(f"/cases/{case_id}", headers=other_headers)
    assert response.status_code == 403


def test_invalid_case_payload_is_rejected(client, db_session):
    patient = create_user(db_session, "valid@example.com", "patient")
    headers = auth_header(client, patient.email)
    response = client.post(
        "/cases",
        headers=headers,
        json={"image_source": "satellite"},
    )
    assert response.status_code == 422


def test_clinician_cannot_access_unassigned_case(client, db_session):
    patient = create_user(db_session, "p1@example.com", "patient")
    clinician = create_user(db_session, "c1@example.com", "clinician")
    patient_headers = auth_header(client, patient.email)
    clinician_headers = auth_header(client, clinician.email)

    created = client.post("/cases", headers=patient_headers, json={})
    case_id = created.json()["id"]

    denied = client.get(f"/cases/{case_id}", headers=clinician_headers)
    assert denied.status_code == 403

    listed = client.get("/cases", headers=clinician_headers)
    assert listed.status_code == 200
    assert listed.json()["total"] == 0


def test_admin_can_assign_clinician_and_clinician_can_review(client, db_session):
    patient = create_user(db_session, "p2@example.com", "patient")
    clinician = create_user(db_session, "c2@example.com", "clinician")
    admin = create_user(db_session, "admin@example.com", "administrator")

    patient_headers = auth_header(client, patient.email)
    clinician_headers = auth_header(client, clinician.email)
    admin_headers = auth_header(client, admin.email)

    created = client.post(
        "/cases",
        headers=patient_headers,
        json={"patient_notes": "itchy patch"},
    )
    case_id = created.json()["id"]

    assigned = client.post(
        f"/cases/{case_id}/assignments",
        headers=admin_headers,
        json={"clinician_id": clinician.id},
    )
    assert assigned.status_code == 201

    clinician_notifications = client.get("/notifications", headers=clinician_headers)
    assert clinician_notifications.status_code == 200
    assigned_notice = next(item for item in clinician_notifications.json() if item["event_type"] == "clinician_assigned")
    assert assigned_notice["title"] == "Case assigned"
    assert assigned_notice["severity"] == "priority"
    assert assigned_notice["case_id"] == case_id
    assert client.patch(f"/notifications/{assigned_notice['id']}/read", headers=clinician_headers).status_code == 200
    assert client.get("/notifications", headers=admin_headers).status_code == 200

    detail = client.get(f"/cases/{case_id}", headers=clinician_headers)
    assert detail.status_code == 200
    assert detail.json()["patient_notes"] == "itchy patch"
    assert detail.json()["patient_id"] == patient.id

    note = client.post(
        f"/cases/{case_id}/notes",
        headers=clinician_headers,
        json={"content": "Recommend follow-up."},
    )
    assert note.status_code == 201
    assert note.json()["note_kind"] == "clinical"


def test_case_follow_up_is_private_idempotent_chronological_and_status_controlled(client, db_session):
    from app.models.audit import AuditLog
    from app.models.follow_up import CaseFollowUp
    from app.models.notification import Notification

    patient = create_user(db_session, "follow-up-owner@example.com", "patient")
    other_patient = create_user(db_session, "follow-up-other@example.com", "patient")
    clinician = create_user(db_session, "follow-up-clinician@example.com", "clinician")
    admin = create_user(db_session, "follow-up-admin@example.com", "administrator")
    patient_headers = auth_header(client, patient.email)
    other_headers = auth_header(client, other_patient.email)
    clinician_headers = auth_header(client, clinician.email)
    admin_headers = auth_header(client, admin.email)

    case_id = client.post("/cases", headers=patient_headers, json={}).json()["id"]
    assigned = client.post(
        f"/cases/{case_id}/assignments",
        headers=admin_headers,
        json={"clinician_id": clinician.id},
    )
    assert assigned.status_code == 201

    payload = {
        "request_id": "00000000-0000-4000-8000-000000000001",
        "due_at": "2026-12-04T09:30:00+05:30",
        "plan": "Review the submitted image with the care team.",
    }
    created = client.post(f"/cases/{case_id}/follow-ups", headers=clinician_headers, json=payload)
    assert created.status_code == 201
    replay = client.post(f"/cases/{case_id}/follow-ups", headers=clinician_headers, json=payload)
    assert replay.status_code == 201
    assert replay.json()["id"] == created.json()["id"]
    second = client.post(f"/cases/{case_id}/follow-ups", headers=clinician_headers, json={
        "request_id": "00000000-0000-4000-8000-000000000003",
        "plan": "Send the patient the appointment details.",
    })
    assert second.status_code == 201
    assert db_session.query(CaseFollowUp).filter_by(case_id=case_id).count() == 2

    inbox = client.get("/notifications", headers=patient_headers)
    assert inbox.status_code == 200
    assert len(inbox.json()) == 2
    assert {item["event_type"] for item in inbox.json()} == {"follow_up_created"}
    assert all(item["case_id"] == case_id and item["read_at"] is None for item in inbox.json())
    assert db_session.query(Notification).filter_by(recipient_id=patient.id).count() == 2
    assert client.get("/notifications", headers=other_headers).json() == []
    assert client.get("/notifications", headers=clinician_headers).status_code == 200
    assert client.get("/notifications", headers=admin_headers).status_code == 200

    patient_detail = client.get(f"/cases/{case_id}", headers=patient_headers)
    assert patient_detail.status_code == 200
    assert [item["id"] for item in patient_detail.json()["follow_ups"]] == [created.json()["id"], second.json()["id"]]
    assert patient_detail.json()["follow_ups"][0]["plan"] == payload["plan"]
    assert client.post(f"/cases/{case_id}/follow-ups", headers=patient_headers, json=payload).status_code == 403
    assert client.get(f"/cases/{case_id}", headers=other_headers).status_code == 403

    updated = client.patch(
        f"/cases/{case_id}/follow-ups/{created.json()['id']}",
        headers=clinician_headers,
        json={"status": "completed"},
    )
    assert updated.status_code == 200
    assert updated.json()["status"] == "completed"
    inbox = client.get("/notifications", headers=patient_headers)
    assert len(inbox.json()) == 3
    status_event = next(item for item in inbox.json() if item["event_type"] == "follow_up_status_changed")
    assert status_event["status"] == "completed"
    marked = client.patch(f"/notifications/{status_event['id']}/read", headers=patient_headers)
    assert marked.status_code == 200
    assert marked.json()["read_at"] is not None
    assert client.patch(f"/notifications/{status_event['id']}/read", headers=patient_headers).json()["read_at"] is not None
    assert client.patch(f"/notifications/{status_event['id']}/read", headers=other_headers).status_code == 404
    assert client.patch(
        f"/cases/{case_id}/follow-ups/{created.json()['id']}",
        headers=patient_headers,
        json={"status": "cancelled"},
    ).status_code == 403
    actions = db_session.query(AuditLog.action).filter(
        AuditLog.resource_type == "case",
        AuditLog.resource_id == str(case_id),
    ).all()
    assert [item[0] for item in actions].count("case.follow_up.create") == 2
    assert [item[0] for item in actions].count("case.follow_up.status") == 1


def test_follow_up_validation_rejects_blank_plan_and_timezone_free_due_date(client, db_session):
    patient = create_user(db_session, "invalid-follow-up@example.com", "patient")
    headers = auth_header(client, patient.email)
    case_id = client.post(f"/cases", headers=headers, json={}).json()["id"]
    payload = {"request_id": "00000000-0000-4000-8000-000000000002", "plan": "   "}
    assert client.post(f"/cases/{case_id}/follow-ups", headers=headers, json=payload).status_code == 422
    payload["plan"] = "Review again"
    payload["due_at"] = "2026-12-04T09:30:00"
    assert client.post(f"/cases/{case_id}/follow-ups", headers=headers, json=payload).status_code == 422


def test_researcher_gets_deidentified_data_only(client, db_session):
    patient = create_user(db_session, "hidden@example.com", "patient")
    researcher = create_user(db_session, "research@example.com", "researcher")
    patient_headers = auth_header(client, patient.email)
    research_headers = auth_header(client, researcher.email)

    client.post(
        "/cases",
        headers=patient_headers,
        json={"patient_notes": "private symptom"},
    )

    forbidden = client.get("/cases", headers=research_headers)
    assert forbidden.status_code == 403

    research = client.get("/research/cases", headers=research_headers)
    assert research.status_code == 200
    payload = research.json()["items"][0]
    assert "patient_notes" not in payload
    assert "email" not in payload
    assert "patient_id" not in payload
    assert "private symptom" not in str(payload)


def test_data_scientist_cannot_read_identifiable_cases(client, db_session):
    ds = create_user(db_session, "ml@example.com", "data_scientist")
    headers = auth_header(client, ds.email)

    forbidden = client.get("/cases", headers=headers)
    assert forbidden.status_code == 403

    allowed = client.get("/ml/analyses", headers=headers)
    assert allowed.status_code == 200
    assert client.get("/notifications", headers=headers).status_code == 200
    assert client.get("/notifications", headers=headers).json() == []


def test_researcher_notification_inbox_does_not_expose_case_events(client, db_session):
    researcher = create_user(db_session, "research-notices@example.com", "researcher")
    headers = auth_header(client, researcher.email)

    inbox = client.get("/notifications", headers=headers)

    assert inbox.status_code == 200
    assert inbox.json() == []


def test_case_image_upload_and_analysis_history(client, db_session):
    patient = create_user(db_session, "img@example.com", "patient")
    headers = auth_header(client, patient.email)
    created = client.post("/cases", headers=headers, json={})
    case_id = created.json()["id"]

    upload = client.post(
        f"/cases/{case_id}/images",
        headers=headers,
        files={"file": ("lesion.png", png_bytes(), "image/png")},
        data={"image_source": "camera", "processing_options": '{"contrast": 0.5}'},
    )
    assert upload.status_code == 201
    assert "processed_image_url" in upload.json()
    assert upload.json()["analysis_status"] == "pending"
    quality = upload.json()["quality_assessment"]
    assert {"resolution", "brightness", "glare", "contrast", "blur"} == set(quality["checks"])
    assert "issues" in quality
    assert upload.json()["case_id"] == case_id
    assert upload.json()["original_retained"] is True
    assert quality["processing_metadata"]["options"]["contrast"] == 0.5
    assert quality["processing_metadata"]["canonical_image_url"].startswith("/images/assets/")
    assert upload.json()["canonical_processed_image_url"].startswith("/images/assets/")
    assert quality["processing_metadata"]["display_image_url"].startswith("/images/assets/")
    if quality["quality_category"]["category"] == "Poor":
        notices = client.get("/notifications", headers=headers)
        assert notices.status_code == 200
        assert [item["event_type"] for item in notices.json()] == ["poor_image_quality"]

    detail = client.get(f"/cases/{case_id}", headers=headers)
    assert detail.status_code == 200
    saved_quality = detail.json()["images"][0]["quality_assessment"]
    assert saved_quality["processing_metadata"]["options"]["contrast"] == 0.5
    assert saved_quality["processing_metadata"]["canonical_image_url"].startswith("/images/assets/")

    second_upload = client.post(
        f"/cases/{case_id}/images",
        headers=headers,
        files={"file": ("lesion-second.png", png_bytes(color=(120, 90, 70)), "image/png")},
    )
    assert second_upload.status_code == 201

    history = client.get(f"/cases/{case_id}/analyses", headers=headers)
    assert history.status_code == 200
    assert len(history.json()) == 2
    assert {item["image_id"] for item in history.json()} == {
        upload.json()["image_id"], second_upload.json()["image_id"]
    }
    assert all(item["status"] == "pending" for item in history.json())
    assert all(item["prediction_label"] is None for item in history.json())

    compare = client.get(
        f"/cases/{case_id}/analyses/compare",
        headers=headers,
        params={
            "left_id": history.json()[0]["id"],
            "right_id": history.json()[1]["id"],
        },
    )
    assert compare.status_code == 200
    assert compare.json()["comparison"]["predictions_available"] is False


def test_case_detail_exposes_original_image_only_as_scoped_signed_media(client, db_session):
    patient = create_user(db_session, "original-image-owner@example.com", "patient")
    other = create_user(db_session, "original-image-other@example.com", "patient")
    headers = auth_header(client, patient.email)
    case_id = client.post("/cases", headers=headers, json={}).json()["id"]
    original = png_bytes(color=(11, 22, 33))
    uploaded = client.post(
        f"/cases/{case_id}/images",
        headers=headers,
        files={
            "file": ("crop.png", png_bytes(color=(90, 80, 70)), "image/png"),
            "original_file": ("source.png", original, "image/png"),
        },
    )
    assert uploaded.status_code == 201, uploaded.text

    detail = client.get(f"/cases/{case_id}", headers=headers).json()
    original_url = detail["images"][0]["original_image_url"]
    assert original_url.startswith("/images/assets/")
    asset = client.get(original_url)
    assert asset.status_code == 200
    assert asset.content == original
    assert client.get(f"/cases/{case_id}", headers=auth_header(client, other.email)).status_code == 403


def test_case_image_prediction_persists_once_and_obeys_case_ownership(
    client, db_session, monkeypatch, tmp_path
):
    from backend.ml import inference
    from app.models.analysis import AnalysisRecord
    from app.core.security import create_access_token
    from app.models.patient import PatientProfile
    from app.models.user import User
    from sqlalchemy import select


    def patient_headers(email):
        patient = User(full_name="Test Patient", email=email, hashed_password="unused",
                       role="patient", is_active=True)
        db_session.add(patient)
        db_session.flush()
        db_session.add(PatientProfile(user_id=patient.id))
        db_session.commit()
        return {"Authorization": f"Bearer {create_access_token(patient.id)}"}

    headers = patient_headers("predict-case@example.com")
    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    checkpoint = tmp_path / "selected-model.pt"
    checkpoint.write_bytes(b"test-checkpoint")
    monkeypatch.setenv("DERMAI_MODEL_PATH", str(checkpoint))
    loaded_paths = []
    monkeypatch.setattr(
        "app.routers.images._load_inference_model",
        lambda path: (loaded_paths.append(path) or (None, None, None, None, {"model_version": "resnet18_run2"})),
    )
    monkeypatch.setattr("app.core.storage.PREDICTION_DIR", prediction_dir)
    case_id = client.post("/cases", headers=headers, json={}).json()["id"]
    upload = client.post(
        f"/cases/{case_id}/images", headers=headers,
        files={"file": ("lesion.png", png_bytes(), "image/png")},
    )
    image_id = upload.json()["image_id"]
    expected = {
        "predicted_class": "BCC", "score": 0.72,
        "top_predictions": [
            {"class": "BCC", "probability": 0.72, "score_percent": 72.0},
            {"class": "MEL", "probability": 0.18, "score_percent": 18.0},
            {"class": "NEV", "probability": 0.10, "score_percent": 10.0},
        ],
        "model_version": "resnet18_run2",
        "warning": "Experimental; not a diagnosis.",
    }
    artifact_key = "a" * 32

    def save_test_explanation(prediction, _image_bytes, _loaded, case_id, image_id):
        (prediction_dir / f"{artifact_key}.png").write_bytes(png_bytes())
        prediction["explainability_image_url"] = f"/cases/{case_id}/images/{image_id}/prediction-artifact"
        prediction["explainability_artifact_key"] = artifact_key

    monkeypatch.setattr("app.routers.cases._add_case_explanation", save_test_explanation)
    monkeypatch.setattr(inference, "predict_image_bytes", lambda *_args, **_kwargs: dict(expected))

    response = client.post(f"/cases/{case_id}/images/{image_id}/predict", headers=headers)
    assert response.status_code == 200, response.text
    assert loaded_paths == [str(checkpoint.resolve())]
    assert response.json()["predicted_class"] == "BCC"
    inbox = client.get("/notifications", headers=headers)
    completed_events = [item for item in inbox.json() if item["event_type"] == "analysis_completed"]
    assert len(completed_events) == 1
    assert completed_events[0]["status"] == "informational"
    marked = client.patch(f"/notifications/{completed_events[0]['id']}/read", headers=headers)
    assert marked.status_code == 200
    assert marked.json()["read_at"] is not None
    assert client.patch(
        f"/notifications/{completed_events[0]['id']}/read",
        headers=patient_headers("other-inbox-reader@example.com"),
    ).status_code == 404
    detail = client.get(f"/cases/{case_id}", headers=headers).json()
    saved = [row for row in detail["analyses"] if row["image_id"] == image_id]
    assert len(saved) == 1
    assert saved[0]["prediction_payload"]["top_predictions"] == expected["top_predictions"]
    assert saved[0]["prediction_payload"]["explainability_image_url"] == (
        f"/cases/{case_id}/images/{image_id}/analyses/{saved[0]['id']}/prediction-artifact"
    )
    assert detail["prediction_result"] == "BCC"
    assert detail["images"][0]["id"] == image_id
    artifact = client.get(
        f"/cases/{case_id}/images/{image_id}/prediction-artifact", headers=headers
    )
    assert artifact.status_code == 200
    assert artifact.headers["cache-control"] == "private, no-store"
    listing = client.get("/cases", headers=headers).json()["items"][0]
    assert listing["latest_image_id"] == image_id
    assert listing["latest_prediction"]["predicted_class"] == "BCC"

    # Reopening/repeating the request reuses the saved analysis row.
    again = client.post(f"/cases/{case_id}/images/{image_id}/predict", headers=headers)
    assert again.status_code == 200
    assert len(db_session.scalars(select(AnalysisRecord).where(
        AnalysisRecord.case_id == case_id,
        AnalysisRecord.image_id == image_id,
        AnalysisRecord.prediction_label.is_not(None),
    )).all()) == 1
    assert len([item for item in client.get("/notifications", headers=headers).json() if item["event_type"] == "analysis_completed"]) == 1

    forbidden = client.post(
        f"/cases/{case_id}/images/{image_id}/predict",
        headers=patient_headers("other-predict-case@example.com"),
    )
    assert forbidden.status_code == 403
    forbidden_artifact = client.get(
        f"/cases/{case_id}/images/{image_id}/prediction-artifact",
        headers=patient_headers("unauthorized-prediction-view@example.com"),
    )
    assert forbidden_artifact.status_code == 403


def test_unauthenticated_image_upload_is_rejected(client):
    response = client.post(
        "/images/upload",
        files={"file": ("demo.png", png_bytes(), "image/png")},
    )
    assert response.status_code == 401


def test_authenticated_sandbox_image_upload_works(client, db_session):
    patient = create_user(db_session, "sandbox@example.com", "patient")
    headers = auth_header(client, patient.email)
    response = client.post(
        "/images/upload",
        headers=headers,
        files={"file": ("demo.png", png_bytes(), "image/png")},
        data={"processing_options": '{"sharpening": 0.25}'},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["processed_dimensions"] == {"width": 512, "height": 512}
    assert body["original_retained"] is True
    assert body["preprocessing"]["stored_image_size"] == [512, 512]
    assert body["preprocessing"]["model_input_size"] == [224, 224]
    assert "quality_assessment" in body
    assert body["preprocessing"]["image_processing"]["options"]["sharpening"] == 0.25


def test_admin_role_change_is_audited(client, db_session):
    admin = create_user(db_session, "ops@example.com", "administrator")
    user = create_user(db_session, "promo@example.com", "patient")
    headers = auth_header(client, admin.email)

    updated = client.patch(
        f"/admin/users/{user.id}/role",
        headers=headers,
        json={"role": "clinician"},
    )
    assert updated.status_code == 200
    assert updated.json()["role"] == "clinician"

    logs = client.get("/admin/audit-logs", headers=headers)
    assert logs.status_code == 200
    actions = [item["action"] for item in logs.json()["items"]]
    assert "user.role_change" in actions


def test_patient_cannot_manage_users(client, db_session):
    patient = create_user(db_session, "nopower@example.com", "patient")
    headers = auth_header(client, patient.email)
    response = client.get("/admin/users", headers=headers)
    assert response.status_code == 403


def test_admin_cannot_grant_administrator_role(client, db_session):
    admin = create_user(db_session, "ops2@example.com", "administrator")
    user = create_user(db_session, "stay@example.com", "patient")
    headers = auth_header(client, admin.email)

    updated = client.patch(
        f"/admin/users/{user.id}/role",
        headers=headers,
        json={"role": "administrator"},
    )
    assert updated.status_code == 422


def test_admin_case_detail_omits_clinical_content(client, db_session):
    patient = create_user(db_session, "p-admin@example.com", "patient")
    admin = create_user(db_session, "ops-view@example.com", "administrator")
    patient_headers = auth_header(client, patient.email)
    admin_headers = auth_header(client, admin.email)

    created = client.post(
        "/cases",
        headers=patient_headers,
        json={"patient_notes": "private clinical text"},
    )
    case_id = created.json()["id"]

    detail = client.get(f"/cases/{case_id}", headers=admin_headers)
    assert detail.status_code == 200
    body = detail.json()
    assert body["patient_notes"] is None
    assert body["notes"] == []
    assert body["images"] == []
    assert body["analyses"] == []
    assert "private clinical text" not in str(body)


def test_rejected_image_formats_and_tiny_resolution(client, db_session):
    patient = create_user(db_session, "badimg@example.com", "patient")
    headers = auth_header(client, patient.email)
    created = client.post("/cases", headers=headers, json={})
    case_id = created.json()["id"]

    gif = client.post(
        f"/cases/{case_id}/images",
        headers=headers,
        files={"file": ("lesion.gif", b"GIF89a-not-valid", "image/gif")},
    )
    assert gif.status_code == 415

    tiny = client.post(
        f"/cases/{case_id}/images",
        headers=headers,
        files={"file": ("tiny.png", png_bytes(width=16, height=16), "image/png")},
    )
    assert tiny.status_code == 400

    corrupt = client.post(
        f"/cases/{case_id}/images",
        headers=headers,
        files={"file": ("bad.png", b"not-an-image", "image/png")},
    )
    assert corrupt.status_code == 400


def test_researcher_cannot_open_identifiable_case(client, db_session):
    patient = create_user(db_session, "r-own@example.com", "patient")
    researcher = create_user(db_session, "r-view@example.com", "researcher")
    created = client.post(
        "/cases",
        headers=auth_header(client, patient.email),
        json={"patient_notes": "secret"},
    )
    case_id = created.json()["id"]
    response = client.get(
        f"/cases/{case_id}",
        headers=auth_header(client, researcher.email),
    )
    assert response.status_code == 403
def test_standalone_prediction_supports_configurable_top_n(
    client, db_session, monkeypatch, tmp_path
):


    patient = create_user(db_session, "top-n@example.com", "patient")
    headers = auth_header(client, patient.email)

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(exist_ok=True)
    (processed_dir / "canonical.png").write_bytes(png_bytes())

    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"test-checkpoint")

    monkeypatch.setenv("DERMAI_MODEL_PATH", str(checkpoint))
    monkeypatch.setattr("app.routers.images.storage.PROCESSED_DIR", processed_dir)
    loaded_paths = []
    monkeypatch.setattr(
        "app.routers.images._load_inference_model",
        lambda path: (loaded_paths.append(path) or object()),
    )

    monkeypatch.setattr(
        "app.routers.images.preprocess_upload",
        lambda *_args: {
            "canonical_processed_image_url": "/processed-images/canonical.png",
            "quality_assessment": {},
            "preprocessing": {},
        },
    )
    monkeypatch.setattr("app.routers.images._add_optional_explanation", lambda *_args: None)

    classes = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]

    def fake_prediction(_image_bytes, _loaded, top_n=3):
        predictions = [
            {"class": name, "probability": 0.5 - index * 0.05,
             "score_percent": (0.5 - index * 0.05) * 100}
            for index, name in enumerate(classes[:top_n])
        ]
        return {
            "predicted_class": predictions[0]["class"],
            "score": predictions[0]["probability"],
            "top_predictions": predictions,
            "model_version": "test-model",
            "warning": "Test only; not a diagnosis.",
        }

    monkeypatch.setattr("backend.ml.inference.predict_image_bytes", fake_prediction)

    default_response = client.post(
        "/images/predict",
        headers=headers,
        files={"file": ("demo.png", png_bytes(), "image/png")},
    )
    assert default_response.status_code == 200, default_response.text
    assert loaded_paths == [str(checkpoint.resolve())]
    assert len(default_response.json()["top_predictions"]) == 3

    for top_n in (1, 3, 6):
        custom_response = client.post(
            f"/images/predict?top_n={top_n}",
            headers=headers,
            files={"file": ("demo.png", png_bytes(), "image/png")},
        )
        assert custom_response.status_code == 200, custom_response.text
        predictions = custom_response.json()["top_predictions"]
        assert len(predictions) == top_n
        assert [item["probability"] for item in predictions] == sorted(
            (item["probability"] for item in predictions), reverse=True
        )

    for invalid_value in (0, 7):
        invalid_response = client.post(
            f"/images/predict?top_n={invalid_value}",
            headers=headers,
            files={"file": ("demo.png", png_bytes(), "image/png")},
        )
        assert invalid_response.status_code == 422
