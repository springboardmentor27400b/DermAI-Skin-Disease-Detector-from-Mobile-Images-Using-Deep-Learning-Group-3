from datetime import datetime, timezone

from app.models.analysis import AnalysisRecord
from app.models.audit import AuditLog
from app.models.case import Case, CaseAssignment
from tests.conftest import auth_header, create_user


def _case(db_session, patient, *, status="completed", created_at=None, location="arm"):
    case = Case(
        patient_id=patient.id,
        body_location=location,
        image_source="upload",
        analysis_status=status,
        created_at=created_at or datetime.now(timezone.utc),
        updated_at=created_at or datetime.now(timezone.utc),
    )
    db_session.add(case)
    db_session.flush()
    return case


def _analysis(db_session, case, label, score, *, created_at=None, model="test-model"):
    record = AnalysisRecord(
        case_id=case.id,
        status="completed",
        model_version=model,
        prediction_label=label,
        prediction_confidence=score,
        prediction_payload={"top_predictions": [{"class": label, "score": score}]},
        summary="Saved research result.",
        created_at=created_at or datetime.now(timezone.utc),
    )
    db_session.add(record)
    db_session.commit()
    return record


def test_patient_dashboard_is_owned_and_date_filtered(client, db_session):
    owner = create_user(db_session, "dashboard-owner@example.com", "patient")
    other = create_user(db_session, "dashboard-other@example.com", "patient")
    current = datetime(2026, 11, 25, 10, tzinfo=timezone.utc)
    old = datetime(2026, 10, 1, 10, tzinfo=timezone.utc)
    own_case = _case(db_session, owner, created_at=current, location="forearm")
    other_case = _case(db_session, other, created_at=current, location="face")
    _analysis(db_session, own_case, "BCC", 0.72, created_at=current)
    _analysis(db_session, other_case, "MEL", 0.91, created_at=current)
    old_case = _case(db_session, owner, created_at=old)
    _analysis(db_session, old_case, "NEV", 0.61, created_at=old)

    response = client.get(
        "/dashboard/summary?start_date=2026-11-25&end_date=2026-11-25",
        headers=auth_header(client, owner.email),
    )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["case_count"] == 1
    assert data["analysis_count"] == 1
    assert [item["prediction_label"] for item in data["recent_analyses"]] == ["BCC"]
    recent = data["recent_analyses"][0]
    assert recent["created_at"].startswith("2026-11-25T10:00:00")
    assert recent["model_version"] == "test-model"
    assert recent["confidence_score"] == 0.72
    assert all(item["case_id"] != other_case.id for item in data["recent_analyses"])


def test_clinician_dashboard_aggregates_assigned_cases_only(client, db_session):
    patient = create_user(db_session, "dashboard-clinical-patient@example.com", "patient")
    other_patient = create_user(db_session, "dashboard-unassigned-patient@example.com", "patient")
    clinician = create_user(db_session, "dashboard-clinician@example.com", "clinician")
    assigned = _case(db_session, patient, status="pending")
    unassigned = _case(db_session, other_patient, status="completed")
    db_session.add(CaseAssignment(case_id=assigned.id, clinician_id=clinician.id, assigned_by_id=clinician.id))
    db_session.commit()
    today = datetime.now(timezone.utc)
    _analysis(db_session, assigned, "BCC", 0.7, created_at=today)
    _analysis(db_session, unassigned, "MEL", 0.9, created_at=today)

    response = client.get("/dashboard/summary", headers=auth_header(client, clinician.email))

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["case_count"] == 1
    assert data["cases_requiring_review"] == 1
    assert data["disease_distribution"] == {"BCC": 1}
    assert data["mean_prediction_score"] == 0.7
    assert all(item["case_id"] == assigned.id for item in data["recent_cases"])


def test_admin_dashboard_returns_aggregate_activity_without_actor_identity(client, db_session):
    admin = create_user(db_session, "dashboard-admin@example.com", "administrator")
    patient = create_user(db_session, "dashboard-admin-patient@example.com", "patient")
    case = _case(db_session, patient)
    _analysis(db_session, case, "NEV", 0.65)
    db_session.add(AuditLog(
        actor_id=patient.id,
        action="case.view",
        resource_type="case",
        resource_id=str(case.id),
    ))
    db_session.commit()

    response = client.get("/dashboard/summary", headers=auth_header(client, admin.email))

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["registered_users"] == 2
    assert data["total_cases"] == 1
    assert data["total_analyses"] == 1
    assert data["prediction_statistics"] == {"NEV": 1}
    assert data["platform_health"]["database"] == "available"
    assert "actor_id" not in data["recent_activity"][0]


def test_dashboard_rejects_reversed_date_range(client, db_session):
    patient = create_user(db_session, "dashboard-date-owner@example.com", "patient")
    response = client.get(
        "/dashboard/summary?start_date=2026-11-26&end_date=2026-11-25",
        headers=auth_header(client, patient.email),
    )
    assert response.status_code == 422
