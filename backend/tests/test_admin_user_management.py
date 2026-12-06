from sqlalchemy import select

from tests.conftest import auth_header, create_user


def test_admin_user_directory_filters_and_paginates_without_password_fields(client, db_session):
    admin = create_user(db_session, "directory-admin@example.com", "administrator")
    create_user(db_session, "directory-patient@example.com", "patient")
    create_user(db_session, "directory-clinician@example.com", "clinician")

    response = client.get(
        "/admin/users/page?skip=0&limit=1&role=clinician&search=directory",
        headers=auth_header(client, admin.email),
    )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["total"] == 1
    assert len(data["items"]) == 1
    assert data["items"][0]["role"] == "clinician"
    assert "hashed_password" not in data["items"][0]
    assert "password" not in data["items"][0]


def test_non_admin_cannot_access_paginated_user_directory(client, db_session):
    patient = create_user(db_session, "directory-access@example.com", "patient")
    response = client.get("/admin/users/page", headers=auth_header(client, patient.email))
    assert response.status_code == 403


def test_admin_can_create_allowed_roles_and_non_admin_cannot(client, db_session):
    from app.models.user import User
    admin = create_user(db_session, "create-directory-admin@example.com", "administrator")
    patient = create_user(db_session, "create-directory-patient@example.com", "patient")
    payload = {
        "full_name": "New Clinician",
        "email": "new-clinician@example.com",
        "password": "temporary-password-123",
        "role": "clinician",
    }
    denied = client.post("/admin/users", json=payload, headers=auth_header(client, patient.email))
    assert denied.status_code == 403
    assert db_session.scalar(select(User).where(User.email == payload["email"])) is None

    created = client.post("/admin/users", json=payload, headers=auth_header(client, admin.email))
    assert created.status_code == 201, created.text
    assert created.json()["role"] == "clinician"
    assert "password" not in created.json()
    assert "hashed_password" not in created.json()


def test_role_update_is_admin_only_and_audited(client, db_session):
    from app.models.audit import AuditLog

    admin = create_user(db_session, "role-change-admin@example.com", "administrator")
    patient = create_user(db_session, "role-change-patient@example.com", "patient")
    clinician = create_user(db_session, "role-change-clinician@example.com", "clinician")
    payload = {"role": "data_scientist"}

    denied = client.patch(
        f"/admin/users/{clinician.id}/role",
        json=payload,
        headers=auth_header(client, patient.email),
    )
    assert denied.status_code == 403

    updated = client.patch(
        f"/admin/users/{clinician.id}/role",
        json=payload,
        headers=auth_header(client, admin.email),
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["role"] == "data_scientist"
    event = db_session.scalar(select(AuditLog).where(AuditLog.action == "user.role_change"))
    assert event is not None
    assert event.details == {"from_role": "clinician", "to_role": "data_scientist"}


def test_audit_history_search_and_pagination_return_total(client, db_session):
    admin = create_user(db_session, "directory-audit-admin@example.com", "administrator")
    from app.models.audit import AuditLog

    db_session.add_all([
        AuditLog(actor_id=admin.id, action="user.created", resource_type="user", resource_id="1"),
        AuditLog(actor_id=admin.id, action="case.updated", resource_type="case", resource_id="2"),
    ])
    db_session.commit()
    response = client.get(
        "/admin/audit-logs?skip=0&limit=1&search=user",
        headers=auth_header(client, admin.email),
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["total"] == 1
    assert len(data["items"]) == 1
    assert data["items"][0]["action"] == "user.created"
    assert "resource_id" not in data["items"][0]
    assert "details" not in data["items"][0]


def test_research_case_search_and_pagination_remain_deidentified(client, db_session):
    from app.models.case import Case

    patient = create_user(db_session, "research-private-person@example.com", "patient")
    researcher = create_user(db_session, "research-viewer@example.com", "researcher")
    db_session.add_all([
        Case(patient_id=patient.id, body_location="forearm", image_source="upload", analysis_status="pending"),
        Case(patient_id=patient.id, body_location="back", image_source="upload", analysis_status="completed"),
    ])
    db_session.commit()
    response = client.get(
        "/research/cases?skip=0&limit=1&search=forearm&status=pending",
        headers=auth_header(client, researcher.email),
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["total"] == 1
    assert len(data["items"]) == 1
    record = data["items"][0]
    assert record["body_location"] == "forearm"
    assert record["research_case_id"] != "1"
    assert len(record["research_case_id"]) == 16
    assert "patient_id" not in record
    assert "patient_email" not in record
    assert "case_id" not in record
