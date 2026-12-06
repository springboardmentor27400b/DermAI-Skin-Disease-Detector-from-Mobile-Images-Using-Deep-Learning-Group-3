from sqlalchemy import select

from app.models.audit import AuditLog
from tests.conftest import create_user


def test_logout_revokes_only_current_token_and_records_audit(
    client, db_session
):
    # Register a test patient
    register_response = client.post(
        "/auth/register",
        json={
            "full_name": "Logout Test Patient",
            "email": "logout-test@example.com",
            "password": "TestPass123!",
        },
    )
    assert register_response.status_code == 201

    # Login twice to create two separate tokens
    first_login = client.post(
        "/auth/login",
        data={
            "username": "logout-test@example.com",
            "password": "TestPass123!",
        },
    )
    second_login = client.post(
        "/auth/login",
        data={
            "username": "logout-test@example.com",
            "password": "TestPass123!",
        },
    )

    assert first_login.status_code == 200
    assert second_login.status_code == 200

    first_headers = {
        "Authorization": f"Bearer {first_login.json()['access_token']}"
    }
    second_headers = {
        "Authorization": f"Bearer {second_login.json()['access_token']}"
    }

    # Logout using the first token
    logout_response = client.post(
        "/auth/logout",
        headers=first_headers,
    )
    assert logout_response.status_code == 200
    assert logout_response.json()["message"] == "Logout successful."

    # The logged-out token must be rejected
    response_after_logout = client.get(
        "/auth/me",
        headers=first_headers,
    )
    assert response_after_logout.status_code == 401

    # The second login token must still work
    response_second_session = client.get(
        "/auth/me",
        headers=second_headers,
    )
    assert response_second_session.status_code == 200

    # Confirm that logout was audited
    logs = db_session.scalars(
        select(AuditLog).where(AuditLog.action == "auth.logout")
    ).all()

    assert len(logs) == 1
    assert logs[0].resource_type == "authentication"


def test_register_is_always_patient_and_audited(client, db_session):
    response = client.post(
        "/auth/register",
        json={
            "full_name": "Forced Patient",
            "email": "forced-patient@example.com",
            "password": "TestPass123!",
            "role": "administrator",
        },
    )
    assert response.status_code == 422

    created = client.post(
        "/auth/register",
        json={
            "full_name": "Forced Patient",
            "email": "forced-patient@example.com",
            "password": "TestPass123!",
        },
    )
    assert created.status_code == 201
    assert created.json()["role"] == "patient"

    logs = db_session.scalars(
        select(AuditLog).where(AuditLog.action == "auth.register")
    ).all()
    assert len(logs) == 1
    assert logs[0].details == {"role": "patient"}


def test_login_does_not_echo_password_and_me_requires_token(client):
    client.post(
        "/auth/register",
        json={
            "full_name": "Safe User",
            "email": "safe-user@example.com",
            "password": "TestPass123!",
        },
    )
    login = client.post(
        "/auth/login",
        data={
            "username": "safe-user@example.com",
            "password": "TestPass123!",
        },
    )
    assert login.status_code == 200
    body = login.json()
    assert "password" not in body
    assert "hashed_password" not in body
    assert body["token_type"] == "bearer"

    me = client.get("/auth/me")
    assert me.status_code == 401


def test_inactive_user_cannot_login(client, db_session):
    user = create_user(db_session, "inactive@example.com", "patient")
    user.is_active = False
    db_session.commit()

    response = client.post(
        "/auth/login",
        data={"username": user.email, "password": "password12"},
    )
    assert response.status_code == 401
    assert "password12" not in response.text

    headers = {"Authorization": "Bearer not-a-token"}
    me = client.get("/auth/me", headers=headers)
    assert me.status_code == 401