"""
DermAI - Module 1, Task 3: Comprehensive Audit Logging Test Suite
==================================================================
Tests all 18 requirements specified in the Audit Logging implementation plan:
  1. Successful registration creates an audit record.
  2. Successful login creates an audit record.
  3. Failed login creates an audit record.
  4. Inactive-account login creates an audit record.
  5. Password change creates an audit record.
  6. Password reset request creates an audit record without exposing secrets.
  7. Password reset completion creates an audit record.
  8. Profile update creates an audit record.
  9. Single-session logout creates an audit record.
  10. All-session logout creates an audit record.
  11. Admin provisioning and status updates continue to create audit records.
  12. Deleting a user preserves their historical audit records with user_id = NULL.
  13. Audit logging failure does not roll back unrelated database changes.
  14. Audit logging failure does not expose secrets or unexpectedly crash operations.
  15. Non-admin users cannot access the admin audit-log endpoint.
  16. Unauthenticated users cannot access the admin audit-log endpoint.
  17. Audit logs never contain passwords, password hashes, JWTs, or reset tokens.
  18. Client IP is captured for web-generated audit events when available.
"""

import pytest
from unittest.mock import patch
from models import AuditLog, PasswordResetToken, User
from security import hash_password


def create_test_admin(client):
    """Helper to provision a verified administrator account in the test database."""
    from database import get_db

    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        admin_email = "audit.admin@dermai.org"
        admin = db.query(User).filter(User.email == admin_email).first()
        if not admin:
            admin = User(
                email=admin_email,
                hashed_password=hash_password("AdminPass123!"),
                role="admin",
                full_name="Audit Administrator",
                is_active=True,
                verification_status="verified",
                token_version=1,
            )
            db.add(admin)
            db.commit()
            db.refresh(admin)

        login_resp = client.post(
            "/api/v1/auth/login",
            json={"email": admin_email, "password": "AdminPass123!"},
        )
        assert login_resp.status_code == 200
        token = login_resp.json()["access_token"]
        return {
            "id": admin.id,
            "email": admin.email,
            "token": token,
            "headers": {"Authorization": f"Bearer {token}"},
        }
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass


# =============================================================================
# 1. Registration Audit Recording
# =============================================================================

def test_registration_audit_record(client, db_session):
    """1. Successful registration creates an audit record with user ID and client IP."""
    email = "audit.reg@dermai.org"
    password = "SecretPassword123!"

    resp = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "role": "patient", "full_name": "Reg User"},
    )
    assert resp.status_code == 201
    user_id = resp.json()["id"]

    db_session.expire_all()
    log = db_session.query(AuditLog).filter(
        AuditLog.action == "auth.register.success",
        AuditLog.user_id == user_id,
    ).first()

    assert log is not None
    assert log.ip_address is not None
    assert "patient" in log.details
    assert password not in log.details


# =============================================================================
# 2. Login Success Audit Recording
# =============================================================================

def test_login_success_audit_record(client, db_session):
    """2. Successful login creates an audit record."""
    email = "audit.login.success@dermai.org"
    password = "SecretPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": "patient"})
    user = db_session.query(User).filter(User.email == email).first()
    assert user is not None

    resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200

    db_session.expire_all()
    log = db_session.query(AuditLog).filter(
        AuditLog.action == "auth.login.success",
        AuditLog.user_id == user.id,
    ).first()

    assert log is not None
    assert log.ip_address is not None
    assert "authenticated successfully" in log.details
    assert password not in log.details
    assert "eyJ" not in log.details


# =============================================================================
# 3. Login Failure (Invalid Credentials) Audit Recording
# =============================================================================

def test_login_failure_credentials_audit_record(client, db_session):
    """3. Failed login creates an audit record without exposing user existence or passwords."""
    bad_email = "nonexistent.user@dermai.org"
    bad_password = "BadPassword123!"

    resp = client.post("/api/v1/auth/login", json={"email": bad_email, "password": bad_password})
    assert resp.status_code == 401

    db_session.expire_all()
    logs = db_session.query(AuditLog).filter(
        AuditLog.action == "auth.login.failure"
    ).all()

    assert len(logs) >= 1
    recent_log = logs[-1]
    assert recent_log.ip_address is not None
    assert "invalid credentials" in recent_log.details.lower()
    assert bad_password not in recent_log.details
    assert recent_log.user_id is None


# =============================================================================
# 4. Login Failure (Inactive Account) Audit Recording
# =============================================================================

def test_login_failure_inactive_account_audit_record(client, db_session):
    """4. Inactive-account login creates an audit record."""
    email = "inactive.user@dermai.org"
    password = "SecretPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": "patient"})
    user = db_session.query(User).filter(User.email == email).first()
    user.is_active = False
    db_session.commit()

    resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 403

    db_session.expire_all()
    log = db_session.query(AuditLog).filter(
        AuditLog.action == "auth.login.failure",
        AuditLog.user_id == user.id,
    ).first()

    assert log is not None
    assert "inactive" in log.details.lower()
    assert password not in log.details


# =============================================================================
# 5. Password Change Audit Recording
# =============================================================================

def test_password_change_audit_record(client, db_session):
    """5. Password change creates an audit record."""
    email = "pwd.change@dermai.org"
    old_pwd = "OldPassword123!"
    new_pwd = "NewSecurePassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": old_pwd, "role": "patient"})
    token = client.post("/api/v1/auth/login", json={"email": email, "password": old_pwd}).json()["access_token"]
    user = db_session.query(User).filter(User.email == email).first()

    resp = client.post(
        "/api/v1/auth/change-password",
        headers={"Authorization": f"Bearer {token}"},
        json={"current_password": old_pwd, "new_password": new_pwd},
    )
    assert resp.status_code == 200

    db_session.expire_all()
    log = db_session.query(AuditLog).filter(
        AuditLog.action == "auth.password.change",
        AuditLog.user_id == user.id,
    ).first()

    assert log is not None
    assert log.ip_address is not None
    assert old_pwd not in log.details
    assert new_pwd not in log.details


# =============================================================================
# 6. Password Reset Request Audit Recording
# =============================================================================

def test_password_reset_request_audit_record(client, db_session):
    """6. Password reset request creates an audit record without exposing secrets."""
    email = "reset.request@dermai.org"
    password = "InitialPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": "patient"})
    user = db_session.query(User).filter(User.email == email).first()

    resp = client.post("/api/v1/auth/forgot-password", json={"email": email})
    assert resp.status_code == 200

    db_session.expire_all()
    log = db_session.query(AuditLog).filter(
        AuditLog.action == "auth.password.reset_request",
        AuditLog.user_id == user.id,
    ).first()

    assert log is not None
    assert log.ip_address is not None
    assert "Password reset requested." in log.details
    assert password not in log.details


# =============================================================================
# 7. Password Reset Completion Audit Recording
# =============================================================================

def test_password_reset_completion_audit_record(client, db_session):
    """7. Password reset completion creates an audit record."""
    email = "reset.complete@dermai.org"
    password = "OldPassword123!"
    new_password = "BrandNewPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": "patient"})
    user = db_session.query(User).filter(User.email == email).first()

    forgot_resp = client.post("/api/v1/auth/forgot-password", json={"email": email})
    assert forgot_resp.status_code == 200
    raw_token = forgot_resp.json().get("dev_token")
    assert raw_token is not None

    reset_resp = client.post(
        "/api/v1/auth/reset-password",
        json={"token": raw_token, "new_password": new_password},
    )
    assert reset_resp.status_code == 200

    db_session.expire_all()
    log = db_session.query(AuditLog).filter(
        AuditLog.action == "auth.password.reset_complete",
        AuditLog.user_id == user.id,
    ).first()

    assert log is not None
    assert log.ip_address is not None
    assert raw_token not in log.details
    assert new_password not in log.details


# =============================================================================
# 8. Profile Update Audit Recording
# =============================================================================

def test_profile_update_audit_record(client, db_session):
    """8. Profile update creates an audit record."""
    email = "profile.user@dermai.org"
    password = "ProfilePassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": "clinician"})
    token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]
    user = db_session.query(User).filter(User.email == email).first()

    patch_resp = client.patch(
        "/api/v1/auth/profile",
        headers={"Authorization": f"Bearer {token}"},
        json={"full_name": "Dr. Dermatologist", "specialization": "Dermato-Oncology"},
    )
    assert patch_resp.status_code == 200

    db_session.expire_all()
    log = db_session.query(AuditLog).filter(
        AuditLog.action == "auth.profile.update",
        AuditLog.user_id == user.id,
    ).first()

    assert log is not None
    assert log.ip_address is not None
    assert "profile" in log.details.lower()


# =============================================================================
# 9. Single-Session Logout Audit Recording
# =============================================================================

def test_single_session_logout_audit_record(client, db_session):
    """9. Single-session logout creates an audit record with client IP."""
    email = "single.logout@dermai.org"
    password = "LogoutPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": "patient"})
    token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]
    user = db_session.query(User).filter(User.email == email).first()

    resp = client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200

    db_session.expire_all()
    log = db_session.query(AuditLog).filter(
        AuditLog.action == "auth.logout",
        AuditLog.user_id == user.id,
    ).first()

    assert log is not None
    assert log.ip_address is not None
    assert "Current session revoked" in log.details


# =============================================================================
# 10. All-Session Logout Audit Recording
# =============================================================================

def test_all_session_logout_audit_record(client, db_session):
    """10. All-session logout creates an audit record."""
    email = "all.logout@dermai.org"
    password = "LogoutPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": "patient"})
    token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]
    user = db_session.query(User).filter(User.email == email).first()

    resp = client.post(
        "/api/v1/auth/logout?all_sessions=true",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200

    db_session.expire_all()
    log = db_session.query(AuditLog).filter(
        AuditLog.action == "auth.logout.all",
        AuditLog.user_id == user.id,
    ).first()

    assert log is not None
    assert log.ip_address is not None
    assert "All active user sessions invalidated" in log.details


# =============================================================================
# 11. Admin Provisioning and Status Updates Continue to Create Audit Records
# =============================================================================

def test_admin_provisioning_and_status_update_audit_records(client, db_session):
    """11. Admin provisioning and status updates continue to create audit records with IP."""
    admin = create_test_admin(client)

    # Provision user
    prov_resp = client.post(
        "/api/v1/admin/users",
        headers=admin["headers"],
        json={"email": "audit.provisioned@dermai.org", "password": "ProvPassword123!", "role": "data_scientist"},
    )
    assert prov_resp.status_code == 201
    new_user_id = prov_resp.json()["id"]

    # Status update
    status_resp = client.patch(
        f"/api/v1/admin/users/{new_user_id}/status",
        headers=admin["headers"],
        json={"is_active": False},
    )
    assert status_resp.status_code == 200

    db_session.expire_all()
    prov_log = db_session.query(AuditLog).filter(
        AuditLog.action == "USER_PROVISIONED",
        AuditLog.user_id == admin["id"],
    ).first()
    assert prov_log is not None
    assert prov_log.ip_address is not None

    status_log = db_session.query(AuditLog).filter(
        AuditLog.action == "USER_STATUS_UPDATED",
        AuditLog.user_id == admin["id"],
    ).first()
    assert status_log is not None
    assert status_log.ip_address is not None


# =============================================================================
# 12. Deleting a User Preserves Historical Audit Records
# =============================================================================

def test_user_deletion_preserves_historical_audit_records(client, db_session):
    """12. Deleting a user preserves their historical audit records with user_id = NULL."""
    email = "delete.me@dermai.org"
    password = "DeletePassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": "patient"})
    user = db_session.query(User).filter(User.email == email).first()
    user_id = user.id

    # Create several audit logs for this user
    client.post("/api/v1/auth/login", json={"email": email, "password": password})

    db_session.expire_all()
    user_logs = db_session.query(AuditLog).filter(AuditLog.user_id == user_id).all()
    assert len(user_logs) >= 2
    log_ids = [l.id for l in user_logs]

    # Delete user from database
    user_to_delete = db_session.query(User).filter(User.id == user_id).first()
    db_session.delete(user_to_delete)
    db_session.commit()

    # Verify user is gone
    assert db_session.query(User).filter(User.id == user_id).first() is None

    # Verify all audit logs STILL exist and user_id is now None
    db_session.expire_all()
    for lid in log_ids:
        persisted = db_session.query(AuditLog).filter(AuditLog.id == lid).first()
        assert persisted is not None, f"Audit record {lid} was lost on user deletion!"
        assert persisted.user_id is None, f"Audit record {lid} user_id is {persisted.user_id}, expected None!"


# =============================================================================
# 13. Audit Logging Failure Isolation
# =============================================================================

def test_audit_logging_failure_isolation(client, db_session):
    """13. Audit logging failure does not roll back unrelated caller database changes."""
    email = "isolation.test@dermai.org"
    password = "IsolationPass123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": "patient"})
    token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]
    user = db_session.query(User).filter(User.email == email).first()
    initial_version = user.token_version

    # Simulate audit database failure inside log_audit_event
    with patch("main.sessionmaker") as mock_sm:
        mock_audit_session = mock_sm.return_value
        mock_audit_session.commit.side_effect = Exception("Simulated DB audit constraint failure")

        resp = client.post(
            "/api/v1/auth/logout?all_sessions=true",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200

    db_session.expire_all()
    updated_user = db_session.query(User).filter(User.email == email).first()
    # token_version MUST have incremented despite audit logging failure!
    assert updated_user.token_version > initial_version


# =============================================================================
# 14. Audit Logging Failure Telemetry and Non-Crashing Operations
# =============================================================================

def test_audit_logging_failure_does_not_crash_operations(client, db_session, caplog):
    """14. Audit logging failure logs telemetry and does not crash application operations."""
    email = "telemetry.test@dermai.org"
    password = "TelemetryPass123!"

    from main import log_audit_event
    import logging

    with caplog.at_level(logging.ERROR, logger="dermai.audit"):
        # Intentionally invoke with an object that fails serialization/insertion
        with patch("main.SessionLocal", side_effect=RuntimeError("Simulated DB connection failure")):
            # Should NOT raise an exception
            log_audit_event(
                db=None,
                user_id=1,
                action="test.failure.event",
                details="Test details",
            )

    # Telemetry should be captured
    assert any("Audit log recording failed" in r.message for r in caplog.records)
    # No passwords or secrets in error log
    for r in caplog.records:
        assert password not in r.message


# =============================================================================
# 15. Non-Admin Users Cannot Access Audit Logs Endpoint
# =============================================================================

def test_non_admin_cannot_access_audit_logs(client):
    """15. Non-admin users cannot access the admin audit-log endpoint (HTTP 403)."""
    email = "regular.patient@dermai.org"
    password = "PatientPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": "patient"})
    token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]

    resp = client.get(
        "/api/v1/admin/audit-logs",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 403


# =============================================================================
# 16. Unauthenticated Users Cannot Access Audit Logs Endpoint
# =============================================================================

def test_unauthenticated_cannot_access_audit_logs(client):
    """16. Unauthenticated users cannot access the admin audit-log endpoint (HTTP 401)."""
    resp = client.get("/api/v1/admin/audit-logs")
    assert resp.status_code == 401


# =============================================================================
# 17. Audit Logs Never Contain Passwords, Hashes, Tokens, or Secrets
# =============================================================================

def test_audit_logs_never_contain_secrets(client, db_session):
    """17. Audit logs never contain passwords, password hashes, JWTs, or reset tokens."""
    # Perform various auth operations
    email = "secrets.check@dermai.org"
    pwd = "CheckSecretPassword999!"

    client.post("/api/v1/auth/register", json={"email": email, "password": pwd, "role": "patient"})
    login_resp = client.post("/api/v1/auth/login", json={"email": email, "password": pwd})
    token = login_resp.json()["access_token"]
    client.post("/api/v1/auth/change-password", headers={"Authorization": f"Bearer {token}"}, json={"current_password": pwd, "new_password": "NewSecretPassword888!"})
    client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {token}"})

    db_session.expire_all()
    all_logs = db_session.query(AuditLog).all()
    assert len(all_logs) > 0

    for log in all_logs:
        details = (log.details or "")
        # No plain passwords
        assert "CheckSecretPassword999!" not in details
        assert "NewSecretPassword888!" not in details
        # No bcrypt hash
        assert "$2b$" not in details
        # No JWT token headers/payloads
        assert "eyJ" not in details
        # Action string must not contain secrets
        assert "CheckSecretPassword999!" not in log.action


# =============================================================================
# 18. Client IP is Captured for Web Events
# =============================================================================

def test_client_ip_captured(client, db_session):
    """18. Client IP is captured for web-generated audit events when available."""
    email = "ip.check@dermai.org"
    password = "IpCheckPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": "patient"})
    user = db_session.query(User).filter(User.email == email).first()

    db_session.expire_all()
    reg_log = db_session.query(AuditLog).filter(
        AuditLog.action == "auth.register.success",
        AuditLog.user_id == user.id,
    ).first()

    assert reg_log is not None
    # FastAPI TestClient passes 'testclient' as client host
    assert reg_log.ip_address == "testclient"
