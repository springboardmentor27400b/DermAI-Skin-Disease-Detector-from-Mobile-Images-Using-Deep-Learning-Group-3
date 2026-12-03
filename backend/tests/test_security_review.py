"""
Security Review Regression Tests
=================================
Verifies that all 5 Stage 2 security fixes are strictly enforced:
  Fix 1: Explicit clinician case assignment (status alone never grants access).
  Fix 2: Research de-identification (patient_identifier stripped, dates minimized).
  Fix 3: Stateless JWT access token invalidation via token_version.
  Fix 4: Safe initial administrator provisioning CLI without automatic promotion.
  Fix 5: Image upload authentication enforcement.

Runs against isolated temporary SQLite databases via pytest.
"""

import json
import pytest
from database import get_db
from models import AuditLog, Case, User
from security import hash_password


def create_user(client, email, password, role="patient", verification_status="verified", is_active=True):
    """Helper to seed a user in the isolated test database."""
    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        user = User(
            email=email,
            hashed_password=hash_password(password),
            role=role,
            is_active=is_active,
            verification_status=verification_status,
            full_name=f"Test {role.capitalize()}",
            token_version=1,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        user_id = user.id
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass

    token = None
    headers = {}
    if is_active:
        login_resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
        if login_resp.status_code == 200:
            token = login_resp.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

    return {
        "id": user_id,
        "email": email,
        "role": role,
        "token": token,
        "headers": headers,
    }


# =============================================================================
# Fix 1 — Clinician Case Authorization Regression Tests
# =============================================================================

def test_unassigned_clinician_cannot_access_cases_in_review_statuses(client):
    """
    Verifies that cases in 'pending_review' or 'under_review' are NOT accessible
    to unassigned clinicians. Status alone never grants authorization.
    """
    patient = create_user(client, "patient.review@dermai.org", "Password123!", role="patient")
    clinician_1 = create_user(client, "dr.assigned@dermai.org", "Password123!", role="clinician", verification_status="verified")
    clinician_2 = create_user(client, "dr.unassigned@dermai.org", "Password123!", role="clinician", verification_status="verified")
    admin = create_user(client, "admin.audit@dermai.org", "Password123!", role="admin")

    # Patient creates case
    create_resp = client.post(
        "/api/v1/cases",
        json={"title": "Private Consultation", "notes": "Private medical history"},
        headers=patient["headers"],
    )
    assert create_resp.status_code == 201
    case_id = create_resp.json()["id"]

    # Admin assigns the case explicitly to Clinician 1 and marks it pending_review
    assign_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": clinician_1["id"], "status": "pending_review"},
        headers=admin["headers"],
    )
    assert assign_resp.status_code == 200

    # 1. Clinician 1 (assigned) can view case
    c1_get = client.get(f"/api/v1/cases/{case_id}", headers=clinician_1["headers"])
    assert c1_get.status_code == 200

    # 2. Clinician 2 (unassigned) CANNOT view case (must return 403)
    c2_get = client.get(f"/api/v1/cases/{case_id}", headers=clinician_2["headers"])
    assert c2_get.status_code == 403
    assert "not assigned" in c2_get.json()["detail"].lower()

    # 3. Clinician 2 (unassigned) CANNOT update case
    c2_patch = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"clinician_notes": "Attempted unauthorized note"},
        headers=clinician_2["headers"],
    )
    assert c2_patch.status_code == 403
    assert "not assigned" in c2_patch.json()["detail"].lower()

    # 4. Clinician 2 (unassigned) does NOT see case in list
    c2_list = client.get("/api/v1/cases", headers=clinician_2["headers"])
    assert c2_list.status_code == 200
    c2_ids = [c["id"] for c in c2_list.json()]
    assert case_id not in c2_ids

    # 5. Clinician 1 DOES see case in list
    c1_list = client.get("/api/v1/cases", headers=clinician_1["headers"])
    assert c1_list.status_code == 200
    c1_ids = [c["id"] for c in c1_list.json()]
    assert case_id in c1_ids


# =============================================================================
# Fix 2 — Research De-Identification Regression Tests
# =============================================================================

def test_research_deidentification_strict_privacy(client):
    """
    Verifies that research records strip direct identifiers (including patient_identifier),
    minimize date precision to YYYY-MM, and exclude notes and owner metadata.
    """
    patient = create_user(client, "patient.pii@dermai.org", "Password123!", role="patient")
    researcher = create_user(client, "researcher.audit@dermai.org", "Password123!", role="researcher")

    fake_mrn = "DISTINCTIVE-FAKE-MRN-999888"
    fake_ssn = "000-11-2222"
    patient_name = "Jane Doe"

    case_resp = client.post(
        "/api/v1/cases",
        json={
            "title": f"Confidential Plaque - {patient_name}",
            "notes": f"Direct identifiers: Name {patient_name}, SSN {fake_ssn}",
            "patient_identifier": fake_mrn,
            "patient_age": 42,
            "patient_gender": "female",
            "anatomical_site": "abdomen",
        },
        headers=patient["headers"],
    )
    assert case_resp.status_code == 201

    # Researcher accesses research records
    res_resp = client.get("/api/v1/research/cases", headers=researcher["headers"])
    assert res_resp.status_code == 200

    raw_json_str = res_resp.text
    # 1. Distinctive fake identifier must NEVER appear in serialized output
    assert fake_mrn not in raw_json_str
    assert fake_ssn not in raw_json_str
    assert patient_name not in raw_json_str

    records = res_resp.json()
    assert len(records) >= 1
    sample = records[0]

    # 2. Key patient_identifier must NOT exist in schema
    assert "patient_identifier" not in sample
    assert "owner_id" not in sample
    assert "notes" not in sample
    assert "title" not in sample

    # 3. Date must be formatted as privacy-preserving string (YYYY-MM)
    assert "created_at" in sample
    assert isinstance(sample["created_at"], str)
    assert len(sample["created_at"]) == 7  # YYYY-MM format (e.g. "2026-10")
    assert "-" in sample["created_at"]


# =============================================================================
# Fix 3 — Access-Token Invalidation Regression Tests
# =============================================================================

def test_token_invalidation_after_password_change(client):
    """
    Verifies that changing password immediately invalidates previously issued tokens
    via the token_version mechanism, and newly issued tokens work.
    """
    user = create_user(client, "pw.inval@dermai.org", "InitialPassword123!", role="patient")
    old_headers = user["headers"]

    # Initial check: old token works
    assert client.get("/api/v1/auth/me", headers=old_headers).status_code == 200

    # User changes password
    chg_resp = client.post(
        "/api/v1/auth/change-password",
        json={"current_password": "InitialPassword123!", "new_password": "NewSecurePassword123!"},
        headers=old_headers,
    )
    assert chg_resp.status_code == 200

    # 1. Old token MUST fail with 401 Unauthorized
    old_resp = client.get("/api/v1/auth/me", headers=old_headers)
    assert old_resp.status_code == 401
    assert "Invalid or expired" in old_resp.json()["detail"]

    # 2. Login with old password fails
    fail_login = client.post("/api/v1/auth/login", json={"email": user["email"], "password": "InitialPassword123!"})
    assert fail_login.status_code == 401

    # 3. Login with new password succeeds and new token works
    new_login = client.post("/api/v1/auth/login", json={"email": user["email"], "password": "NewSecurePassword123!"})
    assert new_login.status_code == 200
    new_token = new_login.json()["access_token"]
    new_headers = {"Authorization": f"Bearer {new_token}"}

    new_me = client.get("/api/v1/auth/me", headers=new_headers)
    assert new_me.status_code == 200
    assert new_me.json()["email"] == user["email"]


def test_token_invalidation_after_password_reset(client):
    """
    Verifies that completing a password reset invalidates old access tokens.
    """
    user = create_user(client, "pw.reset.inval@dermai.org", "OriginalPassword123!", role="patient")
    old_headers = user["headers"]

    # Request reset token
    forgot_resp = client.post("/api/v1/auth/forgot-password", json={"email": user["email"]})
    assert forgot_resp.status_code == 200
    raw_token = forgot_resp.json().get("dev_token")
    assert raw_token is not None

    # Complete reset
    reset_resp = client.post(
        "/api/v1/auth/reset-password",
        json={"token": raw_token, "new_password": "ResetPassword123!"},
    )
    assert reset_resp.status_code == 200

    # Old access token must now be rejected
    rejected = client.get("/api/v1/auth/me", headers=old_headers)
    assert rejected.status_code == 401


# =============================================================================
# Fix 4 — Initial Administrator Provisioning CLI Tests
# =============================================================================

def test_cli_admin_provisioning_and_promotion_prevention(client):
    """
    Verifies that the CLI tool provisions administrators safely and strictly
    refuses to promote existing non-admin accounts.
    """
    from cli.create_admin import provision_admin

    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)

    try:
        # 1. Provision new administrator via CLI helper
        admin = provision_admin(
            email="cli.admin@dermai.org",
            password="StrongAdminPassword123!",
            full_name="CLI Administrator",
            db_session=db,
        )
        assert admin.id is not None
        assert admin.role == "admin"
        assert admin.is_active is True
        assert admin.verification_status == "verified"

        # 2. Duplicate admin creation rejected
        with pytest.raises(ValueError, match="already exists"):
            provision_admin(
                email="cli.admin@dermai.org",
                password="StrongAdminPassword123!",
                db_session=db,
            )

        # 3. Create a normal patient
        patient = User(
            email="existing.patient@dermai.org",
            hashed_password=hash_password("Password123!"),
            role="patient",
            is_active=True,
            verification_status="verified",
        )
        db.add(patient)
        db.commit()

        # 4. Attempting to provision/promote existing patient is strictly blocked
        with pytest.raises(PermissionError, match="Automatic promotion of existing accounts is strictly prohibited"):
            provision_admin(
                email="existing.patient@dermai.org",
                password="AnotherPassword123!",
                db_session=db,
            )

        # 5. Weak password policy rejected
        with pytest.raises(ValueError, match="at least 8 characters"):
            provision_admin(
                email="weak.admin@dermai.org",
                password="short",
                db_session=db,
            )

        # 6. Audit log verified
        log = db.query(AuditLog).filter(AuditLog.action == "INITIAL_ADMIN_PROVISIONED").first()
        assert log is not None
        assert "cli.admin@dermai.org" in log.details

    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass


# =============================================================================
# Fix 5 — Image Upload Authentication Protection Tests
# =============================================================================


def test_cli_admin_provisioning_rolls_back_when_audit_log_fails(client):
    """An audit-log insert failure must also roll back the new Admin."""
    from cli.create_admin import provision_admin
    from sqlalchemy import event

    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)

    def reject_audit_insert(mapper, connection, target):
        raise RuntimeError("Simulated audit log insert failure")

    event.listen(AuditLog, "before_insert", reject_audit_insert)

    try:
        with pytest.raises(RuntimeError, match="Simulated audit log insert failure"):
            provision_admin(
                email="rollback.admin@dermai.org",
                password="StrongAdminPassword123!",
                full_name="Rollback Test Administrator",
                db_session=db,
            )

        remaining_admin = (
            db.query(User)
            .filter(User.email == "rollback.admin@dermai.org")
            .first()
        )
        assert remaining_admin is None, (
            "Admin record remained after audit-log failure; rollback did not work."
        )

    finally:
        event.remove(AuditLog, "before_insert", reject_audit_insert)
        try:
            next(db_gen)
        except StopIteration:
            pass


def test_image_upload_requires_authentication(client):
    """
    Verifies that /api/v1/images/upload requires active authenticated user.
    """
    from tests.conftest import make_test_image
    img_buffer = make_test_image(format="JPEG", size=(320, 240))
    files = {"file": ("unauth.jpg", img_buffer, "image/jpeg")}

    # Anonymous call -> 401 Unauthorized
    anon_resp = client.post("/api/v1/images/upload", files=files)
    assert anon_resp.status_code == 401

    # Authenticated call -> 200 OK
    user = create_user(client, "image.user@dermai.org", "Password123!", role="patient")
    img_buffer_2 = make_test_image(format="JPEG", size=(320, 240))
    files_2 = {"file": ("auth.jpg", img_buffer_2, "image/jpeg")}
    auth_resp = client.post("/api/v1/images/upload", files=files_2, headers=user["headers"])
    assert auth_resp.status_code == 200
    assert auth_resp.json()["processed_array_shape"] == [224, 224, 3]
