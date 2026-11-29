"""
Tests for Role-Based Access Control (RBAC), Case Isolation & Privacy
=====================================================================

Stage 2 Verification:
  1. Public registration role restrictions (allow patient/clinician/researcher; reject admin/data_scientist).
  2. Patient case access isolation (Patient A cannot view/edit/delete Patient B's cases).
  3. Clinician verification enforcement (pending/unverified clinicians cannot access clinical cases).
  4. Verified clinicians cannot access unassigned private cases.
  5. Medical Researcher de-identified data access (direct identifiers, owner IDs, emails are never exposed).
  6. Data Scientist access restrictions (cannot view identifiable patient cases).
  7. Privilege escalation prevention (users cannot edit their own role).
  8. Administrator provisioning and clinician verification.
  9. Authenticated password change with current password validation.
"""

import pytest


def register_and_login(client, email, password, role="patient", **extra_fields):
    """Helper to register and log in a user with a specific role and extra profile fields."""
    payload = {"email": email, "password": password, "role": role, **extra_fields}
    reg_resp = client.post("/api/v1/auth/register", json=payload)
    assert reg_resp.status_code == 201, reg_resp.text

    login_resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login_resp.status_code == 200, login_resp.text
    token = login_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    return {
        "id": reg_resp.json()["id"],
        "email": email,
        "role": reg_resp.json()["role"],
        "verification_status": reg_resp.json()["verification_status"],
        "headers": headers,
    }


def create_admin_user(client, email="admin@dermai.org", password="AdminPassword123!"):
    """Helper to provision a verified administrator account in the test database."""
    from database import get_db
    from models import User
    from security import hash_password

    # Use the test client's overridden database session:
    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        admin = db.query(User).filter(User.email == email).first()
        if not admin:
            admin = User(
                email=email,
                hashed_password=hash_password(password),
                role="admin",
                full_name="System Administrator",
                is_active=True,
                verification_status="verified",
            )
            db.add(admin)
            db.commit()
            db.refresh(admin)
        admin_id = admin.id
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass

    login_resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login_resp.status_code == 200, login_resp.text
    token = login_resp.json()["access_token"]

    return {
        "id": admin_id,
        "email": email,
        "role": "admin",
        "headers": {"Authorization": f"Bearer {token}"},
    }


# =============================================================================
# 1. Registration Role Restrictions
# =============================================================================

def test_public_registration_allowed_roles(client):
    """Verifies that public signup permits Patient, Clinician, and Researcher roles."""
    # 1. Patient
    pat = client.post(
        "/api/v1/auth/register",
        json={"email": "patient@dermai.org", "password": "Password123!", "role": "patient"},
    )
    assert pat.status_code == 201
    assert pat.json()["role"] == "patient"
    assert pat.json()["verification_status"] == "verified"

    # 2. Clinician (starts with verification_status='pending')
    clin = client.post(
        "/api/v1/auth/register",
        json={
            "email": "dr.smith@dermai.org",
            "password": "Password123!",
            "role": "clinician",
            "license_number": "MED-12345",
            "hospital_affiliation": "General Dermatology Clinic",
        },
    )
    assert clin.status_code == 201
    assert clin.json()["role"] == "clinician"
    assert clin.json()["verification_status"] == "pending"

    # 3. Researcher
    res = client.post(
        "/api/v1/auth/register",
        json={
            "email": "researcher@university.edu",
            "password": "Password123!",
            "role": "researcher",
            "institution": "State Medical University",
        },
    )
    assert res.status_code == 201
    assert res.json()["role"] == "researcher"
    assert res.json()["verification_status"] == "verified"


def test_public_registration_prohibited_roles(client):
    """Verifies that public signup rejects attempts to self-assign admin or data_scientist roles."""
    # Attempt to register as admin
    admin_resp = client.post(
        "/api/v1/auth/register",
        json={"email": "hacker@dermai.org", "password": "Password123!", "role": "admin"},
    )
    assert admin_resp.status_code in {403, 422}

    # Attempt to register as data_scientist
    ds_resp = client.post(
        "/api/v1/auth/register",
        json={"email": "ml.engineer@dermai.org", "password": "Password123!", "role": "data_scientist"},
    )
    assert ds_resp.status_code in {403, 422}


# =============================================================================
# 2. Patient Case Access Isolation
# =============================================================================

def test_patient_cannot_access_other_patient_cases(client):
    """Verifies that Patient A cannot view, update, or delete Patient B's cases."""
    patient_a = register_and_login(client, "patient_a@dermai.org", "Password123!")
    patient_b = register_and_login(client, "patient_b@dermai.org", "Password123!")

    # Patient B creates a case
    case_b_resp = client.post(
        "/api/v1/cases",
        json={"title": "Patient B Private Lesion", "notes": "Sensitive patient notes"},
        headers=patient_b["headers"],
    )
    assert case_b_resp.status_code == 201
    case_b_id = case_b_resp.json()["id"]

    # Patient A lists cases -> must not see Patient B's case
    list_a_resp = client.get("/api/v1/cases", headers=patient_a["headers"])
    assert list_a_resp.status_code == 200
    case_ids_a = [c["id"] for c in list_a_resp.json()]
    assert case_b_id not in case_ids_a

    # Patient A tries to GET Patient B's case by ID -> 403 Forbidden
    get_resp = client.get(f"/api/v1/cases/{case_b_id}", headers=patient_a["headers"])
    assert get_resp.status_code == 403
    assert "permission" in get_resp.json()["detail"].lower()

    # Patient A tries to PATCH Patient B's case -> 403 Forbidden
    patch_resp = client.patch(
        f"/api/v1/cases/{case_b_id}",
        json={"title": "Hacked Title"},
        headers=patient_a["headers"],
    )
    assert patch_resp.status_code == 403

    # Patient A tries to DELETE Patient B's case -> 403 Forbidden
    del_resp = client.delete(f"/api/v1/cases/{case_b_id}", headers=patient_a["headers"])
    assert del_resp.status_code == 403

    # Verify Patient B's case is still intact
    intact_resp = client.get(f"/api/v1/cases/{case_b_id}", headers=patient_b["headers"])
    assert intact_resp.status_code == 200
    assert intact_resp.json()["title"] == "Patient B Private Lesion"


# =============================================================================
# 3. Clinician Verification & Assignment Isolation
# =============================================================================

def test_unverified_clinician_cannot_access_clinical_features(client):
    """Verifies that unverified (pending) clinicians cannot access case review endpoints."""
    pending_clinician = register_and_login(client, "dr.pending@dermai.org", "Password123!", role="clinician")
    assert pending_clinician["verification_status"] == "pending"

    # Tries to list cases -> 403 Forbidden
    cases_resp = client.get("/api/v1/cases", headers=pending_clinician["headers"])
    assert cases_resp.status_code == 403
    assert "verification is pending" in cases_resp.json()["detail"]


def test_verified_clinician_cannot_access_unassigned_cases(client):
    """Verifies that even a verified clinician cannot access private cases unless explicitly assigned."""
    admin = create_admin_user(client)

    # 1. Register clinician and approve them via admin
    clinician = register_and_login(client, "dr.verified@dermai.org", "Password123!", role="clinician")
    approve_resp = client.patch(
        f"/api/v1/admin/users/{clinician['id']}/status",
        json={"verification_status": "verified"},
        headers=admin["headers"],
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["verification_status"] == "verified"

    # 2. Patient creates an unassigned private case
    patient = register_and_login(client, "patient_private@dermai.org", "Password123!")
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Private Consultation", "notes": "Private medical history"},
        headers=patient["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # 3. Clinician attempts to view the unassigned case -> 403 Forbidden
    clinician_view = client.get(f"/api/v1/cases/{case_id}", headers=clinician["headers"])
    assert clinician_view.status_code == 403
    assert "not assigned" in clinician_view.json()["detail"].lower()

    # 4. Admin assigns the case to this clinician
    assign_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": clinician["id"], "status": "under_review"},
        headers=admin["headers"],
    )
    assert assign_resp.status_code == 200

    # 5. Clinician can now view and update clinical notes
    assigned_view = client.get(f"/api/v1/cases/{case_id}", headers=clinician["headers"])
    assert assigned_view.status_code == 200
    assert assigned_view.json()["id"] == case_id

    review_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={
            "clinician_notes": "Clinical impression: benign seborrheic keratosis.",
            "follow_up_date": "2026-11-15",
            "follow_up_status": "scheduled",
        },
        headers=clinician["headers"],
    )
    assert review_resp.status_code == 200
    assert review_resp.json()["clinician_notes"] == "Clinical impression: benign seborrheic keratosis."


# =============================================================================
# 4. Medical Researcher Privacy & De-Identification
# =============================================================================

def test_researchers_cannot_retrieve_direct_identifiers(client):
    """Verifies that researchers cannot access full case endpoints and only receive de-identified records."""
    researcher = register_and_login(client, "researcher@dermai.org", "Password123!", role="researcher")
    patient = register_and_login(client, "identifiable.patient@dermai.org", "Password123!")

    # Patient creates case
    case_resp = client.post(
        "/api/v1/cases",
        json={
            "title": "Confidential Patient Record",
            "notes": "Patient John Doe, Phone: 555-0199, Email: john@doe.org",
            "patient_age": 45,
            "patient_gender": "female",
            "anatomical_site": "forearm",
        },
        headers=patient["headers"],
    )
    assert case_resp.status_code == 201

    # 1. Researcher tries full identifiable cases endpoint -> 403 Forbidden
    direct_resp = client.get("/api/v1/cases", headers=researcher["headers"])
    assert direct_resp.status_code == 403
    assert "/api/v1/research/cases" in direct_resp.json()["detail"]

    # 2. Researcher uses de-identified research endpoint -> 200 OK
    research_resp = client.get("/api/v1/research/cases", headers=researcher["headers"])
    assert research_resp.status_code == 200

    records = research_resp.json()
    assert len(records) >= 1
    sample = records[0]

    # Verify absence of PII and owner identifiers
    assert "owner_id" not in sample
    assert "owner_email" not in sample
    assert "notes" not in sample
    assert "title" not in sample

    # Verify clinical research metadata is present
    assert "case_reference" in sample
    assert "patient_age" in sample
    assert "anatomical_site" in sample
    assert "status" in sample


# =============================================================================
# 5. Data Scientist Access Restrictions
# =============================================================================

def test_data_scientist_access_restrictions(client):
    """Verifies that Data Scientists can access model metadata but are blocked from patient cases."""
    admin = create_admin_user(client)

    # Admin provisions Data Scientist
    ds_prov = client.post(
        "/api/v1/admin/users",
        json={
            "email": "ml.lead@dermai.org",
            "password": "MLPassword123!",
            "role": "data_scientist",
            "full_name": "ML Research Engineer",
        },
        headers=admin["headers"],
    )
    assert ds_prov.status_code == 201

    # Log in as Data Scientist
    login_resp = client.post(
        "/api/v1/auth/login",
        json={"email": "ml.lead@dermai.org", "password": "MLPassword123!"},
    )
    ds_headers = {"Authorization": f"Bearer {login_resp.json()['access_token']}"}

    # Blocked from patient cases
    cases_resp = client.get("/api/v1/cases", headers=ds_headers)
    assert cases_resp.status_code == 403
    assert "Data Scientists do not have access" in cases_resp.json()["detail"]

    # Allowed to access ML models and dataset splits
    models_resp = client.get("/api/v1/ml/models", headers=ds_headers)
    assert models_resp.status_code == 200
    assert "candidate_architectures" in models_resp.json()

    splits_resp = client.get("/api/v1/ml/dataset-splits", headers=ds_headers)
    assert splits_resp.status_code == 200
    assert splits_resp.json()["total_samples"] == 2298


# =============================================================================
# 6. Privilege Escalation Prevention
# =============================================================================

def test_user_cannot_elevate_own_privileges(client):
    """Verifies that users cannot edit their own role or verification status."""
    patient = register_and_login(client, "normal.user@dermai.org", "Password123!")

    # Attempt to change role via profile update
    patch_resp = client.patch(
        "/api/v1/auth/profile",
        json={"full_name": "Legit Name", "role": "admin", "verification_status": "verified"},
        headers=patient["headers"],
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["role"] == "patient"  # Unchanged
    assert patch_resp.json()["full_name"] == "Legit Name"

    # Verify /api/v1/auth/me still reports patient
    me_resp = client.get("/api/v1/auth/me", headers=patient["headers"])
    assert me_resp.json()["role"] == "patient"


# =============================================================================
# 7. Administrator User Management & Audit Logs
# =============================================================================

def test_admin_user_management_and_audit_logs(client):
    """Verifies administrator-only user provisioning, status updates, and audit logging."""
    admin = create_admin_user(client)
    regular_user = register_and_login(client, "regular@dermai.org", "Password123!")

    # Non-admin cannot view user list -> 403 Forbidden
    forbidden_list = client.get("/api/v1/admin/users", headers=regular_user["headers"])
    assert forbidden_list.status_code == 403

    # Admin lists users
    user_list = client.get("/api/v1/admin/users", headers=admin["headers"])
    assert user_list.status_code == 200
    assert len(user_list.json()) >= 2

    # Admin provisions a new account
    prov_resp = client.post(
        "/api/v1/admin/users",
        json={"email": "new.ds@dermai.org", "password": "Password123!", "role": "data_scientist"},
        headers=admin["headers"],
    )
    assert prov_resp.status_code == 201
    new_user_id = prov_resp.json()["id"]

    # Admin updates user active status
    deactivate_resp = client.patch(
        f"/api/v1/admin/users/{new_user_id}/status",
        json={"is_active": False},
        headers=admin["headers"],
    )
    assert deactivate_resp.status_code == 200
    assert deactivate_resp.json()["is_active"] is False

    # Deactivated user cannot log in
    login_blocked = client.post(
        "/api/v1/auth/login",
        json={"email": "new.ds@dermai.org", "password": "Password123!"},
    )
    assert login_blocked.status_code == 403

    # Admin views audit logs
    audit_resp = client.get("/api/v1/admin/audit-logs", headers=admin["headers"])
    assert audit_resp.status_code == 200
    logs = audit_resp.json()
    assert len(logs) >= 2
    actions = [l["action"] for l in logs]
    assert "USER_PROVISIONED" in actions
    assert "USER_STATUS_UPDATED" in actions


# =============================================================================
# 8. Password Change Security
# =============================================================================

def test_authenticated_password_change(client):
    """Verifies that authenticated password change requires valid current password and invalidates old credentials."""
    user = register_and_login(client, "pw.change@dermai.org", "InitialPassword123!")

    # 1. Fails with incorrect current password
    fail_resp = client.post(
        "/api/v1/auth/change-password",
        json={"current_password": "WrongPassword999!", "new_password": "NewSecurePassword123!"},
        headers=user["headers"],
    )
    assert fail_resp.status_code == 400
    assert "incorrect current password" in fail_resp.json()["detail"].lower()

    # 2. Succeeds with correct current password
    success_resp = client.post(
        "/api/v1/auth/change-password",
        json={"current_password": "InitialPassword123!", "new_password": "NewSecurePassword123!"},
        headers=user["headers"],
    )
    assert success_resp.status_code == 200
    assert "successfully" in success_resp.json()["message"]

    # 3. Old password no longer works
    old_login = client.post(
        "/api/v1/auth/login",
        json={"email": user["email"], "password": "InitialPassword123!"},
    )
    assert old_login.status_code == 401

    # 4. New password works
    new_login = client.post(
        "/api/v1/auth/login",
        json={"email": user["email"], "password": "NewSecurePassword123!"},
    )
    assert new_login.status_code == 200
    assert "access_token" in new_login.json()
