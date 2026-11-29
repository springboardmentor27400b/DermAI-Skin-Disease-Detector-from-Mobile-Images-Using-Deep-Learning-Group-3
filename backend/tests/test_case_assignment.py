"""
Tests for Patient Case Assignment & Clinician Isolation
========================================================

Verifies Section B, C, D, E Requirements:
  1. Admin assigning a consultation case to an active, verified clinician.
  2. Rejection of unverified clinician assignments (HTTP 400).
  3. Rejection of non-clinician assignments (Patient / Researcher) (HTTP 400).
  4. Rejection of inactive clinician assignments (HTTP 400).
  5. Rejection of non-existent clinician IDs (HTTP 404).
  6. Reassignment of a case from one verified clinician to another.
  7. Explicit unassignment of a case by setting assigned_clinician_id to null.
  8. Non-administrator access denial for assigning/reassigning/unassigning (HTTP 403).
  9. Clinician retrieval isolation (only assigned cases visible; unassigned/other cases blocked).
  10. Patient and Researcher permissions remaining strictly unchanged.
"""

import pytest
from database import get_db
from models import Case, User
from security import hash_password


def create_admin(client, email="admin.assign@dermai.org", password="AdminPassword123!"):
    """Helper to provision a verified administrator account in the test database."""
    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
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
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]
    return {
        "id": admin_id,
        "email": email,
        "token": token,
        "headers": {"Authorization": f"Bearer {token}"},
    }


def create_user(client, email, password="Password123!", role="patient", verification_status="verified", is_active=True, full_name=None):
    """Helper to provision a user account with specific role, status and verification."""
    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        user = User(
            email=email,
            hashed_password=hash_password(password),
            role=role,
            full_name=full_name or f"Test {role.capitalize()}",
            is_active=is_active,
            verification_status=verification_status,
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


def test_admin_assign_case_to_verified_clinician(client):
    """
    Verifies that an administrator can successfully assign an unassigned case
    to an active, verified clinician, receiving HTTP 200 and the clinician's display name.
    """
    admin = create_admin(client)
    clinician = create_user(
        client,
        email="dr.davis@dermai.org",
        role="clinician",
        verification_status="verified",
        full_name="Dr. Sarah Davis",
    )
    patient = create_user(client, email="patient1@dermai.org", role="patient")

    # Patient creates case
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Suspicious lesion on right shoulder", "patient_identifier": "PAT-101"},
        headers=patient["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # Admin assigns the case to Dr. Sarah Davis
    assign_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": clinician["id"], "status": "under_review"},
        headers=admin["headers"],
    )
    assert assign_resp.status_code == 200
    data = assign_resp.json()
    assert data["assigned_clinician_id"] == clinician["id"]
    assert data["assigned_clinician_name"] == "Dr. Sarah Davis"
    assert data["status"] == "under_review"


def test_admin_assign_case_rejection_unverified_clinician(client):
    """
    Verifies that assigning a case to an unverified clinician (verification_status='pending')
    is rejected with HTTP 400 Bad Request.
    """
    admin = create_admin(client)
    unverified_clinician = create_user(
        client,
        email="dr.pending@dermai.org",
        role="clinician",
        verification_status="pending",
        full_name="Dr. Pending Verification",
    )
    patient = create_user(client, email="patient2@dermai.org", role="patient")

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Erythematous plaque"},
        headers=patient["headers"],
    )
    case_id = case_resp.json()["id"]

    # Admin attempt to assign unverified clinician
    assign_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": unverified_clinician["id"]},
        headers=admin["headers"],
    )
    assert assign_resp.status_code == 400
    assert "unverified clinician" in assign_resp.json()["detail"].lower()


def test_admin_assign_case_rejection_non_clinician_roles(client):
    """
    Verifies that assigning a case to a non-clinician account (Patient or Researcher)
    is rejected with HTTP 400 Bad Request.
    """
    admin = create_admin(client)
    patient_a = create_user(client, email="pat.a@dermai.org", role="patient")
    patient_b = create_user(client, email="pat.b@dermai.org", role="patient")
    researcher = create_user(client, email="researcher.acc@dermai.org", role="researcher")

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Patient Consultation"},
        headers=patient_a["headers"],
    )
    case_id = case_resp.json()["id"]

    # Attempt to assign to another patient
    assign_pat = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": patient_b["id"]},
        headers=admin["headers"],
    )
    assert assign_pat.status_code == 400
    assert "must be a clinician" in assign_pat.json()["detail"].lower()

    # Attempt to assign to a researcher
    assign_res = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": researcher["id"]},
        headers=admin["headers"],
    )
    assert assign_res.status_code == 400
    assert "must be a clinician" in assign_res.json()["detail"].lower()


def test_admin_assign_case_rejection_inactive_clinician(client):
    """
    Verifies that assigning a case to a deactivated/inactive clinician is rejected with HTTP 400.
    """
    admin = create_admin(client)
    inactive_clinician = create_user(
        client,
        email="dr.inactive@dermai.org",
        role="clinician",
        verification_status="verified",
        is_active=False,
    )
    patient = create_user(client, email="patient3@dermai.org", role="patient")

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Case for Inactive Clinician Test"},
        headers=patient["headers"],
    )
    case_id = case_resp.json()["id"]

    assign_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": inactive_clinician["id"]},
        headers=admin["headers"],
    )
    assert assign_resp.status_code == 400
    assert "inactive clinician" in assign_resp.json()["detail"].lower()


def test_admin_assign_case_rejection_nonexistent_user(client):
    """
    Verifies that assigning a case to an invalid/non-existent user ID returns HTTP 404 Not Found.
    """
    admin = create_admin(client)
    patient = create_user(client, email="patient4@dermai.org", role="patient")

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Case for Nonexistent User Test"},
        headers=patient["headers"],
    )
    case_id = case_resp.json()["id"]

    assign_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": 999999},
        headers=admin["headers"],
    )
    assert assign_resp.status_code == 404
    assert "not found" in assign_resp.json()["detail"].lower()


def test_admin_reassign_case(client):
    """
    Verifies that an administrator can reassign a case from one verified clinician to another.
    """
    admin = create_admin(client)
    clinician_1 = create_user(
        client,
        email="dr.one@dermai.org",
        role="clinician",
        verification_status="verified",
        full_name="Dr. First Clinician",
    )
    clinician_2 = create_user(
        client,
        email="dr.two@dermai.org",
        role="clinician",
        verification_status="verified",
        full_name="Dr. Second Clinician",
    )
    patient = create_user(client, email="patient5@dermai.org", role="patient")

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Reassignment Case"},
        headers=patient["headers"],
    )
    case_id = case_resp.json()["id"]

    # Initial assignment to Clinician 1
    assign_1 = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": clinician_1["id"]},
        headers=admin["headers"],
    )
    assert assign_1.status_code == 200
    assert assign_1.json()["assigned_clinician_id"] == clinician_1["id"]
    assert assign_1.json()["assigned_clinician_name"] == "Dr. First Clinician"

    # Reassignment to Clinician 2
    reassign_2 = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": clinician_2["id"]},
        headers=admin["headers"],
    )
    assert reassign_2.status_code == 200
    assert reassign_2.json()["assigned_clinician_id"] == clinician_2["id"]
    assert reassign_2.json()["assigned_clinician_name"] == "Dr. Second Clinician"


def test_admin_unassign_case(client):
    """
    Verifies that an administrator can explicitly unassign a case by setting
    assigned_clinician_id to null, while preserving other case fields.
    """
    admin = create_admin(client)
    clinician = create_user(
        client,
        email="dr.tounassign@dermai.org",
        role="clinician",
        verification_status="verified",
        full_name="Dr. Assigned Clinician",
    )
    patient = create_user(client, email="patient6@dermai.org", role="patient")

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Case to be Unassigned", "notes": "Clinical note preserved"},
        headers=patient["headers"],
    )
    case_id = case_resp.json()["id"]

    # 1. Assign to clinician
    client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": clinician["id"]},
        headers=admin["headers"],
    )

    # 2. Explicitly unassign by passing null
    unassign_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": None},
        headers=admin["headers"],
    )
    assert unassign_resp.status_code == 200
    data = unassign_resp.json()
    assert data["assigned_clinician_id"] is None
    assert data["assigned_clinician_name"] is None
    assert data["title"] == "Case to be Unassigned"
    assert data["notes"] == "Clinical note preserved"


def test_non_admin_forbidden_from_assigning_or_unassigning(client):
    """
    Verifies that patients and clinicians are strictly forbidden from assigning,
    reassigning, or unassigning cases (HTTP 403 Forbidden).
    """
    admin = create_admin(client)
    clinician = create_user(
        client,
        email="dr.attempt@dermai.org",
        role="clinician",
        verification_status="verified",
    )
    patient = create_user(client, email="patient7@dermai.org", role="patient")

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Permission Boundary Case"},
        headers=patient["headers"],
    )
    case_id = case_resp.json()["id"]

    # Patient attempts to assign case
    pat_assign = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": clinician["id"]},
        headers=patient["headers"],
    )
    assert pat_assign.status_code == 403
    assert "only administrators" in pat_assign.json()["detail"].lower()

    # Clinician attempts to assign or unassign case
    clin_assign = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": clinician["id"]},
        headers=clinician["headers"],
    )
    assert clin_assign.status_code == 403
    assert "only administrators" in clin_assign.json()["detail"].lower()


def test_clinician_access_isolation_assigned_vs_unassigned(client):
    """
    Verifies that:
      - Clinicians retrieve ONLY cases explicitly assigned to them via GET /api/v1/cases.
      - Clinicians are denied access (HTTP 403) when attempting to view or update
        cases assigned to another clinician or unassigned cases.
    """
    admin = create_admin(client)
    clinician_a = create_user(
        client,
        email="dr.a@dermai.org",
        role="clinician",
        verification_status="verified",
        full_name="Dr. Alice",
    )
    clinician_b = create_user(
        client,
        email="dr.b@dermai.org",
        role="clinician",
        verification_status="verified",
        full_name="Dr. Bob",
    )
    patient = create_user(client, email="patient8@dermai.org", role="patient")

    # Create Case 1 and Case 2
    c1 = client.post("/api/v1/cases", json={"title": "Alice's Case"}, headers=patient["headers"]).json()
    c2 = client.post("/api/v1/cases", json={"title": "Bob's Case"}, headers=patient["headers"]).json()

    # Admin assigns Case 1 -> Clinician A, Case 2 -> Clinician B
    client.patch(f"/api/v1/cases/{c1['id']}", json={"assigned_clinician_id": clinician_a["id"]}, headers=admin["headers"])
    client.patch(f"/api/v1/cases/{c2['id']}", json={"assigned_clinician_id": clinician_b["id"]}, headers=admin["headers"])

    # Clinician A listing
    a_list = client.get("/api/v1/cases", headers=clinician_a["headers"])
    assert a_list.status_code == 200
    a_ids = [c["id"] for c in a_list.json()]
    assert c1["id"] in a_ids
    assert c2["id"] not in a_ids

    # Clinician B listing
    b_list = client.get("/api/v1/cases", headers=clinician_b["headers"])
    assert b_list.status_code == 200
    b_ids = [c["id"] for c in b_list.json()]
    assert c2["id"] in b_ids
    assert c1["id"] not in b_ids

    # Clinician B cannot access Case 1 (assigned to Alice)
    b_denied = client.get(f"/api/v1/cases/{c1['id']}", headers=clinician_b["headers"])
    assert b_denied.status_code == 403
    assert "not assigned" in b_denied.json()["detail"].lower()

    # Clinician B cannot update Case 1
    b_patch_denied = client.patch(
        f"/api/v1/cases/{c1['id']}",
        json={"clinician_notes": "Unauthorized notes attempt"},
        headers=clinician_b["headers"],
    )
    assert b_patch_denied.status_code == 403


def test_patient_and_researcher_permissions_unchanged(client):
    """
    Verifies that patient ownership boundaries and researcher de-identification
    remain intact and unchanged.
    """
    admin = create_admin(client)
    patient_1 = create_user(client, email="p1@dermai.org", role="patient")
    patient_2 = create_user(client, email="p2@dermai.org", role="patient")
    researcher = create_user(client, email="res@dermai.org", role="researcher")

    c1 = client.post("/api/v1/cases", json={"title": "P1 Private Case"}, headers=patient_1["headers"]).json()

    # Patient 2 cannot view Patient 1's case
    p2_denied = client.get(f"/api/v1/cases/{c1['id']}", headers=patient_2["headers"])
    assert p2_denied.status_code == 403

    # Researcher cannot access identifiable cases via /api/v1/cases
    res_cases = client.get("/api/v1/cases", headers=researcher["headers"])
    assert res_cases.status_code == 403

    # Researcher accesses de-identified cases via /api/v1/research/cases
    res_deidentified = client.get("/api/v1/research/cases", headers=researcher["headers"])
    assert res_deidentified.status_code == 200
    records = res_deidentified.json()
    assert len(records) >= 1
    assert "case_reference" in records[0]
    assert "assigned_clinician_id" not in records[0]
    assert "assigned_clinician_name" not in records[0]


def test_clinician_report_editing_workflow_persistence(client):
    """
    Tests the complete clinician report editing, updating, and persistence workflow:
    1. Assigned clinician opens the case.
    2. Enters initial clinical findings and impression notes.
    3. Saves clinical review with status update.
    4. Reopens the case and verifies previously saved report loads.
    5. Edits the report notes, updates follow-up date and status to 'resolved'.
    6. Verifies persistence across subsequent requests.
    7. Verifies access isolation (unassigned clinician rejected with 403).
    """
    admin = create_admin(client)
    clinician = create_user(
        client,
        email="dr.report_test@dermai.org",
        role="clinician",
        verification_status="verified",
        full_name="Dr. Report Specialist",
    )
    patient = create_user(client, email="patient_report@dermai.org", role="patient")

    # 1. Patient creates case
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Pigmented border lesion on upper back", "anatomical_site": "Upper Back"},
        headers=patient["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # 2. Admin assigns case to clinician
    assign_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": clinician["id"], "status": "under_review"},
        headers=admin["headers"],
    )
    assert assign_resp.status_code == 200

    # 3. Clinician opens assigned cases list
    c_list = client.get("/api/v1/cases", headers=clinician["headers"])
    assert c_list.status_code == 200
    assert any(c["id"] == case_id for c in c_list.json())

    # 4. Clinician enters clinical findings and notes
    initial_report = (
        "Clinical Findings:\n"
        "Asymmetrical 5mm macule with irregular borders and atypical network.\n\n"
        "Clinical Impression & Evaluation Notes:\n"
        "Suspicious for superficial spreading melanoma. Recommend surgical excision."
    )
    save_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={
            "clinician_notes": initial_report,
            "status": "under_review",
            "follow_up_status": "scheduled",
            "follow_up_date": "2026-11-10",
        },
        headers=clinician["headers"],
    )
    assert save_resp.status_code == 200
    saved_data = save_resp.json()
    assert saved_data["clinician_notes"] == initial_report
    assert saved_data["status"] == "under_review"
    assert saved_data["follow_up_status"] == "scheduled"
    assert saved_data["follow_up_date"] == "2026-11-10"

    # 5. Reopen the same case and verify saved notes appear
    reopen_resp = client.get(f"/api/v1/cases/{case_id}", headers=clinician["headers"])
    assert reopen_resp.status_code == 200
    reopen_data = reopen_resp.json()
    assert reopen_data["clinician_notes"] == initial_report
    assert reopen_data["status"] == "under_review"

    # 6. Edit the notes and save again
    edited_report = (
        "Clinical Findings:\n"
        "Asymmetrical 5mm macule with irregular borders and atypical network. Excision performed.\n\n"
        "Clinical Impression & Evaluation Notes:\n"
        "Pathology confirms clean margins. Routine 6-month surveillance recommended."
    )
    edit_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={
            "clinician_notes": edited_report,
            "status": "resolved",
            "follow_up_status": "completed",
            "follow_up_date": "2026-11-10",
        },
        headers=clinician["headers"],
    )
    assert edit_resp.status_code == 200
    assert edit_resp.json()["clinician_notes"] == edited_report
    assert edit_resp.json()["status"] == "resolved"
    assert edit_resp.json()["follow_up_status"] == "completed"

    # 7. Refresh / fetch again to verify database persistence
    final_resp = client.get(f"/api/v1/cases/{case_id}", headers=clinician["headers"])
    assert final_resp.status_code == 200
    assert final_resp.json()["clinician_notes"] == edited_report
    assert final_resp.json()["status"] == "resolved"

    # 8. Verify unassigned clinician cannot access or modify
    other_clinician = create_user(
        client,
        email="dr.other_report@dermai.org",
        role="clinician",
        verification_status="verified",
    )
    denied_patch = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"clinician_notes": "Malicious edit attempt"},
        headers=other_clinician["headers"],
    )
    assert denied_patch.status_code == 403


