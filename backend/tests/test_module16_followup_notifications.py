"""
Module 16 Regression Test Suite:
Follow-up Notifications & Alert System Integration
Verifies dynamic in-app follow-up notifications (Upcoming & Overdue),
RBAC, data safety, deduplication, and non-regression of existing notifications.
"""

from datetime import datetime, timedelta, timezone
import pytest
from dependencies import get_db
from models import Case, Prediction, UploadedImage, User
from security import hash_password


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
            full_name=full_name or email.split("@")[0].capitalize(),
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

    login_resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]
    return {
        "id": user_id,
        "email": email,
        "token": token,
        "headers": {"Authorization": f"Bearer {token}"},
    }


def test_upcoming_followup_notification_returned(client):
    """1. An upcoming follow-up generates a 'followup_upcoming' notification."""
    patient = create_user(client, "patient.upcoming@dermai.org", role="patient")
    upcoming_date = (datetime.now(timezone.utc) + timedelta(days=7)).strftime("%Y-%m-%d")

    # Create patient case
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Upcoming Follow-up Case", "patient_age": 42},
        headers=patient["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # Set follow-up in DB
    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        c = db.query(Case).filter(Case.id == case_id).first()
        c.follow_up_date = upcoming_date
        c.follow_up_status = "scheduled"
        db.commit()
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass

    # Fetch notifications
    notif_resp = client.get("/api/v1/notifications", headers=patient["headers"])
    assert notif_resp.status_code == 200
    data = notif_resp.json()
    assert data["total"] >= 1

    followup_notifs = [n for n in data["notifications"] if n.get("type") == "followup_upcoming"]
    assert len(followup_notifs) == 1
    n = followup_notifs[0]
    assert n["case_id"] == case_id
    assert n["severity"] == "warning"
    assert n["follow_up_date"] == upcoming_date
    assert "Upcoming" in n["title"]
    assert n["read"] is False


def test_overdue_followup_notification_returned(client):
    """2. An overdue follow-up generates a 'followup_overdue' notification with high severity."""
    patient = create_user(client, "patient.overdue@dermai.org", role="patient")
    past_date = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d")

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Overdue Follow-up Case", "patient_age": 55},
        headers=patient["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        c = db.query(Case).filter(Case.id == case_id).first()
        c.follow_up_date = past_date
        c.follow_up_status = "scheduled"
        db.commit()
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass

    notif_resp = client.get("/api/v1/notifications", headers=patient["headers"])
    assert notif_resp.status_code == 200
    data = notif_resp.json()

    followup_notifs = [n for n in data["notifications"] if n.get("type") == "followup_overdue"]
    assert len(followup_notifs) == 1
    n = followup_notifs[0]
    assert n["case_id"] == case_id
    assert n["severity"] == "high"
    assert n["follow_up_date"] == past_date
    assert "Overdue" in n["title"]
    assert n["read"] is False


def test_followup_without_date_does_not_generate_alert(client):
    """3. Follow-up without a date does not generate an alert."""
    patient = create_user(client, "patient.nodate@dermai.org", role="patient")

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "No Date Case", "patient_age": 30},
        headers=patient["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # Explicitly ensure date is None and status is none
    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        c = db.query(Case).filter(Case.id == case_id).first()
        c.follow_up_date = None
        c.follow_up_status = "none"
        db.commit()
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass

    notif_resp = client.get("/api/v1/notifications", headers=patient["headers"])
    assert notif_resp.status_code == 200
    data = notif_resp.json()

    followup_notifs = [n for n in data["notifications"] if n.get("category") == "follow_up"]
    assert len(followup_notifs) == 0


def test_existing_notifications_remain_available(client):
    """4. Existing prediction notifications remain available alongside follow-up alerts."""
    patient = create_user(client, "patient.existingnotifs@dermai.org", role="patient")
    upcoming_date = (datetime.now(timezone.utc) + timedelta(days=14)).strftime("%Y-%m-%d")

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Case with Analysis & Follow-up"},
        headers=patient["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        c = db.query(Case).filter(Case.id == case_id).first()
        c.follow_up_date = upcoming_date
        c.follow_up_status = "scheduled"

        # Add a simulated prediction
        pred = Prediction(
            case_id=case_id,
            image_id=None,
            predicted_class="Nevus",
            confidence="92.5",
            model_version="1.0.0-resnet18-cbam",
        )
        db.add(pred)
        db.commit()
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass

    notif_resp = client.get("/api/v1/notifications", headers=patient["headers"])
    assert notif_resp.status_code == 200
    data = notif_resp.json()

    types = [n.get("type") for n in data["notifications"]]
    assert "analysis_completed" in types
    assert "followup_upcoming" in types


def test_duplicate_followup_alerts_not_generated(client):
    """5. Deduplication ensures only 1 follow-up alert per case."""
    patient = create_user(client, "patient.dedup@dermai.org", role="patient")
    past_date = (datetime.now(timezone.utc) - timedelta(days=3)).strftime("%Y-%m-%d")

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Dedup Case"},
        headers=patient["headers"],
    )
    case_id = case_resp.json()["id"]

    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        c = db.query(Case).filter(Case.id == case_id).first()
        c.follow_up_date = past_date
        c.follow_up_status = "scheduled"
        db.commit()
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass

    notif_resp = client.get("/api/v1/notifications", headers=patient["headers"])
    assert notif_resp.status_code == 200
    data = notif_resp.json()

    followup_notifs = [n for n in data["notifications"] if n.get("case_id") == case_id and n.get("category") == "follow_up"]
    assert len(followup_notifs) == 1


def test_patient_cannot_see_other_patient_followup_notifications(client):
    """6. Patients can only see follow-up notifications for their own cases."""
    patient_a = create_user(client, "patient.alice@dermai.org", role="patient")
    patient_b = create_user(client, "patient.bob@dermai.org", role="patient")
    future_date = (datetime.now(timezone.utc) + timedelta(days=5)).strftime("%Y-%m-%d")

    # Patient A creates a case with follow-up
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Alice Private Case"},
        headers=patient_a["headers"],
    )
    alice_case_id = case_resp.json()["id"]

    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        c = db.query(Case).filter(Case.id == alice_case_id).first()
        c.follow_up_date = future_date
        c.follow_up_status = "scheduled"
        db.commit()
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass

    # Patient B fetches notifications
    bob_notifs_resp = client.get("/api/v1/notifications", headers=patient_b["headers"])
    assert bob_notifs_resp.status_code == 200
    bob_data = bob_notifs_resp.json()

    # Bob must NOT see Alice's case or follow-up
    bob_case_ids = [n.get("case_id") for n in bob_data["notifications"]]
    assert alice_case_id not in bob_case_ids


def test_clinician_cannot_access_unauthorized_cases(client):
    """7. Clinicians can only see follow-ups for assigned or owned cases."""
    patient = create_user(client, "patient.caseowner@dermai.org", role="patient")
    clinician_assigned = create_user(client, "dr.assigned@dermai.org", role="clinician", verification_status="verified")
    clinician_unassigned = create_user(client, "dr.unassigned@dermai.org", role="clinician", verification_status="verified")
    future_date = (datetime.now(timezone.utc) + timedelta(days=10)).strftime("%Y-%m-%d")

    # Case created and assigned to clinician_assigned
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Assigned Consultation Case"},
        headers=patient["headers"],
    )
    case_id = case_resp.json()["id"]

    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        c = db.query(Case).filter(Case.id == case_id).first()
        c.assigned_clinician_id = clinician_assigned["id"]
        c.follow_up_date = future_date
        c.follow_up_status = "scheduled"
        db.commit()
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass

    # Assigned clinician sees the notification
    assigned_resp = client.get("/api/v1/notifications", headers=clinician_assigned["headers"])
    assert assigned_resp.status_code == 200
    assigned_data = assigned_resp.json()
    assert any(n.get("case_id") == case_id and n.get("category") == "follow_up" for n in assigned_data["notifications"])

    # Unassigned clinician does NOT see the notification
    unassigned_resp = client.get("/api/v1/notifications", headers=clinician_unassigned["headers"])
    assert unassigned_resp.status_code == 200
    unassigned_data = unassigned_resp.json()
    assert not any(n.get("case_id") == case_id for n in unassigned_data["notifications"])


def test_admin_can_view_all_followup_notifications(client):
    """8. System Administrator can view follow-up notifications across all cases."""
    admin = create_user(client, "admin.notif@dermai.org", role="admin", verification_status="verified")
    patient = create_user(client, "patient.foradmin@dermai.org", role="patient")
    future_date = (datetime.now(timezone.utc) + timedelta(days=3)).strftime("%Y-%m-%d")

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Admin Observable Case"},
        headers=patient["headers"],
    )
    case_id = case_resp.json()["id"]

    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        c = db.query(Case).filter(Case.id == case_id).first()
        c.follow_up_date = future_date
        c.follow_up_status = "scheduled"
        db.commit()
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass

    admin_resp = client.get("/api/v1/notifications", headers=admin["headers"])
    assert admin_resp.status_code == 200
    admin_data = admin_resp.json()
    assert any(n.get("case_id") == case_id and n.get("category") == "follow_up" for n in admin_data["notifications"])


def test_invalid_or_missing_followup_data_handled_safely(client):
    """9. Malformed follow-up dates and completed statuses are handled safely without 500 error."""
    patient = create_user(client, "patient.safedata@dermai.org", role="patient")

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Malformed Follow-up Case"},
        headers=patient["headers"],
    )
    case_id = case_resp.json()["id"]

    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        c = db.query(Case).filter(Case.id == case_id).first()
        c.follow_up_date = "invalid-date-format-xyz"
        c.follow_up_status = "scheduled"
        db.commit()
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass

    # Malformed date safely skipped, endpoint succeeds
    notif_resp = client.get("/api/v1/notifications", headers=patient["headers"])
    assert notif_resp.status_code == 200
    data = notif_resp.json()
    assert not any(n.get("case_id") == case_id and n.get("category") == "follow_up" for n in data["notifications"])

    # Completed status also skips alert
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        c = db.query(Case).filter(Case.id == case_id).first()
        c.follow_up_date = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%d")
        c.follow_up_status = "completed"
        db.commit()
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass

    notif_resp2 = client.get("/api/v1/notifications", headers=patient["headers"])
    assert notif_resp2.status_code == 200
    data2 = notif_resp2.json()
    assert not any(n.get("case_id") == case_id and n.get("category") == "follow_up" for n in data2["notifications"])


def test_existing_followup_scheduling_behavior_unchanged(client):
    """10. Clinicians can schedule follow-up; patients are rejected from altering clinician schedule."""
    patient = create_user(client, "patient.sched@dermai.org", role="patient")
    clinician = create_user(client, "dr.scheduler@dermai.org", role="clinician", verification_status="verified")
    admin = create_user(client, "admin.assigner@dermai.org", role="admin", verification_status="verified")

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Scheduling Test Case"},
        headers=patient["headers"],
    )
    case_id = case_resp.json()["id"]

    # Admin assigns case to clinician
    assign_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"assigned_clinician_id": clinician["id"]},
        headers=admin["headers"],
    )
    assert assign_resp.status_code == 200

    # Clinician schedules follow-up via PATCH
    sched_date = (datetime.now(timezone.utc) + timedelta(days=21)).strftime("%Y-%m-%d")
    patch_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={
            "follow_up_date": sched_date,
            "follow_up_status": "scheduled",
            "clinician_notes": "Clinical review scheduled.",
        },
        headers=clinician["headers"],
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["follow_up_date"] == sched_date
    assert patch_resp.json()["follow_up_status"] == "scheduled"

    # Patient attempts to modify follow-up fields (patient role is restricted from altering follow-up)
    patient_patch_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"follow_up_date": "2099-01-01", "follow_up_status": "cancelled"},
        headers=patient["headers"],
    )
    # The patch endpoint succeeds for title/notes but ignores patient follow_up changes
    assert patient_patch_resp.status_code == 200
    assert patient_patch_resp.json()["follow_up_date"] == sched_date
    assert patient_patch_resp.json()["follow_up_status"] == "scheduled"
