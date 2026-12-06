"""
DermAI — Complete Phase 7 & Phase 8 Verification Suite
Covers the full 12-item test matrix:
1. Patient can register, log in, view their own profile, create/view their own cases, and upload images.
2. Patient cannot access another patient's cases or privileged administration routes.
3. Clinician can view assigned cases and perform permitted review/note actions.
4. Clinician cannot access unassigned cases unless explicitly authorized by the backend.
5. Researcher cannot access restricted identifiable patient case data.
6. Data scientist / ML engineer cannot access restricted patient case data.
7. Administrator can perform only the administrative actions supported by the backend.
8. Invalid credentials fail safely.
9. Logout revokes the session as implemented by the backend.
10. Direct navigation to restricted pages does not expose protected information.
11. Image cropping, rotation, preview, quality warnings, and case image uploads still work.
12. Patient profile changes persist only if the supported update API confirms success.
"""

from fastapi.testclient import TestClient
from tests.conftest import auth_header, create_user, png_bytes
from app.models.analysis import AnalysisRecord

def test_matrix_1_patient_registration_login_profile_case_and_image(client: TestClient, db_session):
    # Register new patient
    email = "matrix_patient@example.com"
    pwd = "SecurePassword123!"
    reg = client.post(
        "/auth/register",
        json={"full_name": "Matrix Patient", "email": email, "password": pwd},
    )
    assert reg.status_code == 201
    assert reg.json()["role"] == "patient"

    # Login
    login = client.post("/auth/login", data={"username": email, "password": pwd})
    assert login.status_code == 200
    token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # View own profile
    profile = client.get("/patients/me", headers=headers)
    assert profile.status_code == 200
    assert profile.json()["patient_id"] == reg.json()["id"]

    # Create case
    case_res = client.post(
        "/cases",
        headers=headers,
        json={"body_location": "Right shoulder", "patient_notes": "Small pink spot"},
    )
    assert case_res.status_code == 201
    case_id = case_res.json()["id"]

    # Upload case image
    upload = client.post(
        f"/cases/{case_id}/images",
        headers=headers,
        files={"file": ("lesion.png", png_bytes(width=64, height=64), "image/png")},
        data={"image_source": "upload"},
    )
    assert upload.status_code == 201
    assert "processed_image_url" in upload.json()

    # View own cases
    cases_list = client.get("/cases", headers=headers)
    assert cases_list.status_code == 200
    assert any(c["id"] == case_id for c in cases_list.json()["items"])


def test_matrix_2_patient_cannot_access_other_patient_case_or_admin_routes(client: TestClient, db_session):
    p1 = create_user(db_session, "p1_matrix@example.com", "patient")
    p2 = create_user(db_session, "p2_matrix@example.com", "patient")
    h1 = auth_header(client, p1.email)
    h2 = auth_header(client, p2.email)

    # p1 creates case
    created = client.post("/cases", headers=h1, json={"body_location": "Neck"})
    c_id = created.json()["id"]

    # p2 tries to view p1's case -> 403
    forbidden_view = client.get(f"/cases/{c_id}", headers=h2)
    assert forbidden_view.status_code == 403

    # p2 tries to access admin routes -> 403
    forbidden_admin_users = client.get("/admin/users", headers=h2)
    assert forbidden_admin_users.status_code == 403

    forbidden_audit = client.get("/admin/audit-logs", headers=h2)
    assert forbidden_audit.status_code == 403


def test_matrix_3_clinician_can_view_assigned_case_and_add_clinical_notes(client: TestClient, db_session):
    patient = create_user(db_session, "p_clin@example.com", "patient")
    clinician = create_user(db_session, "clin_doc@example.com", "clinician")
    admin = create_user(db_session, "admin_ops@example.com", "administrator")

    p_head = auth_header(client, patient.email)
    c_head = auth_header(client, clinician.email)
    a_head = auth_header(client, admin.email)

    # Patient creates case
    c = client.post("/cases", headers=p_head, json={"body_location": "Back"}).json()
    case_id = c["id"]

    # Admin assigns clinician
    assign = client.post(
        f"/cases/{case_id}/assignments",
        headers=a_head,
        json={"clinician_id": clinician.id},
    )
    assert assign.status_code == 201

    # Clinician views assigned case
    detail = client.get(f"/cases/{case_id}", headers=c_head)
    assert detail.status_code == 200

    # Clinician adds clinical note
    note = client.post(
        f"/cases/{case_id}/notes",
        headers=c_head,
        json={"content": "Benign appearance. Re-evaluate in 6 months."},
    )
    assert note.status_code == 201
    assert note.json()["note_kind"] == "clinical"


def test_matrix_4_clinician_cannot_access_unassigned_cases(client: TestClient, db_session):
    patient = create_user(db_session, "p_unassign@example.com", "patient")
    clinician = create_user(db_session, "c_unassign@example.com", "clinician")
    p_head = auth_header(client, patient.email)
    c_head = auth_header(client, clinician.email)

    c = client.post("/cases", headers=p_head, json={"body_location": "Cheek"}).json()
    case_id = c["id"]

    # Unassigned clinician is denied
    denied = client.get(f"/cases/{case_id}", headers=c_head)
    assert denied.status_code == 403

    # Listing assigned cases returns 0
    listed = client.get("/cases", headers=c_head)
    assert listed.status_code == 200
    assert not any(item["id"] == case_id for item in listed.json()["items"])


def test_matrix_5_researcher_cannot_access_identifiable_patient_cases(client: TestClient, db_session):
    patient = create_user(db_session, "p_res@example.com", "patient")
    researcher = create_user(db_session, "res_matrix@example.com", "researcher")
    p_head = auth_header(client, patient.email)
    r_head = auth_header(client, researcher.email)

    c = client.post(
        "/cases",
        headers=p_head,
        json={"body_location": "Leg", "patient_notes": "Sensitive symptom info"},
    ).json()

    # Researcher cannot access identifiable cases endpoint
    assert client.get("/cases", headers=r_head).status_code == 403
    assert client.get(f"/cases/{c['id']}", headers=r_head).status_code == 403

    # Researcher CAN access de-identified research endpoint
    res_data = client.get("/research/cases", headers=r_head)
    assert res_data.status_code == 200
    items = res_data.json()["items"]
    assert all("patient_notes" not in item for item in items)
    assert all("email" not in item for item in items)


def test_matrix_6_data_scientist_cannot_access_identifiable_patient_cases(client: TestClient, db_session):
    patient = create_user(db_session, "p_ds@example.com", "patient")
    ds = create_user(db_session, "ds_matrix@example.com", "data_scientist")
    p_head = auth_header(client, patient.email)
    ds_head = auth_header(client, ds.email)

    client.post("/cases", headers=p_head, json={"body_location": "Arm"})

    # Denied from identifiable clinical cases
    assert client.get("/cases", headers=ds_head).status_code == 403

    # Allowed on ML metadata endpoints
    assert client.get("/ml/images", headers=ds_head).status_code == 200
    assert client.get("/ml/analyses", headers=ds_head).status_code == 200

def test_data_scientist_analysis_response_excludes_patient_identifiers_and_internal_payload(
    client: TestClient, db_session
):
    patient = create_user(db_session, "privacy_patient@example.com", "patient")
    ds = create_user(db_session, "privacy_ds@example.com", "data_scientist")
    patient_headers = auth_header(client, patient.email)
    ds_headers = auth_header(client, ds.email)

    case_response = client.post(
        "/cases",
        headers=patient_headers,
        json={
            "body_location": "Arm",
            "patient_notes": "PRIVATE_PATIENT_NOTE_12345",
        },
    )
    assert case_response.status_code == 201
    case_id = case_response.json()["id"]

    record = AnalysisRecord(
        case_id=case_id,
        status="completed",
        model_version="privacy-test-model",
        prediction_label="BCC",
        prediction_confidence=0.72,
        prediction_payload={
            "top_predictions": [{"class": "BCC", "probability": 0.72}],
            "explainability_artifact_key": "PRIVATE_ARTIFACT_KEY_12345",
        },
        summary="Experimental image classification completed; not a medical diagnosis.",
    )
    db_session.add(record)
    db_session.commit()

    response = client.get("/ml/analyses", headers=ds_headers)

    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 1
    matching_items = [
        entry for entry in data["items"]
        if entry["analysis_id"] == record.id
    ]
    assert len(matching_items) == 1

    item = matching_items[0]


    # Explicitly document the fields currently exposed to Data Scientists.
    assert set(item.keys()) == {
        "analysis_id",
        "status",
        "model_version",
        "prediction_label",
        "prediction_confidence",
        "summary",
        "created_at",
    }

    # Patient identifiers and internal data must not be exposed.
    forbidden_fields = {
        "case_id",
        "image_id",
        "patient_id",
        "patient_name",
        "patient_email",
        "patient_notes",
        "prediction_payload",
        "explainability_artifact_key",
        "image_url",
        "processed_image_url",
    }
    assert forbidden_fields.isdisjoint(item.keys())
    assert "PRIVATE_PATIENT_NOTE_12345" not in response.text
    assert "PRIVATE_ARTIFACT_KEY_12345" not in response.text
    assert patient.email not in response.text

    # Data Scientists remain blocked from identifiable case endpoints.
    assert client.get("/cases", headers=ds_headers).status_code == 403

def test_matrix_7_admin_can_perform_only_supported_administrative_actions(client: TestClient, db_session):
    admin = create_user(db_session, "admin_action@example.com", "administrator")
    a_head = auth_header(client, admin.email)

    # 1. Admin can list users
    users = client.get("/admin/users", headers=a_head)
    assert users.status_code == 200

    # 2. Admin can create privileged user (e.g. clinician)
    created_user = client.post(
        "/admin/users",
        headers=a_head,
        json={
            "full_name": "New Clinician",
            "email": "new_clinician@example.com",
            "password": "Password123!",
            "role": "clinician",
        },
    )
    assert created_user.status_code == 201

    # 3. Admin CANNOT grant administrator role
    elevate = client.patch(
        f"/admin/users/{created_user.json()['id']}/role",
        headers=a_head,
        json={"role": "administrator"},
    )
    assert elevate.status_code == 422

    # 4. Admin case inspection strips private clinical notes
    patient = create_user(db_session, "p_admin_test@example.com", "patient")
    p_head = auth_header(client, patient.email)
    c = client.post(
        "/cases",
        headers=p_head,
        json={"patient_notes": "Super secret patient note"},
    ).json()

    admin_view = client.get(f"/cases/{c['id']}", headers=a_head)
    assert admin_view.status_code == 200
    assert admin_view.json()["patient_notes"] is None
    assert admin_view.json()["notes"] == []


def test_matrix_8_invalid_credentials_fail_safely(client: TestClient):
    # Non-existent user
    bad_login = client.post(
        "/auth/login",
        data={"username": "does_not_exist@example.com", "password": "WrongPassword!"},
    )
    assert bad_login.status_code == 401
    assert "WrongPassword!" not in bad_login.text


def test_matrix_9_logout_revokes_session(client: TestClient, db_session):
    patient = create_user(db_session, "p_logout@example.com", "patient")
    login = client.post(
        "/auth/login",
        data={"username": patient.email, "password": "password12"},
    )
    token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Verify token works
    assert client.get("/auth/me", headers=headers).status_code == 200

    # Logout
    logout = client.post("/auth/logout", headers=headers)
    assert logout.status_code == 200

    # Verify token is now revoked
    assert client.get("/auth/me", headers=headers).status_code == 401


def test_matrix_10_unauthenticated_requests_blocked(client: TestClient):
    assert client.get("/cases").status_code == 401
    assert client.get("/patients/me").status_code == 401
    assert client.get("/admin/users").status_code == 401
    assert client.get("/research/cases").status_code == 401
    assert client.get("/ml/images").status_code == 401


def test_matrix_11_image_upload_quality_and_validation(client: TestClient, db_session):
    patient = create_user(db_session, "p_img_qual@example.com", "patient")
    headers = auth_header(client, patient.email)

    # Standalone sandbox upload
    sandbox_res = client.post(
        "/images/upload",
        headers=headers,
        files={"file": ("test.png", png_bytes(width=128, height=128), "image/png")},
    )
    assert sandbox_res.status_code == 200
    assert "quality_assessment" in sandbox_res.json()
    assert sandbox_res.json()["processed_dimensions"] == {"width": 512, "height": 512}


def test_matrix_12_patient_profile_persistence_and_validation(client: TestClient, db_session):
    patient = create_user(db_session, "p_prof_persist@example.com", "patient")
    headers = auth_header(client, patient.email)

    # Valid update
    update_res = client.patch(
        "/patients/me",
        headers=headers,
        json={
            "year_of_birth": 1988,
            "gender": "female",
            "medical_history": "History of eczema.",
            "known_allergies": "Penicillin",
        },
    )
    assert update_res.status_code == 200
    data = update_res.json()
    assert data["year_of_birth"] == 1988
    assert data["gender"] == "female"
    assert data["medical_history"] == "History of eczema."
    assert data["known_allergies"] == "Penicillin"

    # Fetch to confirm persistence
    fetched = client.get("/patients/me", headers=headers)
    assert fetched.status_code == 200
    assert fetched.json()["year_of_birth"] == 1988
    assert fetched.json()["gender"] == "female"

    # Invalid gender rejected by validation
    invalid_gender = client.patch(
        "/patients/me",
        headers=headers,
        json={"gender": "invalid_gender_val"},
    )
    assert invalid_gender.status_code == 422


def test_role_switching_and_dashboard_contracts(client: TestClient, db_session):
    """
    Verifies that switching between accounts with different roles yields the correct
    authenticated user profile, navigation data, and role-boundary enforcement.
    """
    # 1. Setup accounts for all 5 roles
    patient = create_user(db_session, "switch_p@example.com", "patient", "password12", "Patient User")
    clinician = create_user(db_session, "switch_c@example.com", "clinician", "password12", "Dr. Clinician")
    researcher = create_user(db_session, "switch_r@example.com", "researcher", "password12", "Researcher User")
    data_scientist = create_user(db_session, "switch_ds@example.com", "data_scientist", "password12", "Data Scientist User")
    admin = create_user(db_session, "switch_a@example.com", "administrator", "password12", "Administrator User")

    # Step A: Login as Patient
    p_head = auth_header(client, patient.email)
    p_me = client.get("/auth/me", headers=p_head).json()
    assert p_me["role"] == "patient"
    assert p_me["full_name"] == "Patient User"
    assert client.get("/patients/me", headers=p_head).status_code == 200
    assert client.get("/cases", headers=p_head).status_code == 200
    assert client.get("/admin/users", headers=p_head).status_code == 403
    assert client.get("/research/cases", headers=p_head).status_code == 403

    # Step B: Switch to Clinician
    c_head = auth_header(client, clinician.email)
    c_me = client.get("/auth/me", headers=c_head).json()
    assert c_me["role"] == "clinician"
    assert c_me["full_name"] == "Dr. Clinician"
    assert client.get("/cases", headers=c_head).status_code == 200
    assert client.get("/patients/me", headers=c_head).status_code == 403
    assert client.get("/admin/users", headers=c_head).status_code == 403

    # Step C: Switch to Researcher
    r_head = auth_header(client, researcher.email)
    r_me = client.get("/auth/me", headers=r_head).json()
    assert r_me["role"] == "researcher"
    assert r_me["full_name"] == "Researcher User"
    assert client.get("/research/cases", headers=r_head).status_code == 200
    assert client.get("/cases", headers=r_head).status_code == 403
    assert client.get("/admin/users", headers=r_head).status_code == 403

    # Step D: Switch to Data Scientist
    ds_head = auth_header(client, data_scientist.email)
    ds_me = client.get("/auth/me", headers=ds_head).json()
    assert ds_me["role"] == "data_scientist"
    assert ds_me["full_name"] == "Data Scientist User"
    assert client.get("/ml/images", headers=ds_head).status_code == 200
    assert client.get("/ml/analyses", headers=ds_head).status_code == 200
    assert client.get("/cases", headers=ds_head).status_code == 403

    # Step E: Switch to Administrator
    a_head = auth_header(client, admin.email)
    a_me = client.get("/auth/me", headers=a_head).json()
    assert a_me["role"] == "administrator"
    assert a_me["full_name"] == "Administrator User"
    assert client.get("/admin/users", headers=a_head).status_code == 200
    assert client.get("/admin/audit-logs", headers=a_head).status_code == 200
    assert client.get("/cases", headers=a_head).status_code == 200
    assert client.get("/patients/me", headers=a_head).status_code == 403

    # Step F: Admin provisions a new clinician via existing admin provisioning flow
    prov = client.post(
        "/admin/users",
        headers=a_head,
        json={
            "full_name": "Provisioned Clinician",
            "email": "prov_clinician@example.com",
            "password": "Password123!",
            "role": "clinician",
        },
    )
    assert prov.status_code == 201
    assert prov.json()["role"] == "clinician"

    # Step G: Switch to the newly provisioned clinician
    prov_head = auth_header(client, "prov_clinician@example.com", "Password123!")
    prov_me = client.get("/auth/me", headers=prov_head).json()
    assert prov_me["role"] == "clinician"
    assert prov_me["full_name"] == "Provisioned Clinician"
