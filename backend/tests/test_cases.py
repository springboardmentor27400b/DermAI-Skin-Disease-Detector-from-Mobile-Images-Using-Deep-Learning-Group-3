"""
Tests for Consultation Case Management Endpoints
================================================
Milestone 1 Verification:
  - POST   /api/v1/cases
  - GET    /api/v1/cases
  - GET    /api/v1/cases/{case_id}
  - DELETE /api/v1/cases/{case_id}
"""


def test_create_case_success(client, auth_user):
    """
    Verifies that an authenticated user can create a consultation case
    with title and optional clinical notes, receiving HTTP 201.
    """
    payload = {
        "title": "Left Forearm Erythematous Plaque",
        "notes": "Patient presents with a 3-week history of mild pruritus with raised erythematous borders.",
    }
    response = client.post("/api/v1/cases", json=payload, headers=auth_user["headers"])
    assert response.status_code == 201

    data = response.json()
    assert data["id"] is not None
    assert data["title"] == payload["title"]
    assert data["notes"] == payload["notes"]
    assert data["status"] == "created"
    assert data["owner_id"] == auth_user["id"]
    assert "created_at" in data


def test_create_case_without_notes(client, auth_user):
    """
    Verifies that clinical notes are optional when creating a case.
    """
    payload = {"title": "Pigmented Macule - Right Malar"}
    response = client.post("/api/v1/cases", json=payload, headers=auth_user["headers"])
    assert response.status_code == 201

    data = response.json()
    assert data["title"] == payload["title"]
    assert data["notes"] is None


def test_create_case_unauthorized(client):
    """
    Verifies that unauthenticated requests to create a case are rejected with HTTP 401.
    """
    response = client.post("/api/v1/cases", json={"title": "Unauthenticated Case"})
    assert response.status_code == 401


def test_create_case_validation_errors(client, auth_user):
    """
    Verifies that empty titles or titles exceeding 200 characters trigger HTTP 422.
    """
    # Empty title
    empty_resp = client.post(
        "/api/v1/cases",
        json={"title": ""},
        headers=auth_user["headers"],
    )
    assert empty_resp.status_code == 422

    # Title exceeding 200 characters
    long_resp = client.post(
        "/api/v1/cases",
        json={"title": "A" * 201},
        headers=auth_user["headers"],
    )
    assert long_resp.status_code == 422


def test_list_cases_empty(client, auth_user):
    """
    Verifies that GET /api/v1/cases returns an empty list when the user has no cases.
    """
    response = client.get("/api/v1/cases", headers=auth_user["headers"])
    assert response.status_code == 200
    assert response.json() == []


def test_list_cases_order_and_multiplicity(client, auth_user):
    """
    Verifies that multiple cases are returned ordered by created_at descending.
    """
    client.post(
        "/api/v1/cases",
        json={"title": "First Case"},
        headers=auth_user["headers"],
    )
    client.post(
        "/api/v1/cases",
        json={"title": "Second Case"},
        headers=auth_user["headers"],
    )

    response = client.get("/api/v1/cases", headers=auth_user["headers"])
    assert response.status_code == 200

    cases = response.json()
    assert len(cases) == 2
    # Reverse chronological order: second case should be first
    assert cases[0]["title"] == "Second Case"
    assert cases[1]["title"] == "First Case"


def test_user_case_isolation(client, auth_user):
    """
    Verifies that cases created by User A are strictly isolated and NOT visible to User B.
    """
    # User A creates a case
    client.post(
        "/api/v1/cases",
        json={"title": "User A Private Case"},
        headers=auth_user["headers"],
    )

    # Register and log in User B
    b_creds = {"email": "user_b@dermai.org", "password": "UserBPassword123!"}
    client.post("/api/v1/auth/register", json=b_creds)
    b_login = client.post("/api/v1/auth/login", json=b_creds)
    b_headers = {"Authorization": f"Bearer {b_login.json()['access_token']}"}

    # User B queries cases
    b_cases = client.get("/api/v1/cases", headers=b_headers).json()
    assert len(b_cases) == 0


def test_get_and_delete_case(client, auth_user):
    """
    Verifies retrieving a specific case by ID and deleting it via HTTP 204.
    """
    created = client.post(
        "/api/v1/cases",
        json={"title": "Case to Delete", "notes": "Temporary audit record."},
        headers=auth_user["headers"],
    ).json()
    case_id = created["id"]

    # Retrieve case
    get_resp = client.get(f"/api/v1/cases/{case_id}", headers=auth_user["headers"])
    assert get_resp.status_code == 200
    assert get_resp.json()["id"] == case_id

    # Delete case
    del_resp = client.delete(f"/api/v1/cases/{case_id}", headers=auth_user["headers"])
    assert del_resp.status_code == 204

    # Confirm case is no longer found
    post_del_resp = client.get(f"/api/v1/cases/{case_id}", headers=auth_user["headers"])
    assert post_del_resp.status_code == 404


def test_update_case_details_and_status(client, auth_user):
    """
    Verifies that a case owner can update title, notes, anatomical_site,
    and change status to Active, Completed, or Closed.
    """
    created = client.post(
        "/api/v1/cases",
        json={"title": "Initial Title", "notes": "Initial Notes", "anatomical_site": "Arm"},
        headers=auth_user["headers"],
    ).json()
    case_id = created["id"]
    assert created["status"] == "created"

    # Update title, notes, and status to Active
    update_payload = {
        "title": "Updated Title",
        "notes": "Updated clinical observations",
        "anatomical_site": "Left Forearm",
        "status": "Active",
    }
    patch_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json=update_payload,
        headers=auth_user["headers"],
    )
    assert patch_resp.status_code == 200
    updated = patch_resp.json()
    assert updated["title"] == "Updated Title"
    assert updated["notes"] == "Updated clinical observations"
    assert updated["anatomical_site"] == "Left Forearm"
    assert updated["status"] == "Active"

    # Update status to Completed
    comp_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"status": "Completed"},
        headers=auth_user["headers"],
    )
    assert comp_resp.status_code == 200
    assert comp_resp.json()["status"] == "Completed"

    # Update status to Closed
    close_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"status": "Closed"},
        headers=auth_user["headers"],
    )
    assert close_resp.status_code == 200
    assert close_resp.json()["status"] == "Closed"


def test_update_case_isolation(client, auth_user):
    """
    Verifies that User B cannot edit or update status of User A's case (returns 403 Forbidden).
    """
    # User A creates a case
    created = client.post(
        "/api/v1/cases",
        json={"title": "User A Private Case"},
        headers=auth_user["headers"],
    ).json()
    case_id = created["id"]

    # User B logs in
    b_creds = {"email": "user_b_edit@dermai.org", "password": "UserBPassword123!"}
    client.post("/api/v1/auth/register", json=b_creds)
    b_login = client.post("/api/v1/auth/login", json=b_creds)
    b_headers = {"Authorization": f"Bearer {b_login.json()['access_token']}"}

    # User B attempts to patch User A's case
    forbidden_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json={"title": "Hacked Title", "status": "Closed"},
        headers=b_headers,
    )
    assert forbidden_resp.status_code == 403
    assert "Access forbidden" in forbidden_resp.json()["detail"]


def test_case_status_filter_case_insensitivity_and_all(client, auth_user):
    """
    Verifies that the status filter supports case-insensitivity, normalization,
    and 'all' matching for all case statuses.
    """
    # Create 3 cases
    c1 = client.post(
        "/api/v1/cases",
        json={"title": "Case Active"},
        headers=auth_user["headers"],
    ).json()
    client.patch(
        f"/api/v1/cases/{c1['id']}",
        json={"status": "Active"},
        headers=auth_user["headers"],
    )

    c2 = client.post(
        "/api/v1/cases",
        json={"title": "Case Under Review"},
        headers=auth_user["headers"],
    ).json()
    client.patch(
        f"/api/v1/cases/{c2['id']}",
        json={"status": "under_review"},
        headers=auth_user["headers"],
    )

    c3 = client.post(
        "/api/v1/cases",
        json={"title": "Case Created Default"},
        headers=auth_user["headers"],
    ).json()

    # 1. status=all should return all cases
    all_resp = client.get("/api/v1/cases?status=all", headers=auth_user["headers"])
    assert all_resp.status_code == 200
    ids = [c["id"] for c in all_resp.json()]
    assert c1["id"] in ids and c2["id"] in ids and c3["id"] in ids

    # 2. Case-insensitive 'active' matching 'Active'
    active_resp = client.get("/api/v1/cases?status=active", headers=auth_user["headers"])
    assert active_resp.status_code == 200
    active_ids = [c["id"] for c in active_resp.json()]
    assert c1["id"] in active_ids
    assert c2["id"] not in active_ids

    upper_active = client.get("/api/v1/cases?status=ACTIVE", headers=auth_user["headers"])
    assert upper_active.status_code == 200
    assert c1["id"] in [c["id"] for c in upper_active.json()]

    # 3. Normalized 'under-review' and 'Under Review' matching 'under_review'
    review_resp1 = client.get("/api/v1/cases?status=under_review", headers=auth_user["headers"])
    assert review_resp1.status_code == 200
    assert c2["id"] in [c["id"] for c in review_resp1.json()]

    review_resp2 = client.get("/api/v1/cases?status=Under Review", headers=auth_user["headers"])
    assert review_resp2.status_code == 200
    assert c2["id"] in [c["id"] for c in review_resp2.json()]

    # 4. Status with 0 matching records returns empty list
    none_resp = client.get("/api/v1/cases?status=nonexistent_status", headers=auth_user["headers"])
    assert none_resp.status_code == 200
    assert none_resp.json() == []


def test_create_case_with_medical_history_and_allergies(client, auth_user):
    """
    Verifies that a patient can create a case with dedicated medical history and allergies fields,
    and both fields are persisted and returned in case queries.
    """
    payload = {
        "title": "Atypical Nevus - Right Shoulder",
        "notes": "Patient noticed darkening over 4 weeks.",
        "medical_history": "History of dysplastic nevus syndrome; mother treated for melanoma.",
        "allergies": "Severe allergy to povidone-iodine and latex.",
        "anatomical_site": "Right Shoulder",
    }
    response = client.post("/api/v1/cases", json=payload, headers=auth_user["headers"])
    assert response.status_code == 201

    data = response.json()
    assert data["medical_history"] == payload["medical_history"]
    assert data["allergies"] == payload["allergies"]
    case_id = data["id"]

    # Verify GET /api/v1/cases/{id} returns medical_history and allergies
    get_resp = client.get(f"/api/v1/cases/{case_id}", headers=auth_user["headers"])
    assert get_resp.status_code == 200
    get_data = get_resp.json()
    assert get_data["medical_history"] == payload["medical_history"]
    assert get_data["allergies"] == payload["allergies"]


def test_case_health_history_backward_compatibility(client, auth_user):
    """
    Verifies that creating a case without medical history and allergies succeeds
    and returns None for both fields without validation errors.
    """
    payload = {"title": "Legacy Style Consultation"}
    response = client.post("/api/v1/cases", json=payload, headers=auth_user["headers"])
    assert response.status_code == 201
    data = response.json()
    assert data["medical_history"] is None
    assert data["allergies"] is None


def test_update_case_medical_history_and_allergies(client, auth_user):
    """
    Verifies that a patient can update their own case's medical history and allergies via PATCH.
    """
    created = client.post(
        "/api/v1/cases",
        json={"title": "Updatable Case"},
        headers=auth_user["headers"],
    ).json()
    case_id = created["id"]

    patch_payload = {
        "medical_history": "Hypertension treated with ACE inhibitors; mild atopic dermatitis.",
        "allergies": "Sulfa drugs, nickel sensitivity.",
    }
    patch_resp = client.patch(
        f"/api/v1/cases/{case_id}",
        json=patch_payload,
        headers=auth_user["headers"],
    )
    assert patch_resp.status_code == 200
    patch_data = patch_resp.json()
    assert patch_data["medical_history"] == patch_payload["medical_history"]
    assert patch_data["allergies"] == patch_payload["allergies"]


def test_case_health_history_rbac_isolation(client, auth_user):
    """
    Verifies that User B cannot access or inspect User A's case health history.
    """
    # User A creates a case with sensitive health history
    case = client.post(
        "/api/v1/cases",
        json={
            "title": "Private Medical Case",
            "medical_history": "Confidential history: immunosuppressive therapy.",
            "allergies": "Anaphylaxis to penicillin.",
        },
        headers=auth_user["headers"],
    ).json()
    case_id = case["id"]

    # User B registers and attempts access
    user_b_creds = {"email": "user_b_privacy@dermai.org", "password": "UserBPassword123!"}
    client.post("/api/v1/auth/register", json=user_b_creds)
    b_login = client.post("/api/v1/auth/login", json=user_b_creds)
    b_headers = {"Authorization": f"Bearer {b_login.json()['access_token']}"}

    forbidden_resp = client.get(f"/api/v1/cases/{case_id}", headers=b_headers)
    assert forbidden_resp.status_code == 403


def test_researcher_deidentified_cases_privacy(client, auth_user):
    """
    Verifies that researcher de-identified case endpoints strictly exclude
    medical_history, allergies, and direct patient identifiers.
    """
    # Create a case with medical history and allergies
    client.post(
        "/api/v1/cases",
        json={
            "title": "Researcher Test Lesion",
            "medical_history": "Sensitive confidential patient history.",
            "allergies": "Latex, penicillin.",
            "anatomical_site": "Left Anterior Thigh",
            "patient_age": 45,
            "patient_gender": "female",
        },
        headers=auth_user["headers"],
    )

    # Register and login as a researcher
    researcher_creds = {"email": "researcher_privacy@dermai.org", "password": "ResearcherPassword123!"}
    reg_resp = client.post("/api/v1/auth/register", json={**researcher_creds, "role": "researcher"})
    if reg_resp.status_code == 422:
        reg_resp = client.post("/api/v1/auth/register", json=researcher_creds)
    # Ensure role is researcher in DB
    from models import User
    with client.db_session_factory() as db:
        u = db.query(User).filter(User.email == researcher_creds["email"]).first()
        if u:
            u.role = "researcher"
            db.commit()

    r_login = client.post("/api/v1/auth/login", json=researcher_creds)
    r_headers = {"Authorization": f"Bearer {r_login.json()['access_token']}"}

    research_resp = client.get("/api/v1/research/cases", headers=r_headers)
    assert research_resp.status_code == 200
    research_cases = research_resp.json()
    assert len(research_cases) >= 1

    # Ensure no de-identified record contains medical_history or allergies
    for r_case in research_cases:
        assert "medical_history" not in r_case
        assert "allergies" not in r_case
        assert "owner_id" not in r_case
        assert "patient_identifier" not in r_case


