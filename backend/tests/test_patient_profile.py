from io import BytesIO
from tests.conftest import auth_header, create_user, png_bytes


def test_patient_profile_read_and_patch(client, db_session):
    patient = create_user(
        db_session,
        "patient.profile@example.com",
        "patient",
        name="Elena Rostova",
    )
    headers = auth_header(client, "patient.profile@example.com")

    # Read initial profile
    res = client.get("/patients/me", headers=headers)
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["patient_id"] == patient.id
    assert data["full_name"] == "Elena Rostova"
    assert data["email"] == "patient.profile@example.com"
    assert data["age"] is None

    # Patch profile with DOB and phone
    patch_res = client.patch(
        "/patients/me",
        headers=headers,
        json={
            "date_of_birth": "1994-05-15",
            "phone_number": "+1 (555) 234-5678",
            "gender": "female",
            "medical_history": "Mild eczema during winter seasons.",
            "known_allergies": "Penicillin",
        },
    )
    assert patch_res.status_code == 200, patch_res.text
    updated = patch_res.json()
    assert updated["date_of_birth"] == "1994-05-15"
    assert updated["year_of_birth"] == 1994
    assert updated["age"] is not None
    assert updated["age"] >= 30
    assert updated["phone_number"] == "+1 (555) 234-5678"
    assert updated["gender"] == "female"
    assert updated["medical_history"] == "Mild eczema during winter seasons."
    assert updated["known_allergies"] == "Penicillin"


def test_patient_profile_photo_workflow(client, db_session):
    create_user(
        db_session,
        "patient.photo@example.com",
        "patient",
        name="Marcus Vance",
    )
    headers = auth_header(client, "patient.photo@example.com")

    # Upload photo
    image_data = png_bytes(200, 200)
    files = {"file": ("avatar.png", BytesIO(image_data), "image/png")}
    upload_res = client.post("/patients/me/photo", headers=headers, files=files)
    assert upload_res.status_code == 200, upload_res.text
    profile = upload_res.json()
    assert profile["profile_photo_url"] is not None
    assert profile["profile_photo_url"].startswith("/images/assets/")

    # Delete photo
    delete_res = client.delete("/patients/me/photo", headers=headers)
    assert delete_res.status_code == 200, delete_res.text
    assert delete_res.json()["profile_photo_url"] is None


def test_non_patient_forbidden(client, db_session):
    create_user(db_session, "doctor@example.com", "clinician")
    headers = auth_header(client, "doctor@example.com")

    res = client.get("/patients/me", headers=headers)
    assert res.status_code == 403


def test_invalid_photo_type_rejected(client, db_session):
    create_user(db_session, "patient.bad@example.com", "patient")
    headers = auth_header(client, "patient.bad@example.com")

    files = {"file": ("notes.txt", BytesIO(b"Hello text"), "text/plain")}
    res = client.post("/patients/me/photo", headers=headers, files=files)
    assert res.status_code == 400
