from datetime import datetime, timedelta, timezone

import jwt

from app.core.security import JWT_ALGORITHM, JWT_SECRET_KEY
from tests.conftest import auth_header, create_user, png_bytes


def test_uploaded_image_uses_expiring_signed_url_instead_of_public_path(client, db_session):
    patient = create_user(db_session, "media.patient@example.com", "patient")
    headers = auth_header(client, patient.email)
    response = client.post(
        "/images/upload",
        headers=headers,
        files={"file": ("skin.png", png_bytes(), "image/png")},
    )

    assert response.status_code == 200, response.text
    image_url = response.json()["processed_image_url"]
    assert image_url.startswith("/images/assets/")

    image = client.get(image_url)
    assert image.status_code == 200
    assert image.headers["cache-control"] == "private, no-store"
    assert image.headers["content-type"] == "image/png"

    claims = jwt.decode(
        image_url.rsplit("/", 1)[-1],
        JWT_SECRET_KEY,
        algorithms=[JWT_ALGORITHM],
        options={"verify_exp": False},
    )
    filename = claims["name"]
    assert client.get(f"/processed-images/{filename}").status_code == 404


def test_expired_or_invalid_media_capability_is_not_served(client):
    expired = jwt.encode(
        {
            "sub": "1",
            "purpose": "dermai:media",
            "scope": "processed-images",
            "name": "example.png",
            "exp": datetime.now(timezone.utc) - timedelta(seconds=1),
        },
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )
    assert client.get(f"/images/assets/{expired}").status_code == 404
    assert client.get("/images/assets/not-a-valid-token").status_code == 404


def test_profile_photo_uses_signed_url_and_public_profile_mount_is_removed(client, db_session):
    patient = create_user(db_session, "photo.patient@example.com", "patient")
    headers = auth_header(client, patient.email)
    response = client.post(
        "/patients/me/photo",
        headers=headers,
        files={"file": ("avatar.png", png_bytes(100, 100), "image/png")},
    )

    assert response.status_code == 200, response.text
    photo_url = response.json()["profile_photo_url"]
    assert photo_url.startswith("/images/assets/")
    assert client.get(photo_url).status_code == 200

    claims = jwt.decode(
        photo_url.rsplit("/", 1)[-1],
        JWT_SECRET_KEY,
        algorithms=[JWT_ALGORITHM],
        options={"verify_exp": False},
    )
    assert claims["scope"] == "profile-photos"
    assert client.get(f"/profile-photos/{claims['name']}").status_code == 404
