"""
Tests for Case Image Attachment & Preprocessing Endpoints
=========================================================
Requirements:
  - POST   /api/v1/cases/{case_id}/images (upload & attach)
  - GET    /api/v1/cases/{case_id}/images (list attached images)
  - GET    /api/v1/cases/{case_id}/images/{image_id}/file (preview/download)
  - DELETE /api/v1/cases/{case_id}/images/{image_id} (remove image)
  - Case multi-tenant isolation and strict RBAC enforcement
  - Reused image quality assessment & preprocessing
"""

import io
from PIL import Image
from tests.conftest import make_test_image


def test_upload_image_to_case_success(client, auth_user):
    """
    Verifies that an authenticated patient can upload a valid JPEG image to their case,
    receiving HTTP 201 with quality metrics, dimensions, and database persistence.
    """
    # 1. Create a consultation case
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Right Forearm Lesion"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # 2. Upload a skin image to the case
    img_buf = make_test_image(format="JPEG", size=(400, 300), color=(180, 120, 100))
    files = {"file": ("lesion_sample.jpg", img_buf, "image/jpeg")}

    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files=files,
        headers=auth_user["headers"],
    )
    assert upload_resp.status_code == 201
    data = upload_resp.json()

    assert data["case_id"] == case_id
    assert data["filename"] == "lesion_sample.jpg"
    assert data["image_format"] == "JPEG"
    assert data["width"] == 400
    assert data["height"] == 300
    assert data["file_path"].startswith(f"uploads/cases/{case_id}/")
    assert "sharpness" in data
    assert "brightness" in data
    assert "quality_status" in data

    # 3. Verify case details now shows image_filename and attached images
    detail_resp = client.get(f"/api/v1/cases/{case_id}", headers=auth_user["headers"])
    assert detail_resp.status_code == 200
    c_data = detail_resp.json()
    assert c_data["image_filename"] == "lesion_sample.jpg"
    assert len(c_data["images"]) >= 1
    assert c_data["images"][0]["id"] == data["id"]


def test_upload_png_image_to_case(client, auth_user):
    """
    Verifies that PNG skin images are accepted and stored with PNG image_format.
    """
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Torso Plaque"},
        headers=auth_user["headers"],
    )
    case_id = case_resp.json()["id"]

    img_buf = make_test_image(format="PNG", size=(320, 320), color=(100, 150, 120))
    files = {"file": ("torso_lesion.png", img_buf, "image/png")}

    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files=files,
        headers=auth_user["headers"],
    )
    assert upload_resp.status_code == 201
    assert upload_resp.json()["image_format"] == "PNG"


def test_upload_image_validation_errors(client, auth_user):
    """
    Verifies that empty files, oversized files, and unsupported formats are rejected.
    """
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Validation Case"},
        headers=auth_user["headers"],
    )
    case_id = case_resp.json()["id"]

    # 1. Empty file
    empty_buf = io.BytesIO(b"")
    resp_empty = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("empty.jpg", empty_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert resp_empty.status_code == 400
    assert "empty" in resp_empty.json()["detail"].lower()

    # 2. Oversized file (> 5 MB)
    oversized = io.BytesIO(b"X" * (5 * 1024 * 1024 + 100))
    resp_over = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("large.jpg", oversized, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert resp_over.status_code == 413
    assert "exceeds" in resp_over.json()["detail"].lower()

    # 3. Invalid image data
    fake = io.BytesIO(b"This is plaintext not image data.")
    resp_fake = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("fake.jpg", fake, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert resp_fake.status_code == 400


def test_case_image_isolation_and_rbac(client, auth_user):
    """
    Verifies multi-tenant case isolation:
    Users cannot upload, list, or download images belonging to another user's case.
    """
    # User 1 creates a case and uploads an image
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "User 1 Private Case"},
        headers=auth_user["headers"],
    )
    case_id = case_resp.json()["id"]

    img_buf = make_test_image(format="JPEG", size=(250, 250))
    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("private.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert up_resp.status_code == 201
    image_id = up_resp.json()["id"]

    # Register and authenticate User 2
    user2_reg = client.post(
        "/api/v1/auth/register",
        json={"email": "attacker@dermai.org", "password": "Password123!"},
    )
    assert user2_reg.status_code == 201
    user2_login = client.post(
        "/api/v1/auth/login",
        json={"email": "attacker@dermai.org", "password": "Password123!"},
    )
    user2_headers = {"Authorization": f"Bearer {user2_login.json()['access_token']}"}

    # User 2 attempts to upload to User 1's case -> 403
    img_buf2 = make_test_image(format="JPEG", size=(250, 250))
    attack_up = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("hacked.jpg", img_buf2, "image/jpeg")},
        headers=user2_headers,
    )
    assert attack_up.status_code == 403

    # User 2 attempts to list images of User 1's case -> 403
    attack_list = client.get(f"/api/v1/cases/{case_id}/images", headers=user2_headers)
    assert attack_list.status_code == 403

    # User 2 attempts to download image of User 1's case -> 403
    attack_dl = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/file",
        headers=user2_headers,
    )
    assert attack_dl.status_code == 403


def test_case_image_cross_case_isolation(client, auth_user):
    """
    Verifies that an image belonging to Case A cannot be retrieved via Case B URL,
    even by the same user.
    """
    # Create Case A with image
    case_a = client.post(
        "/api/v1/cases",
        json={"title": "Case A"},
        headers=auth_user["headers"],
    ).json()

    img_buf = make_test_image(format="JPEG", size=(250, 250))
    up_resp = client.post(
        f"/api/v1/cases/{case_a['id']}/images",
        files={"file": ("case_a.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    img_id = up_resp.json()["id"]

    # Create Case B
    case_b = client.post(
        "/api/v1/cases",
        json={"title": "Case B"},
        headers=auth_user["headers"],
    ).json()

    # Requesting img_id via Case B URL must return 404
    cross_resp = client.get(
        f"/api/v1/cases/{case_b['id']}/images/{img_id}/file",
        headers=auth_user["headers"],
    )
    assert cross_resp.status_code == 404
    assert "not found for this case" in cross_resp.json()["detail"].lower()


def test_preview_case_image_file(client, auth_user):
    """
    Verifies that the image file can be downloaded or previewed using Bearer token
    or query parameter ?token=.
    """
    case = client.post(
        "/api/v1/cases",
        json={"title": "Preview Test Case"},
        headers=auth_user["headers"],
    ).json()

    img_buf = make_test_image(format="JPEG", size=(300, 300), color=(150, 200, 250))
    up_resp = client.post(
        f"/api/v1/cases/{case['id']}/images",
        files={"file": ("preview_test.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    img_id = up_resp.json()["id"]

    # 1. Download via Bearer header
    header_dl = client.get(
        f"/api/v1/cases/{case['id']}/images/{img_id}/file",
        headers=auth_user["headers"],
    )
    assert header_dl.status_code == 200
    assert header_dl.headers["content-type"] == "image/jpeg"
    assert len(header_dl.content) > 0

    # 2. Download via ?token= query parameter (for direct <img> tags)
    token = auth_user["token"]
    query_dl = client.get(f"/api/v1/cases/{case['id']}/images/{img_id}/file?token={token}")
    assert query_dl.status_code == 200
    assert query_dl.headers["content-type"] == "image/jpeg"
    assert len(query_dl.content) > 0

    # 3. Unauthenticated download rejected with 401
    no_auth = client.get(f"/api/v1/cases/{case['id']}/images/{img_id}/file")
    assert no_auth.status_code == 401


def test_delete_case_image(client, auth_user):
    """
    Verifies that the case owner can delete an attached image, removing it from
    both the database and physical file storage.
    """
    case = client.post(
        "/api/v1/cases",
        json={"title": "Delete Image Case"},
        headers=auth_user["headers"],
    ).json()

    img_buf = make_test_image(format="JPEG", size=(200, 200))
    up_resp = client.post(
        f"/api/v1/cases/{case['id']}/images",
        files={"file": ("to_delete.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    img_id = up_resp.json()["id"]

    # Delete the image
    del_resp = client.delete(
        f"/api/v1/cases/{case['id']}/images/{img_id}",
        headers=auth_user["headers"],
    )
    assert del_resp.status_code == 204

    # Subsequent request for the deleted file should return 404
    check_dl = client.get(
        f"/api/v1/cases/{case['id']}/images/{img_id}/file",
        headers=auth_user["headers"],
    )
    assert check_dl.status_code == 404

    # List images should now be empty
    list_resp = client.get(
        f"/api/v1/cases/{case['id']}/images",
        headers=auth_user["headers"],
    )
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 0


def _make_test_image_with_exif(datetime_str=None, offset_str=None, format="JPEG", size=(320, 240)):
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=(160, 110, 90))
    if datetime_str or offset_str:
        exif = img.getexif()
        if datetime_str:
            exif[36867] = datetime_str
        if offset_str:
            exif[36881] = offset_str
        img.save(buf, format=format, exif=exif)
    else:
        img.save(buf, format=format)
    buf.seek(0)
    return buf


def test_upload_image_source_validation(client, auth_user):
    """
    Verifies that image_source accepts valid values ('camera', 'dataset_import', 'gallery_upload')
    and falls back safely to 'gallery_upload' for unknown values.
    """
    case = client.post(
        "/api/v1/cases",
        json={"title": "Image Source Verification"},
        headers=auth_user["headers"],
    ).json()

    # 1. Camera capture source
    buf_camera = _make_test_image_with_exif()
    resp_cam = client.post(
        f"/api/v1/cases/{case['id']}/images",
        files={"file": ("camera_shot.jpg", buf_camera, "image/jpeg")},
        data={"image_source": "camera"},
        headers=auth_user["headers"],
    )
    assert resp_cam.status_code == 201
    assert resp_cam.json()["image_source"] == "camera"

    # 2. Dataset import source
    buf_dataset = _make_test_image_with_exif()
    resp_data = client.post(
        f"/api/v1/cases/{case['id']}/images",
        files={"file": ("isic_sample.jpg", buf_dataset, "image/jpeg")},
        data={"image_source": "dataset_import"},
        headers=auth_user["headers"],
    )
    assert resp_data.status_code == 201
    assert resp_data.json()["image_source"] == "dataset_import"

    # 3. Invalid source falls back to gallery_upload
    buf_invalid = _make_test_image_with_exif()
    resp_inv = client.post(
        f"/api/v1/cases/{case['id']}/images",
        files={"file": ("invalid_src.jpg", buf_invalid, "image/jpeg")},
        data={"image_source": "unknown_scanner"},
        headers=auth_user["headers"],
    )
    assert resp_inv.status_code == 201
    assert resp_inv.json()["image_source"] == "gallery_upload"


def test_upload_image_source_omitted_defaults_to_gallery(client, auth_user):
    """
    Verifies that omitting image_source defaults to 'gallery_upload' for backward compatibility.
    """
    case = client.post(
        "/api/v1/cases",
        json={"title": "Default Image Source Case"},
        headers=auth_user["headers"],
    ).json()

    buf = _make_test_image_with_exif()
    resp = client.post(
        f"/api/v1/cases/{case['id']}/images",
        files={"file": ("default_src.jpg", buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert resp.status_code == 201
    assert resp.json()["image_source"] == "gallery_upload"


def test_upload_image_exif_capture_date_with_offset(client, auth_user):
    """
    Verifies that images with EXIF DateTimeOriginal and OffsetTimeOriginal
    correctly record local naive capture_date and signed offset in minutes without UTC drift.
    """
    case = client.post(
        "/api/v1/cases",
        json={"title": "EXIF Offset Case"},
        headers=auth_user["headers"],
    ).json()

    # Capture at 10:15:30 in India Standard Time (+05:30 -> +330 minutes)
    buf = _make_test_image_with_exif(datetime_str="2026:08:14 10:15:30", offset_str="+05:30")
    resp = client.post(
        f"/api/v1/cases/{case['id']}/images",
        files={"file": ("exif_offset.jpg", buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert resp.status_code == 201
    data = resp.json()

    assert data["capture_date"] is not None
    assert "2026-08-14" in data["capture_date"]
    assert "10:15:30" in data["capture_date"]
    assert data["capture_date_offset_minutes"] == 330
    assert data["capture_date_is_fallback"] is False
    assert data["capture_date_source"] == "exif_offset_verified"


def test_upload_image_exif_capture_date_naive_handling(client, auth_user):
    """
    Verifies that images with EXIF timestamp but no offset preserve original naive wall-clock time
    and set offset_minutes to None rather than guessing UTC.
    """
    case = client.post(
        "/api/v1/cases",
        json={"title": "EXIF Naive Case"},
        headers=auth_user["headers"],
    ).json()

    buf = _make_test_image_with_exif(datetime_str="2026:07:20 18:45:00", offset_str=None)
    resp = client.post(
        f"/api/v1/cases/{case['id']}/images",
        files={"file": ("exif_naive.jpg", buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert resp.status_code == 201
    data = resp.json()

    assert data["capture_date"] is not None
    assert "2026-07-20" in data["capture_date"]
    assert "18:45:00" in data["capture_date"]
    assert data["capture_date_offset_minutes"] is None
    assert data["capture_date_is_fallback"] is False
    assert data["capture_date_source"] == "exif_local_naive"


def test_upload_image_exif_fallback_handling(client, auth_user):
    """
    Verifies that images without EXIF metadata fall back to upload time,
    marking capture_date_is_fallback=True and capture_date_source='upload_time_fallback'.
    """
    case = client.post(
        "/api/v1/cases",
        json={"title": "EXIF Fallback Case"},
        headers=auth_user["headers"],
    ).json()

    buf = make_test_image(format="PNG", size=(200, 200))
    resp = client.post(
        f"/api/v1/cases/{case['id']}/images",
        files={"file": ("no_exif.png", buf, "image/png")},
        headers=auth_user["headers"],
    )
    assert resp.status_code == 201
    data = resp.json()

    assert data["capture_date"] is not None
    assert data["capture_date_offset_minutes"] is None
    assert data["capture_date_is_fallback"] is True
    assert data["capture_date_source"] == "upload_time_fallback"


def test_get_case_images_includes_all_metadata(client, auth_user):
    """
    Verifies that GET /api/v1/cases/{case_id}/images serializes all Module 2 metadata fields.
    """
    case = client.post(
        "/api/v1/cases",
        json={"title": "List Metadata Case"},
        headers=auth_user["headers"],
    ).json()

    buf = _make_test_image_with_exif(datetime_str="2026:09:01 12:00:00", offset_str="-04:00")
    client.post(
        f"/api/v1/cases/{case['id']}/images",
        files={"file": ("meta_list.jpg", buf, "image/jpeg")},
        data={"image_source": "camera"},
        headers=auth_user["headers"],
    )

    list_resp = client.get(
        f"/api/v1/cases/{case['id']}/images",
        headers=auth_user["headers"],
    )
    assert list_resp.status_code == 200
    images = list_resp.json()
    assert len(images) == 1
    img = images[0]
    assert img["image_source"] == "camera"
    assert "2026-09-01" in img["capture_date"]
    assert img["capture_date_offset_minutes"] == -240
    assert img["capture_date_is_fallback"] is False
    assert img["capture_date_source"] == "exif_offset_verified"


