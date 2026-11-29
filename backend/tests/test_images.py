"""
Tests for Image Upload & In-Memory Preprocessing Pipeline
=========================================================
Milestone 1 Verification & Stage 2 Security:
  - POST /api/v1/images/upload requires active authenticated user
  - Anonymous callers rejected with HTTP 401 Unauthorized
  - File format validation (JPEG/PNG)
  - File size limits (0 bytes, <= 5 MB ceiling)
  - 224x224 RGB resizing and tensor conversion
  - Non-diagnostic clinical disclaimer
"""

import io
from pathlib import Path
from tests.conftest import make_test_image


def test_upload_anonymous_rejected(client):
    """
    Verifies that unauthenticated anonymous calls to /api/v1/images/upload
    are rejected with HTTP 401 Unauthorized.
    """
    img_buffer = make_test_image(format="JPEG", size=(320, 240))
    files = {"file": ("anonymous.jpg", img_buffer, "image/jpeg")}
    response = client.post("/api/v1/images/upload", files=files)
    assert response.status_code == 401
    assert "Invalid or expired authentication token" in response.json()["detail"]


def test_upload_valid_jpeg_image(client, auth_user):
    """
    Verifies that uploading a valid JPEG image by an authenticated user returns HTTP 200,
    records original dimensions, resizes to target 224x224,
    and returns a 3-channel RGB array shape [224, 224, 3].
    """
    img_buffer = make_test_image(format="JPEG", size=(640, 480), color=(120, 180, 200))
    files = {"file": ("skin_lesion.jpg", img_buffer, "image/jpeg")}

    response = client.post("/api/v1/images/upload", files=files, headers=auth_user["headers"])
    assert response.status_code == 200

    data = response.json()
    assert data["filename"] == "skin_lesion.jpg"
    assert data["original_dimensions"] == {"width": 640, "height": 480}
    assert data["processed_dimensions"] == {"width": 224, "height": 224}
    assert data["processed_array_shape"] == [224, 224, 3]
    assert "Image uploaded, validated, and preprocessed successfully." in data["message"]
    assert "Preliminary research" in data["disclaimer"]
    assert "no medical diagnosis performed" in data["disclaimer"]


def test_upload_valid_png_image(client, auth_user):
    """
    Verifies that uploading a valid PNG image is accepted and preprocessed to 224x224.
    """
    img_buffer = make_test_image(format="PNG", size=(500, 500), color=(80, 160, 90))
    files = {"file": ("lesion_sample.png", img_buffer, "image/png")}

    response = client.post("/api/v1/images/upload", files=files, headers=auth_user["headers"])
    assert response.status_code == 200

    data = response.json()
    assert data["filename"] == "lesion_sample.png"
    assert data["original_dimensions"] == {"width": 500, "height": 500}
    assert data["processed_dimensions"] == {"width": 224, "height": 224}
    assert data["processed_array_shape"] == [224, 224, 3]


def test_upload_empty_file_rejected(client, auth_user):
    """
    Verifies that uploading an empty file (0 bytes) returns HTTP 400 Bad Request.
    """
    empty_buffer = io.BytesIO(b"")
    files = {"file": ("empty.jpg", empty_buffer, "image/jpeg")}

    response = client.post("/api/v1/images/upload", files=files, headers=auth_user["headers"])
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_upload_oversized_file_rejected(client, auth_user):
    """
    Verifies that uploading a file larger than 5 MB returns HTTP 413 Payload Too Large.
    """
    oversized_bytes = b"X" * (5 * 1024 * 1024 + 10)
    oversized_buffer = io.BytesIO(oversized_bytes)
    files = {"file": ("oversized.jpg", oversized_buffer, "image/jpeg")}

    response = client.post("/api/v1/images/upload", files=files, headers=auth_user["headers"])
    assert response.status_code == 413
    assert "exceeds the maximum limit" in response.json()["detail"]


def test_upload_corrupted_or_non_image_file_rejected(client, auth_user):
    """
    Verifies that uploading a text or corrupted file with an image extension returns HTTP 400 or 415.
    """
    corrupt_buffer = io.BytesIO(b"This is a text document, not a real image stream.")
    files = {"file": ("fake_image.jpg", corrupt_buffer, "image/jpeg")}

    response = client.post("/api/v1/images/upload", files=files, headers=auth_user["headers"])
    assert response.status_code in [400, 415]


def test_upload_does_not_persist_to_disk(client, auth_user):
    """
    Verifies that uploading an image does not save files to disk in the backend directory.
    """
    backend_dir = Path(__file__).resolve().parent.parent
    before_files = set(backend_dir.rglob("*"))

    img_buffer = make_test_image(format="JPEG", size=(250, 250))
    files = {"file": ("in_memory_only.jpg", img_buffer, "image/jpeg")}
    response = client.post("/api/v1/images/upload", files=files, headers=auth_user["headers"])
    assert response.status_code == 200

    after_files = set(backend_dir.rglob("*"))
    # Exclude __pycache__ or temporary sqlite files created in tmp_path
    new_backend_files = [
        f for f in (after_files - before_files)
        if "__pycache__" not in str(f) and not str(f).endswith(".pyc")
    ]
    assert new_backend_files == [], f"Unexpected disk persistence: {new_backend_files}"
