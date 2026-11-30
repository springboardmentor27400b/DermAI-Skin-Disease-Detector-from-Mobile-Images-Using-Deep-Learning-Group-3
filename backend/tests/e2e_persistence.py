"""Process-level auth and case/image persistence verification.

This starts FastAPI in a subprocess, creates and retrieves a case, restarts the
server on the same temporary SQLite database, then proves the records and file
remain available. Run from the repository root with the dev Python environment.
"""
from __future__ import annotations

import io
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time

import httpx
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
checks: list[str] = []


def check(label: str, condition: bool) -> None:
    if not condition:
        raise AssertionError(label)
    checks.append(label)
    print(f"PASS {label}", flush=True)


def image_bytes() -> bytes:
    rng = np.random.default_rng(27)
    pixels = rng.integers(100, 220, (420, 420, 3), dtype=np.uint8)
    image = Image.fromarray(pixels, "RGB")
    ImageDraw.Draw(image).ellipse((130, 120, 290, 280), fill=(130, 58, 48))
    result = io.BytesIO()
    image.save(result, format="PNG")
    return result.getvalue()


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def start_server(env: dict[str, str], port: int) -> subprocess.Popen:
    log_path = Path(env["UPLOAD_DIR"]).parent / f"uvicorn-{port}.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=BACKEND,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        if process.poll() is not None:
            output = log_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"FastAPI exited during startup with status {process.returncode}:\n{output}")
        try:
            if httpx.get(base + "/api/health", timeout=1, trust_env=False).status_code == 200:
                return process
        except httpx.HTTPError:
            time.sleep(0.2)
    stop_server(process)
    output = log_path.read_text(encoding="utf-8", errors="replace")
    raise TimeoutError(f"FastAPI did not become ready within 25 seconds:\n{output}")


def stop_server(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
    # Give Windows file scanners time to release handles on the SQLite file.
    time.sleep(0.5)


with tempfile.TemporaryDirectory(prefix="dermai-persist-", dir=BACKEND) as temporary:
    data_dir = Path(temporary)
    upload_dir = data_dir / "uploads"
    database_name = data_dir.name
    env = os.environ.copy()
    env.update({
        "DATABASE_URL": f"sqlite:///./{database_name}/dermai.db",
        "UPLOAD_DIR": str(upload_dir),
        # Persistence checks use an empty model registry; loading production
        # checkpoints is unrelated to the API restart behavior under test.
        "MODEL_DIR": str(data_dir / "models"),
        "SECRET_KEY": secrets.token_urlsafe(48),
        "MAX_UPLOAD_MB": "5",
    })
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    email = f"persist-{secrets.token_hex(5)}@example.com"
    other_email = f"other-{secrets.token_hex(5)}@example.com"
    password = "valid-test-password-123"
    raw_image = image_bytes()

    server = start_server(env, port)
    try:
        with httpx.Client(base_url=base, timeout=20, trust_env=False) as client:
            registration = client.post("/api/auth/register", json={"email": email, "password": password, "name": "Persistence Check", "role": "patient"})
            check("Registration returns a session", registration.status_code == 200 and bool(registration.json().get("token")))
            owner_token = registration.json()["token"]
            owner = {"Authorization": f"Bearer {owner_token}"}
            invalid_login = client.post("/api/auth/login", json={"email": email, "password": "incorrect-password"})
            check("Invalid password is rejected", invalid_login.status_code == 401)
            valid_login = client.post("/api/auth/login", json={"email": email, "password": password})
            check("Valid credentials return a session", valid_login.status_code == 200 and bool(valid_login.json().get("token")))
            no_auth = client.get("/api/cases")
            check("Protected case route rejects missing credentials", no_auth.status_code == 401)
            other = client.post("/api/auth/register", json={"email": other_email, "password": password, "name": "Other User", "role": "patient"})
            check("Second account can be created for ownership check", other.status_code == 200)
            other_headers = {"Authorization": f"Bearer {other.json()['token']}"}

            upload = client.post("/api/cases/upload", headers=owner,
                                 files={"image": ("photo.png", raw_image, "image/png")},
                                 data={"body_location": "Arm / hand", "age": "42"})
            check("Valid image upload creates a case", upload.status_code == 201)
            result = upload.json()
            cid, image_id = result["case_id"], result["image"]["image_id"]
            check("Response contains real database IDs and upload status", cid > 0 and image_id and result["status"] == "uploaded")
            stored_file = upload_dir / result["image"]["storage_key"]
            check("Generated storage-key file exists after request", stored_file.is_file())
            prep = result["image"]["preprocessing"]
            processed_file = upload_dir / prep["preview_key"]
            tensor_file = upload_dir / prep["array_key"]
            check("Original bytes, metadata and processed artifacts are persisted",
                  stored_file.read_bytes() == raw_image and processed_file.is_file() and tensor_file.is_file()
                  and prep["status"] == "completed" and prep["original_size_bytes"] == len(raw_image))
            case = client.get(f"/api/cases/{cid}", headers=owner)
            image = client.get(f"/api/cases/{cid}/images/{image_id}", headers=owner)
            check("Owner retrieves case metadata and image bytes", case.status_code == 200 and image.status_code == 200 and image.content == stored_file.read_bytes())
            preview = client.get(f"/api/cases/{cid}/images/{image_id}/processed", headers=owner)
            tensor = client.get(f"/api/cases/{cid}/images/{image_id}/tensor", headers=owner)
            check("Owner retrieves processed preview and normalized tensor", preview.status_code == 200 and tensor.status_code == 200)
            check("Another owner is denied access to the case", client.get(f"/api/cases/{cid}", headers=other_headers).status_code == 403)
            check("Another owner is denied access to the image", client.get(f"/api/cases/{cid}/images/{image_id}", headers=other_headers).status_code == 403)
            check("Corrupt image receives 422", client.post("/api/cases/upload", headers=owner, files={"image": ("bad.png", b"not image bytes", "image/png")}).status_code == 422)
            check("Unsupported image format receives 415", client.post("/api/cases/upload", headers=owner, files={"image": ("bad.gif", b"GIF89a", "image/gif")}).status_code == 415)
            oversized = b"x" * (5 * 1024 * 1024 + 1)
            check("Oversized image receives 413", client.post("/api/cases/upload", headers=owner, files={"image": ("large.png", oversized, "image/png")}).status_code == 413)
    finally:
        stop_server(server)

    # A second Uvicorn process opens the same SQLite database and storage folder.
    server = start_server(env, port)
    try:
        with httpx.Client(base_url=base, timeout=20, trust_env=False) as client:
            login = client.post("/api/auth/login", json={"email": email, "password": password})
            check("User can log in after backend restart", login.status_code == 200 and bool(login.json().get("token")))
            headers = {"Authorization": f"Bearer {login.json()['token']}"}
            case = client.get(f"/api/cases/{cid}", headers=headers)
            image = client.get(f"/api/cases/{cid}/images/{image_id}", headers=headers)
            check("Database case and image record persist across restart", case.status_code == 200 and case.json()["id"] == cid and case.json()["images"][0]["image_id"] == image_id)
            check("Stored file persists and is served after restart", stored_file.is_file() and image.status_code == 200 and image.content == stored_file.read_bytes())
            preview = client.get(f"/api/cases/{cid}/images/{image_id}/processed", headers=headers)
            check("Preprocessing record and output persist across restart", case.status_code == 200
                  and case.json()["images"][0]["preprocessing"]["version"] == prep["version"]
                  and preview.status_code == 200 and preview.content == processed_file.read_bytes())
    finally:
        stop_server(server)

print(f"\n{len(checks)}/{len(checks)} process-level checks passed", flush=True)
