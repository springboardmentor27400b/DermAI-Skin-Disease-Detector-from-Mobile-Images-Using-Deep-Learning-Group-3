import io
import os
import tempfile
import uuid

# Keep the temporary database relative to the backend working directory. This
# avoids SQLAlchemy mis-parsing Windows drive letters in absolute SQLite URLs.
os.environ["DATABASE_URL"] = f"sqlite:///./test-{uuid.uuid4().hex}.db"
os.environ["UPLOAD_DIR"] = tempfile.mkdtemp()
os.environ["MODEL_DIR"] = tempfile.mkdtemp()
os.environ["SECRET_KEY"] = "test-only-secret-key-long-enough-for-hs256"
os.environ["ADMIN_EMAIL"] = "root@example.com"
os.environ["ADMIN_PASSWORD"] = "adminpass123"

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

from app.main import app  # noqa: E402


def lesion_png(blur=False, size=400, dark=False):
    rng = np.random.default_rng(1)
    base = np.full((size, size, 3), (60 if dark else 205, 20 if dark else 160, 15 if dark else 140), np.uint8)
    base = np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8)
    im = Image.fromarray(base)
    d = ImageDraw.Draw(im)
    d.ellipse((130, 130, 270, 270), fill=(120 if dark else 150, 50, 50))
    for _ in range(40):
        x, y = rng.integers(140, 260, 2)
        d.ellipse((x, y, x + 6, y + 6), fill=(90, 30, 30))
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(25))
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()


def signup(c, email, role="patient"):
    r = c.post("/api/auth/register", json={"email": email, "password": "password123", "name": "T", "role": role})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}


def test_full_flow():
    with TestClient(app) as c:
        assert c.get("/api/health").json()["simulated"] is True
        pat, doc = signup(c, "p@x.com"), signup(c, "d@x.com", "clinician")
        assert c.post("/api/auth/register", json={"email": "a@x.com", "password": "password123", "role": "admin"}).status_code == 400
        assert c.post("/api/auth/login", json={"email": "p@x.com", "password": "bad"}).status_code == 401
        assert c.get("/api/analysis").status_code == 401

        r = c.post("/api/analysis", headers=pat, files={"image": ("l.png", lesion_png(), "image/png")},
                   data={"age": "55", "body_location": "Arm / hand", "fitzpatrick": "II"})
        assert r.status_code == 200, r.text
        a = r.json()
        assert a["simulated"] and abs(sum(p["p"] for p in a["probs"]) - 1) < 1e-6 and a["quality"] in ("Good", "Acceptable")
        for kind in ("original", "attention", "lesion"):
            assert c.get(f"/api/analysis/{a['id']}/image?kind={kind}", headers=pat).headers["content-type"] == "image/png"
        for fmt, sig in (("pdf", b"%PDF"), ("json", b"{"), ("csv", b"analysis_id")):
            assert c.get(f"/api/analysis/{a['id']}/report.{fmt}", headers=pat).content.startswith(sig)

        r2 = c.post("/api/analysis", headers=pat, files={"image": ("l.png", lesion_png(), "image/png")}, data={"case_id": a["case_id"]})
        assert c.get(f"/api/analysis/compare?a={a['id']}&b={r2.json()['id']}", headers=pat).json()["same_class"] is True
        assert len(c.get("/api/analysis", headers=pat).json()) == 2

        # quality gates
        assert c.post("/api/analysis", headers=pat, files={"image": ("b.png", lesion_png(blur=True), "image/png")}).status_code == 422
        assert c.post("/api/analysis", headers=pat, files={"image": ("s.png", lesion_png(size=100), "image/png")}).status_code == 422
        assert c.post("/api/analysis", headers=pat, files={"image": ("x.png", b"nope", "image/png")}).status_code == 422

        # access control
        other = signup(c, "o@x.com")
        assert c.get(f"/api/analysis/{a['id']}", headers=other).status_code == 404
        assert c.get(f"/api/analysis/{a['id']}", headers=doc).status_code == 200
        assert c.get("/api/dashboard/clinician", headers=pat).status_code == 403
        assert c.get("/api/dashboard/clinician", headers=doc).json()["total_analyses"] == 2
        assert any(n["message"].startswith("Analysis") for n in c.get("/api/notifications", headers=pat).json())

        # admin + model registry
        adm = {"Authorization": "Bearer " + c.post("/api/auth/login", json={"email": "root@example.com", "password": "adminpass123"}).json()["token"]}
        assert c.get("/api/dashboard/admin", headers=adm).json()["registered_users"] >= 4
        uid = [u for u in c.get("/api/admin/users", headers=adm).json() if u["email"] == "d@x.com"][0]["id"]
        assert c.patch(f"/api/admin/users/{uid}?role=ml_engineer", headers=adm).json()["role"] == "ml_engineer"
        assert c.get("/api/models", headers=pat).json()[0]["version"] == "demo-v0"
        assert c.post("/api/models", headers=pat, json={"version": "v", "arch": "a", "path": ""}).status_code == 403


# ---------- Module 1-3 gap closers ----------
def edge_lesion_png():
    base = np.full((400, 400, 3), (205, 160, 140), np.uint8)
    im = Image.fromarray(np.clip(base + np.random.default_rng(2).normal(0, 6, base.shape), 0, 255).astype(np.uint8))
    ImageDraw.Draw(im).ellipse((-60, 120, 130, 320), fill=(150, 50, 50))  # lesion cut off by the left edge
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()


def test_sessions_and_password_reset():
    from app.services import mailer
    with TestClient(app) as c:
        h = signup(c, "s@x.com")
        assert c.post("/api/auth/refresh", headers=h).status_code == 200
        c.post("/api/auth/login", json={"email": "s@x.com", "password": "wrong-pass"})
        adm = {"Authorization": "Bearer " + c.post("/api/auth/login", json={"email": "root@example.com", "password": "adminpass123"}).json()["token"]}
        assert any(a["action"] == "login_failed" for a in c.get("/api/dashboard/admin", headers=adm).json()["recent_activity"])
        assert c.post("/api/auth/logout", headers=h).status_code == 200
        assert c.get("/api/auth/me", headers=h).status_code == 401  # revoked server-side

        mailer.outbox.clear()
        assert c.post("/api/auth/forgot-password", json={"email": "nobody@x.com"}).json() == {"ok": True}
        assert not mailer.outbox  # no email, and no hint that the account does not exist
        c.post("/api/auth/forgot-password", json={"email": "s@x.com"})
        token = mailer.outbox[-1]["body"].split("#reset=")[1].split()[0]
        assert c.post("/api/auth/reset-password", json={"token": "bad", "new": "newpassword1"}).status_code == 400
        assert c.post("/api/auth/reset-password", json={"token": token, "new": "newpassword1"}).status_code == 200
        assert c.post("/api/auth/reset-password", json={"token": token, "new": "another-pass1"}).status_code == 400  # single use
        assert c.post("/api/auth/login", json={"email": "s@x.com", "password": "newpassword1"}).status_code == 200
        assert c.post("/api/auth/login", json={"email": "s@x.com", "password": "password123"}).status_code == 401
        # a reset token must not work as a session token
        assert c.get("/api/auth/me", headers={"Authorization": "Bearer " + token}).status_code == 401
        # Google sign-in is off without credentials, and its callback rejects a forged state
        assert c.get("/api/auth/providers").json() == {"google": False}
        assert c.get("/api/auth/google/login", follow_redirects=False).status_code == 404


def test_google_login_redirect_when_configured():
    from app.config import settings
    settings.google_client_id, settings.google_client_secret = "cid", "sec"
    try:
        with TestClient(app) as c:
            r = c.get("/api/auth/google/login", follow_redirects=False)
            assert r.status_code in (302, 307) and "client_id=cid" in r.headers["location"] and "state=" in r.headers["location"]
            assert c.get("/api/auth/google/callback?code=x&state=forged", follow_redirects=False).status_code == 400
    finally:
        settings.google_client_id = settings.google_client_secret = None


def test_case_workflow_status_capture_date_and_framing():
    with TestClient(app) as c:
        h = signup(c, "w@x.com")
        case = c.post("/api/cases", headers=h, json={"age": 30, "allergies": "penicillin", "history": "eczema"}).json()
        assert c.patch(f"/api/cases/{case['id']}", headers=h, json={"allergies": "none"}).json()["allergies"] == "none"
        assert c.patch(f"/api/cases/{case['id']}", headers=h, json={"notes": "x"}).json()["history"] == "eczema"  # partial update

        qc = c.post("/api/analysis/quality-check", headers=h, files={"image": ("l.png", lesion_png(), "image/png")}).json()
        assert qc["quality"]["label"] in ("Good", "Acceptable") and "lesion_complete" in qc["quality"]["checks"]
        assert c.post("/api/analysis/quality-check", headers=h, files={"image": ("x.png", b"nope", "image/png")}).status_code == 422

        a = c.post("/api/analysis", headers=h, files={"image": ("l.png", lesion_png(), "image/png")},
                   data={"case_id": case["id"], "captured_at": "2026-03-01", "source": "camera"}).json()
        assert a["status"] == "completed" and a["captured_at"] == "2026-03-01" and len(a["image_id"]) == 32 and a["image_source"] == "camera"
        assert c.post("/api/analysis", headers=h, files={"image": ("l.png", lesion_png(), "image/png")}, data={"captured_at": "yesterday"}).status_code == 422
        assert "capture_date" in c.get(f"/api/analysis/{a['id']}/report.json", headers=h).text

        cut = c.post("/api/analysis/quality-check", headers=h, files={"image": ("e.png", edge_lesion_png(), "image/png")}).json()["quality"]
        assert cut["checks"]["lesion_complete"] is False and cut["label"] != "Good"
