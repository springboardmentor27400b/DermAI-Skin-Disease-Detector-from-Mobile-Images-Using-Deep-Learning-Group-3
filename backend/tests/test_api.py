import io
import os
import tempfile
import uuid
from pathlib import Path

TEST_DATA_DIR = Path(__file__).resolve().parent / ".data"
TEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
TEST_DATABASE_PATH = (TEST_DATA_DIR / f"test-{uuid.uuid4().hex}.db").resolve()
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DATABASE_PATH.as_posix()}"
os.environ["UPLOAD_DIR"] = tempfile.mkdtemp()
os.environ["MODEL_DIR"] = tempfile.mkdtemp()
os.environ["SECRET_KEY"] = "test-only-secret-key-long-enough-for-hs256"
os.environ["ADMIN_EMAIL"] = "root@example.com"
os.environ["ADMIN_PASSWORD"] = "adminpass123"

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

from app.config import settings  # noqa: E402
from app.main import REACT_UI, app  # noqa: E402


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


def authenticate(c, email, password):
    response = c.post("/api/auth/login", json={"email": email, "password": password})
    return response


def signup(c, email, role="patient"):
    # Self-registration is patient-only; integration tests request other existing
    # roles through the same administrator endpoint used in production.
    r = c.post("/api/auth/register", json={"email": email, "password": "password123", "name": "T", "role": "patient"})
    assert r.status_code == 200, r.text
    registration = r.json()
    if role != "patient":
        admin = authenticate(c, "root@example.com", "adminpass123")
        assert admin.status_code == 200, admin.text
        admin_headers = {"Authorization": "Bearer " + admin.json()["token"]}
        changed = c.patch(f"/api/admin/users/{r.json()['user']['id']}", params={"role": role}, headers=admin_headers)
        assert changed.status_code == 200 and changed.json()["role"] == role, changed.text
    return {"Authorization": "Bearer " + registration["token"]}


def test_registration_name_and_email_only_login():
    with TestClient(app) as c:
        registered = c.post("/api/auth/register", json={
            "email": "skin.patient@example.com", "username": "skinpatient",
            "name": "Taylor Patient", "password": "password123",
        })
        assert registered.status_code == 200 and registered.json().get("token"), registered.text
        assert registered.json()["user"]["username"] == "skinpatient"
        assert registered.json()["user"]["name"] == "Taylor Patient"

        username_login = c.post("/api/auth/login", json={"email": "SKINPATIENT", "password": "password123"})
        email_login = authenticate(c, "skin.patient@example.com", "password123")
        assert username_login.status_code == 422
        assert email_login.status_code == 200
        assert email_login.json()["user"]["username"] == "skinpatient"


def test_full_flow(monkeypatch):
    with TestClient(app) as c:
        from app.services import explain
        from app.services.inference import predictor

        classes = list(predictor.classes)
        probabilities = [0.001] * len(classes)
        probabilities[0] = 1.0 - 0.001 * (len(classes) - 1)
        monkeypatch.setattr(predictor, "model", object())
        monkeypatch.setattr(predictor, "target", None)
        monkeypatch.setattr(predictor, "demo", False)
        monkeypatch.setattr(predictor, "version", "test-checkpoint")
        monkeypatch.setattr(predictor, "input_size", 224)
        monkeypatch.setattr(predictor, "classes", classes)
        monkeypatch.setattr(predictor, "predict", lambda arr: probabilities)
        monkeypatch.setattr(
            explain, "attention_map",
            lambda pred, arr, idx, method="grad_cam++": np.full((arr.shape[1], arr.shape[2]), 0.5, dtype=np.float32),
        )

        assert c.get("/api/health").json()["simulated"] is False
        pat, doc = signup(c, "p@x.com"), signup(c, "d@x.com", "clinician")
        oversized = b"x" * (settings.max_upload_mb * 1024 * 1024 + 1)
        too_large_quality = c.post(
            "/api/analysis/quality-check", headers=pat,
            files={"image": ("large.png", oversized, "image/png")},
        )
        assert too_large_quality.status_code == 413
        too_large_analysis = c.post(
            "/api/analysis", headers=pat,
            files={"image": ("large.png", oversized, "image/png")},
            data={"occlusion_present": "false"},
        )
        assert too_large_analysis.status_code == 413
        role_request = c.post("/api/auth/register", json={"email": "a@x.com", "password": "password123", "role": "admin"})
        assert role_request.status_code == 200
        assert role_request.json()["user"]["role"] == "patient"
        assert role_request.json()["user"]["requested_role"] == "admin"
        assert c.post("/api/auth/login", json={"email": "p@x.com", "password": "bad"}).status_code == 401
        assert c.get("/api/analysis").status_code == 401

        r = c.post("/api/analysis", headers=pat, files={"image": ("l.png", lesion_png(), "image/png")},
                   data={"age": "55", "body_location": "Arm / hand", "fitzpatrick": "II", "occlusion_present": "false"})
        assert r.status_code == 200, r.text
        a = r.json()
        assert not a["simulated"] and abs(sum(p["p"] for p in a["probs"]) - 1) < 1e-6 and a["quality"] in ("Good Quality", "Acceptable Quality")
        for kind in ("original", "attention", "lesion"):
            assert c.get(f"/api/analysis/{a['id']}/image?kind={kind}", headers=pat).headers["content-type"] == "image/png"
        for fmt, sig in (("pdf", b"%PDF"), ("json", b"{"), ("csv", b"analysis_id")):
            assert c.get(f"/api/analysis/{a['id']}/report.{fmt}", headers=pat).content.removeprefix(b"\xef\xbb\xbf").startswith(sig)

        r2 = c.post("/api/analysis", headers=pat, files={"image": ("l.png", lesion_png(), "image/png")}, data={"case_id": a["case_id"], "occlusion_present": "false"})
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
        notifications = c.get("/api/notifications", headers=pat).json()
        analysis_notice = next(n for n in notifications if n["analysis_id"] == a["id"] and n["category"] == "analysis")
        assert analysis_notice["title"] == "Analysis complete"
        assert analysis_notice["case_id"] == a["case_id"]
        assert "model confidence" in analysis_notice["message"]

        # admin + model registry
        adm = {"Authorization": "Bearer " + authenticate(c, "root@example.com", "adminpass123").json()["token"]}
        assert c.get("/api/dashboard/admin", headers=adm).json()["registered_users"] >= 4
        uid = [u for u in c.get("/api/admin/users", headers=adm).json() if u["email"] == "d@x.com"][0]["id"]
        assert c.patch(f"/api/admin/users/{uid}?role=ml_engineer", headers=adm).json()["role"] == "ml_engineer"
        requested_user = c.post("/api/auth/register", json={"email": "requested-role@x.com", "password": "password123", "role": "clinician"}).json()["user"]
        assert requested_user["role"] == "patient" and requested_user["requested_role"] == "clinician"
        listed = [u for u in c.get("/api/admin/users", headers=adm).json() if u["email"] == "requested-role@x.com"][0]
        assert listed["requested_role"] == "clinician"
        assert c.patch(f"/api/admin/users/{listed['id']}?role=clinician", headers=adm).json()["role"] == "clinician"
        listed_after_approval = [u for u in c.get("/api/admin/users", headers=adm).json() if u["id"] == listed["id"]][0]
        assert listed_after_approval["requested_role"] is None
        assert c.get("/api/models", headers=pat).json()[0]["version"] == "demo-v0"
        assert c.post("/api/models", headers=pat, json={"version": "v", "arch": "a", "path": ""}).status_code == 403
        # End inference mocks before model activation swaps predictor state.
        monkeypatch.undo()
        original_predictor_state = predictor.__dict__.copy()
        from app.routers import registry

        checkpoint = Path(settings.model_dir) / "test-switch-v1.pt"
        checkpoint.write_bytes(b"test checkpoint placeholder")
        registered = c.post("/api/models", headers=adm, json={
            "version": "test-switch-v1", "arch": "test", "path": checkpoint.name,
        })
        assert registered.status_code == 200
        model = next(row for row in c.get("/api/models", headers=adm).json()
                     if row["version"] == "test-switch-v1")
        activated = c.post(f"/api/models/{model['id']}/activate", headers=adm)
        assert activated.status_code == 422
        after_failed_activation = c.get("/api/models", headers=adm).json()
        assert next(row for row in after_failed_activation if row["version"] == "demo-v0")["active"] is True
        assert next(row for row in after_failed_activation if row["version"] == "test-switch-v1")["active"] is False

        class ValidCheckpoint:
            def __init__(self):
                self.model, self.demo, self.load_error, self.arch = None, True, None, "test"
                self.version = "demo-v0"

            def load(self, _path, version):
                self.model, self.demo, self.load_error = object(), False, None
                self.version = version

        monkeypatch.setattr(registry, "Predictor", ValidCheckpoint)
        second_checkpoint = Path(settings.model_dir) / "test-switch-v2.pt"
        second_checkpoint.write_bytes(b"mocked valid checkpoint")
        second_registered = c.post("/api/models", headers=adm, json={
            "version": "test-switch-v2", "arch": "test", "path": second_checkpoint.name,
        })
        assert second_registered.status_code == 200
        second_model = next(row for row in c.get("/api/models", headers=adm).json()
                            if row["version"] == "test-switch-v2")
        deployed = c.post(f"/api/models/{second_model['id']}/activate", headers=adm)
        assert deployed.status_code == 200 and deployed.json()["active"] is True
        after_deployment = c.get("/api/models", headers=adm).json()
        demo = next(row for row in after_deployment if row["version"] == "demo-v0")
        assert demo["active"] is False

        rollback = c.post(f"/api/models/{demo['id']}/activate", headers=adm)
        assert rollback.status_code == 200 and rollback.json()["active"] is True
        after_rollback = c.get("/api/models", headers=adm).json()
        assert next(row for row in after_rollback if row["version"] == "test-switch-v2")["active"] is False
        from app.db import SessionLocal
        from app.models import ModelVersion
        with SessionLocal() as db:
            db.query(ModelVersion).filter(ModelVersion.version.in_(["test-switch-v1", "test-switch-v2"])).delete(synchronize_session=False)
            db.commit()
        checkpoint.unlink(missing_ok=True)
        second_checkpoint.unlink(missing_ok=True)
        predictor.__dict__.clear()
        predictor.__dict__.update(original_predictor_state)


# ---------- Module 1-3 gap closers ----------
def edge_lesion_png():
    base = np.full((400, 400, 3), (205, 160, 140), np.uint8)
    im = Image.fromarray(np.clip(base + np.random.default_rng(2).normal(0, 6, base.shape), 0, 255).astype(np.uint8))
    ImageDraw.Draw(im).ellipse((-60, 120, 130, 320), fill=(150, 50, 50))  # lesion cut off by the left edge
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()


def test_analysis_returns_503_without_trained_checkpoint():
    with TestClient(app) as c:
        patient = signup(c, "no-checkpoint@x.com")
        health = c.get("/api/health").json()
        assert health["inference_available"] is False
        response = c.post(
            "/api/analysis", headers=patient,
            files={"image": ("lesion.png", lesion_png(), "image/png")},
            data={"occlusion_present": "false"},
        )
        assert response.status_code == 503
        assert "No trained checkpoint" in response.text

def test_sessions_and_password_reset():
    from app.services import mailer
    from app.db import SessionLocal
    from app.models import User
    from app.security import verify_pw
    with TestClient(app) as c:
        h = signup(c, "s@x.com")
        account_id = c.get("/api/auth/me", headers=h).json()["id"]
        with SessionLocal() as db:
            stored_hash = db.get(User, account_id).hashed_password
        assert stored_hash != "password123" and verify_pw("password123", stored_hash)
        requested = c.post("/api/auth/register", json={"email": "self-clinician@x.com", "password": "password123", "role": "clinician"})
        assert requested.status_code == 200
        assert requested.json()["user"]["role"] == "patient"
        assert requested.json()["user"]["requested_role"] == "clinician"
        assert c.patch("/api/auth/me", headers=h, json={"role": "clinician"}).status_code == 403
        assert c.post("/api/auth/refresh", headers=h).status_code == 200
        c.post("/api/auth/login", json={"email": "s@x.com", "password": "wrong-pass"})
        adm = {"Authorization": "Bearer " + authenticate(c, "root@example.com", "adminpass123").json()["token"]}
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
        assert authenticate(c, "s@x.com", "newpassword1").status_code == 200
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


def test_case_workflow_status_capture_date_and_framing(monkeypatch):
    with TestClient(app) as c:
        from app.services import explain
        from app.services.inference import predictor

        classes = list(predictor.classes)
        probabilities = [0.001] * len(classes)
        probabilities[0] = 1.0 - 0.001 * (len(classes) - 1)
        monkeypatch.setattr(predictor, "model", object())
        monkeypatch.setattr(predictor, "target", None)
        monkeypatch.setattr(predictor, "demo", False)
        monkeypatch.setattr(predictor, "version", "test-checkpoint")
        monkeypatch.setattr(predictor, "input_size", 224)
        monkeypatch.setattr(predictor, "classes", classes)
        monkeypatch.setattr(predictor, "predict", lambda arr: probabilities)
        monkeypatch.setattr(
            explain, "attention_map",
            lambda pred, arr, idx, method="grad_cam++": np.full((arr.shape[1], arr.shape[2]), 0.5, dtype=np.float32),
        )
        h = signup(c, "w@x.com")
        case = c.post("/api/cases", headers=h, json={"age": 30, "allergies": "penicillin", "history": "eczema"}).json()
        assert c.patch(f"/api/cases/{case['id']}", headers=h, json={"allergies": "none"}).json()["allergies"] == "none"
        assert c.patch(f"/api/cases/{case['id']}", headers=h, json={"notes": "x"}).json()["history"] == "eczema"  # partial update

        qc = c.post("/api/analysis/quality-check", headers=h, files={"image": ("l.png", lesion_png(), "image/png")}).json()
        assert qc["quality"]["label"] in ("Good", "Acceptable") and "lesion_complete" in qc["quality"]["checks"]
        assert c.post("/api/analysis/quality-check", headers=h, files={"image": ("x.png", b"nope", "image/png")}).status_code == 422

        a = c.post("/api/analysis", headers=h, files={"image": ("l.png", lesion_png(), "image/png")},
                   data={"case_id": case["id"], "captured_at": "2026-03-01", "source": "camera", "occlusion_present": "false"}).json()
        assert a["status"] == "completed" and a["captured_at"] == "2026-03-01" and len(a["image_id"]) == 32 and a["image_source"] == "camera"
        assert c.post("/api/analysis", headers=h, files={"image": ("l.png", lesion_png(), "image/png")}, data={"captured_at": "yesterday", "occlusion_present": "false"}).status_code == 422
        assert "capture_date" in c.get(f"/api/analysis/{a['id']}/report.json", headers=h).text

        cut = c.post("/api/analysis/quality-check", headers=h, files={"image": ("e.png", edge_lesion_png(), "image/png")}).json()["quality"]
        assert cut["checks"]["lesion_complete"] is None
        assert cut["lesion_visibility"]["validated"] is False
        assert cut["label"] == "Acceptable"


def test_case_image_upload_persistence_validation_and_permissions():
    from pathlib import Path
    from app.config import settings

    with TestClient(app) as c:
        owner = signup(c, "upload-owner@x.com")
        other = signup(c, "upload-other@x.com")
        raw = lesion_png()

        assert c.post("/api/cases/upload", files={"image": ("lesion.png", raw, "image/png")}).status_code == 401
        assert c.post("/api/cases/upload", headers={"Authorization": "Bearer invalid"},
                      files={"image": ("lesion.png", raw, "image/png")}).status_code == 401

        uploaded = c.post("/api/cases/upload", headers=owner,
                          files={"image": ("lesion.png", raw, "image/png")},
                          data={"body_location": "Arm", "age": "42"})
        assert uploaded.status_code == 201, uploaded.text
        body = uploaded.json()
        assert body["case_id"] > 0 and body["owner_id"] > 0 and body["status"] == "uploaded"
        assert "AI analysis has not been run" in body["message"]
        assert not ({"pred_class", "confidence", "probs", "prediction"} & body.keys())
        image = body["image"]
        assert image["status"] == "uploaded" and image["size_bytes"] > 0
        assert image["original_filename"] == "lesion.png"
        assert image["preprocessing"]["status"] == "completed"
        assert image["preprocessing"]["version"] == "dermai-imagenet-v2"
        assert image["preprocessing"]["original_size_bytes"] == len(raw)
        assert image["preprocessing"]["quality"]["status"] in ("pass", "warning")
        stored_path = settings.upload_dir / image["storage_key"]
        assert stored_path.is_file() and stored_path.read_bytes() == raw

        details = c.get(f"/api/cases/{body['case_id']}", headers=owner)
        assert details.status_code == 200
        assert details.json()["id"] == body["case_id"]
        assert details.json()["images"][0]["storage_key"] == image["storage_key"]
        retrieved_image = c.get(f"/api/cases/{body['case_id']}/images/{image['image_id']}", headers=owner)
        assert retrieved_image.status_code == 200 and retrieved_image.headers["content-type"] == "image/png"
        assert retrieved_image.content == raw
        with Image.open(io.BytesIO(retrieved_image.content)) as decoded:
            assert decoded.size == (400, 400)

        preview = c.get(f"/api/cases/{body['case_id']}/images/{image['image_id']}/processed", headers=owner)
        assert preview.status_code == 200 and preview.headers["content-type"] == "image/png"
        with Image.open(io.BytesIO(preview.content)) as decoded:
            assert decoded.size == (224, 224) and decoded.mode == "RGB"
        tensor_response = c.get(f"/api/cases/{body['case_id']}/images/{image['image_id']}/tensor", headers=owner)
        tensor = np.load(io.BytesIO(tensor_response.content), allow_pickle=False)
        assert tensor_response.status_code == 200 and tensor.shape == (3, 224, 224) and tensor.dtype == np.float32

        assert c.get(f"/api/cases/{body['case_id']}", headers=other).status_code == 403
        assert c.get(f"/api/cases/{body['case_id']}/images/{image['image_id']}", headers=other).status_code == 403
        assert c.get(f"/api/cases/{body['case_id']}/images/{image['image_id']}/processed", headers=other).status_code == 403
        assert c.get("/api/cases/99999999", headers=owner).status_code == 404
        assert c.get(f"/api/cases/{body['case_id']}").status_code == 401

        assert c.post("/api/cases/upload", headers=owner,
                      files={"image": ("bad.png", b"not an image", "image/png")}).status_code == 422
        assert c.post("/api/cases/upload", headers=owner,
                      files={"image": ("animated.gif", b"GIF89a", "image/gif")}).status_code == 415
        gif = io.BytesIO()
        Image.open(io.BytesIO(raw)).save(gif, format="GIF")
        assert c.post("/api/cases/upload", headers=owner,
                      files={"image": ("mislabelled.png", gif.getvalue(), "image/png")}).status_code == 415
        too_large = b"x" * (settings.max_upload_mb * 1024 * 1024 + 1)
        assert c.post("/api/cases/upload", headers=owner,
                      files={"image": ("large.png", too_large, "image/png")}).status_code == 413


def test_role_based_case_and_analysis_access():
    with TestClient(app) as c:
        legacy = c.get("/uploader/", follow_redirects=False)
        legacy_ui = Path(__file__).resolve().parents[2] / "frontend" / "uploader" / "index.html"
        if REACT_UI.exists() or legacy_ui.exists():
            assert legacy.status_code == 200
        else:
            assert legacy.status_code == 404
        patient = signup(c, "rbac-patient@x.com")
        clinician = signup(c, "rbac-clinician@x.com", "clinician")
        researcher = signup(c, "rbac-researcher@x.com", "researcher")
        ml_engineer = signup(c, "rbac-ml@x.com", "ml_engineer")

        created = c.post("/api/cases", headers=patient, json={"body_location": "Arm"})
        assert created.status_code == 200
        case_id = created.json()["id"]
        assert c.get(f"/api/cases/{case_id}", headers=patient).status_code == 200
        assert c.get(f"/api/cases/{case_id}", headers=clinician).status_code == 200

        for platform_user in (researcher, ml_engineer):
            assert c.get("/api/cases", headers=platform_user).status_code == 403
            assert c.get(f"/api/cases/{case_id}", headers=platform_user).status_code == 403
            assert c.post("/api/cases/upload", headers=platform_user,
                          files={"image": ("lesion.png", lesion_png(), "image/png")}).status_code == 403
            assert c.get("/api/analysis", headers=platform_user).status_code == 403
            assert c.post("/api/analysis/quality-check", headers=platform_user,
                          files={"image": ("lesion.png", lesion_png(), "image/png")}).status_code == 403
            assert c.get("/api/dashboard/admin", headers=platform_user).status_code == 200
        assert c.get("/api/admin/users", headers=researcher).status_code == 403
        assert c.get("/api/admin/users", headers=clinician).status_code == 403
        assert c.get("/api/dashboard/me", headers=clinician).status_code == 403
        assert c.get("/api/cases").status_code == 401


def test_case_upload_storage_and_database_failures_are_not_success(monkeypatch, tmp_path):
    from sqlalchemy import event
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.orm import Session
    from app.config import settings

    with TestClient(app) as c:
        owner = signup(c, "upload-failure@x.com")
        data = lesion_png()

        blocker = tmp_path / "not-a-directory"
        blocker.write_text("blocked")
        monkeypatch.setattr(settings, "upload_dir", blocker)
        response = c.post("/api/cases/upload", headers=owner,
                          files={"image": ("lesion.png", data, "image/png")})
        assert response.status_code == 500 and "case_id" not in response.json()

        upload_dir = tmp_path / "uploads"
        upload_dir.mkdir()
        monkeypatch.setattr(settings, "upload_dir", upload_dir)

        def fail_commit(_session):
            raise OperationalError("commit", {}, RuntimeError("forced database failure"))

        event.listen(Session, "before_commit", fail_commit)
        try:
            response = c.post("/api/cases/upload", headers=owner,
                              files={"image": ("lesion.png", data, "image/png")})
        finally:
            event.remove(Session, "before_commit", fail_commit)
        assert response.status_code == 500 and "case_id" not in response.json()
        assert list(upload_dir.iterdir()) == []


def test_first_admin_bootstrap_is_local_and_one_time():
    from app.db import SessionLocal
    from app.models import User

    with TestClient(app, client=("127.0.0.1", 50123)) as local:
        with SessionLocal() as db:
            db.query(User).filter_by(role="admin").update({"active": False})
            db.commit()
        assert local.get("/api/auth/bootstrap/status").json() == {"available": True}

        with TestClient(app, client=("192.0.2.15", 50124)) as remote:
            denied = remote.post("/api/auth/bootstrap", json={"email": "first-admin@example.com", "password": "a-strong-password-1"})
            assert denied.status_code == 403

        created = local.post("/api/auth/bootstrap", json={"email": "first-admin@example.com", "password": "a-strong-password-1", "name": "First Admin"})
        assert created.status_code == 201, created.text
        assert created.json()["user"]["role"] == "admin"
        assert created.json()["user"]["email"] == "first-admin@example.com"
        assert created.json().get("token")
        assert local.get("/api/auth/bootstrap/status").json() == {"available": False}
        assert local.post("/api/auth/bootstrap", json={"email": "second-admin@example.com", "password": "a-strong-password-1"}).status_code == 409
