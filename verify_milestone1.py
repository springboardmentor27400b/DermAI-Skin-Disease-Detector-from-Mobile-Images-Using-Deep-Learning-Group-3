"""
DermAI — Reproducible Milestone 1 & Regression Verification Suite
================================================================
Uses an isolated temporary SQLite database and temporary upload directory
for all data-modifying tests, preserving the recovered database and uploads.
Also performs read-only connectivity checks against the running Docker services.
"""

import base64
import io
import os
import sys
import tempfile
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from jose import jwt
from PIL import Image, ImageDraw

# 1. Configure isolated test environment BEFORE importing backend.app
TEST_TMP_DIR = Path(tempfile.mkdtemp(prefix="dermai_m1_test_"))
TEST_DB_PATH = TEST_TMP_DIR / "test_dermai.db"
TEST_UPLOAD_DIR = TEST_TMP_DIR / "uploads"
TEST_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

os.environ["APP_ENV"] = "development"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB_PATH.as_posix()}"
os.environ["UPLOAD_DIR"] = str(TEST_UPLOAD_DIR)

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
m2_site = PROJECT_ROOT / ".venv-milestone2" / "Lib" / "site-packages"
if m2_site.is_dir() and str(m2_site) not in sys.path:
    sys.path.append(str(m2_site))

from fastapi.testclient import TestClient  # noqa: E402
from backend.app.main import app  # noqa: E402
from backend.app.database import SessionLocal  # noqa: E402
from backend.app.models import AuditLog, Case, Prediction, User  # noqa: E402
from backend.app.security import ALGORITHM, SECRET_KEY, verify_password  # noqa: E402
from backend.app.ai_model import load_model  # noqa: E402

client = TestClient(app)

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, passed: bool, detail: str):
    RESULTS.append((name, passed, detail))
    tag = "PASS" if passed else "FAIL"
    print(f"[{tag}] {name}: {detail}")


def make_synthetic_image_bytes(size=(320, 240), fmt="JPEG", exif_rotate=False) -> bytes:
    img = Image.new("RGB", size, color=(215, 175, 155))
    draw = ImageDraw.Draw(img)
    draw.ellipse([size[0] // 4, size[1] // 4, 3 * size[0] // 4, 3 * size[1] // 4], fill=(90, 45, 35))
    buf = io.BytesIO()
    if exif_rotate and fmt == "JPEG":
        exif = img.getexif()
        exif[274] = 6  # Orientation 6 (90 deg CW)
        img.save(buf, format=fmt, exif=exif)
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


def login_as(email: str, password: str) -> str:
    r = client.post("/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, f"Login failed for {email}: {r.status_code} {r.text}"
    return r.json()["access_token"]


def run_all():
    # --- 1. Health & Swagger ---
    r = client.get("/health")
    record("Backend /health (TestClient)", r.status_code == 200 and r.json().get("status") == "ok", f"status={r.status_code}")

    r = client.get("/docs")
    record("Swagger /docs (TestClient)", r.status_code == 200, f"status={r.status_code}")

    # --- 2. Live Docker Connectivity (Read-Only) ---
    for label, url in [
        ("Docker Backend /health", "http://127.0.0.1:8000/health"),
        ("Docker Swagger /docs", "http://127.0.0.1:8000/docs"),
        ("Docker Frontend /", "http://localhost:8080/"),
    ]:
        try:
            with urllib.request.urlopen(url, timeout=4) as resp:
                record(label, resp.status == 200, f"HTTP {resp.status}")
        except Exception as exc:
            record(label, False, f"Unreachable: {exc}")

    # --- 3. Registration, Password Hashing, Admin Prevention ---
    r_reg = client.post(
        "/auth/register",
        json={"email": "m1_patient1@test.local", "full_name": "M1 Patient One", "password": "TestPass123!"},
    )
    reg_ok = r_reg.status_code == 200 and r_reg.json().get("role") == "patient"
    record("User registration (patient default)", reg_ok, f"status={r_reg.status_code}, role={r_reg.json().get('role')}")

    r_admin_reg = client.post(
        "/auth/register",
        json={"email": "evil_admin@test.local", "full_name": "Evil", "password": "TestPass123!", "role": "admin"},
    )
    record("Admin self-registration blocked", r_admin_reg.status_code in (400, 403, 422), f"status={r_admin_reg.status_code}")

    with SessionLocal() as db:
        u1 = db.query(User).filter(User.email == "m1_patient1@test.local").first()
        hash_ok = u1 is not None and u1.hashed_password != "TestPass123!" and verify_password("TestPass123!", u1.hashed_password)
        record("Password hashing (bcrypt)", hash_ok, "Hashed password verified via bcrypt")

    # --- 4. Valid Login, Invalid Login, JWT Expiration, Disabled Endpoints, Google OAuth ---
    p1_token = login_as("m1_patient1@test.local", "TestPass123!")
    record("Valid login & JWT issuance", bool(p1_token), "JWT issued")

    r_bad = client.post("/auth/login", json={"email": "m1_patient1@test.local", "password": "WrongPassword!"})
    record("Invalid credentials rejected", r_bad.status_code == 401, f"status={r_bad.status_code}")

    expired_token = jwt.encode(
        {"sub": "1", "role": "patient", "exp": datetime.now(timezone.utc) - timedelta(minutes=5)},
        SECRET_KEY,
        algorithm=ALGORITHM,
    )
    r_exp = client.get("/auth/me", headers={"Authorization": f"Bearer {expired_token}"})
    record("Expired JWT rejected", r_exp.status_code == 401, f"status={r_exp.status_code}")

    r_ql = client.post("/auth/quick-login")
    r_rp = client.post("/auth/reset-password")
    record("Disabled quick-login & reset-password", r_ql.status_code == 403 and r_rp.status_code == 403, f"quick-login={r_ql.status_code}, reset-password={r_rp.status_code}")

    r_g_mock = client.post("/auth/google", json={"credential": "mock:fake"})
    r_g_bad = client.post("/auth/google", json={"credential": "some_real_looking_token"})
    record("Google OAuth status", r_g_mock.status_code == 403 and r_g_bad.status_code in (401, 501), f"mock={r_g_mock.status_code}, invalid_or_unconfigured={r_g_bad.status_code}")

    # --- 5. All 5 Roles & RBAC ---
    tokens = {
        "patient": login_as("patient@dermai.local", "Patient123!"),
        "clinician": login_as("clinician@dermai.local", "Clinician123!"),
        "researcher": login_as("researcher@dermai.local", "Researcher123!"),
        "ml_engineer": login_as("ml@dermai.local", "MlEngineer123!"),
        "admin": login_as("admin@dermai.local", "Admin123!"),
    }
    rbac_ok = (
        client.get("/admin/stats", headers={"Authorization": f"Bearer {tokens['patient']}"}).status_code == 403
        and client.get("/clinician/cases", headers={"Authorization": f"Bearer {tokens['patient']}"}).status_code == 403
        and client.get("/researcher/cases", headers={"Authorization": f"Bearer {tokens['patient']}"}).status_code == 403
        and client.get("/ml/pipeline/status", headers={"Authorization": f"Bearer {tokens['patient']}"}).status_code == 403
        and client.get("/admin/stats", headers={"Authorization": f"Bearer {tokens['admin']}"}).status_code == 200
    )
    record("5-role RBAC enforcement", rbac_ok, "Patient blocked from admin/clinician/researcher/ml; admin allowed")

    # Deactivated account restriction
    r_reg2 = client.post(
        "/auth/register",
        json={"email": "m1_patient2@test.local", "full_name": "M1 Patient Two", "password": "TestPass123!"},
    )
    p2_id = r_reg2.json()["id"]
    p2_token = login_as("m1_patient2@test.local", "TestPass123!")
    r_deact = client.patch(
        f"/admin/users/{p2_id}/status",
        json={"is_active": False},
        headers={"Authorization": f"Bearer {tokens['admin']}"},
    )
    r_deact_me = client.get("/auth/me", headers={"Authorization": f"Bearer {p2_token}"})
    record("Deactivated account blocked", r_deact.status_code == 200 and r_deact_me.status_code == 403, f"deactivated /auth/me={r_deact_me.status_code}")

    # --- 6. Case CRUD + Ownership + Update ---
    h_p1 = {"Authorization": f"Bearer {p1_token}"}
    r_create = client.post("/cases", json={"title": "M1 Lesion Case", "notes": "Initial note"}, headers=h_p1)
    case_id = r_create.json()["id"]
    r_list = client.get("/cases", headers=h_p1)
    r_get = client.get(f"/cases/{case_id}", headers=h_p1)
    r_upd = client.patch(f"/cases/{case_id}", json={"title": "M1 Updated Title", "notes": "Updated note"}, headers=h_p1)
    crud_ok = (
        r_create.status_code == 200
        and r_list.status_code == 200
        and any(c["id"] == case_id for c in r_list.json())
        and r_get.status_code == 200
        and r_upd.status_code == 200
        and r_upd.json()["title"] == "M1 Updated Title"
    )
    record("Case CRUD (create/list/get/update)", crud_ok, f"case_id={case_id}, updated_title={r_upd.json().get('title')}")

    # Cross-patient ownership check across case, prediction, and upload endpoints
    h_pat_demo = {"Authorization": f"Bearer {tokens['patient']}"}
    r_snoop = client.get(f"/cases/{case_id}", headers=h_pat_demo)
    r_snoop_upd = client.patch(f"/cases/{case_id}", json={"title": "Hacked"}, headers=h_pat_demo)
    r_snoop_pred = client.get(f"/cases/{case_id}/prediction", headers=h_pat_demo)
    r_snoop_up = client.post(
        f"/cases/{case_id}/image",
        files={"image": ("snoop.jpg", make_synthetic_image_bytes(), "image/jpeg")},
        headers=h_pat_demo,
    )
    record(
        "Cross-patient case/prediction/upload blocked",
        r_snoop.status_code == 403 and r_snoop_upd.status_code == 403 and r_snoop_pred.status_code == 403 and r_snoop_up.status_code == 403,
        f"get={r_snoop.status_code}, patch={r_snoop_upd.status_code}, pred={r_snoop_pred.status_code}, upload={r_snoop_up.status_code}",
    )

    # --- 7. Image Upload, Validation & Preprocessing ---
    # 7a. Invalid / corrupted / tiny image rejection
    r_bad_mime = client.post(
        f"/cases/{case_id}/image",
        files={"image": ("bad.txt", b"not an image", "text/plain")},
        headers=h_p1,
    )
    r_corrupt = client.post(
        f"/cases/{case_id}/image",
        files={"image": ("corrupt.jpg", b"not actually a jpeg", "image/jpeg")},
        headers=h_p1,
    )
    tiny_bytes = make_synthetic_image_bytes(size=(16, 16), fmt="PNG")
    r_tiny = client.post(
        f"/cases/{case_id}/image",
        files={"image": ("tiny.png", tiny_bytes, "image/png")},
        headers=h_p1,
    )
    uploads_before = len(list(TEST_UPLOAD_DIR.iterdir()))
    reject_ok = r_bad_mime.status_code == 415 and r_corrupt.status_code == 400 and r_tiny.status_code == 400 and uploads_before == 0
    record("Invalid/corrupted/tiny image rejected (0 orphan files)", reject_ok, f"mime={r_bad_mime.status_code}, corrupt={r_corrupt.status_code}, tiny={r_tiny.status_code}, orphans={uploads_before}")

    # 7b. Valid EXIF-rotated upload & 224x224 preprocessing
    valid_bytes = make_synthetic_image_bytes(size=(320, 240), fmt="JPEG", exif_rotate=True)
    r_up = client.post(
        f"/cases/{case_id}/image",
        files={"image": ("lesion.jpg", valid_bytes, "image/jpeg")},
        headers=h_p1,
    )
    up_data = r_up.json()
    proc_file = TEST_UPLOAD_DIR / up_data["processed_filename"]
    with Image.open(proc_file) as pim:
        prep_ok = r_up.status_code == 200 and pim.size == (224, 224) and pim.mode == "RGB"
        record("Valid image upload & 224x224 RGB preprocessing", prep_ok, f"size={pim.size}, mode={pim.mode}, file={proc_file.name}")

    # 7c. Authenticated image access & cross-patient rejection
    r_img_anon = client.get(f"/uploads/{up_data['processed_filename']}")
    r_img_owner = client.get(f"/uploads/{up_data['processed_filename']}", headers=h_p1)
    r_img_other = client.get(f"/uploads/{up_data['processed_filename']}", headers=h_pat_demo)
    img_auth_ok = r_img_anon.status_code in (401, 403) and r_img_owner.status_code == 200 and r_img_other.status_code == 404
    record("Authenticated & cross-patient image access", img_auth_ok, f"anon={r_img_anon.status_code}, owner={r_img_owner.status_code}, other_patient={r_img_other.status_code}")

    # --- 8. Audit Logging & Database Integrity ---
    with SessionLocal() as db:
        audit_actions = {row[0] for row in db.query(AuditLog.action).all()}
        audit_ok = {"USER_REGISTER", "LOGIN_SUCCESS", "CASE_CREATED", "CASE_UPDATED", "IMAGE_UPLOADED"}.issubset(audit_actions)
        record("Audit logging persistence", audit_ok, f"actions_found={sorted(audit_actions)}")

    # --- 9. Regression: Milestone 2-4 Features ---
    model, classes = load_model()
    record("EfficientNet-B0 model loading", classes == ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"], f"classes={classes}")

    r_pred = client.post(
        "/predict",
        data={"case_id": str(case_id)},
        files={"image": ("lesion.jpg", valid_bytes, "image/jpeg")},
        headers=h_p1,
    )
    pred_ok = r_pred.status_code == 200 and r_pred.json().get("predicted_class") in classes and 0.0 <= r_pred.json().get("confidence", -1) <= 1.0
    record("Regression: Live prediction (/predict)", pred_ok, f"status={r_pred.status_code}, pred={r_pred.json().get('predicted_class')}, conf={r_pred.json().get('confidence')}")

    r_hist = client.get(f"/cases/{case_id}/prediction", headers=h_p1)
    record("Regression: Prediction history (/cases/{id}/prediction)", r_hist.status_code == 200, f"status={r_hist.status_code}")

    r_gcam = client.post(
        "/ai/gradcam",
        files={"file": ("lesion.jpg", valid_bytes, "image/jpeg")},
        headers=h_p1,
    )
    gcam_ok = r_gcam.status_code == 200 and len(base64.b64decode(r_gcam.json()["gradcam_image"])) > 100
    record("Regression: Grad-CAM heatmap (/ai/gradcam)", gcam_ok, f"status={r_gcam.status_code}, model={r_gcam.json().get('model')}")

    r_clin = client.get("/clinician/cases", headers={"Authorization": f"Bearer {tokens['clinician']}"})
    r_res = client.get("/researcher/cases", headers={"Authorization": f"Bearer {tokens['researcher']}"})
    r_res_exp = client.post("/researcher/export", headers={"Authorization": f"Bearer {tokens['researcher']}"})
    r_ml = client.get("/ml/metrics", headers={"Authorization": f"Bearer {tokens['ml_engineer']}"})
    r_adm = client.get("/admin/audit-logs", headers={"Authorization": f"Bearer {tokens['admin']}"})
    portals_ok = all(r.status_code == 200 for r in (r_clin, r_res, r_res_exp, r_ml, r_adm))
    record("Regression: Clinician/Researcher/ML/Admin APIs", portals_ok, f"statuses={[r_clin.status_code, r_res.status_code, r_res_exp.status_code, r_ml.status_code, r_adm.status_code]}")

    res_items = r_res.json()
    res_no_raw_pii = all(
        "raw_image_url" not in item and "owner_email" not in item and "owner_name" not in item
        for item in res_items
    )
    record("Researcher /researcher/cases omits raw_image_url & PII", res_no_raw_pii, f"checked {len(res_items)} records")

    # --- 10. Clinician Case Assignment & Authorization (20-point security check) ---
    # Create Clinician A (existing demo clinician), Clinician B (active), and Clinician C (inactive) via admin
    h_adm = {"Authorization": f"Bearer {tokens['admin']}"}
    r_clin_b = client.post(
        "/admin/users",
        json={"email": "clinician_b@test.local", "full_name": "Clinician B", "password": "ClinicianB123!", "role": "clinician"},
        headers=h_adm,
    )
    r_clin_c = client.post(
        "/admin/users",
        json={"email": "clinician_c@test.local", "full_name": "Clinician C Inactive", "password": "ClinicianC123!", "role": "clinician"},
        headers=h_adm,
    )
    clin_a_id = client.get("/auth/me", headers={"Authorization": f"Bearer {tokens['clinician']}"}).json()["id"]
    clin_b_id = r_clin_b.json()["id"]
    clin_c_id = r_clin_c.json()["id"]
    client.patch(f"/admin/users/{clin_c_id}/status", json={"is_active": False}, headers=h_adm)
    clin_b_token = login_as("clinician_b@test.local", "ClinicianB123!")
    h_ca = {"Authorization": f"Bearer {tokens['clinician']}"}
    h_cb = {"Authorization": f"Bearer {clin_b_token}"}

    # Unassigned case is inaccessible to both Clinician A and Clinician B (tests 18)
    r_unass_a = client.get(f"/clinician/cases/{case_id}", headers=h_ca)
    r_unass_img = client.get(f"/uploads/{up_data['processed_filename']}", headers=h_ca)
    r_unass_list = client.get("/clinician/cases", headers=h_ca)
    record(
        "Unassigned case inaccessible to clinicians",
        r_unass_a.status_code == 403 and r_unass_img.status_code == 404 and all(c["id"] != case_id for c in r_unass_list.json()),
        f"get={r_unass_a.status_code}, img={r_unass_img.status_code}",
    )

    # Non-admin roles cannot assign (tests 8, 9, 10, 11)
    r_pat_assign = client.patch(f"/admin/cases/{case_id}/assign", json={"clinician_id": clin_a_id}, headers=h_p1)
    r_res_assign = client.patch(f"/admin/cases/{case_id}/assign", json={"clinician_id": clin_a_id}, headers={"Authorization": f"Bearer {tokens['researcher']}"})
    r_ml_assign = client.patch(f"/admin/cases/{case_id}/assign", json={"clinician_id": clin_a_id}, headers={"Authorization": f"Bearer {tokens['ml_engineer']}"})
    r_clin_self = client.patch(f"/admin/cases/{case_id}/assign", json={"clinician_id": clin_a_id}, headers=h_ca)
    record(
        "Non-admin assignment & clinician self-assign blocked",
        all(r.status_code == 403 for r in (r_pat_assign, r_res_assign, r_ml_assign, r_clin_self)),
        f"statuses={[r_pat_assign.status_code, r_res_assign.status_code, r_ml_assign.status_code, r_clin_self.status_code]}",
    )

    # Invalid, inactive, and non-clinician assignment rejected (tests 12, 13, 14)
    pat_demo_id = client.get("/auth/me", headers=h_pat_demo).json()["id"]
    r_inv_id = client.patch(f"/admin/cases/{case_id}/assign", json={"clinician_id": 999999}, headers=h_adm)
    r_inact_id = client.patch(f"/admin/cases/{case_id}/assign", json={"clinician_id": clin_c_id}, headers=h_adm)
    r_non_clin = client.patch(f"/admin/cases/{case_id}/assign", json={"clinician_id": pat_demo_id}, headers=h_adm)
    record(
        "Invalid/inactive/non-clinician assignment rejected",
        r_inv_id.status_code == 404 and r_inact_id.status_code == 400 and r_non_clin.status_code == 400,
        f"invalid={r_inv_id.status_code}, inactive={r_inact_id.status_code}, non_clinician={r_non_clin.status_code}",
    )

    # Test 1-4: Admin assigns to Clinician A; Clinician A views case, images, prediction, and submits review
    r_assign_a = client.patch(f"/admin/cases/{case_id}/assign", json={"clinician_id": clin_a_id}, headers=h_adm)
    r_ca_get = client.get(f"/clinician/cases/{case_id}", headers=h_ca)
    r_ca_orig = client.get(f"/uploads/{up_data['image_filename']}", headers=h_ca)
    r_ca_proc = client.get(f"/uploads/{up_data['processed_filename']}", headers=h_ca)
    r_ca_pred = client.get(f"/cases/{case_id}/prediction", headers=h_ca)
    r_ca_rev = client.patch(
        f"/clinician/cases/{case_id}/review",
        json={"clinical_status": "reviewed", "clinician_notes": "Assigned review by Clinician A"},
        headers=h_ca,
    )
    record(
        "Clinician A assigned access (case, images, prediction, review)",
        all(r.status_code == 200 for r in (r_assign_a, r_ca_get, r_ca_orig, r_ca_proc, r_ca_pred, r_ca_rev)),
        f"statuses={[r_assign_a.status_code, r_ca_get.status_code, r_ca_orig.status_code, r_ca_proc.status_code, r_ca_pred.status_code, r_ca_rev.status_code]}",
    )

    # Test 5-7: Clinician B cannot view case, images, prediction, or submit review
    r_cb_get = client.get(f"/clinician/cases/{case_id}", headers=h_cb)
    r_cb_img = client.get(f"/uploads/{up_data['processed_filename']}", headers=h_cb)
    r_cb_pred = client.get(f"/cases/{case_id}/prediction", headers=h_cb)
    r_cb_rev = client.patch(
        f"/clinician/cases/{case_id}/review",
        json={"clinical_status": "reviewed", "clinician_notes": "Unauthorized"},
        headers=h_cb,
    )
    record(
        "Unassigned Clinician B blocked (case, image, prediction, review)",
        r_cb_get.status_code == 403 and r_cb_img.status_code == 404 and r_cb_pred.status_code == 403 and r_cb_rev.status_code == 403,
        f"get={r_cb_get.status_code}, img={r_cb_img.status_code}, pred={r_cb_pred.status_code}, rev={r_cb_rev.status_code}",
    )

    # Test 15-16: Admin reassigns to Clinician B; Clinician A loses access & review history preserved
    r_reassign = client.patch(f"/admin/cases/{case_id}/assign", json={"clinician_id": clin_b_id}, headers=h_adm)
    r_ca_lost = client.get(f"/clinician/cases/{case_id}", headers=h_ca)
    r_ca_lost_img = client.get(f"/uploads/{up_data['processed_filename']}", headers=h_ca)
    r_cb_now = client.get(f"/clinician/cases/{case_id}", headers=h_cb)
    review_preserved = r_cb_now.status_code == 200 and r_cb_now.json().get("reviewed_by_id") == clin_a_id
    record(
        "Reassignment revokes Clinician A & preserves review history",
        r_reassign.status_code == 200 and r_ca_lost.status_code == 403 and r_ca_lost_img.status_code == 404 and review_preserved,
        f"ca_get={r_ca_lost.status_code}, ca_img={r_ca_lost_img.status_code}, cb_get={r_cb_now.status_code}, reviewed_by_id={r_cb_now.json().get('reviewed_by_id')}",
    )

    # Test 17-19: Admin unassigns case; Clinician B loses access; audit logs record assignments
    r_unassign = client.patch(f"/admin/cases/{case_id}/assign", json={"clinician_id": None}, headers=h_adm)
    r_cb_lost = client.get(f"/clinician/cases/{case_id}", headers=h_cb)
    with SessionLocal() as db:
        assign_actions = {row[0] for row in db.query(AuditLog.action).all()}
    record(
        "Unassignment revokes access & assignment audit logs recorded",
        r_unassign.status_code == 200 and r_cb_lost.status_code == 403 and {"CASE_ASSIGNED", "CASE_UNASSIGNED"}.issubset(assign_actions),
        f"cb_get={r_cb_lost.status_code}, audit_ok={ {'CASE_ASSIGNED', 'CASE_UNASSIGNED'}.issubset(assign_actions) }",
    )

    # --- 10. Case Deletion ---
    r_del = client.delete(f"/cases/{case_id}", headers=h_p1)
    r_after_del = client.get(f"/cases/{case_id}", headers=h_p1)
    record("Case deletion", r_del.status_code == 200 and r_after_del.status_code == 404, f"delete={r_del.status_code}, get_after={r_after_del.status_code}")

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print(f"\nSUMMARY: {passed}/{total} checks passed.")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    run_all()
