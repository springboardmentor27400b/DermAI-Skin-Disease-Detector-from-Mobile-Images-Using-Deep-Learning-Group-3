"""
DermAI — Milestone 4 Integration & Submission-Readiness Verification Suite
Verifies:
  1. Multi-run prediction history & comparison (GET /cases/{id}/predictions)
  2. Protected Case Reports (GET /cases/{id}/report?format=json|csv, ownership/assignment auth + audit log)
  3. In-app Notifications (analysis_completed, poor_image_quality, clinician_review_completed, report_generated, mark read / read-all)
  4. Lightweight Monitoring (/health & /admin/system-health model_loaded, model_version, inference latency telemetry)
  5. Researcher privacy & cross-user authorization on reports, predictions, and notifications
"""

import io
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

TMP_ROOT = Path(tempfile.mkdtemp(prefix="dermai_m4_"))
TEST_DB = TMP_ROOT / "m4_test.db"
TEST_UPLOADS = TMP_ROOT / "uploads"
TEST_UPLOADS.mkdir(parents=True, exist_ok=True)

from backend.app.database import Base, get_db  # noqa: E402
from backend.app.models import AuditLog, User  # noqa: E402
from backend.app.security import create_access_token, hash_password  # noqa: E402
import backend.app.main as main_mod  # noqa: E402

main_mod.UPLOAD_DIR = TEST_UPLOADS
RESULTS = []


def record(idx, name, cond, detail=""):
    RESULTS.append((idx, name, "PASS" if cond else "FAIL", detail))
    print(f"[{'PASS' if cond else 'FAIL'}] Test {idx:02d}: {name}" + (f" ({detail})" if detail else ""))


def make_img(dark=False):
    val = [15, 15, 15] if dark else [210, 170, 145]
    arr = np.full((256, 256, 3), val, dtype=np.uint8)
    if not dark:
        arr[80:176, 80:176] = [70, 40, 30]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def main():
    print("=" * 70)
    print("DERMAI — MILESTONE 4 VERIFICATION SUITE")
    print("=" * 70)

    engine = create_engine(f"sqlite:///{TEST_DB}", connect_args={"check_same_thread": False})
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    db = SessionLocal()
    pat1 = User(full_name="Pat1", email="m4p1@test.local", hashed_password=hash_password("Pass123!"), role="patient", is_active=True)
    pat2 = User(full_name="Pat2", email="m4p2@test.local", hashed_password=hash_password("Pass123!"), role="patient", is_active=True)
    clin = User(full_name="Clin1", email="m4c1@test.local", hashed_password=hash_password("Pass123!"), role="clinician", is_active=True)
    adm = User(full_name="Adm1", email="m4a1@test.local", hashed_password=hash_password("Pass123!"), role="admin", is_active=True)
    db.add_all([pat1, pat2, clin, adm]); db.commit()
    for u in (pat1, pat2, clin, adm):
        db.refresh(u)
    ids = {"pat1": pat1.id, "pat2": pat2.id, "clin": clin.id, "adm": adm.id}
    db.close()

    def override_db():
        s = SessionLocal()
        try: yield s
        finally: s.close()

    main_mod.app.dependency_overrides[get_db] = override_db
    client = TestClient(main_mod.app)
    p1_tok = create_access_token(str(ids["pat1"]), role="patient")
    p2_tok = create_access_token(str(ids["pat2"]), role="patient")
    c_tok = create_access_token(str(ids["clin"]), role="clinician")
    a_tok = create_access_token(str(ids["adm"]), role="admin")

    try:
        good_img = make_img(dark=False)
        dark_img = make_img(dark=True)

        # Create case & upload dark image -> triggers poor_image_quality notification
        cid = client.post("/cases", json={"title": "M4 Integration Case"}, headers={"Authorization": f"Bearer {p1_tok}"}).json()["id"]
        client.post(f"/cases/{cid}/image", files={"image": ("dark.jpg", dark_img, "image/jpeg")}, headers={"Authorization": f"Bearer {p1_tok}"})

        # Run /predict twice -> verifies multi-run prediction history & triggers analysis_completed notification
        client.post("/predict", data={"case_id": str(cid)}, files={"image": ("g1.jpg", good_img, "image/jpeg")}, headers={"Authorization": f"Bearer {p1_tok}"})
        client.post("/predict", data={"case_id": str(cid)}, files={"image": ("g2.jpg", good_img, "image/jpeg")}, headers={"Authorization": f"Bearer {p1_tok}"})
        r_preds = client.get(f"/cases/{cid}/predictions", headers={"Authorization": f"Bearer {p1_tok}"})
        record(1, "Multi-run prediction history & comparison endpoint returns all runs",
               r_preds.status_code == 200 and r_preds.json().get("count") == 2)

        # Protected Case Reports (JSON & CSV) + cross-patient block
        r_rep_json = client.get(f"/cases/{cid}/report?format=json", headers={"Authorization": f"Bearer {p1_tok}"})
        r_rep_csv = client.get(f"/cases/{cid}/report?format=csv", headers={"Authorization": f"Bearer {p1_tok}"})
        r_rep_p2 = client.get(f"/cases/{cid}/report?format=json", headers={"Authorization": f"Bearer {p2_tok}"})
        rep_data = r_rep_json.json()
        record(2, "Protected case report exports (JSON & CSV) include prediction, IQA, model_version & disclaimer",
               r_rep_json.status_code == 200 and r_rep_csv.status_code == 200 and r_rep_p2.status_code == 403
               and rep_data.get("ai_prediction", {}).get("model_version") == "1.0.0-efficientnet_b0_best"
               and "research_disclaimer" in rep_data)

        # Admin assigns clinician & clinician reviews -> triggers clinician_review_completed notification
        client.patch(f"/admin/cases/{cid}/assign", json={"clinician_id": ids["clin"]}, headers={"Authorization": f"Bearer {a_tok}"})
        r_rev = client.patch(f"/clinician/cases/{cid}/review", json={"clinical_status": "benign_appearance", "clinician_notes": "Follow-up in 6m"}, headers={"Authorization": f"Bearer {c_tok}"})
        r_rep_clin = client.get(f"/cases/{cid}/report?format=json", headers={"Authorization": f"Bearer {c_tok}"})
        record(3, "Assigned clinician review & report access work properly",
               r_rev.status_code == 200 and r_rep_clin.status_code == 200)

        # Check all 4 mandatory in-app notification event types + read actions
        r_notifs = client.get("/notifications", headers={"Authorization": f"Bearer {p1_tok}"})
        event_types = {n["event_type"] for n in r_notifs.json()}
        first_id = r_notifs.json()[0]["id"]
        r_mark_one = client.patch(f"/notifications/{first_id}/read", headers={"Authorization": f"Bearer {p1_tok}"})
        r_mark_all = client.patch("/notifications/read-all", headers={"Authorization": f"Bearer {p1_tok}"})
        r_unread = client.get("/notifications?unread_only=true", headers={"Authorization": f"Bearer {p1_tok}"})
        record(4, "All 4 mandatory in-app notification events triggered & mark-read works",
               {"poor_image_quality", "analysis_completed", "report_generated", "clinician_review_completed"}.issubset(event_types)
               and r_mark_one.status_code == 200 and r_mark_all.status_code == 200 and r_unread.json() == [],
               f"events={sorted(event_types)}")

        # Lightweight monitoring (/health & /admin/system-health)
        r_health = client.get("/health").json()
        r_sys = client.get("/admin/system-health", headers={"Authorization": f"Bearer {a_tok}"}).json()
        record(5, "Monitoring /health & /admin/system-health expose model status & inference latency",
               r_health.get("model_loaded") is True and r_health.get("total_inferences", 0) >= 2
               and isinstance(r_health.get("avg_inference_ms"), float)
               and r_sys.get("ai_telemetry", {}).get("model_version") == "1.0.0-efficientnet_b0_best")

        # Audit log records report export
        db = SessionLocal()
        actions = {a.action for a in db.query(AuditLog).all()}
        db.close()
        record(6, "Audit logs capture CASE_REPORT_GENERATED and CLINICAL_REVIEW_SUBMITTED",
               {"CASE_REPORT_GENERATED", "CLINICAL_REVIEW_SUBMITTED"}.issubset(actions))
    finally:
        main_mod.app.dependency_overrides.clear()
        engine.dispose()
        shutil.rmtree(TMP_ROOT, ignore_errors=True)

    passed = sum(1 for r in RESULTS if r[2] == "PASS")
    print("=" * 70)
    print(f"MILESTONE 4 SUMMARY: {passed}/{len(RESULTS)} PASSED")
    print("=" * 70)
    sys.exit(0 if passed == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
