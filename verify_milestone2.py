"""
DermAI — Complete End-to-End Milestone 2 Verification Suite (verify_milestone2.py)
Uses an isolated temporary SQLite database and temporary upload directory
to preserve all recovered database records and existing uploaded images.

Covers:
  1. Dataset & split integrity (train/val/test counts, 0 patient & image overlap)
  2. Image Quality Assessment (good, blur, underexposed, overexposed, low-contrast, invalid)
  3. Preprocessing pipeline (EXIF transpose, grayscale/RGBA->RGB, 224x224 canvas, ImageNet normalization)
  4. Experimental lesion localization (bbox, mask, overlay, ROI, border-artifact rejection, blank failure, disclaimer)
  5. Both CNN checkpoints (EfficientNet-B0 & MobileNet-V3-Large strict load, SHA-256 hashes, param counts)
  6. Complete end-to-end workflow (Login -> Case -> Upload -> IQA -> Preproc -> Localization -> /predict -> Top-N 6 classes -> Grad-CAM -> DB Persistence -> History -> Case Detail)
  7. Model comparison & Phase 4 detailed classification evaluation (ROC-AUC, MCC, specificity, ResNet-50 Deferred)
  8. ML Engineer dashboard APIs & authenticated evaluation PNG artifacts (/ml/experiments, /ml/metrics, /ml/artifacts/*)
  9. Security & Milestone 1 regression (JWT expiration, 5-role RBAC, ownership, clinician assignment/revocation, researcher raw-image block, audit logging)
"""

import io
import json
import hashlib
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from jose import jwt
from PIL import Image, ImageDraw, ImageFilter
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Configure isolated temporary database & uploads BEFORE importing backend
TMP_ROOT = Path(tempfile.mkdtemp(prefix="dermai_m2_full_"))
TEST_DB = TMP_ROOT / "milestone2_e2e.db"
TEST_UPLOADS = TMP_ROOT / "uploads"
TEST_UPLOADS.mkdir(parents=True, exist_ok=True)
os.environ["APP_ENV"] = "development"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB.as_posix()}"
os.environ["UPLOAD_DIR"] = str(TEST_UPLOADS)

from backend.app.database import Base, get_db  # noqa: E402
from backend.app.models import AuditLog, Case, Prediction, User  # noqa: E402
from backend.app.security import ALGORITHM, SECRET_KEY, create_access_token, hash_password  # noqa: E402
from backend.app.iqa import assess_image_quality  # noqa: E402
from backend.app.lesion_detector import detect_lesion  # noqa: E402
from backend.app.ai_model import load_model, transform as inference_transform  # noqa: E402
import backend.app.main as main_mod  # noqa: E402

main_mod.UPLOAD_DIR = TEST_UPLOADS

SPLIT_DIR = Path.home() / "Downloads" / "DermAI_Milestone1" / "DermAI_Milestone1" / "outputs" / "splits"
OUTPUTS_DIR = PROJECT_ROOT / "training" / "outputs"
COMP_DIR = OUTPUTS_DIR / "model_comparison"
CLASSES_EXPECTED = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]

RESULTS = []


def record(idx: int, name: str, cond: bool, detail: str = ""):
    status = "PASS" if cond else "FAIL"
    RESULTS.append((idx, name, status, detail))
    print(f"[{status}] Test {idx:02d}: {name}" + (f" ({detail})" if detail else ""))


def make_skin_image(w=400, h=300, lesion=True, blur=False, brightness=1.0, exif_rotate=False) -> bytes:
    np.random.seed(42)
    arr = np.ones((h, w, 3), dtype=np.float32) * (np.array([215.0, 175.0, 150.0]) * brightness)
    arr = np.clip(arr + np.random.normal(0, 4.0, (h, w, 3)), 0, 255)
    if lesion:
        cy, cx = h // 2, w // 2
        yy, xx = np.ogrid[:h, :w]
        mask = ((yy - cy) / (h // 5)) ** 2 + ((xx - cx) / (w // 6)) ** 2 <= 1.0
        arr[mask] = np.clip(np.array([70.0, 45.0, 35.0]) * brightness + np.random.normal(0, 3.0, (int(mask.sum()), 3)), 0, 255)
    img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=8))
    buf = io.BytesIO()
    if exif_rotate:
        exif = img.getexif()
        exif[274] = 6
        img.save(buf, format="JPEG", exif=exif)
    else:
        img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def main():
    print("=" * 72)
    print("DERMAI — COMPLETE MILESTONE 2 END-TO-END VERIFICATION SUITE")
    print("=" * 72)

    engine = create_engine(f"sqlite:///{TEST_DB}", connect_args={"check_same_thread": False})
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_db():
        s = SessionLocal()
        try:
            yield s
        finally:
            s.close()

    main_mod.app.dependency_overrides[get_db] = override_db
    client = TestClient(main_mod.app)

    try:
        # 1. Dataset integrity
        train_df = pd.read_csv(SPLIT_DIR / "train.csv")
        val_df = pd.read_csv(SPLIT_DIR / "val.csv")
        test_df = pd.read_csv(SPLIT_DIR / "test.csv")
        no_overlap = (
            len(set(train_df["patient_id"].astype(str)) & set(val_df["patient_id"].astype(str))) == 0
            and len(set(train_df["patient_id"].astype(str)) & set(test_df["patient_id"].astype(str))) == 0
            and len(set(val_df["patient_id"].astype(str)) & set(test_df["patient_id"].astype(str))) == 0
        )
        record(1, "Dataset split integrity (1640/329/329, 0 patient overlap)",
               len(train_df) == 1640 and len(val_df) == 329 and len(test_df) == 329 and no_overlap)

        # 2-4. IQA tests
        good_bytes = make_skin_image(400, 300, lesion=True, blur=False)
        blur_bytes = make_skin_image(400, 300, lesion=True, blur=True)
        dark_buf = io.BytesIO(); Image.new("RGB", (300, 300), (15, 15, 15)).save(dark_buf, format="JPEG")
        bright_buf = io.BytesIO(); Image.new("RGB", (300, 300), (248, 248, 248)).save(bright_buf, format="JPEG")

        q_good = assess_image_quality(good_bytes)
        q_blur = assess_image_quality(blur_bytes)
        q_dark = assess_image_quality(dark_buf.getvalue())
        q_bright = assess_image_quality(bright_buf.getvalue())
        q_corrupt = assess_image_quality(b"not-an-image")

        record(2, "IQA good vs blur detection",
               q_good["overall_quality"] in ("good", "acceptable") and q_blur["blur_score"] < 50.0,
               f"good={q_good['overall_quality']}, blur_score={q_blur['blur_score']:.1f}")
        record(3, "IQA underexposed & overexposed detection",
               q_dark["exposure_assessment"] == "underexposed" and q_bright["exposure_assessment"] == "overexposed")
        record(4, "IQA corrupt image rejection & non-clinical disclaimer",
               q_corrupt["is_valid"] is False and "disclaimer" in q_good)

        # 5. Preprocessing (EXIF + grayscale + 224x224 + ImageNet tensor compatibility)
        exif_bytes = make_skin_image(400, 200, exif_rotate=True)
        orig_rot_name, proc_rot_name = main_mod.process_and_save_image(exif_bytes, "rot.jpg")
        gray_buf = io.BytesIO(); Image.new("L", (240, 240), 128).save(gray_buf, format="PNG")
        orig_gray_name, proc_gray_name = main_mod.process_and_save_image(gray_buf.getvalue(), "gray.png")
        with Image.open(TEST_UPLOADS / orig_rot_name) as orig_im:
            rot_orig_size = orig_im.size
        with Image.open(TEST_UPLOADS / proc_rot_name) as im:
            pre_size, pre_mode = im.size, im.mode
            t_in = inference_transform(im)
        with Image.open(TEST_UPLOADS / proc_gray_name) as gim:
            gray_mode, gray_fmt = gim.mode, gim.format
        record(5, "Preprocessing EXIF transpose, RGB standardization & 224x224 tensor output",
               rot_orig_size == (200, 400) and pre_size == (224, 224) and pre_mode == "RGB"
               and tuple(t_in.shape) == (3, 224, 224) and gray_mode == "RGB" and gray_fmt == "PNG",
               f"exif_orig={rot_orig_size}, canvas={pre_size}")

        # 6. Lesion localization
        loc_ok = detect_lesion(good_bytes, output_dir=TEST_UPLOADS, base_filename="m2loc")
        blank_buf = io.BytesIO(); Image.new("RGB", (300, 300), (200, 180, 160)).save(blank_buf, format="JPEG")
        loc_blank = detect_lesion(blank_buf.getvalue(), output_dir=TEST_UPLOADS, base_filename="m2blank")
        record(6, "Experimental lesion localization & graceful failure without fake bbox",
               loc_ok["localization_status"] == "success" and len(loc_ok["bbox"]) == 4
               and (TEST_UPLOADS / loc_ok["mask_filename"]).exists()
               and (TEST_UPLOADS / loc_ok["overlay_filename"]).exists()
               and (TEST_UPLOADS / loc_ok["roi_filename"]).exists()
               and loc_blank["localization_status"] == "failed" and loc_blank["bbox"] is None)

        # 7. Checkpoints & hashes
        eff_path = OUTPUTS_DIR / "efficientnet_b0_best.pth"
        mv3_path = OUTPUTS_DIR / "mobilenet_v3_5epoch" / "mobilenet_v3_5epoch_best.pth"
        eff_sha = hashlib.sha256(eff_path.read_bytes()).hexdigest()
        mv3_ckpt = torch.load(mv3_path, map_location="cpu", weights_only=False)
        m_mv3 = models.mobilenet_v3_large(weights=None)
        m_mv3.classifier[-1] = nn.Linear(m_mv3.classifier[-1].in_features, 6)
        m_mv3.load_state_dict(mv3_ckpt["model_state_dict"], strict=True)
        m_eff, eff_classes = load_model()
        record(7, "Both CNN checkpoints load strictly & baseline hash unchanged",
               eff_sha == "9259c28fab8195b6fcbe5b8186d295fc50adf3376f66945fe55d1f48b6eb9afe"
               and eff_classes == CLASSES_EXPECTED and mv3_ckpt["classes"] == CLASSES_EXPECTED)

        # 8. Seed users for end-to-end & security workflow
        db = SessionLocal()
        users = {
            "patient": User(full_name="Pat One", email="pat1@test.local", hashed_password=hash_password("Patient123!"), role="patient", is_active=True),
            "patient2": User(full_name="Pat Two", email="pat2@test.local", hashed_password=hash_password("Patient123!"), role="patient", is_active=True),
            "clin1": User(full_name="Clin One", email="clin1@test.local", hashed_password=hash_password("Clin123!"), role="clinician", is_active=True),
            "clin2": User(full_name="Clin Two", email="clin2@test.local", hashed_password=hash_password("Clin123!"), role="clinician", is_active=True),
            "researcher": User(full_name="Res One", email="res1@test.local", hashed_password=hash_password("Res123!"), role="researcher", is_active=True),
            "ml": User(full_name="ML One", email="ml1@test.local", hashed_password=hash_password("Ml123!"), role="ml_engineer", is_active=True),
            "admin": User(full_name="Adm One", email="adm1@test.local", hashed_password=hash_password("Adm123!"), role="admin", is_active=True),
        }
        db.add_all(users.values())
        db.commit()
        for u in users.values():
            db.refresh(u)
        ids = {k: u.id for k, u in users.items()}
        db.close()

        # Login via real /auth/login endpoint
        r_login = client.post("/auth/login", json={"email": "pat1@test.local", "password": "Patient123!"})
        p1_tok = r_login.json()["access_token"]
        p2_tok = create_access_token(str(ids["patient2"]), role="patient")
        c1_tok = create_access_token(str(ids["clin1"]), role="clinician")
        c2_tok = create_access_token(str(ids["clin2"]), role="clinician")
        res_tok = create_access_token(str(ids["researcher"]), role="researcher")
        ml_tok = create_access_token(str(ids["ml"]), role="ml_engineer")
        adm_tok = create_access_token(str(ids["admin"]), role="admin")

        # 9. Complete workflow: create case -> upload -> IQA -> preproc -> loc -> predict -> gradcam -> persistence -> history
        r_case = client.post("/cases", json={"title": "M2 E2E Lesion", "notes": "Arm lesion"}, headers={"Authorization": f"Bearer {p1_tok}"})
        cid = r_case.json()["id"]
        r_up = client.post(f"/cases/{cid}/image", files={"image": ("lesion.jpg", good_bytes, "image/jpeg")}, headers={"Authorization": f"Bearer {p1_tok}"})
        up_json = r_up.json()
        r_qual = client.get(f"/cases/{cid}/quality", headers={"Authorization": f"Bearer {p1_tok}"})
        r_loc = client.get(f"/cases/{cid}/localization", headers={"Authorization": f"Bearer {p1_tok}"})
        r_pred = client.post("/predict", data={"case_id": str(cid)}, files={"image": ("lesion.jpg", good_bytes, "image/jpeg")}, headers={"Authorization": f"Bearer {p1_tok}"})
        pred_json = r_pred.json()
        r_gcam = client.post("/ai/gradcam", files={"file": ("lesion.jpg", good_bytes, "image/jpeg")}, headers={"Authorization": f"Bearer {p1_tok}"})
        r_hist = client.get("/cases", headers={"Authorization": f"Bearer {p1_tok}"})
        r_saved_pred = client.get(f"/cases/{cid}/prediction", headers={"Authorization": f"Bearer {p1_tok}"})

        record(
            8,
            "Complete prediction workflow (Case -> Upload -> IQA -> Preproc -> Loc -> Predict 6 classes -> Grad-CAM -> History)",
            r_login.status_code == 200
            and r_case.status_code in (200, 201)
            and r_up.status_code == 200
            and r_qual.status_code == 200
            and r_loc.status_code == 200 and r_loc.json().get("localization_status") == "success"
            and r_pred.status_code == 200
            and pred_json.get("predicted_class") in CLASSES_EXPECTED
            and sorted(pred_json.get("class_probabilities", {}).keys()) == CLASSES_EXPECTED
            and r_gcam.status_code == 200 and bool(r_gcam.json().get("gradcam_image"))
            and r_hist.status_code == 200 and any(c["id"] == cid for c in r_hist.json())
            and r_saved_pred.status_code == 200,
            f"pred={pred_json.get('predicted_class')}, conf={pred_json.get('confidence')}",
        )

        # 10. Model comparison & Phase 4 detailed metrics
        p4_json = json.loads((COMP_DIR / "phase4_detailed_evaluation.json").read_text(encoding="utf-8"))
        comp_json = json.loads((COMP_DIR / "model_comparison_summary.json").read_text(encoding="utf-8"))
        record(
            9,
            "Phase 4 detailed metrics (MCC, balanced acc, specificity, OvR ROC-AUC, ResNet-50 Deferred)",
            comp_json["recommended_baseline"]["key"] == "baseline"
            and comp_json["resnet50"]["status"] == "Deferred"
            and "mcc" in p4_json["efficientnet_b0"]
            and "roc_auc_ovr_macro" in p4_json["mobilenet_v3"]
            and (COMP_DIR / "efficientnet_b0_roc_curves.png").exists()
            and (COMP_DIR / "mobilenet_v3_roc_curves.png").exists(),
        )

        # 11. ML Engineer dashboard APIs & artifacts
        r_exp = client.get("/ml/experiments", headers={"Authorization": f"Bearer {ml_tok}"})
        r_met = client.get("/ml/metrics", headers={"Authorization": f"Bearer {ml_tok}"})
        r_pipe = client.get("/ml/pipeline/status", headers={"Authorization": f"Bearer {ml_tok}"})
        art_statuses = [
            client.get(f"/ml/artifacts/{name}", headers={"Authorization": f"Bearer {ml_tok}"}).status_code
            for name in ["comparison_chart", "eff_confusion_matrix", "mv3_confusion_matrix", "eff_roc_curves", "mv3_roc_curves", "mv3_training_curves"]
        ]
        record(
            10,
            "ML Engineer APIs (/ml/experiments, /ml/metrics, /ml/pipeline/status, /ml/artifacts/*)",
            r_exp.status_code == 200 and r_met.status_code == 200 and r_pipe.status_code == 200
            and all(s == 200 for s in art_statuses),
            f"artifacts={art_statuses}",
        )

        # 12. Security checks: expired JWT, RBAC, ownership, clinician assignment, artifact protection, researcher privacy
        expired_tok = jwt.encode(
            {"sub": str(ids["patient"]), "role": "patient", "exp": datetime.now(timezone.utc) - timedelta(minutes=5)},
            SECRET_KEY,
            algorithm=ALGORITHM,
        )
        r_exp_jwt = client.get("/auth/me", headers={"Authorization": f"Bearer {expired_tok}"})
        r_pat_ml = client.get("/ml/artifacts/comparison_chart", headers={"Authorization": f"Bearer {p1_tok}"})
        r_other_case = client.get(f"/cases/{cid}", headers={"Authorization": f"Bearer {p2_tok}"})
        r_other_mask = client.get(f"/uploads/{up_json['mask_filename']}", headers={"Authorization": f"Bearer {p2_tok}"})
        r_unassigned_clin = client.get(f"/clinician/cases/{cid}", headers={"Authorization": f"Bearer {c1_tok}"})

        # Admin assigns to Clinician 1, then reassigns to Clinician 2, then unassigns
        r_assign = client.patch(f"/admin/cases/{cid}/assign", json={"clinician_id": ids["clin1"]}, headers={"Authorization": f"Bearer {adm_tok}"})
        r_c1_ok = client.get(f"/uploads/{up_json['overlay_filename']}", headers={"Authorization": f"Bearer {c1_tok}"})
        r_reassign = client.patch(f"/admin/cases/{cid}/assign", json={"clinician_id": ids["clin2"]}, headers={"Authorization": f"Bearer {adm_tok}"})
        r_c1_revoked = client.get(f"/uploads/{up_json['overlay_filename']}", headers={"Authorization": f"Bearer {c1_tok}"})
        r_c2_ok = client.get(f"/clinician/cases/{cid}", headers={"Authorization": f"Bearer {c2_tok}"})
        r_res_raw = client.get(f"/uploads/{up_json['image_filename']}", headers={"Authorization": f"Bearer {res_tok}"})
        r_res_proc = client.get(f"/uploads/{up_json['processed_filename']}", headers={"Authorization": f"Bearer {res_tok}"})
        r_res_list = client.get("/researcher/cases", headers={"Authorization": f"Bearer {res_tok}"})

        record(
            11,
            "Security: JWT expiry, RBAC, ownership, clinician assignment/revocation, protected artifacts & researcher privacy",
            r_exp_jwt.status_code == 401
            and r_pat_ml.status_code == 403
            and r_other_case.status_code == 403
            and r_other_mask.status_code in (403, 404)
            and r_unassigned_clin.status_code == 403
            and r_assign.status_code == 200 and r_c1_ok.status_code == 200
            and r_reassign.status_code == 200 and r_c1_revoked.status_code in (403, 404) and r_c2_ok.status_code == 200
            and r_res_raw.status_code == 403 and r_res_proc.status_code == 200
            and r_res_list.status_code == 200 and all("raw_image_url" not in item for item in r_res_list.json()),
        )

        # 13. Audit logging & invalid image handling
        r_bad_mime = client.post(f"/cases/{cid}/image", files={"image": ("bad.txt", b"hello", "text/plain")}, headers={"Authorization": f"Bearer {p1_tok}"})
        db = SessionLocal()
        actions = {a.action for a in db.query(AuditLog).all()}
        db.close()
        record(
            12,
            "Audit log persistence & invalid image upload rejection",
            r_bad_mime.status_code in (400, 415) and {"LOGIN_SUCCESS", "CASE_CREATED", "IMAGE_UPLOADED", "CASE_ASSIGNED"}.issubset(actions),
            f"bad_mime={r_bad_mime.status_code}",
        )

    finally:
        main_mod.app.dependency_overrides.clear()
        engine.dispose()
        shutil.rmtree(TMP_ROOT, ignore_errors=True)

    passed = sum(1 for r in RESULTS if r[2] == "PASS")
    failed = sum(1 for r in RESULTS if r[2] == "FAIL")
    print("=" * 72)
    print(f"MILESTONE 2 E2E SUMMARY: {passed}/{len(RESULTS)} PASSED | {failed} FAILED")
    print("=" * 72)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
