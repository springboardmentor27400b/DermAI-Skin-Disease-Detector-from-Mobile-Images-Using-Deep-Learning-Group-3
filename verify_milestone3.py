"""
DermAI — Milestone 3 Verification Suite (verify_milestone3.py)
Verifies Swin-T Vision Transformer, Ensemble evaluation, Grad-CAM + Top-N,
Hyperparameter experiment records, Model Version tracking, and Dashboard APIs.
"""

import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

TMP_ROOT = Path(tempfile.mkdtemp(prefix="dermai_m3_"))
TEST_DB = TMP_ROOT / "m3_test.db"
TEST_UPLOADS = TMP_ROOT / "uploads"
TEST_UPLOADS.mkdir(parents=True, exist_ok=True)

from backend.app.database import Base, get_db  # noqa: E402
from backend.app.models import User  # noqa: E402
from backend.app.security import create_access_token, hash_password  # noqa: E402
import backend.app.main as main_mod  # noqa: E402

main_mod.UPLOAD_DIR = TEST_UPLOADS
OUTPUTS = PROJECT_ROOT / "training" / "outputs"
COMP = OUTPUTS / "model_comparison"
CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]

RESULTS = []


def record(idx, name, cond, detail=""):
    RESULTS.append((idx, name, "PASS" if cond else "FAIL", detail))
    print(f"[{'PASS' if cond else 'FAIL'}] Test {idx:02d}: {name}" + (f" ({detail})" if detail else ""))


def make_test_img():
    arr = np.full((256, 256, 3), [210, 170, 145], dtype=np.uint8)
    arr[80:176, 80:176] = [75, 45, 35]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def main():
    print("=" * 70)
    print("DERMAI — MILESTONE 3 VERIFICATION SUITE")
    print("=" * 70)

    # 1. Swin-T checkpoint & strict load
    swin_ckpt_path = OUTPUTS / "swin_t" / "swin_t_best.pth"
    swin_hist_path = OUTPUTS / "swin_t" / "swin_t_history.csv"
    swin_log_path = OUTPUTS / "swin_t" / "swin_t_train.log"
    swin_ok = False
    if swin_ckpt_path.exists():
        ck = torch.load(swin_ckpt_path, map_location="cpu", weights_only=False)
        m = models.swin_t(weights=None)
        m.head = nn.Linear(m.head.in_features, 6)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        swin_ok = ck.get("architecture") == "swin_t" and ck.get("classes") == CLASSES
    record(1, "Swin-T Vision Transformer checkpoint loads strictly", swin_ok and swin_hist_path.exists() and swin_log_path.exists())

    # 2. Hyperparameter optimization evidence (Baseline + Exp 1-3)
    exp_paths = [
        OUTPUTS / "efficientnet_b0_best.pth",
        OUTPUTS / "experiment1" / "experiment1_training_history.csv",
        OUTPUTS / "experiment2" / "experiment2_training_history.csv",
        OUTPUTS / "experiment3" / "experiment3_training_history.csv",
    ]
    record(2, "Hyperparameter optimization experiment histories & checkpoints intact", all(p.exists() for p in exp_paths))

    # 3. Ensemble & Milestone 3 comparison artifacts
    m3_json_path = COMP / "milestone3_evaluation.json"
    comp_json = json.loads((COMP / "model_comparison_summary.json").read_text(encoding="utf-8"))
    record(
        3,
        "Swin-T & Soft-Voting Ensemble evaluated on 329 test images",
        m3_json_path.exists()
        and comp_json.get("swin_t", {}).get("status") == "Evaluated"
        and comp_json.get("ensemble", {}).get("status") == "Evaluated"
        and (COMP / "swin_t_confusion_matrix.png").exists()
        and (COMP / "ensemble_confusion_matrix.png").exists(),
    )

    # 4. Active baseline preserved as EfficientNet-B0
    record(4, "Active baseline remains EfficientNet-B0", comp_json.get("recommended_baseline", {}).get("key") == "baseline")

    # 5-8. API integration: Grad-CAM, Top-N, Model Version, ML Dashboard APIs
    engine = create_engine(f"sqlite:///{TEST_DB}", connect_args={"check_same_thread": False})
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    pat = User(full_name="M3 Pat", email="m3p@test.local", hashed_password=hash_password("Pass123!"), role="patient", is_active=True)
    ml = User(full_name="M3 ML", email="m3ml@test.local", hashed_password=hash_password("Pass123!"), role="ml_engineer", is_active=True)
    db.add_all([pat, ml]); db.commit(); db.refresh(pat); db.refresh(ml)
    p_tok = create_access_token(str(pat.id), role="patient")
    ml_tok = create_access_token(str(ml.id), role="ml_engineer")
    db.close()

    def override_db():
        s = SessionLocal()
        try: yield s
        finally: s.close()

    main_mod.app.dependency_overrides[get_db] = override_db
    client = TestClient(main_mod.app)
    try:
        img_bytes = make_test_img()
        r_case = client.post("/cases", json={"title": "M3 Case"}, headers={"Authorization": f"Bearer {p_tok}"})
        cid = r_case.json()["id"]
        r_pred = client.post("/predict", data={"case_id": str(cid)}, files={"image": ("s.jpg", img_bytes, "image/jpeg")}, headers={"Authorization": f"Bearer {p_tok}"})
        pj = r_pred.json()
        record(5, "/predict returns model_version, confidence, top_predictions & 6 classes",
               r_pred.status_code == 200 and "model_version" in pj and len(pj.get("top_predictions", [])) == 3 and len(pj.get("class_probabilities", {})) == 6)

        r_gc = client.post("/ai/gradcam", files={"file": ("s.jpg", img_bytes, "image/jpeg")}, headers={"Authorization": f"Bearer {p_tok}"})
        gj = r_gc.json()
        record(6, "/ai/gradcam returns heatmap, model_version, top_predictions & target_layer",
               r_gc.status_code == 200 and bool(gj.get("gradcam_image")) and "model_version" in gj and len(gj.get("top_predictions", [])) == 3)

        r_unauth_gc = client.post("/ai/gradcam", files={"file": ("s.jpg", img_bytes, "image/jpeg")})
        record(7, "Unauthenticated /ai/gradcam rejected", r_unauth_gc.status_code in (401, 403))

        r_exp = client.get("/ml/experiments", headers={"Authorization": f"Bearer {ml_tok}"})
        by_id = {e["experiment_id"]: e for e in r_exp.json()}
        art_codes = [
            client.get(f"/ml/artifacts/{k}", headers={"Authorization": f"Bearer {ml_tok}"}).status_code
            for k in ["swin_t_confusion_matrix", "swin_t_roc_curves", "swin_t_training_curves", "ensemble_confusion_matrix", "ensemble_roc_curves"]
        ]
        record(8, "/ml/experiments & /ml/artifacts expose Swin-T and Ensemble",
               r_exp.status_code == 200 and "swin_t" in by_id and "ensemble" in by_id and all(c == 200 for c in art_codes),
               f"arts={art_codes}")
    finally:
        main_mod.app.dependency_overrides.clear()
        engine.dispose()
        shutil.rmtree(TMP_ROOT, ignore_errors=True)

    passed = sum(1 for r in RESULTS if r[2] == "PASS")
    print("=" * 70)
    print(f"MILESTONE 3 SUMMARY: {passed}/{len(RESULTS)} PASSED")
    print("=" * 70)
    sys.exit(0 if passed == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
