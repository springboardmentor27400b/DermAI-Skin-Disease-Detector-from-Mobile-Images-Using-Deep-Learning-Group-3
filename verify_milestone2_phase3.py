"""
DermAI — Milestone 2 Phase 3 Automated Verification Suite (Revised Recovery Plan)
Verifies two completed distinct CNN architectures (EfficientNet-B0 + MobileNet-V3-Large)
with ResNet-50 explicitly documented as Deferred (without hiding genuine failures):
  - Preservation of original EfficientNet-B0 checkpoint & interrupted MobileNet-V3 checkpoint
  - Clean 5-epoch MobileNet-V3-Large checkpoint, resumable state, persistent log, & curves
  - Transfer learning model instantiation & class ordering consistency
  - Patient-level split integrity across train/val/test (0 patient & image leakage)
  - Recommended baseline selected by validation macro F1-score
  - Two-architecture comparison JSON, CSV, predictions CSV, & comparison chart
  - Classification reports & confusion matrices for both evaluated architectures
  - ResNet-50 explicitly marked Deferred (not falsely reported as evaluated/passed)
  - Backend /ml/experiments API & RBAC enforcement
"""

import sys
import json
from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parent
TRAINING_DIR = PROJECT_ROOT / "training"
OUTPUTS_DIR = TRAINING_DIR / "outputs"
MV3_DIR = OUTPUTS_DIR / "mobilenet_v3_5epoch"
COMP_DIR = OUTPUTS_DIR / "model_comparison"
SPLIT_DIR = Path.home() / "Downloads" / "DermAI_Milestone1" / "DermAI_Milestone1" / "outputs" / "splits"

CLASSES_EXPECTED = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]

passed = 0
failed = 0
errors = []


def record(test_num, name, condition, details=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  [PASS] Test {test_num:02d}: {name}")
    else:
        failed += 1
        msg = f"  [FAIL] Test {test_num:02d}: {name} - {details}"
        print(msg)
        errors.append(msg)


print("=" * 70)
print("DermAI — Milestone 2 Phase 3 Verification Suite (2-Architecture Scope)")
print("=" * 70)

# --- 1. Checkpoint & Preservation Checks ---
eff_ckpt_path = OUTPUTS_DIR / "efficientnet_b0_best.pth"
interrupted_mv3_path = OUTPUTS_DIR / "mobilenet_v3" / "mobilenet_v3_best.pth"
mv3_best_path = MV3_DIR / "mobilenet_v3_5epoch_best.pth"
mv3_last_path = MV3_DIR / "mobilenet_v3_5epoch_last.pth"
mv3_log_path = MV3_DIR / "mobilenet_v3_5epoch_train.log"

record(
    1,
    "Original EfficientNet-B0 and interrupted MobileNet-V3 checkpoints preserved",
    eff_ckpt_path.exists() and interrupted_mv3_path.exists(),
    f"eff={eff_ckpt_path.exists()}, interrupted_mv3={interrupted_mv3_path.exists()}",
)

record(
    2,
    "Clean 5-epoch MobileNet-V3 best & resumable checkpoints exist",
    mv3_best_path.exists() and mv3_last_path.exists(),
    f"best={mv3_best_path.exists()}, last={mv3_last_path.exists()}",
)

record(
    3,
    "Persistent MobileNet-V3 training log exists and contains epoch records",
    mv3_log_path.exists() and ("Epoch 01/" in mv3_log_path.read_text(encoding="utf-8", errors="ignore")),
    f"log_exists={mv3_log_path.exists()}",
)

# --- 2. Checkpoint Loading & State Validation ---
mv3_data = torch.load(mv3_best_path, map_location="cpu", weights_only=False) if mv3_best_path.exists() else {}
mv3_last_data = torch.load(mv3_last_path, map_location="cpu", weights_only=False) if mv3_last_path.exists() else {}

record(
    4,
    "MobileNet-V3 best checkpoint has valid state dict, classes, and validation macro-F1",
    "model_state_dict" in mv3_data
    and mv3_data.get("classes") == CLASSES_EXPECTED
    and isinstance(mv3_data.get("val_macro_f1"), float),
    f"keys={list(mv3_data.keys())}",
)

record(
    5,
    "Resumable checkpoint contains optimizer, scheduler, epoch, and history state",
    all(
        k in mv3_last_data
        for k in ["epoch", "model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "history"]
    ),
    f"keys={list(mv3_last_data.keys())}",
)

try:
    m_mv3 = models.mobilenet_v3_large(weights=None)
    m_mv3.classifier[-1] = nn.Linear(m_mv3.classifier[-1].in_features, len(CLASSES_EXPECTED))
    m_mv3.load_state_dict(mv3_data["model_state_dict"], strict=True)
    m_mv3.eval()
    mv3_loaded = True
    mv3_params = sum(p.numel() for p in m_mv3.parameters())
except Exception as e:
    mv3_loaded = False
    mv3_params = 0
    print(f"    MV3 load error: {e}")

record(
    6,
    "MobileNet-V3-Large instantiates and loads checkpoint strictly",
    mv3_loaded and mv3_params == 4209718,
    f"loaded={mv3_loaded}, params={mv3_params}",
)

try:
    eff_data = torch.load(eff_ckpt_path, map_location="cpu", weights_only=False)
    m_eff = models.efficientnet_b0(weights=None)
    m_eff.classifier[1] = nn.Linear(m_eff.classifier[1].in_features, len(CLASSES_EXPECTED))
    m_eff.load_state_dict(eff_data.get("model_state_dict", eff_data), strict=True)
    m_eff.eval()
    eff_loaded = True
    eff_params = sum(p.numel() for p in m_eff.parameters())
except Exception as e:
    eff_loaded = False
    eff_params = 0
    print(f"    EffNet load error: {e}")

record(
    7,
    "EfficientNet-B0 instantiates and loads checkpoint strictly",
    eff_loaded and eff_params == 4015234,
    f"loaded={eff_loaded}, params={eff_params}",
)

# --- 3. Training History & Curves ---
mv3_hist_path = MV3_DIR / "mobilenet_v3_5epoch_history.csv"
mv3_curves_path = MV3_DIR / "mobilenet_v3_5epoch_curves.png"
hist_df = pd.read_csv(mv3_hist_path) if mv3_hist_path.exists() else pd.DataFrame()

record(
    8,
    "MobileNet-V3 training history CSV (<=5 epochs) and curves PNG exist",
    mv3_hist_path.exists() and mv3_curves_path.exists() and 1 <= len(hist_df) <= 5,
    f"rows={len(hist_df)}, curves={mv3_curves_path.exists()}",
)

# --- 4. Split Integrity (Zero Leakage) ---
train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "val.csv")
test_df = pd.read_csv(SPLIT_DIR / "test.csv")

no_patient_overlap = (
    len(set(train_df["patient_id"].astype(str)) & set(val_df["patient_id"].astype(str))) == 0
    and len(set(train_df["patient_id"].astype(str)) & set(test_df["patient_id"].astype(str))) == 0
    and len(set(val_df["patient_id"].astype(str)) & set(test_df["patient_id"].astype(str))) == 0
)
record(
    9,
    "Patient-level splits intact (1640 train / 329 val / 329 test, 0 overlap)",
    len(train_df) == 1640 and len(val_df) == 329 and len(test_df) == 329 and no_patient_overlap,
    f"counts=({len(train_df)},{len(val_df)},{len(test_df)}), overlap_free={no_patient_overlap}",
)

# --- 5. Model Comparison & Reports ---
summary_json_path = COMP_DIR / "model_comparison_summary.json"
summary_csv_path = COMP_DIR / "model_comparison_summary.csv"
chart_png_path = COMP_DIR / "architecture_comparison_chart.png"
comp_preds_path = COMP_DIR / "comparison_predictions.csv"

summary_data = {}
if summary_json_path.exists():
    with open(summary_json_path, encoding="utf-8") as f:
        summary_data = json.load(f)

record(
    10,
    "Comparison summary JSON includes baseline, mobilenet_v3, recommended_baseline, and deferred resnet50",
    all(k in summary_data for k in ["baseline", "mobilenet_v3", "recommended_baseline", "resnet50"])
    and summary_data.get("resnet50", {}).get("status") == "Deferred",
    f"keys={list(summary_data.keys())}",
)

rec = summary_data.get("recommended_baseline", {})
expected_rec_key = (
    "baseline"
    if (summary_data.get("baseline", {}).get("val_macro_f1") or 0)
    >= (summary_data.get("mobilenet_v3", {}).get("val_macro_f1") or 0)
    else "mobilenet_v3"
)
record(
    11,
    "Recommended baseline selected strictly by validation macro F1",
    rec.get("key") == expected_rec_key and "validation macro f1" in rec.get("selection_criterion", "").lower(),
    f"rec={rec}, expected={expected_rec_key}",
)

record(
    12,
    "Comparison chart PNG and comparison CSV exist",
    chart_png_path.exists() and summary_csv_path.exists(),
    f"chart={chart_png_path.exists()}, csv={summary_csv_path.exists()}",
)

preds_df = pd.read_csv(comp_preds_path) if comp_preds_path.exists() else pd.DataFrame()
record(
    13,
    "Comparison predictions CSV evaluates all 329 held-out test images for both architectures",
    len(preds_df) == 329 and {"img_id", "actual", "efficientnet_b0_pred", "mobilenet_v3_pred"}.issubset(preds_df.columns),
    f"rows={len(preds_df)}, cols={list(preds_df.columns)}",
)

eff_rep = COMP_DIR / "efficientnet_b0_classification_report.csv"
mv3_rep = COMP_DIR / "mobilenet_v3_classification_report.csv"
eff_cm = COMP_DIR / "efficientnet_b0_confusion_matrix.png"
mv3_cm = COMP_DIR / "mobilenet_v3_confusion_matrix.png"

record(
    14,
    "EfficientNet-B0 classification report and confusion matrix exist",
    eff_rep.exists() and eff_cm.exists(),
    f"rep={eff_rep.exists()}, cm={eff_cm.exists()}",
)

record(
    15,
    "MobileNet-V3 classification report and confusion matrix exist",
    mv3_rep.exists() and mv3_cm.exists(),
    f"rep={mv3_rep.exists()}, cm={mv3_cm.exists()}",
)

# --- 6. Backend /ml/experiments API & RBAC (Isolated Temporary SQLite DB) ---
import shutil
import tempfile
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from fastapi.testclient import TestClient

from backend.app.database import Base, get_db
from backend.app.models import User
from backend.app.security import create_access_token, hash_password
from backend.app.main import app

temp_dir = tempfile.mkdtemp(prefix="dermai_m2p3_test_")
test_db_path = Path(temp_dir) / "test_m2p3.db"
test_engine = create_engine(f"sqlite:///{test_db_path}", connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
Base.metadata.create_all(bind=test_engine)

db = TestingSessionLocal()
ml_user = User(
    full_name="ML Engineer Test",
    email="ml@dermai.test",
    hashed_password=hash_password("StrongPass123!"),
    role="ml_engineer",
    is_active=True,
)
patient_user = User(
    full_name="Patient Test",
    email="patient@dermai.test",
    hashed_password=hash_password("StrongPass123!"),
    role="patient",
    is_active=True,
)
db.add_all([ml_user, patient_user])
db.commit()
db.refresh(ml_user)
db.refresh(patient_user)
ml_user_id = str(ml_user.id)
patient_user_id = str(patient_user.id)
db.close()


def override_get_db():
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()


app.dependency_overrides[get_db] = override_get_db
try:
    client = TestClient(app)
    ml_token = create_access_token(ml_user_id, role="ml_engineer")
    patient_token = create_access_token(patient_user_id, role="patient")

    resp_unauth = client.get("/ml/experiments", headers={"Authorization": f"Bearer {patient_token}"})
    record(
        16,
        "Non-ML/admin role blocked from /ml/experiments (HTTP 403)",
        resp_unauth.status_code == 403,
        f"status={resp_unauth.status_code}",
    )

    resp_auth = client.get("/ml/experiments", headers={"Authorization": f"Bearer {ml_token}"})
    data_auth = resp_auth.json() if resp_auth.status_code == 200 else []
    by_id = {e.get("experiment_id"): e for e in data_auth}

    record(
        17,
        "Authorized /ml/experiments exposes both Evaluated architectures and Deferred ResNet-50",
        resp_auth.status_code == 200
        and by_id.get("baseline", {}).get("status") == "Evaluated"
        and by_id.get("mobilenet_v3", {}).get("status") == "Evaluated"
        and by_id.get("resnet50", {}).get("status") == "Deferred"
        and by_id.get("resnet50", {}).get("accuracy") is None,
        f"status={resp_auth.status_code}, statuses={{k: v.get('status') for k, v in by_id.items()}}",
    )

    record(
        18,
        "Evaluated experiments include latency, parameter count, validation metrics, and checkpoint size",
        all(
            isinstance(by_id.get(k, {}).get(field), (int, float))
            for k in ("baseline", "mobilenet_v3")
            for field in ("accuracy", "macro_f1", "weighted_f1", "val_macro_f1", "latency_ms_per_image", "num_parameters", "checkpoint_size_mb")
        ),
        f"baseline={by_id.get('baseline')}, mv3={by_id.get('mobilenet_v3')}",
    )
finally:
    app.dependency_overrides.clear()
    test_engine.dispose()
    shutil.rmtree(temp_dir, ignore_errors=True)

record(
    19,
    "ResNet-50 training script preserved for future experiments",
    (TRAINING_DIR / "train_resnet50.py").exists(),
    "train_resnet50.py missing",
)

print("\n" + "=" * 70)
print(f"VERIFICATION RESULTS: {passed} PASSED | {failed} FAILED")
print("=" * 70)

if failed > 0:
    print("Failed checks:")
    for err in errors:
        print(err)
    sys.exit(1)
else:
    print("All Phase 3 checks passed successfully!")
    sys.exit(0)
