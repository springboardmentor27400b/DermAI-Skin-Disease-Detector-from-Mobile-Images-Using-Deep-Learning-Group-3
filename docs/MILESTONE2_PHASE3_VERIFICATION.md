# DermAI — Milestone 2 Phase 3: Verification and Implementation Report

**Project Directory:** `C:\Users\Mr.Arasu Kumar.S\Downloads\DermAI_Milestone1_Starter\DermAI`  
**Current Branch:** `cloud-deployment`  
**Scope:** Two Completed CNN Architectures (`EfficientNet-B0` Baseline + `MobileNet-V3-Large` 5-Epoch Experiment); `ResNet-50` Deferred  
**Active Production Model:** `EfficientNet-B0` (`training/outputs/efficientnet_b0_best.pth` — **preserved unchanged**)  

---

## 1. Recovery Context & Checkpoint Preservation

During initial Phase 3 execution on `2026-11-28`, parallel CPU runs of MobileNet-V3-Large (`Task 821`) and ResNet-50 (`Task 826`) were terminated by a host/server restart at `2026-11-30T06:52:24Z`. Under the approved recovery plan:

1. **Original Baseline Preserved:** [`training/outputs/efficientnet_b0_best.pth`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/outputs/efficientnet_b0_best.pth) (`16,359,301` bytes, SHA-256 `9259c28fab8195b6fcbe5b8186d295fc50adf3376f66945fe55d1f48b6eb9afe`) remains bit-for-bit intact as the active production model.
2. **Interrupted MobileNet-V3 Checkpoint Preserved:** [`training/outputs/mobilenet_v3/mobilenet_v3_best.pth`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/outputs/mobilenet_v3/mobilenet_v3_best.pth) and [`training/outputs/mobilenet_v3_best.pth`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/outputs/mobilenet_v3_best.pth) (`17,043,451` bytes, SHA-256 `92a3fea9a27a8d756df6bf9540bc833a1766c5f1287f1892d245c62e1ff9ba74`, Epoch 2) remain bit-for-bit untouched.
3. **Unverified Historical Metrics Archived:** Previously reconstructed Epoch 2 metrics were moved out of active outputs to [`training/outputs/archived_interrupted_mobilenet_v3/`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/outputs/archived_interrupted_mobilenet_v3/README.md).
4. **ResNet-50 Deferred:** [`training/train_resnet50.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/train_resnet50.py) is preserved for future experiments with GPU or dedicated compute. ResNet-50 is explicitly marked `Deferred` across the comparison JSON, API, and ML Engineer dashboard with no fabricated metrics.

---

## 2. Clean 5-Epoch MobileNet-V3-Large Experiment

**Script:** [`training/train_mobilenet_v3.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/train_mobilenet_v3.py)  
**Configuration:** `MAX_EPOCHS = 5`, `EARLY_STOPPING_PATIENCE = 3`, `BATCH_SIZE = 16`, `LEARNING_RATE = 1e-4`, `WEIGHT_DECAY = 1e-4`, `SEED = 42`, `torch_threads = 4`, CPU, inverse-frequency class weighting with `label_smoothing = 0.05`, spatial + mild color-jitter training augmentation.  
**Persistence & Resumability:** Line-buffered persistent log ([`mobilenet_v3_5epoch_train.log`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/outputs/mobilenet_v3_5epoch/mobilenet_v3_5epoch_train.log)), resumable per-epoch state checkpoint ([`mobilenet_v3_5epoch_last.pth`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/outputs/mobilenet_v3_5epoch/mobilenet_v3_5epoch_last.pth)) supporting `--resume`, best checkpoint ([`mobilenet_v3_5epoch_best.pth`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/outputs/mobilenet_v3_5epoch/mobilenet_v3_5epoch_best.pth), SHA-256 `ed9cf9ca06d7e61816026a9839ea980c3a6d00b5eeee8f4ed10cdc0c1b310473`), incremental CSV history, and training curves PNG.

### Epoch-Wise Training & Validation Metrics ([`mobilenet_v3_5epoch_history.csv`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/outputs/mobilenet_v3_5epoch/mobilenet_v3_5epoch_history.csv))

| Epoch | Train Loss | Train Acc | Train Macro F1 | Val Loss | Val Acc | Val Macro F1 | Val Weighted F1 | LR | Duration (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.6952 | 40.18% | 0.3381 | 1.4052 | 63.83% | 0.5207 | 0.6155 | `1.00e-04` | 795.56 |
| 2 | 1.2755 | 58.96% | 0.5424 | 1.3729 | 61.40% | 0.5692 | 0.6406 | `1.00e-04` | 676.87 |
| **3 (Best)** | **1.1091** | **65.67%** | **0.6357** | **1.2739** | **67.78%** | **0.5989** | **0.6788** | **`1.00e-04`** | **816.54** |
| 4 | 1.0420 | 70.00% | 0.6637 | 1.3649 | 69.30% | 0.5840 | 0.6997 | `1.00e-04` | 602.65 |
| 5 | 0.9684 | 74.76% | 0.7382 | 1.3822 | 63.53% | 0.5589 | 0.6520 | `1.00e-04` | 671.86 |

- **Total training time:** `3,599.11 s` (`59.99 min`)
- **Best checkpoint:** Epoch 3 (`val_macro_f1 = 0.598861`, `val_accuracy = 67.78%`)

---

## 3. Dataset Split Integrity & Parameter Count Verification

- **Split Verification ([`training/check_patient_overlap.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/check_patient_overlap.py)):**
  - Train: `1,640` images (`978` unique patients) | Val: `329` images (`198` unique patients) | Test: `329` images (`197` unique patients) | Total: `2,298` images.
  - Overlapping patients / overlapping images across Train–Val, Train–Test, Val–Test: **0 / 0**.
- **Exact PyTorch Parameter Counts:**
  - `EfficientNet-B0` (`Linear(1280, 6)`): `4,015,234` parameters
  - `MobileNet-V3-Large` (`Linear(1280, 6)`): `4,209,718` parameters (`+4.84%` / `0.95x` relative to EfficientNet-B0, correcting prior misstatement that MobileNet-V3 had fewer parameters; MobileNet-V3 achieves lower CPU latency via depthwise-separable architecture rather than fewer weights)
  - `ResNet-50` (`Linear(2048, 6)` — Deferred): `23,520,326` parameters (`5.86x` larger than EfficientNet-B0)

---

## 4. Model Comparison & Baseline Selection ([`training/compare_models.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/compare_models.py))

All metrics below were measured after training stopped, under identical hardware/conditions: **CPU (`torch_threads = 4`), `batch_size = 16`, `5` warm-up batches**, on the exact same `329` validation images and `329` held-out test images (`EXIF transpose -> RGB -> Resize(224,224) -> ImageNet normalization`).

| Architecture | Status | Epochs (Best / Max) | Val Acc | Val Macro F1 | Test Acc | Test Macro F1 | Weighted F1 | Parameters | Ckpt Size | CPU Latency (ms/img) | Training Duration |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EfficientNet-B0 Baseline** *(Recommended)* | **Evaluated** | **7 / 10** | **71.12%** | **0.6586** | **72.04%** | **0.6606** | **0.7197** | `4,015,234` | `15.60 MB` | `297.96 ms` | Pre-existing Milestone 1 baseline (duration not logged in `train.py`) |
| **MobileNet-V3-Large (5-Epoch)** | **Evaluated** | 3 / 5 | 67.78% | 0.5989 | 69.91% | 0.6193 | 0.6884 | `4,209,718` | `16.26 MB` | **`196.37 ms`** | `3,599.11 s` (`59.99 min`) |
| **ResNet-50** | **Deferred** | — | — | — | — | — | — | `23,520,326` | — | — | Deferred (CPU constraints) |

- **Recommended Baseline Selection:** **EfficientNet-B0 Baseline** selected strictly by validation macro F1 (`0.658643` vs `0.598861`), confirming the active production checkpoint should **remain unchanged**.
- **Inference Speed Tradeoff:** MobileNet-V3-Large is `34.1%` faster on CPU (`196.37 ms/img` vs `297.96 ms/img`), making it a strong efficiency candidate if trained longer on GPU.

### Class-Wise Test Performance (329 Held-Out Images)

| Class (Support) | EfficientNet-B0 P / R / F1 | MobileNet-V3-Large P / R / F1 |
|---|---|---|
| **ACK** (104) | 0.7478 / 0.8269 / **0.7854** | 0.8235 / 0.6731 / 0.7407 |
| **BCC** (121) | 0.8155 / 0.6942 / 0.7500 | 0.7083 / 0.8430 / **0.7698** |
| **MEL** (7) | 0.6667 / 0.5714 / 0.6154 | 0.5455 / 0.8571 / **0.6667** |
| **NEV** (35) | 0.6905 / 0.8286 / **0.7532** | 0.5918 / 0.8286 / 0.6905 |
| **SCC** (28) | 0.3929 / 0.3929 / **0.3929** | 0.3125 / 0.1786 / 0.2273 |
| **SEK** (34) | 0.6571 / 0.6765 / **0.6667** | 0.7500 / 0.5294 / 0.6207 |

Generated comparison artifacts in [`training/outputs/model_comparison/`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/outputs/model_comparison/model_comparison_summary.json):
- `model_comparison_summary.json` & `model_comparison_summary.csv`
- `comparison_predictions.csv`
- `efficientnet_b0_classification_report.csv` & `mobilenet_v3_classification_report.csv`
- `efficientnet_b0_confusion_matrix.png` & `mobilenet_v3_confusion_matrix.png`
- `architecture_comparison_chart.png`

---

## 5. Backend, Frontend & Dashboard Integration

- **Backend ([`backend/app/main.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/backend/app/main.py#L1802-L1873)):** `GET /ml/experiments` reads `model_comparison_summary.json`, enforces `require_ml_or_admin`, exposes `baseline` and `mobilenet_v3` with validation/test metrics, parameter counts, checkpoint size, latency, and `recommended_baseline` flag, and reports `resnet50` cleanly as `"status": "Deferred"`.
- **Frontend ([`frontend/src/pages/MLEngineerDashboard.jsx`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/frontend/src/pages/MLEngineerDashboard.jsx)):** Displays `RECOMMENDED` and `NEW ARCH` badges, latency (`ms/img`), parameters, checkpoint size, and Deferred ResNet-50 status. Built cleanly via `npm run build` (`vite build`, 0 errors).

---

## 6. Verification & Regression Suite Results

| Suite | Scope | Result | Notes |
|---|---|---|---|
| [`verify_milestone2_phase3.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/verify_milestone2_phase3.py) | Phase 3 (checkpoints, logs, splits, comparison, reports, API/RBAC, deferred ResNet-50) | **19 / 19 PASSED** | Isolated temporary SQLite DB |
| [`verify_milestone2_phase2.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/verify_milestone2_phase2.py) | Phase 2 regression (IQA, preprocessing, heuristic localization, auth, Grad-CAM/prediction) | **23 / 23 PASSED** | Isolated temporary SQLite DB |
| [`verify_milestone1.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/verify_milestone1.py) | Milestone 1 regression (auth, JWT, 5-role RBAC, clinician assignment, Grad-CAM, audit log) | **32 / 35 PASSED** | 3 failures are local Docker endpoints (`127.0.0.1:8000` / `localhost:8080`) not started locally; all API/DB/ML checks passed via TestClient |
| Backend Python Compilation | `compileall` on `backend/app` and `training/` scripts | **PASS (exit 0)** | — |
| Frontend Build | `npm run build` (`vite build`) | **PASS (0 errors)** | `dist/` updated |

---

## 7. Known Limitations

1. **ResNet-50 Deferred:** Training a `23.52M`-parameter ResNet-50 on local 4-vCPU hardware requires ~4–5+ hours and is deferred until GPU/cloud compute is available.
2. **MobileNet-V3 Epoch Budget:** Trained for `5` epochs on CPU (~60 min) vs `10` epochs for the pre-existing EfficientNet-B0 baseline; longer training with GPU could narrow the macro-F1 gap.
3. **Class Imbalance & Rare-Class Support:** Test split contains only `7` MEL and `28` SCC samples; SCC F1 remains low across both models (`0.3929` EfficientNet-B0, `0.2273` MobileNet-V3).
4. **Live Docker Containers Not Running Locally:** Local `verify_milestone1.py` Docker connectivity checks (`127.0.0.1:8000` / `localhost:8080`) are unreachable when containers are stopped; container image rebuild is needed before containerized deployment.
5. **Research Prototype Notice:** Models and metrics are evaluated on a single held-out PAD-UFES-20 test split for research/screening decision support only and are not clinically validated or approved.
