# DermAI – Milestone 2

> **Medical Safety Disclaimer:** DermAI is a **research, screening, and clinical decision-support prototype**. It is **not** an autonomous medical diagnostic system.

## 1. Project Overview

Milestone 2 expands DermAI (`FastAPI` + `SQLite` + `PyTorch` + `React/Vite`) with multi-metric **Image Quality Assessment (IQA)**, **Experimental Heuristic Lesion Localization**, **Multi-Architecture CNN Evaluation** (`EfficientNet-B0` vs `MobileNet-V3-Large`; `ResNet-50` deferred), comprehensive classification reports/ROC-AUC metrics, and an upgraded **ML Engineer Dashboard**.

## 2. Dataset & Patient-Disjoint Splits

- **Dataset:** PAD-UFES-20 (`2,298` images, `1,373` patients, `6` classes: `ACK`, `BCC`, `MEL`, `NEV`, `SCC`, `SEK`).
- **Splits (`0` patient & `0` image overlap):**
  - Training: `1,640` images (`978` patients)
  - Validation: `329` images (`198` patients)
  - Testing (Held-out): `329` images (`197` patients)

## 3. Model Development & Comparison

| Model | Status | Epochs (Best/Max) | Val Acc | Val Macro F1 | Test Acc | Test Macro F1 | Weighted F1 | OvR Macro AUC | Params | Batch CPU Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EfficientNet-B0 Baseline** *(Active & Recommended)* | **Evaluated** | `7 / 10` | `71.12%` | `0.6586` | `72.04%` | `0.6606` | `0.7197` | `0.9034` | `4,015,234` | `297.96 ms/img` |
| **MobileNet-V3-Large (5-Epoch)** | **Evaluated** | `3 / 5` | `67.78%` | `0.5989` | `69.91%` | `0.6193` | `0.6884` | `0.9179` | `4,209,718` | `196.37 ms/img` |
| **ResNet-50** | **Deferred** | — | — | — | — | — | — | — | `23,520,326` | Deferred (CPU constraints) |

- **Selected Baseline (by validation macro F1):** **EfficientNet-B0 Baseline** (`training/outputs/efficientnet_b0_best.pth` preserved unchanged).

## 4. Pipeline Additions (Milestone 2)

- **Image Quality Assessment (`backend/app/iqa.py`):** Experimental blur, brightness, exposure, contrast, resolution, and MIME/integrity validation (`GET /cases/{case_id}/quality`).
- **Experimental Lesion Localization (`backend/app/lesion_detector.py`):** Adaptive Otsu + morphological bounding box, binary mask, overlay, and ROI extraction with graceful blank-image failure (`GET /cases/{case_id}/localization`). Marked `PARTIAL` (PAD-UFES-20 lacks ground-truth segmentation masks).
- **ML Telemetry & Visual Artifacts (`GET /ml/experiments`, `GET /ml/artifacts/{name}`):** Serves comparison chart, confusion matrices, OvR ROC curves, and training curves to authenticated ML Engineers & Admins.

## 5. Documentation & Verification Files

- [`docs/MILESTONE2_REPORT.md`](docs/MILESTONE2_REPORT.md) — Complete Milestone 2 technical report
- [`docs/MILESTONE2_VERIFICATION.md`](docs/MILESTONE2_VERIFICATION.md) — 11-requirement & 6-outcome audit matrix
- [`docs/MILESTONE2_TEST_RESULTS.md`](docs/MILESTONE2_TEST_RESULTS.md) — Automated suite outputs, latency benchmarks, & Docker commands
- [`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md) & [`docs/MODEL_TRAINING.md`](docs/MODEL_TRAINING.md) — Training & evaluation breakdown
- [`docs/IMAGE_QUALITY_ASSESSMENT.md`](docs/IMAGE_QUALITY_ASSESSMENT.md) & [`docs/LESION_DETECTION.md`](docs/LESION_DETECTION.md) — Pipeline specifications & limitations
- [`verify_milestone2.py`](verify_milestone2.py) (`12/12 PASSED`), [`verify_milestone2_phase3.py`](verify_milestone2_phase3.py) (`19/19 PASSED`), [`verify_milestone2_phase2.py`](verify_milestone2_phase2.py) (`23/23 PASSED`)

## 6. Running the Application

Backend (from `DermAI/`):
```powershell
..\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```
Frontend (from `DermAI/frontend/`):
```powershell
npm run dev
```
