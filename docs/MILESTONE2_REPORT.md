# DermAI — Milestone 2 Final Technical Report

> **Research Prototype Notice:** DermAI is an experimental **research, screening, and clinical decision-support prototype**. It is **not** a clinically certified diagnostic tool or autonomous medical system.

---

## 1. Executive Summary

Milestone 2 integrated end-to-end **Image Quality Assessment (IQA)**, standardized **224×224 Preprocessing**, **Experimental Computer-Vision Lesion Localization**, and **Multi-Architecture CNN Evaluation** into the existing DermAI full-stack platform (`FastAPI` + `SQLite` + `PyTorch` + `React/Vite`) while preserving all Milestone 1 security, role-based access control, clinician case-assignment isolation, and existing patient/checkpoint data.

- **Evaluated CNN Architectures:** `EfficientNet-B0` Baseline (`4,015,234` params) and `MobileNet-V3-Large` 5-Epoch (`4,209,718` params).
- **Deferred Architecture:** `ResNet-50` (`23,520,326` params; [`training/train_resnet50.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/train_resnet50.py) preserved) deferred due to local 4-vCPU constraints.
- **Recommended & Active Baseline:** **EfficientNet-B0 Baseline** (selected by validation macro F1: `0.6586` vs `0.5989`; held-out test accuracy `72.04%`, macro F1 `0.6606`, weighted F1 `0.7197`, OvR macro ROC-AUC `0.9034`).

---

## 2. System & Data Integrity

1. **Dataset (`PAD-UFES-20`):** `2,298` verified RGB PNG images (`1,373` unique patients, `6` classes: `ACK=730`, `BCC=845`, `MEL=52`, `NEV=244`, `SCC=192`, `SEK=235`), Mendeley Data CC BY 4.0.
2. **Patient-Disjoint Splits:** `train=1,640` (`978` patients), `val=329` (`198` patients), `test=329` (`197` patients) — **0 patient overlap, 0 image overlap** ([`check_patient_overlap.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/check_patient_overlap.py)).
3. **Preserved Checkpoints (SHA-256 Verified):**
   - `efficientnet_b0_best.pth`: `9259c28fab8195b6fcbe5b8186d295fc50adf3376f66945fe55d1f48b6eb9afe`
   - `mobilenet_v3_5epoch_best.pth`: `ed9cf9ca06d7e61816026a9839ea980c3a6d00b5eeee8f4ed10cdc0c1b310473`
   - Preserved interrupted `mobilenet_v3/mobilenet_v3_best.pth`: `92a3fea9a27a8d756df6bf9540bc833a1766c5f1287f1892d245c62e1ff9ba74`

---

## 3. Core Milestone 2 Capabilities Implemented

1. **Image Quality Assessment ([`docs/IMAGE_QUALITY_ASSESSMENT.md`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/docs/IMAGE_QUALITY_ASSESSMENT.md)):** Multi-metric Laplacian blur, brightness, dark/bright pixel ratios, and contrast scoring on a normalized 512px canvas (`good` / `acceptable` / `poor`), persisted in SQLite (`image_quality_details`) and surfaced via `GET /cases/{case_id}/quality` and patient analysis UI.
2. **Standardized Preprocessing Pipeline:** EXIF orientation transpose, RGB standardization, 224×224 Lanczos aspect-preserving display canvas, and ImageNet tensor transform compatible with `EfficientNet-B0`.
3. **Experimental Lesion Localization ([`docs/LESION_DETECTION.md`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/docs/LESION_DETECTION.md)):** Heuristic Morphological-Otsu saliency algorithm generating candidate bbox, binary mask, overlay, and ROI artifacts with vignette rejection and blank-image graceful failure (`localization_status="failed"`). Marked **PARTIAL** due to lack of PAD-UFES-20 segmentation ground truth.
4. **Multi-Architecture Training & Comparison ([`docs/MODEL_TRAINING.md`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/docs/MODEL_TRAINING.md), [`docs/MODEL_COMPARISON.md`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/docs/MODEL_COMPARISON.md)):** Full metrics (`Accuracy`, `Balanced Accuracy`, `MCC`, `Precision`, `Recall`, `Sensitivity`, `Specificity`, `F1`, `OvR ROC-AUC`), confusion matrices, ROC curves, and CPU latency benchmarks.
5. **API, Dashboards & Security:**
   - Added `GET /cases/{id}/quality`, `GET /cases/{id}/localization`, `GET /ml/artifacts/{name}`, and enriched `GET /ml/experiments`.
   - Updated [`MLEngineerDashboard.jsx`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/frontend/src/pages/MLEngineerDashboard.jsx) to render validation/test metrics, `RECOMMENDED`/`NEW ARCH`/`Deferred` status badges, comparison chart, confusion matrices, ROC curves, and training curves behind authenticated `<SecureImage />`.
   - Preserved `Patient`, `Clinician`, `Researcher`, and `Administrator` dashboards, RBAC, clinician case assignment isolation, and `POST /predict` + `/ai/gradcam` explainability.

---

## 4. Verification & Known Limitations

- **Automated Suites (Isolated DB):** `verify_milestone2.py` (**12/12**), `verify_milestone2_phase3.py` (**19/19**), `verify_milestone2_phase2.py` (**23/23**), `verify_milestone1.py` (**32/35**, 3 local Docker URLs blocked), `compileall` (**exit 0**), `vite build` (**4.89s, 0 errors**).
- **Docker Verification:** Compose files (`docker-compose.yml`, `docker-compose.recovery.yml`, `docker-compose.dataset.yml`) preserved; live WSL Docker rebuild/test is **BLOCKED** locally (`unix:///var/run/docker.sock` permission denied). Safe manual commands provided in [`docs/MILESTONE2_TEST_RESULTS.md`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/docs/MILESTONE2_TEST_RESULTS.md).
- **Research Limitations:** Rare `MEL` (`n=7`) and `SCC` (`n=28`) test support, unequal CPU epoch budgets (`10` vs `5`), deferred ResNet-50, heuristic-only IQA/localization without ground truth, and SQLite prototype storage.
