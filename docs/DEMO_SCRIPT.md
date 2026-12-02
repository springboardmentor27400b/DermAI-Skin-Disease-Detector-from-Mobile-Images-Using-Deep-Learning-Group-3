# DermAI — Presentation Outline & 5-Minute Live Demo Script

> **Medical Safety Disclaimer:** DermAI is a research, screening, and clinical decision-support **prototype**. It does **not** perform autonomous medical diagnosis.

---

## Part 1: Presentation Deck Outline (Suggested 10 Slides)

1. **Title & Problem Statement:** Accessible mobile skin lesion triage & screening decision-support under clinical dermatologist shortages (`ACK`, `BCC`, `MEL`, `NEV`, `SCC`, `SEK`).
2. **Dataset & Leakage-Free Split Design:** PAD-UFES-20 (`2,298` smartphone images, `1,373` unique patients, Mendeley Data CC BY 4.0) with strict patient-disjoint `1,640 / 329 / 329` splits (`0` patient overlap, `0` image overlap).
3. **Full-Stack System Architecture:** React 18 / Vite SPA -> Nginx -> FastAPI REST + RBAC (`5` portals) -> SQLite (`4` core tables + `notifications`) -> PyTorch AI & Grad-CAM -> Docker Compose.
4. **Milestone 1 Foundation & Security:** `bcrypt` + `HS256` JWT auth, 5 distinct role portals, clinician case-assignment isolation (`403` on unassigned cases), de-identified Researcher views (`ANON-CASE-XXXXX`), authenticated `/uploads/{filename}`.
5. **Milestone 2 Pipeline & Quality Engineering:** Multi-metric IQA (`blur`, luminance, exposure, contrast), EXIF/224×224 standardized preprocessing, experimental morphological-Otsu lesion localization (`PARTIAL` — no ground-truth masks).
6. **Milestone 3 Multi-Paradigm AI Benchmarking:** CNNs (`EfficientNet-B0`, `MobileNet-V3-Large`, `ResNet-50 [Deferred]`) vs. Vision Transformer (`Swin-T` frozen backbone + linear head) vs. Validation-Weighted Soft-Voting Ensemble + Grad-CAM visual attention.
7. **Milestone 4 Clinical Usability & Reporting:** Multi-run prediction history & comparison, protected PDF/CSV/JSON Case Reports with disclaimers, 4 event-driven in-app notifications, and `/health` + `/admin/system-health` latency monitoring.
8. **Verification & Quality Assurance:** Automated API/RBAC/ML suites (`verify_milestone1.py` through `verify_milestone4.py`), `vite build`, Python `compileall`, checkpoint SHA-256 verification.
9. **Honest Limitations & Clinical Safety Boundaries:** Rare-class `MEL`/`SCC` test sizes, CPU epoch constraints (`ResNet-50` deferred), heuristic-only localization, SQLite prototype persistence, non-diagnostic disclaimer.
10. **Future Roadmap:** Dermatologist feedback loop, GPU fine-tuning of ViT & ResNet-50, PostgreSQL migration, calibrated uncertainty thresholds, and external multi-site clinical validation.

---

## Part 2: 5-Minute Live Demo Script

### Minute 0:00 – 0:45 | Introduction, Architecture & Safety Framing
- Open Landing Page (`/`) -> highlight the **6 target skin conditions** (`ACK`, `BCC`, `MEL`, `NEV`, `SCC`, `SEK`) and **Medical Safety Disclaimer**.
- Open Swagger UI (`http://127.0.0.1:8000/docs`) or `/health` briefly to show live API readiness, loaded `EfficientNet-B0` model status, and version metadata.

### Minute 0:45 – 2:00 | Patient End-to-End Screening Flow (`/login/patient`)
- Log in as `patient@dermai.local` -> navigate to **New Analysis**.
- Create a case and upload a skin lesion image -> show **Image Quality Assessment (IQA)** metrics (`good`/`acceptable`/`poor`), **224×224 preprocessed preview**, and **Experimental Lesion Localization** overlay.
- Click **Analyze with AI** (`POST /predict`) -> display predicted class, calibrated top-3 probabilities, inference latency, and **Grad-CAM** attention heatmap (`POST /ai/gradcam`).

### Minute 2:00 – 3:00 | History, Multi-Run Comparison, Reports & Notifications
- Click the top-bar **Notification Bell** -> show real-time `analysis_completed` notification (`poor_image_quality` appears automatically if a blurry/dark image was uploaded).
- Open **History** -> demonstrate **From / To date filtering** -> click a case to inspect **Multi-Run Prediction Comparison**.
- Click **Report PDF** and **Report JSON/CSV** -> show the `report_generated` notification and `CASE_REPORT_GENERATED` audit trail + disclaimer in the downloaded report.

### Minute 3:00 – 4:00 | Admin Case Assignment & Clinician Review (`/login/admin`, `/login/clinician`)
- Briefly switch to **Administrator** (`admin@dermai.local`) -> assign the case to a clinician (`PATCH /admin/cases/{id}/assign`) and point out **System Health** (`/admin/system-health`) + **Audit Logs**.
- Switch to **Clinician** (`clinician@dermai.local`) -> show that only assigned cases appear -> inspect original vs. 224×224 preprocessed images + Grad-CAM -> submit structured review notes (`reviewed` / `follow_up_needed`), triggering `clinician_review_completed`.

### Minute 4:00 – 5:00 | Researcher De-Identification & ML Engineer Evaluation (`/login/researcher`, `/login/ml-engineer`)
- Show **Researcher** portal (`researcher@dermai.local`): anonymized case IDs (`ANON-CASE-XXXXX`), raw image exclusion, and PAD-UFES-20 dataset analytics.
- Finish on **ML Engineer** portal (`ml@dermai.local`): compare `EfficientNet-B0` *(Active Recommended Baseline)*, `MobileNet-V3-Large`, `Swin-T` Vision Transformer, `Soft-Voting Ensemble`, and `ResNet-50 (Deferred)` with live confusion matrices, OvR ROC curves, and training curves.
