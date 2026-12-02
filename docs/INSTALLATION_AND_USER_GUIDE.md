# DermAI — Installation & User Guide

> **Medical Safety Disclaimer:** DermAI is an academic and clinical decision-support **prototype**. It is **not** a medical device or autonomous diagnostic system. Always consult a qualified dermatologist for clinical evaluation.

---

## 1. Prerequisites

- **Python:** `3.11` – `3.13` (project verified on Python `3.13` with `.venv`)
- **Node.js:** `18+` / `20+` and `npm`
- **Optional:** Docker Desktop (with Docker Compose v2) for containerized execution
- **Dataset (for ML evaluation / Researcher explorer):** PAD-UFES-20 (`metadata.csv` and extracted PNG images, Mendeley Data CC BY 4.0)

---

## 2. Local Setup & Running

### Backend API
From `DermAI/`:
```powershell
# Using project virtual environment
..\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
Swagger API documentation is available at `http://127.0.0.1:8000/docs` and health telemetry at `http://127.0.0.1:8000/health`.

### Frontend Web Application
From `DermAI/frontend/`:
```powershell
npm install
npm run dev       # Development server (http://localhost:5173)
npm run build     # Production Vite bundle -> frontend/dist/
```

---

## 3. Role-Based User Guide

When `APP_ENV=development` (default local mode), five demo accounts are seeded automatically on startup:

| Role | Portal URL | Email | Password |
|---|---|---|---|
| **Patient** | `/login/patient` | `patient@dermai.local` | `Patient123!` |
| **Clinician** | `/login/clinician` | `clinician@dermai.local` | `Clinician123!` |
| **Researcher** | `/login/researcher` | `researcher@dermai.local` | `Researcher123!` |
| **ML Engineer** | `/login/ml-engineer` | `ml@dermai.local` | `MlEngineer123!` |
| **Administrator** | `/login/admin` | `admin@dermai.local` | `Admin123!` |

### Patient Workflow
1. Log in at `/login/patient` -> lands on `/patient/dashboard` (**Overview**).
2. Navigate to **New Analysis** -> create a case title/notes, upload a JPEG/PNG/WEBP lesion image (`64×64` to `8192×8192`, `<= 10 MB`).
3. Review automated **Image Quality Assessment (IQA)** feedback (blur, brightness, exposure, contrast). If quality is `poor`, a warning and in-app notification are generated.
4. Inspect **Experimental Lesion Localization** overlay/ROI and click **Analyze with AI** (`POST /predict`) to run `EfficientNet-B0` inference and view 6-class probabilities (`ACK`, `BCC`, `MEL`, `NEV`, `SCC`, `SEK`) plus **Grad-CAM** visual attention heatmap.
5. Open **Cases** or **History** (supports class, search, and **From / To date range** filtering) -> open any case to compare **Multi-Run Predictions** and export protected **PDF**, **CSV**, or **JSON** case reports.
6. Click the top-bar **Notification Bell** to inspect alerts (`analysis_completed`, `poor_image_quality`, `clinician_review_completed`, `report_generated`) and mark items read.

### Clinician Workflow
1. Log in at `/login/clinician` -> view only cases **explicitly assigned** by an Administrator.
2. Open an assigned case to inspect original vs. 224×224 preprocessed images, IQA status, AI predictions, and Grad-CAM attention.
3. Submit structured clinical status (`reviewed`, `follow_up_needed`, `flagged`) and review notes -> triggers a `clinician_review_completed` notification to the patient.

### Researcher Workflow
1. Log in at `/login/researcher` -> explore de-identified case records (`ANON-CASE-XXXXX`; raw original images blocked) and PAD-UFES-20 dataset analytics.
2. Export audited anonymized CSV/JSON cohorts.

### ML Engineer Workflow
1. Log in at `/login/ml-engineer` -> monitor image preprocessing stats, IQA/localization pipeline readiness, model registry (`EfficientNet-B0`, `MobileNet-V3-Large`, `Swin-T`, `Soft-Voting Ensemble`, `ResNet-50 [Deferred]`), and interactive visual charts (comparison chart, confusion matrices, OvR ROC curves, training curves).

### Administrator Workflow
1. Log in at `/login/admin` -> manage user accounts/roles, assign clinicians to patient cases (`PATCH /admin/cases/{id}/assign`), inspect audit logs (`CASE_REPORT_GENERATED`, `CLINICAL_REVIEW_SUBMITTED`, etc.), and monitor `/admin/system-health` runtime & inference latency telemetry.
