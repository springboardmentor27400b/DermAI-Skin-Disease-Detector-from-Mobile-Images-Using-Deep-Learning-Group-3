# DermAI — Skin Disease Detector from Mobile Images Using Deep Learning

> **Medical Safety Disclaimer:** DermAI is a **research, screening, and clinical decision-support prototype**. It is **not** an autonomous medical diagnosis system and does not replace qualified dermatological evaluation. Always consult a licensed healthcare professional for any skin concern.

---DEPLOYMENT ---------
https://dermai-weld.vercel.app/
---USE THIS  LINK TO  CHECK MY PROJECT------------------------------------- 

## Overview

DermAI is a containerized full-stack dermatology research and clinical decision-support platform featuring **5 role-based portals**, **PAD-UFES-20 dataset tooling**, **multi-metric Image Quality Assessment (IQA)**, **224×224 image preprocessing**, **experimental computer-vision lesion localization**, an active **EfficientNet-B0** 6-class skin lesion classifier (`ACK`, `BCC`, `MEL`, `NEV`, `SCC`, `SEK`) benchmarked against **MobileNet-V3-Large**, **Swin-T Vision Transformer**, and a **Validation-Weighted Soft-Voting Ensemble**, **Grad-CAM** visual explainability, **protected PDF/CSV/JSON case reports**, **multi-run prediction comparison**, **in-app notifications**, and **health/latency telemetry**.

### Target Skin Conditions (PAD-UFES-20)
- **ACK** — Actinic Keratosis (`730` images)
- **BCC** — Basal Cell Carcinoma (`845` images)
- **MEL** — Melanoma (`52` images)
- **NEV** — Nevus (`244` images)
- **SCC** — Squamous Cell Carcinoma (`192` images)
- **SEK** — Seborrheic Keratosis (`235` images)

---

## Five Role Portals

| Role | Portal Login | Dashboard | Primary Capabilities |
|---|---|---|---|
| **Patient** (`patient`) | `/login/patient` | `/patient/dashboard` | Case CRUD (`POST/GET/PATCH/DELETE`), image upload & IQA, 224×224 preprocessing, AI prediction & Grad-CAM, multi-run history + date filtering, PDF/CSV/JSON case reports, notifications |
| **Clinician** (`clinician`) | `/login/clinician` | `/clinician/dashboard` | Assigned-case queue inspection, dual-image & IQA viewer, Grad-CAM inspection, clinical review notes & status, patient notifications, case reports |
| **Researcher** (`researcher`) | `/login/researcher` | `/researcher/dashboard` | De-identified case records (`ANON-CASE-XXXXX`), PAD-UFES-20 explorer, audited JSON/CSV export |
| **ML Engineer** (`ml_engineer`) | `/login/ml-engineer` | `/ml-engineer/dashboard` | Preprocessing telemetry, multi-architecture experiment registry (EfficientNet-B0, MobileNet-V3, Swin-T, Soft Ensemble, ResNet-50 Deferred), evaluation charts |
| **Administrator** (`admin`) | `/login/admin` | `/admin/dashboard` | User & role governance, case-clinician assignment, storage & runtime latency telemetry (`/admin/system-health`), audit logs |

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | React 18, Vite, React Router v7, Lucide Icons, jsPDF, ExcelJS |
| **Backend** | Python 3.11+, FastAPI, Uvicorn, SQLAlchemy ORM |
| **Database** | SQLite (`dermai.db`; PostgreSQL migration notes in `docs/DATABASE_SCHEMA.md`) |
| **Security** | JWT (`HS256`, `python-jose`), `bcrypt` (cost 12), role-based access control (RBAC) |
| **AI & Explainability** | PyTorch, `torchvision` EfficientNet-B0 (`training/outputs/efficientnet_b0_best.pth`), Grad-CAM |
| **Containers** | Docker & Docker Compose (`docker-compose.yml`) |

---

## Quick Start (Docker & Local)

### Docker Environment (Recommended)
- **Frontend:** `http://localhost:8080`
- **Backend API:** `http://127.0.0.1:8000`
- **Swagger Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

### Local Development
1. **Backend:**
   ```bash
   cd backend
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   uvicorn app.main:app --reload
   ```
2. **Frontend:**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

### Pre-Seeded Development Demo Accounts
*(Seeded only when `APP_ENV=development`)*
- Patient: `patient@dermai.local` / `Patient123!`
- Clinician: `clinician@dermai.local` / `Clinician123!`
- Researcher: `researcher@dermai.local` / `Researcher123!`
- ML Engineer: `ml@dermai.local` / `MlEngineer123!`
- Administrator: `admin@dermai.local` / `Admin123!`

---

## Dataset & Reproducibility

Original PAD-UFES-20 images and patient-level metadata are **not** included in Git. Place the dataset locally and run:
```bash
python analysis/eda.py --csv "<path>/metadata.csv" --images "<path>/images/extracted" --out analysis/output
python training/check_patient_overlap.py --image-dir "<path>/images/extracted" --out analysis/output/split_verification_report.json
```

---

## Security & Limitations

- Public registration (`/auth/register`) forbids `admin` role creation.
- `/auth/quick-login` and `/auth/reset-password` are disabled (`403`).
- `/auth/google` requires `GOOGLE_CLIENT_ID` (mock tokens rejected with `403`).
- Clinicians can only access, review, and retrieve images/predictions for cases explicitly assigned to them by an administrator (`PATCH /admin/cases/{case_id}/assign`); unassigned cases are inaccessible.
- Uploaded images are served only via authenticated `GET /uploads/{filename}` with role/ownership/assignment checks.
- **Limitations:** SQLite is used in this prototype (not PostgreSQL); audit logs are database records (not cryptographically immutable); DermAI is not HIPAA-certified or clinically validated for diagnosis.

---

### Model Checkpoints (GitHub Clone Setup)
Large `.pth` weight files are excluded from GitHub (`.gitignore`). On a fresh clone, place or train the active baseline checkpoint at `training/outputs/efficientnet_b0_best.pth` (or run `python training/train.py` after setting up PAD-UFES-20) so `/predict` and `/ai/gradcam` load `EfficientNet-B0`.

---

## Documentation Index
- [System Architecture](docs/SYSTEM_ARCHITECTURE.md)
- [Database Schema](docs/DATABASE_SCHEMA.md)
- [Dataset Documentation](docs/DATASET_DOCUMENTATION.md)
- [API Documentation](docs/API_DOCUMENTATION.md)
- [Installation & User Guide](docs/INSTALLATION_AND_USER_GUIDE.md)
- [Deployment Guide](docs/DEPLOYMENT_GUIDE.md)
- [UI Wireframes](docs/UI_WIREFRAMES.md)
- [Milestone 1–4 Completion Checklist](docs/FINAL_REQUIREMENTS_CHECKLIST.md)
- [Milestone 1 Report](docs/MILESTONE1_REPORT.md) | [Verification](docs/MILESTONE1_VERIFICATION.md) | [Test Results](docs/MILESTONE1_TEST_RESULTS.md)
- [Milestone 2 Overview](README_Milestone2.md) | [Report](docs/MILESTONE2_REPORT.md) | [Verification](docs/MILESTONE2_VERIFICATION.md) | [Test Results](docs/MILESTONE2_TEST_RESULTS.md)
- [Milestone 3 Evaluation Report](README_M3.md) | [Milestone 3 Completion](docs/MILESTONE3_REPORT.md)
- [Milestone 4 Completion Report](docs/MILESTONE4_REPORT.md)
- [Final Test Results](docs/FINAL_TEST_RESULTS.md)
- [Model Comparison](docs/MODEL_COMPARISON.md) | [Model Training](docs/MODEL_TRAINING.md)
- [Image Quality Assessment](docs/IMAGE_QUALITY_ASSESSMENT.md) | [Experimental Lesion Detection](docs/LESION_DETECTION.md)
- [5-Minute Demo & Presentation Script](docs/DEMO_SCRIPT.md)
- [GitHub Submission Guide](docs/GITHUB_SUBMISSION_GUIDE.md)
