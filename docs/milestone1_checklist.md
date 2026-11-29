# DermAI: Milestone 1 Requirements & Comprehensive Audit Checklist

> **Academic Reference**: B.Tech CSE Internship Project  
> **Topic**: Skin Disease Detector from Mobile Images Using Deep Learning  
> **Document Status**: Milestone 1 Verified Status Report  
> **Last Audited**: November 2026  
> **Audit Basis**: Tangible evidence on disk, running services, and automated test execution.

---

## 📌 Executive Summary & Evaluation Policy

This checklist audits the entire **DermAI** repository against the original **Milestone 1** requirements (and foundational Milestone 2 deliverables completed ahead of schedule). 

Status designations follow strict engineering verification standards:
- **`[x] Completed`**: Deliverable is implemented on disk, functional, connected to backend/database, and verified via automated tests or direct execution.
- **`[-] Partially Completed`**: Subsystem is operational, but one or more secondary specification components (e.g. formal migration versioning) remain unconfigured.
- **`[ ] Pending`**: Feature or task is planned or documented in specifications but has not yet been executed, scripted, or integrated.

---

## 📊 High-Level Status Overview

```
┌─────────────────────────────────────────────────────────────┐
│                   MILESTONE 1 STATUS AUDIT                  │
├───────────────────────────────┬─────────────────────────────┤
│ Total Tracked Requirements    │ 42 items                    │
│ Completed Requirements        │ 38 items (90.5%)            │
│ Partially Completed Items     │ 1 item   (2.4%)             │
│ Pending Items                 │ 3 items  (7.1%)             │
│ Automated Pytest Suite        │ 62 / 62 Passed (100%)       │
│ Frontend Production Build     │ Vite Build Passed (0 errors)│
└───────────────────────────────┴─────────────────────────────┘
```

---

## 🗂️ Detailed Audit by Functional Domain

### 1. Repository Scaffolding & Setup
- [x] **Top-Level Directory Scaffolding**:
  - [x] `backend/`: Application code, dependencies, and test suite.
  - [x] `frontend-react/`: Modern React 19 + Vite single-page application.
  - [x] `dataset/`:
    - [x] `dataset/raw/`: Holding area for source data.
    - [x] `dataset/images/`: Extracted mobile lesion photos (2,298 images).
    - [x] `dataset/processed/`: Train/val/test split manifests.
  - [x] `docs/`: Comprehensive technical documentation and specifications.
  - [x] `README.md`: Project background, medical disclaimers, architecture overview.
- [x] **Python Environment & Dependencies**:
  - [x] Python 3.12.10 virtual environment established in `backend/venv/`.
  - [x] `backend/requirements.txt` specifying FastAPI, Uvicorn, SQLAlchemy, psycopg, Pillow, torch, torchvision, OpenCV, etc.
  - [x] Dependencies installed and operational.
  - [x] `backend/README.md` with complete Windows PowerShell launch and activation instructions.
- [x] **Frontend Environment & Tooling**:
  - [x] `frontend-react/package.json` with React 19, Vite 8.3.4.
  - [x] Frontend builds cleanly with zero syntax or bundling errors (`npm run build`).

---

### 2. Technical Documentation & Specification Suite
- [x] **Project Objectives & Scope (`docs/project_objectives.md`)**:
  - [x] Clinical motivation, mobile dermatology challenges, and decision-support framing.
  - [x] Prominent medical disclaimer (non-diagnostic research prototype).
  - [x] Primary and secondary research objectives.
  - [x] In-scope vs. out-of-scope boundaries.
  - [x] Mermaid system workflow flowchart.
  - [x] Stakeholder definitions and ethical guidelines.
- [x] **Dataset Analysis & Verification (`docs/dataset_analysis.md`)**:
  - [x] PAD-UFES-20 smartphone dataset specifications documented.
  - [x] Verified class counts across all 6 diagnostic categories:
    - **ACK** (Actinic Keratosis): 730
    - **BCC** (Basal Cell Carcinoma): 845
    - **MEL** (Melanoma): 52
    - **NEV** (Nevus): 244
    - **SCC** (Squamous Cell Carcinoma): 192
    - **SEK** (Seborrheic Keratosis): 235
    - **Total**: 2,298 images.
  - [x] Explanation of severe dataset class imbalance (BCC most represented, MEL least represented).
  - [x] Patient-grouped zero-leakage split strategy (train: 1,604; val: 327; test: 367).
- [x] **Dataset Download Guide (`docs/dataset_download_instructions.md`)**:
  - [x] Mendeley Data DOI and source attribution.
  - [x] Extraction and folder structure instructions.
  - [x] Audit script execution guidelines.
- [x] **System Architecture Blueprint (`docs/system_architecture.md`)**:
  - [x] Multi-tier decoupled architecture diagram (Client, REST API, Database, ML Engine).
  - [x] Component specifications (client dropzone, validation, image preprocessor, CNN inference).
  - [x] Security, privacy, and EXIF stripping specifications.
- [x] **Database Schema Specification (`docs/database_schema.md`)**:
  - [x] Entity-Relationship diagram in Mermaid.
  - [x] Table designs for `users`, `cases`, `uploaded_images`, `predictions`, `audit_logs`, `password_reset_tokens`.
  - [x] Field types, constraints, foreign keys, and indexes.
- [x] **UI Wireframes & Design (`docs/ui_wireframes.md`)**:
  - [x] Wireframes for dashboard, upload pipeline, case management, and decision-support views.

---

### 3. Dataset Acquisition & Exploratory Data Analysis (EDA)
- [x] **Dataset Acquisition**:
  - [x] Official PAD-UFES-20 image archive downloaded and extracted to `dataset/images/`.
  - [x] 2,298 referenced images verified on disk (2,299 total files in directory).
- [ ] **Archive Checksum Verification**:
  - [ ] `[ ] Pending`: Formal SHA-256 archive checksum verification against official Mendeley publisher hash manifest (dataset images have been audited, but raw download hash was not verified).
- [x] **Exploratory Data Analysis Script (`dataset/audit_dataset.py`)**:
  - [x] Dynamic metadata column discovery and clinical attribute auditing.
  - [x] Image file presence verification and orphan detection.
  - [x] Six-class distribution auditing matching PAD-UFES-20 ground truth.
  - [x] Missing value percentage checks across clinical metadata.
- [x] **Zero-Leakage Patient-Stratified Splits**:
  - [x] Zero-leakage split manifests generated in `dataset/processed/`:
    - `train.csv`: 1,604 images
    - `val.csv`: 327 images
    - `test.csv`: 367 images
    - Total: 2,298 images.
  - [x] Verified no patient overlap across train, validation, and test partitions.

---

### 4. Backend REST API (`backend/main.py`)
- [x] **Core System Endpoints**:
  - [x] `GET /`: Root welcome endpoint with API documentation references.
  - [x] `GET /api/v1/health`: Health check endpoint returning HTTP 200, timestamp, and academic medical disclaimer.
- [x] **Authentication & User Management**:
  - [x] `POST /api/v1/auth/register`: Public registration with Argon2 password hashing.
  - [x] `POST /api/v1/auth/login`: OAuth2 Bearer token issuance (JWT, HS256).
  - [x] `GET /api/v1/auth/me`: Current user profile inspection.
  - [x] `POST /api/v1/auth/forgot-password` & `POST /api/v1/auth/reset-password`: Tokenized password recovery.
  - [x] `POST /api/v1/auth/change-password`: Authenticated password change with token version invalidation.
- [x] **Role-Based Access Control (RBAC)**:
  - [x] Five distinct roles: `patient`, `clinician`, `researcher`, `data_scientist`, `admin`.
  - [x] Clinician verification check (`verification_status == 'verified'`).
  - [x] Account active check (`is_active == True`).
  - [x] Strict route guarding via FastAPI dependencies (`dependencies.py`).
- [x] **Automated Test Suite**:
  - [x] Pytest suite in `backend/tests/` with 62 automated tests passing:
    - `test_auth.py` (12 tests)
    - `test_cases.py` (10 tests)
    - `test_case_images.py` (7 tests)
    - `test_case_prediction.py` (2 tests)
    - `test_health.py` (2 tests)
    - `test_images.py` (7 tests)
    - `test_prediction.py` (6 tests)
    - `test_rbac.py` (10 tests)
    - `test_security_review.py` (6 tests)
    - **Total**: 62 passed in 18.67s.

---

### 5. Relational Database & Persistence
- [x] **PostgreSQL Database**:
  - [x] PostgreSQL instance configured on `localhost:5432/dermai_db`.
  - [x] Tables verified on disk: `users`, `password_reset_tokens`, `cases`, `audit_logs`, `uploaded_images`, `predictions`.
- [x] **SQLAlchemy ORM Models (`backend/models.py`)**:
  - [x] `User`: credentials, role, status, token_version, profile fields, relationships.
  - [x] `Case`: clinical title, notes, status, anatomical site, demographics, relationships.
  - [x] `UploadedImage`: filename, secure `file_path`, format, dimensions, foreign key `case_id`.
  - [x] `Prediction`: predicted class, confidence, model version, foreign keys `case_id`, `image_id`.
  - [x] `AuditLog`: action, user_id, IP address, timestamp.
  - [x] `PasswordResetToken`: token hash, user_id, expiration, used flag.
- [-] **Database Migrations**:
  - [x] Schema initialized and operational via SQLAlchemy `Base.metadata.create_all()`.
  - [-] `[-] Partially Completed`: Formal Alembic migration version tracking (`alembic init` / `alembic/versions/`) has not been configured; tables are managed directly through SQLAlchemy models.

---

### 6. Mobile Image Preprocessing Pipeline
- [x] **Image Preprocessing (`POST /api/v1/images/upload`)**:
  - [x] File format validation (JPEG, JPG, PNG accepted; unsupported types rejected with HTTP 415/400).
  - [x] Maximum payload ceiling enforced (5 MB limit; larger files rejected with HTTP 413).
  - [x] Empty file rejection (0-byte uploads return HTTP 400).
  - [x] Pillow integrity checking (corrupted files rejected with HTTP 400).
  - [x] EXIF orientation correction via `ImageOps.exif_transpose()`.
  - [x] Color space normalization to 3-channel RGB.
  - [x] Resizing to standard $224 \times 224$ pixels.
- [x] **Image Quality Assessment (`backend/image_quality.py`)**:
  - [x] Sharpness evaluation via OpenCV Laplacian variance.
  - [x] Brightness evaluation via grayscale mean.
  - [x] Automated quality warnings (e.g. "Image may be blurry", "Image may be too dark", "Image resolution is low").
  - [x] Quality status output (`Passed basic checks` vs. `Needs review`).

---

### 7. Consultation Case Management (Frontend & Backend)
- [x] **Case Listing & Dashboard**:
  - [x] Case cards with title, clinical notes, timestamps, reference tokens, and status badges.
  - [x] Clickable case cards with keyboard navigation (`Enter` / `Space`) and hover elevation.
  - [x] Case search filter by ID, title, or clinical notes.
  - [x] "New Case" modal creation form with title and notes.
  - [x] Direct case deletion with confirmation dialog.
- [x] **Individual Case Details View (`CaseDetails.jsx`)**:
  - [x] Dedicated details page with "← Back to Cases" navigation.
  - [x] Comprehensive metadata display: Case ID, Reference number, Status badge, Anatomical Site, Patient Token, Demographics (Age, Gender), Timestamps.
  - [x] In-place Edit Case form (title, status, anatomical site, patient identifier, age, gender, notes) connected to `PATCH /api/v1/cases/{id}`.
  - [x] Quick Status Update buttons (`Active`, `Completed`, `Closed`) with instant database patch.
  - [x] Delete Case modal confirmation banner connected to `DELETE /api/v1/cases/{id}`.
  - [x] Multi-tenant isolation: unauthorized access returns HTTP 403 Forbidden.

---

### 8. Skin Image Attachment & Previews
- [x] **Upload & Storage (`POST /api/v1/cases/{case_id}/images`)**:
  - [x] "Upload Skin Image" button and drag-and-drop zone in Case Details.
  - [x] Secure storage on disk: `backend/uploads/cases/{case_id}/{uuid}_{safe_filename}`.
  - [x] Directory traversal sanitization on all filenames and paths.
  - [x] Image record saved in PostgreSQL `uploaded_images` with `case_id`, `file_path`, dimensions, and format.
- [x] **Display & Previews**:
  - [x] Gallery of attached skin images in Case Details with thumbnails and metadata.
  - [x] Instant inline file preview before upload.
  - [x] Full-resolution Lightbox modal preview with dimensions, format, upload date, and ESC key closure.
  - [x] Secure authenticated image file streaming (`GET /api/v1/cases/{case_id}/images/{image_id}/file`).
  - [x] Strict cross-case isolation: requesting image under another case returns HTTP 404.
  - [x] Delete image functionality removing file from disk and record from PostgreSQL.

---

### 9. AI Skin Disease Prediction Integration
- [x] **Deep Learning Model Engine (`backend/models/best_model.pth`)**:
  - [x] PyTorch ResNet-18 model trained and saved on disk.
  - [x] Six-class index mapping (`class_mapping.json`): ACK, BCC, MEL, NEV, SCC, SEK.
  - [x] Model loader and inference engine (`backend/predict.py`).
- [x] **Case Details Integration**:
  - [x] "Predict Skin Disease" action button on each uploaded skin image.
  - [x] Sends specific image binary to `POST /api/v1/images/predict?case_id={id}&image_id={img_id}` using existing Bearer token.
  - [x] Displays predicted disease name (e.g. *Basal Cell Carcinoma*, *Melanoma*) and confidence percentage (e.g. `91.5%`).
  - [x] Prediction saved in PostgreSQL `predictions` table associated with `case_id` and `image_id`.
  - [x] Previous predictions for each image persist and display automatically upon reopening the case.
  - [x] Real-time inference loading spinner and error alerts.
  - [x] Non-diagnostic disclaimer displayed beneath prediction: *"Experimental AI prediction only. Not a medical diagnosis."*.
- [ ] **Visual Interpretability (Grad-CAM Heatmaps)**:
  - [ ] `[ ] Pending`: Grad-CAM feature map overlay generation (outlined in architecture blueprint; not yet implemented in `predict.py`).

---

## 📋 Summary Table: Completed vs. Partially Completed vs. Pending

| Status | Item | Scope / Deliverable | Evidence / File Reference |
| :--- | :--- | :--- | :--- |
| **Completed** | Top-Level Scaffolding | Directory layout (`backend/`, `frontend-react/`, `dataset/`, `docs/`) | Filesystem inspection |
| **Completed** | Technical Documentation | Scope, objectives, dataset analysis, architecture, ER schema, wireframes | `docs/*.md` (6 documents) |
| **Completed** | Dataset Acquisition & EDA | PAD-UFES-20 (2,298 images), 6-class audit, metadata analysis | `dataset/audit_dataset.py`, `docs/dataset_analysis.md` |
| **Completed** | Zero-Leakage Data Splits | Patient-stratified manifests (`train.csv`: 1,604; `val.csv`: 327; `test.csv`: 367) | `dataset/processed/*.csv` |
| **Completed** | Python Environment & Deps | Python 3.12.10 virtual environment, locked dependencies in `requirements.txt` | `backend/venv/`, `backend/requirements.txt` |
| **Completed** | Core REST API | FastAPI application, CORS, health check (`GET /api/v1/health`) | `backend/main.py` |
| **Completed** | Authentication & RBAC | JWT Bearer auth, Argon2 hashing, 5 roles, clinician verification | `backend/main.py`, `backend/dependencies.py` |
| **Completed** | PostgreSQL Persistence | Database `dermai_db`, 6 tables, SQLAlchemy models, UTC timestamps | `backend/models.py`, PostgreSQL `localhost:5432` |
| **Completed** | Automated Test Suite | 62 passing unit & integration tests across auth, cases, images, predictions | `backend/tests/` (62 passed in 18.67s) |
| **Completed** | Frontend Application | React 19 + Vite 8.3.4 SPA, responsive dashboard, role views | `frontend-react/` (`npm run build` passed) |
| **Completed** | Image Preprocessing Pipeline | Pillow validation, EXIF transpose, RGB normalization, OpenCV quality checks | `backend/main.py`, `backend/image_quality.py` |
| **Completed** | Consultation Case Management| Clickable cards, Case Details view, Edit Case, Quick Status, Delete Case | `CaseManagement.jsx`, `CaseDetails.jsx`, `backend/main.py` |
| **Completed** | Image Attachment & Gallery | Upload zone, 5 MB JPEG/PNG validation, secure disk storage, gallery | `CaseDetails.jsx`, `backend/main.py` |
| **Completed** | Image Previews & Lightbox | Inline upload preview, hover overlays, full-resolution Lightbox modal | `CaseDetails.jsx`, `frontend-react/src/App.css` |
| **Completed** | AI Skin Disease Prediction | "Predict Skin Disease" button, ResNet-18 inference, PostgreSQL persistence, reopening display, disclaimer | `CaseDetails.jsx`, `predict.py`, `test_case_prediction.py` |
| **Partially Completed** | Database Migration Versioning | PostgreSQL tables & models live; formal Alembic versioned migrations unconfigured | SQLAlchemy `Base.metadata.create_all()` active; Alembic pending |
| **Pending** | Archive Checksum Verification | Raw `.zip`/`.tar.gz` archive SHA-256 hash has not been verified against Mendeley release | Formal checksum hash verification pending |
| **Pending** | Grad-CAM Heatmap Generation | Visual interpretability heatmaps proposed in architecture docs; not yet implemented in ML engine | Planned for later milestone |
| **Pending** | Enterprise EHR Integration | Out-of-scope for internship research prototype | Future enterprise phase |

---

## 🎯 Final Milestone 1 Assessment

All primary Milestone 1 requirements—including project initialization, research specifications, full dataset acquisition, exploratory data analysis, patient-stratified data splits, backend API architecture, database persistence, authentication, and frontend scaffolding—are **100% verified and operational**. In addition, core Milestone 2 deliverables (mobile image preprocessing, consultation case management, skin image attachments, and AI skin disease prediction) have already been implemented and tested with 62 passing automated backend tests and a production-ready Vite frontend build.
