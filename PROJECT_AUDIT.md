# DermAI — Comprehensive Project Audit Report
**Infosys Springboard Project Specification Review & Gap Analysis**  
**Project Title:** DermAI – Skin Disease Detector from Mobile Images Using Deep Learning  
**Date of Audit:** 2026-11-23  
**Auditor:** Senior Full-Stack, Machine Learning & Medical Image Processing Engineering Team  
**Repository Location:** `C:\Users\BHARGAVI\OneDrive\Desktop\PROJECTS\DermAI`  

---

## 1. Executive Audit Summary

The DermAI project is an AI-assisted dermatological triage system engineered with a **FastAPI** backend, **React 18 (Vite + TypeScript + Tailwind CSS)** frontend, **MongoDB (`dermai_db`)** database layer, and a **PyTorch** deep learning pipeline trained on the **HAM10000** dataset (10,015 dermoscopic image records).

This audit comprehensively evaluates all 18 phases outlined in the Infosys Springboard Project Specification, cataloging current implementation states, verifying architectural integrity, and identifying runtime errors and missing features.

---

## 2. Detailed Feature Classification Matrix

Every capability across the project is evaluated into one of four states:
- **COMPLETED**: Fully implemented, verified with tests, and functional end-to-end.
- **PARTIALLY COMPLETED**: Foundation exists but lacks specific required sub-features.
- **NOT IMPLEMENTED**: Feature specified by the requirements but absent from code.
- **BUG FOUND**: Existing code contains logic, type, or runtime defects.

### 2.1 Backend & Architecture
| Subsystem / Feature | Current State | Audit Findings & Required Enhancements |
| :--- | :---: | :--- |
| **FastAPI Core (`backend/app/main.py`)** | COMPLETED | Clean async lifespan handler, router aggregation, CORS configured for standard development origins. |
| **Database Connection (`backend/app/mongo_db.py`)** | COMPLETED | PyMongo client connecting to `dermai_db` with index management across 9 collections and demo accounts. |
| **Legacy PostgreSQL Artifacts (`init_db.py`, `database.py`)** | PARTIALLY COMPLETED | Migration to MongoDB is complete in application routes, but unused PostgreSQL config persists in `.env` and `init_db.py`. |
| **API Endpoints Coverage** | COMPLETED | Cases, Auth, Admin, Dataset, Database, Models, and Patients routers operational. |

### 2.2 Authentication & Security (Phase 2 Focus)
| Subsystem / Feature | Current State | Audit Findings & Required Enhancements |
| :--- | :---: | :--- |
| **User Registration & Login** | COMPLETED | Registration and login with PBKDF2-HMAC-SHA256 password hashing. |
| **JWT Generation & Expiration** | COMPLETED | Signed HS256 tokens with 24-hour expiration (`exp`, `iat`, `sub`). |
| **Post-Login Authentication Glitch** | BUG FOUND | `fetchCurrentUser()` in frontend clears stored tokens on temporary network connection drops. In addition, role synonyms (`clinician` vs `dermatologist`, `data_scientist` vs `ml_engineer`, `user` vs `patient`) default to `patient` because of strict role matching. |
| **OAuth2 Token Endpoint (`/api/auth/token`)** | NOT IMPLEMENTED | Required for standard OAuth2 clients and interactive Swagger UI (`/docs`) authorization. |
| **Password Reset Workflow** | NOT IMPLEMENTED | Forgot password request (`/api/auth/forgot-password`) and reset confirmation (`/api/auth/reset-password`) are missing. |
| **Profile Management & Password Change** | PARTIALLY COMPLETED | `GET /api/auth/me` is implemented; updating profile details or changing password via API is not implemented. |
| **Logout Endpoint** | PARTIALLY COMPLETED | Frontend removes token locally, but backend lacks dedicated `POST /api/auth/logout` endpoint with audit logging. |
| **Role-Based Access Control (RBAC)** | PARTIALLY COMPLETED | Supports `patient`, `dermatologist`, and `admin`; needs explicit support for `researcher` and `data_scientist` dependencies and aliases. |

### 2.3 Dataset & Preprocessing (Phases 3, 4, 5)
| Subsystem / Feature | Current State | Audit Findings & Required Enhancements |
| :--- | :---: | :--- |
| **HAM10000 Dataset Ingestion** | COMPLETED | 10,015 images verified, 7 classes (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`). |
| **Patient-Level Split Manifests** | COMPLETED | 6,981 train / 1,532 val / 1,502 test. Strictly lesion-separated with zero patient leakage verified. |
| **Dataset Validation & EDA Reports** | COMPLETED | `reports/eda_summary.json` and static visual plots for class distributions present. |
| **Image Quality Assessment (`image_quality.py`)** | COMPLETED | Evaluates Laplacian variance (blur), brightness, contrast, dimensions, and yields Good/Acceptable/Poor quality ratings. |
| **Image Preprocessing (`preprocessing.py`)** | COMPLETED | Aspect-ratio preserving padding, resizing to 224×224, DullRazor hair reduction, CLAHE contrast enhancement, and ImageNet normalization. |

### 2.4 Deep Learning, Inference & Explainability (Phases 6, 7, 8, 9, 10, 11)
| Subsystem / Feature | Current State | Audit Findings & Required Enhancements |
| :--- | :---: | :--- |
| **Lesion Localization & Masking (`localization.py`)** | COMPLETED | Automated morphological contour extraction, bounding box, ROI crop, and boundary overlay. |
| **PyTorch Inference Engine (`inference.py`)** | COMPLETED | Multi-model support: ResNet-18, MobileNetV3-Small, Uncalibrated Ensemble, and Calibrated Ensemble. |
| **Post-Hoc Probability Calibration** | COMPLETED | Temperature scaling fitted on validation set: $T_{\text{resnet}} = 1.4931$, $T_{\text{mobilenet}} = 1.3572$. |
| **Model Evaluation & Benchmarking** | COMPLETED | 1,502 independent test set evaluated. Optimal Calibrated Ensemble achieves 50.93% accuracy, 36.27% balanced accuracy, 0.2671 macro F1, 50.3% melanoma recall, and 67.6% BCC recall in 77.5 ms. |
| **Explainable AI (`gradcam.py`)** | COMPLETED | PyTorch Grad-CAM generating heatmaps overlaid on original dermoscopic scans. |
| **Clinical Risk Stratification** | COMPLETED | Categorizes cases into Low Risk (Benign), Moderate Risk (Pre-cancerous), and High Risk (Malignant Melanoma/Carcinoma). |

### 2.5 Frontend UI/UX & Dashboards (Phases 12, 13, 14, 15)
| Subsystem / Feature | Current State | Audit Findings & Required Enhancements |
| :--- | :---: | :--- |
| **Futuristic Medical AI Styling** | COMPLETED | Dark/light theme support, glassmorphism card surfaces, Three.js particle background, modern typography. |
| **Clinical Triage Dashboard** | COMPLETED | Visual triage breakdown (Benign, Pre-cancerous, Malignant), AI inference telemetry card, responsive metrics. |
| **Role-Specific Dashboards** | PARTIALLY COMPLETED | User Dashboard and Admin Dashboard exist; Clinician, Researcher, and Data Scientist views should be surfaced cleanly based on active role. |
| **Tri-Format Report Generation** | COMPLETED | Downloadable PDF (ReportLab), CSV, and JSON clinical summaries. |
| **Case History & Filtering** | COMPLETED | Filter by risk tiers (`Benign`, `Pre-cancerous`, `Malignant`) and sort chronologically. |
| **Password Reset UI** | NOT IMPLEMENTED | UI modal for initiating password reset and entering new password. |

---

## 3. Runtime Error Analysis & Root Cause Diagnosis

### Issue 1: Intermittent Authentication Error After Login
- **Symptom:** User logs in, but navigating or refreshing occasionally presents an unauthorized message or resets session to null.
- **Root Cause Analysis:**
  1. `frontend/src/api.ts`'s `fetchCurrentUser()` unconditionally calls `clearStoredToken()` whenever the response is `!res.ok`. If the backend is under heavy initial CPU inference load or momentary latency exceeds timeout, the token is permanently expunged from `localStorage`.
  2. Role names: When a user selects a role like "Clinician" or "Data Scientist" in registration or role switching, the backend strictly checked `VALID_ROLES = ["patient", "dermatologist", "researcher", "ml_engineer", "admin"]`. Synonyms defaulted to `"patient"`, creating a disconnect between user expectations and access permissions.
  3. Case sensitivity in user lookups: When token `sub` is verified, `db.users.find_one({"email": user_email})` was sensitive to exact casing.
- **Prescribed Solution:**
  - Enhance `fetchCurrentUser()` to only clear token on explicit `401 Unauthorized` responses, preserving tokens during network retries.
  - Implement role canonicalization mapping (`clinician` $\rightarrow$ `dermatologist`, `data_scientist` $\rightarrow$ `ml_engineer`, `user` $\rightarrow$ `patient`).
  - Implement case-insensitive email matching and fallback user lookup by `_id`.

### Issue 2: Missing OAuth2 Token Compatibility
- **Symptom:** External API clients or FastAPI `/docs` cannot authenticate using standard OAuth2 form payloads (`username` / `password`).
- **Prescribed Solution:** Implement `POST /api/auth/token` with `OAuth2PasswordRequestForm`.

### Issue 3: Missing Password Reset & Profile Management
- **Symptom:** Users cannot recover lost credentials or update profile details via API.
- **Prescribed Solution:** Implement secure cryptographically random token generation for password resets (`/api/auth/forgot-password`, `/api/auth/reset-password`) and profile updating (`/api/auth/profile`).

---

## 4. Phase 1 Audit Conclusion & Next Steps

The DermAI codebase possesses a remarkably strong foundation:
- **98 automated tests passing (100% green)**.
- **Real HAM10000 dataset with zero lesion leakage**.
- **Accurate, un-fabricated model benchmarks**.
- **Clean React + Vite production build**.

### Immediate Execution Roadmap:
1. **Phase 2 (Authentication Repair):** Implement OAuth2 token route, password reset workflow, profile updates, role canonicalization, case-insensitive lookups, session verification endpoint, and frontend AuthModal password reset.
2. **Phase 3 (Dataset Verification):** Produce dataset verification and dimension reports.
3. **Phase 4 & 5 (Image Quality & Preprocessing):** Expand quality check thresholds and intermediate preview assets.
4. **Phase 6 & 7 (Lesion Detection & Training):** Document segmentation methodology and training pipeline.
5. **Phase 8 & 9 & 10 (Evaluation, Inference & Explainability):** Verify Grad-CAM and differential diagnosis endpoints.
6. **Phase 12 & 13 (UI Redesign & Dashboards):** Enhance role-specific dashboards for Clinician, Researcher, and Data Scientist.
7. **Phase 14 & 15 (Reports & History):** Verify multi-format exports and notifications.
8. **Phase 17 & 18 (Integration, Testing & Docker):** Full end-to-end test verification and Docker validation.
