# DermAI — Final Project Documentation

**Project:** Skin Disease Detector from Mobile Images Using Deep Learning  
**Reviewed:** 25 November 2026  
**Project type:** Research and educational prototype; not a diagnostic service.

## 1. Abstract

DermAI is a web-based prototype for acquiring and preparing skin images, organizing them in patient cases, exploring six-class skin-lesion classification experiments, and reviewing saved analyses. It combines a React frontend, a FastAPI API, PostgreSQL persistence, private local image storage, classical image-quality heuristics, experimental lesion-localization proposals, and optional checkpoint-backed PyTorch classification. It also provides role-aware case and analysis history, clinician follow-up plans, a persisted patient notification inbox for follow-up events, and JSON, CSV, and PDF exports of saved analyses.

The software has useful research and workflow paths, but it is not clinically validated. The available lesion labels do not include validated normal/abnormal or severity labels, and no ground-truth lesion masks were found. Classifier scores are uncalibrated. Do not use DermAI to diagnose, triage, or replace a qualified clinician.

## 2. Problem, objectives, and scope

The project explores whether mobile skin images can be captured, checked for basic technical quality, standardized, and connected to research classification experiments and case review. The intended prototype objectives are:

- Support authenticated users, role-based access, cases, image uploads, and saved analysis records.
- Provide crop, rotation, technical quality feedback, standardization, and optional processing previews.
- Demonstrate a reproducible six-class model experimentation path and a qualitative Grad-CAM preview.
- Provide saved history, role-specific dashboards, follow-up plans, and report downloads.
- Keep unsupported clinical claims unavailable and clearly identify experimental outputs.

This repository is a web application. The specification lists React Native/Expo as possible mobile tools, but this repository does not contain a native mobile app. The browser camera/gallery path is the implemented mobile-friendly acquisition workflow. Cloud services, clinical operations, and autonomous diagnosis are outside the verified scope.

## 3. System architecture

```mermaid
flowchart LR
  U[Patient / Clinician / Researcher / Data Scientist / Admin] --> FE[React 19 + Vite]
  FE -->|JWT-authenticated REST| API[FastAPI]
  API --> AUTH[Authentication, permissions, audit]
  API --> DB[(PostgreSQL via SQLAlchemy)]
  API --> FS[(Local private image and artifact storage)]
  API --> IMG[Validation, quality, preprocessing, ROI heuristics]
  API -. optional configured checkpoint .-> ML[PyTorch classifier and Grad-CAM]
  TRAIN[Separate training / evaluation commands] --> ML
  API --> R[Saved JSON / CSV / PDF reports]
```

Frontend routes are managed in `frontend/src/App.jsx` using browser history: public `/`, `/about`, `/login`, `/register`, and authenticated `/workspace/dashboard`, `/workspace/cases`, `/workspace/analysis`, `/workspace/dataset`, `/workspace/history`, and `/workspace/profile`. The page shown depends on the authenticated role and selected route. FastAPI routers are grouped under authentication, patients, images, cases, research, ML, and administration. Training/evaluation utilities under `backend/ml/` are separate from normal API startup.

The API persists structured records in PostgreSQL and stores image/artifact files on disk. A local optional Docker Compose configuration is included in this completion; it is intended for a local demo and has not been built or run in this environment.

## 4. Technology stack

| Area | Current implementation |
|---|---|
| Frontend | React 19, JavaScript, Vite, plain CSS |
| API | Python, FastAPI, Pydantic, Uvicorn |
| Persistence | SQLAlchemy, PostgreSQL, psycopg |
| Authentication | OAuth2 password-form login flow, JWT bearer tokens, token revocation, Argon2 password hashing through `pwdlib` |
| Image processing | Pillow, NumPy, OpenCV/scikit-image where used by optional processing modules |
| Models | PyTorch/torchvision; scikit-learn, pandas, NumPy for dataset and metrics |
| Reports | JSON, CSV, and PDF (ReportLab) |
| Tests | Python pytest; Node's built-in test runner; ESLint; Vite production build |
| Optional local containers | Docker Compose, PostgreSQL, Python slim, Nginx |

The original specification mentions Tailwind, Chart.js/Plotly, React Native/Expo, Redis, cloud image storage, and MLflow as possible technologies. They are not represented as active services in this repository.

## 5. Dataset, labels, and EDA

The local dataset is identified in project files as a Mendeley skin-lesion image dataset. Dataset files are excluded from source control; the exact external download URL, license, and acquisition provenance should be verified against the dataset provider before redistribution or deployment. The audited metadata contains 2,298 rows and fields including `img_id`, `diagnostic`, `patient_id`, and lesion metadata. The audit matched 2,298 image IDs, found no corrupt images and no missing patient/lesion IDs, and found 15 byte-identical excess copies that did not cross patient IDs. No annotation/mask or bounding-box files were identified.

| Supported label | Source row count |
|---|---:|
| ACK | 730 |
| BCC | 845 |
| MEL | 52 |
| NEV | 244 |
| SCC | 192 |
| SEK | 235 |
| **Total** | **2,298** |

The supported labels are exactly `ACK`, `BCC`, `MEL`, `NEV`, `SCC`, and `SEK`. No `NORMAL` label or validated normal/abnormal mapping exists. The MEL class is small and the source classes are imbalanced. Splitting groups patient IDs and identical image content to reduce leakage. The corrected Phase A/B split artifacts are hash-pinned; the current manifest described in the milestone report contains 1,600 training, 332 validation, and 342 test rows. These are not interchangeable with the older experiment split used for the historical metrics below.

EDA outputs and dataset audit scripts are in `backend/eda.py`, `backend/ml/audit_dataset.py`, and the ignored local `backend/eda_outputs/` directory. Aggregate EDA artifacts include label counts/distribution, missing values, image matching/validity, and sample visualization. Individual patient data and image samples are not reproduced here.

## 6. Database design

SQLAlchemy models are registered in `backend/app/models/`:

- `users` and `patient_profiles`: account, role, status, and patient profile fields.
- `cases`: patient-owned case, body location, source, status, and notes.
- `case_images`: case-associated upload metadata, dimensions, source, capture date, and quality/preprocessing metadata.
- `analysis_records`: append-only saved prediction/status records associated with cases and optional images.
- `case_assignments`: unique clinician/case assignment with the assigning administrator.
- `case_notes`: patient or clinical notes tied to a case and author.
- `case_follow_ups`: separate follow-up plans, due date/status, creator, and idempotency request ID.
- `audit_logs`: recorded user/security and case workflow actions.
- `revoked_tokens`: invalidated JWT identifiers used by logout.

Foreign keys and SQLAlchemy relationships preserve case ownership and history links. Follow-ups were added as a separate table; existing records and columns are not reset by `backend/create_tables.py`. That script uses `Base.metadata.create_all`, which creates missing tables but is not a general migration system and does not alter existing columns. No migration/version framework is present. Back up an existing database before applying schema changes and use a proper reviewed migration for future column changes.

## 7. Authentication, roles, and permissions

Registration creates patient accounts. Login accepts OAuth2 password-form credentials and issues JWT bearer tokens. Passwords are hashed. Logout records token revocation. Backend permission helpers enforce patient-owned and clinician-assigned case access; frontend role-aware navigation is not the security boundary.

- **Patient:** own profile, cases, uploads, saved analyses/history, reports, and patient-visible follow-up history.
- **Clinician:** assigned cases, associated analysis history, clinical notes, follow-up workflows, and reports.
- **Researcher:** de-identified case summaries and permitted research history.
- **Data scientist:** permitted dataset/model evaluation summaries and experiment history; no identifiable case exports.
- **Administrator:** user/role management, case assignment operations, permitted audit history, and supported aggregate overview. Administrator case detail is intentionally stripped of clinical content.

The visible **History** sidebar item is role-specific and reuses existing views/data: patients see Prediction History; clinicians see Case History; researchers/data scientists see their permitted research/analysis history; administrators see audit activity permitted by existing access rules. The active route is highlighted, and existing workspace route handling is retained. API tests cover role and case authorization. Manual desktop/mobile navigation testing was not performed in this final verification pass.

## 8. Patient, case, and follow-up workflows

Patients create cases, attach images, review saved analyses, and see follow-up history. Clinicians can work only with assigned cases, add clinical notes, create follow-up plans, and update scheduled/completed/cancelled statuses. Patients can view plans for their own cases and receive persisted in-app notifications when a clinician creates a follow-up plan or changes its status. Notification listing and read updates enforce patient ownership. The notification stores event type, case/follow-up identifiers and status, not the plan text. No scheduled reminder, email, or SMS delivery is implemented.

Analysis records are append-only. History and comparison read saved records; comparison reports differences in stored model outputs and must not be interpreted as disease progression. Report generation uses saved data and does not rerun inference.

## 9. Image acquisition, preprocessing, and quality

The Image Workbench supports gallery selection, a browser camera path with fallback, source preview, crop, rotation, optional processing, ROI preview, user confirmation, and original restoration. The project owner has manually confirmed live camera capture works. Gallery permissions, mobile-device coverage, and the complete authenticated upload flow were not manually checked in this pass.

The crop editor uses an image-relative rectangle with move and all eight resize handles, pointer/touch and keyboard input, and a rule-of-thirds guide. The controlled zoom runs from 100% to 200%, scales the image and overlay for display, and accounts for the scale in pointer deltas. Zoom does not change crop coordinates or output pixels. Applying a crop generates a derivative; the original selected file is separately retained byte-for-byte. Rotation and the existing crop/reset/cancel/apply behavior are covered by code-level tests in parts, but no live crop gesture or zoom browser interaction was performed in this pass.

The shared preprocessing path validates supported formats, size/dimensions, and decodability; corrects EXIF orientation; converts to RGB; fits on a 512×512 aspect-preserving white canvas; and prepares a 224×224 model input with ImageNet normalization. Training augmentation is kept separate from deterministic validation/test/inference transforms. Optional brightness, contrast, color, sharpness, ROI, and background operations are disabled by default or preview-only as documented in the UI/API.

Image quality grades (Good/Acceptable/Poor) and warnings use engineering heuristics for resolution, brightness, glare, contrast, and sharpness/blur. They are not validated against a medical photography reference set and do not reliably judge lesion visibility or background interference. The user can review warnings and confirm proceeding; the checks are not diagnoses and do not establish medical image suitability. No quantitative quality-classification accuracy or rejection-rate result is available.

## 10. Localization and segmentation

Color/contrast heuristics propose lesion regions, ROI crops, and masks for visualization. The code supports an optional external segmentation-model interface, but no trained DermAI segmentation checkpoint or annotation-backed model result is available. The dataset audit found no suitable ground-truth masks/boxes. Dice, IoU, pixel accuracy, Hausdorff distance, or mAP are therefore not reportable. Treat ROI/localization output as experimental and potentially wrong; do not present it as a verified lesion boundary.

## 11. Classification models and methodology

The model code supports a compact baseline CNN, ResNet18, EfficientNet-B0, and an optional ViT-B/16 Transformer. The model head is configured for the six source labels. Training uses patient/content-grouped splits, training-only augmentation and class weighting, validation macro-F1 checkpoint selection (validation loss tie-break), early stopping, and optional validation-loss `ReduceLROnPlateau` scheduling. Test metrics are descriptive and not used to select a checkpoint. Training/evaluation are explicit commands and separate from API startup.

The one-epoch results below are **historical preliminary results from an earlier 357-image held-out split**, not new results on the corrected Phase A/B split. They are not converged performance claims or clinical validation.

| Model | Validation macro-F1 | Test accuracy | Test macro-F1 | Test weighted-F1 |
|---|---:|---:|---:|---:|
| Baseline CNN | 0.2076 | 0.3613 | 0.2092 | 0.3228 |
| ResNet18 (pretrained) | 0.3983 | 0.4454 | 0.3556 | 0.4261 |
| EfficientNet-B0 (pretrained) | 0.3595 | 0.5014 | 0.3856 | 0.4865 |

ResNet18 was the provisional selection by validation macro-F1; EfficientNet-B0's higher historical test metrics did not select it. The Transformer path has not been trained or evaluated. No model was trained, test-evaluated, or run on real images for this completion task. The local selected historical checkpoint is excluded from Git; inference works only when compatible local weights and ML dependencies are explicitly configured. Without weights the API returns an unavailable response.

## 12. Explainability and risk

Grad-CAM can produce a qualitative activation overlay for a predicted class and can be retrieved for an authorized case and embedded in a saved PDF report when present. It does not establish causality, correctness, lesion boundaries, or clinical relevance. SHAP and other requested explanation methods are not implemented. No explanation-stability or localization-consistency metric was measured.

The system reports clinical risk as unavailable. No validated severity/risk labels or approved evidence-based decision rules were found. Softmax output is not a risk score. No normal/abnormal class, risk category, disease stage, or clinical recommendation threshold has been invented.

## 13. Dashboards and screens

- **Public:** Home, About, Login, Registration.
- **Patient workspace:** overview, My Cases, image preprocessing, Prediction History, profile, analysis details, available saved reports, and follow-up history.
- **Clinician workspace:** overview, Assigned Cases, Case History, case/patient details available to that assignment, notes, follow-up management, and reports.
- **Researcher workspace:** de-identified research case summaries, dataset exploration, and permitted research history.
- **Data scientist workspace:** dataset/model experiment summaries, evaluation/comparison history, available per-class metrics and confusion matrices, and permitted data-science history.
- **Administrator workspace:** user/role tools, assignment operations, audit history, and supported aggregate system information. This is not a complete infrastructure monitoring console.

The dashboard summary is served from role-scoped saved database rows with an inclusive date range. Patient and clinician recent analyses are limited to eight records; clinician distribution and confidence use assigned cases only. Administrator activity omits actor identity and case identifiers. Researchers and data scientists receive aggregate counts only. The dashboard shows validation-only model metrics. Empty and error states are visible in the UI. These dashboard states have API coverage but have not been manually reviewed in a browser.

The repository contains responsive CSS and a mobile sidebar state. Layout and responsive behavior were not visually/browser-verified in this final pass. Do not treat a successful production build as a visual QA result.

## 14. Reports and API overview

Case analysis exports are JSON, CSV, or PDF, are based on a selected saved analysis, and enforce patient ownership/clinician assignment. Responses are private/no-store. The project owner has manually confirmed PDF report viewing works. Automated API tests exercise export paths. Download behavior across all browsers/devices was not manually checked here.

Reports include saved image-quality and prediction data, model version, risk-unavailable status, stored segmentation candidate metadata, and an explanation-artifact endpoint when available. PDF includes the saved Grad-CAM image when it exists. Grad-CAM remains qualitative and is not evidence of medical correctness. The browser download flow has not been exercised in this verification pass.

Representative route groups:

- `/auth/*`: register, login, current user, logout.
- `/patients/*`: authenticated patient profile and photo operations.
- `/images/*`: image preprocessing/upload, experimental localization/ROI, segmentation results, and optional checkpoint-backed prediction.
- `/cases/*`: case creation/list/detail, assignments, images, notes, segmentation, predictions, follow-ups, analyses, comparison, and reports.
- `/research/*`: permitted de-identified research case summaries.
- `/ml/*`: permitted aggregate model evaluation and experiment information.
- `/admin/*`: administrator user, role, assignment, and audit operations.

### Notifications and model registry

The patient inbox includes idempotent informational events for saved analysis completion and images that received the existing Poor technical-quality category, alongside follow-up events. It does not infer high risk or low confidence. No confidence threshold or clinical review rule is defined. Report downloads are read-only GET requests and do not create an event. Scheduled reminders, email and SMS are not implemented.

`/ml/registry` builds an inventory from local model directories and saved artifacts. Administrators can register an audit snapshot of a run through `/ml/registry/register/{run_id}`. The snapshot records only metadata present in project artifacts, including validation metrics when recorded. Checkpoint presence is labeled unvalidated. No activation, deployment, replacement or rollback action is exposed. The additive `model_registrations` and `workflow_notifications` tables are part of the schema code; no existing database was migrated or modified.
- `/health`: API health response; `/docs`: FastAPI OpenAPI interface.

The exact route definitions and role dependencies in `backend/app/routers/` are authoritative. Do not expose private case data through new endpoints without applying the same server-side authorization.

## 15. Security and privacy

The application uses JWT bearer authentication, hashed passwords, role checks, clinician assignment checks, case ownership checks, token revocation, audit records, input validation, randomized stored filenames, and private/no-store report responses. Research/data-science responses are de-identified and aggregate. Local files and database credentials must be protected by the host operator. The local Compose setup binds published ports to loopback and uses environment configuration; it is not a production deployment recipe.

The final review found that processed images and profile photos had been mounted at unauthenticated static paths. Those mounts were removed. Authorized image/profile API responses now issue signed media URLs scoped to a private storage folder and filename, with a 15-minute expiry; invalid/expired tokens and the former direct static paths are rejected. Existing `<img>` consumers continue to use returned URLs. These URLs are bearer capabilities during their validity window, so avoid sharing them and configure TLS before network use. Segmentation artifacts continue to use their separately authorized routes. `/eda-assets` remains a static route and must contain only non-sensitive, approved aggregate/demo artifacts.

No external security audit, penetration test, encryption-at-rest deployment, or privacy impact assessment was performed. Before handling real patient information, review TLS/reverse-proxy configuration, storage encryption and access control, backup/retention policy, secrets management, audit retention, and applicable law/institutional policy.

## 16. Tests and verification evidence

Commands rerun on 25 November 2026:

| Command (run from) | Result |
|---|---|
| `backend`: `\.venv-ml\Scripts\python.exe -m pytest -q --basetemp=.pytest-module13-19-final-20261125` | **181 passed**, 0 failed, one Starlette/httpx deprecation warning in 48.29 seconds. Includes dashboard and registry APIs, signed original media, notifications, saved-report routes, authorization, mocked prediction persistence, and segmentation fallback coverage. |
| `frontend`: `npm test` | **12 passed**, 0 failed. Node test runner. |
| `frontend`: `npm run lint` | Passed; no lint errors. |
| `frontend`: `npm run build` | Passed; Vite 8.3.4 production build completed. |
| `backend`: `\.venv-ml\Scripts\python.exe -m compileall -q app ml tests` | Passed. |
| Repository root: `git diff --check` | Passed; Git printed line-ending conversion notices for existing modified text files. |

Frontend tests cover quality feedback, camera fallback helpers, processing defaults, segmentation URL cleanup, crop geometry/pixel output/source immutability, and inclusive history date filtering. They do **not** simulate the interactive React crop editor at multiple zoom levels or notification UI. No training, held-out test evaluation, or real-image inference was run.

**Manually confirmed by the project owner:** live camera capture works; PDF report viewing works. **Not verified in this pass:** live desktop/mobile History navigation, responsive visual layout, pointer drag/eight-handle crop interaction at every zoom, keyboard resizing in a browser, crop apply/reset/cancel/rotation interaction in a browser, end-to-end authenticated upload/report download, and Docker execution. No screenshots were captured.

## 17. Install and run locally

Requirements: a supported Python installation, Node.js/npm, PostgreSQL, and the repository's existing dataset/model artifacts only for research workflows. Do not put credentials in source control. Local backend configuration uses `backend/.env`; provide at least `DATABASE_URL` and `JWT_SECRET_KEY` according to `backend/app/database.py` and `backend/app/core/security.py`.

```powershell
# Backend: from the repository root, after configuring backend/.env
Push-Location backend
& .\.venv\Scripts\python.exe create_tables.py
& .\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
Pop-Location

# Frontend, in another terminal
Push-Location frontend
npm ci
npm run dev
Pop-Location
```

Open the Vite URL shown in the terminal (normally `http://localhost:5173`). The API fallback is `http://127.0.0.1:8000`; set `VITE_API_BASE_URL` before the frontend build/dev process if the API uses another URL. `create_tables.py` creates missing tables and preserves rows; it is not a schema migration tool.

For optional ML experiments, use the isolated `backend/.venv-ml` and packages in `backend/requirements-ml.txt`. Inspect existing split manifests, checkpoints, and output directories first. The owner explicitly prohibited training, test-set evaluation, real inference, weight downloads, dataset/split/checkpoint changes, and destructive database operations for this completion; none was performed.

## 18. Docker and deployment

Added local-demo container files: root `compose.yaml`, `.env.example`, `.dockerignore`, `backend/Dockerfile`, `frontend/Dockerfile`, and `frontend/nginx.conf`; `frontend/package-lock.json` was generated offline for the Dockerfile `npm ci` step. The Compose stack contains PostgreSQL, the FastAPI API, and a production-built React bundle served by Nginx; it includes database/API/frontend health checks, named persistent PostgreSQL/image-storage volumes, and loopback-only published ports. Uvicorn/Nginx output uses container stdout/stderr. The API container runs the existing additive `create_tables.py` at startup; it does not reset data or apply arbitrary column migrations.

Docker CLI/Compose was not available in this workspace, so the configuration was not parsed by Docker, built, or launched. Treat it as prepared, not verified. For local use:

```powershell
if (Test-Path .env) { throw "Root .env already exists; preserve and review it manually." }
Copy-Item .env.example .env
# Edit .env: replace POSTGRES_PASSWORD and JWT_SECRET_KEY with local secrets.
docker compose config
docker compose up --build
```

Use `http://localhost:5173`; API health is at `http://localhost:8000/health`. Persisted data is in Compose named volumes. Do not run `docker compose down -v` if you need to retain those volumes. The configured Docker image intentionally does not copy local model checkpoints, datasets, or ignored EDA artifacts. No cloud account, production TLS/reverse proxy, hosted database/object storage, automated deployment, external monitoring, or production deployment was configured or verified. Before production, use secrets management, TLS, restricted networking, backups, reviewed schema migrations, and an explicit model/artifact distribution plan.

## 19. Limitations and future work

- Establish dataset source/license/provenance documentation and review privacy/consent requirements.
- Run longer, pre-registered, reproducible experiments only when separately authorized; report corrected split results without changing held-out test use.
- Train/evaluate ViT only in a new isolated run if approved.
- Obtain patient-grouped, expert-reviewed masks/boxes before claiming validated segmentation or lesion localization.
- Obtain defensible labels and clinical oversight before adding normal/abnormal or risk categories.
- Add appropriate calibration, external validation, subgroup analysis, explanation quality assessment, and clinical safety review before any clinical use.
- Add scheduled reminder or email/SMS delivery, consent, retry, and operational audit behavior only if required; the persisted patient inbox covers follow-up creation/status events but does not send reminders.
- Add model registry/version promotion and rollback only with a deployment and governance design.
- Perform browser/device visual QA, authenticated end-to-end checks, security testing, performance testing, and Docker verification in a suitable environment.
- Add a real schema migration workflow and production observability before deployment.
- Verify signed media URLs and all affected browser views in a supported browser, including expiry/refresh behavior. API tests cover removal of the direct static paths and rejection of invalid/expired tokens; live browser refresh behavior remains unverified.

## 20. Milestone status

| Milestone | Status | Evidence and remaining work |
|---|---|---|
| 1 — initialization, dataset, auth, case core | **Substantially implemented; source provenance/deployment governance remain open.** | React/FastAPI/PostgreSQL architecture, auth/RBAC, cases, upload, preprocessing, and aggregate dataset audit exist. Dataset is local/excluded; citation/license details need owner confirmation. |
| 2 — image processing and classification | **Software paths implemented; experimental and only partly manually verified.** | Upload, crop/rotation/zoom, quality heuristics, preprocessing, heuristic localization, six-class model path, historical model reports and exports exist. Owner confirmed camera capture and PDF viewing; browser/device flows remain open. No new inference/evaluation/training was performed. |
| 3 — advanced AI and explainability | **Partial.** | CNN/ResNet/EfficientNet and a ViT experiment path exist; Grad-CAM is qualitative; saved history/comparison exists. ViT has no experiment; SHAP, calibrated confidence, validated risk, and normal/abnormal classification are unavailable. |
| 4 — reporting, analytics, testing, deployment | **Core application paths implemented; completion not established.** | Dashboards/history/follow-ups/reports and patient follow-up notifications exist, and backend/frontend automated checks pass. Scheduled reminders, external/production deployment, live browser/device testing, security/performance testing, Docker execution, and operational monitoring remain open. |

## 21. Final completion summary

DermAI is a demonstrable research prototype with integrated role-based accounts, case workflows, image upload/preprocessing, history, follow-up plans and notifications, optional model APIs, and saved reports. Verification in this pass confirms automated suites/build checks and the owner-confirmed camera/PDF paths. It does not establish clinical validity, full manual end-to-end correctness, container execution, or production readiness. Milestones 1 and 2 are substantially implemented; Milestone 3 is partial; Milestone 4 is partially implemented. See [DEPLOYMENT.md](DEPLOYMENT.md) for deployment steps and known limits.
