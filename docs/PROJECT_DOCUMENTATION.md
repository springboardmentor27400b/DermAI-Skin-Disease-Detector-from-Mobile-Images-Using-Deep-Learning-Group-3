# DermAI Project Documentation

This guide describes the application currently implemented in this repository. The supplied project report describes the intended design; for feature-by-feature implementation status and evidence gaps, see [`deliverables/MODULE_CHECKLIST.md`](../deliverables/MODULE_CHECKLIST.md).

## Purpose and scope

DermAI is a web and mobile skin-lesion image review prototype. A user can create an account, submit a photograph, review image-quality feedback, and view a model result when a compatible trained checkpoint is available. Clinicians can review cases; research, ML engineering, and admin roles have separate dashboard and model-management access.

DermAI is for research and decision support. It is not a medical diagnostic system and must not replace examination by a qualified clinician. The classifiers are trained for six PAD-UFES-20 lesion labels: `ACK`, `BCC`, `MEL`, `NEV`, `SCC`, and `SEK`. The label set has no normal-skin class, so the app cannot determine whether a photo shows normal skin or a lesion.

## Architecture

```mermaid
flowchart LR
    Web[React web client] -->|HTTP /api| Proxy[Nginx in Docker]
    Mobile[Expo Android / iOS app] -->|HTTPS /api| API[FastAPI backend]
    Proxy -->|/api proxy| API
    Proxy -->|static files| Web
    API --> DB[(PostgreSQL in Compose / SQLite locally)]
    API --> Files[(Upload and model files)]
    API --> Registry[Model registry and inference]
    API -. optional .-> Mail[SMTP / Google OAuth]
    API -. optional .-> Chat[External chat provider]
```

| Component | Location | Responsibility |
| --- | --- | --- |
| Web client | `frontend/react/` | React/Vite interface for upload, results, cases, dashboards, and model administration. |
| Legacy web client | `frontend/` | Static fallback screens served by the API. |
| Native client | `frontend/mobile/` | Expo Android/iOS client for patient and clinician workflows. |
| API | `backend/app/` | FastAPI endpoints, authentication, case access, image analysis, reports, dashboards, and model registry. |
| Database models | `backend/app/models.py` | SQLAlchemy records for users, cases, images, analyses, model versions, notifications, and audit events. |
| ML code | `backend/app/ml/`, `backend/app/services/`, `ml/` | Image processing, quality checks, segmentation proposals, inference, explanations, training, and evaluation. |
| Deployment | `docker-compose.yml`, `render.yaml`, `infra/aws/` | Local containers and cloud deployment templates. Templates are not evidence that cloud infrastructure has been deployed. |

In Docker Compose, Nginx serves the built React client on port 3000 and forwards `/api` requests to FastAPI on port 8000. PostgreSQL is exposed only on the local machine at port 5432. The API also serves the legacy interface and, when built into the image, the React client directly.

## Main request flow

1. The user signs in and selects or creates a case.
2. The client sends a photo to `POST /api/analysis/quality-check`. This checks that the file is a valid JPG/PNG, applies orientation and color handling, and reports heuristic quality checks and a candidate region. This step does not store or classify the photo.
3. The user confirms the photo is not obscured. Poor-quality images are returned for recapture.
4. The client submits the image for analysis. The backend preprocesses it according to the loaded checkpoint metadata, runs inference, stores the case/analysis records and image artifacts, and prepares explanation and report data.
5. The user sees the result, confidence, model version, quality summary, and available explanation. A clinician can add a review record.

If no compatible classification checkpoint is loaded, the health endpoint reports inference unavailable and `POST /api/analysis` returns HTTP 503. The app does not manufacture a model prediction in that case.

## Model and image processing

- Supported classification checkpoints define their own architecture, label order, input size, and input mode. The registry validates checkpoint metadata before activation.
- A checkpoint can be a single supported model or a soft-voting ensemble described by an `.ensemble.json` manifest. Candidate checkpoint and metrics files live in the configured model directory.
- Image preprocessing applies EXIF orientation, converts input to RGB, resizes to the checkpoint input size, and applies ImageNet normalization. Existing full-frame checkpoints use the full image; ROI input is supported only by checkpoints trained with that same crop contract.
- Image quality review uses image statistics and a user confirmation for occlusion. Thresholds are heuristic starting points, not clinically calibrated thresholds.
- A trained U-Net segmentation checkpoint can provide a trained mask. Without one, the app may show a heuristic or user-guided candidate region for visualization; that candidate is not a validated lesion boundary and does not gate or crop the classifier input.
- Explanation views may use Grad-CAM/Grad-CAM++, transformer attention, or input-gradient saliency depending on the model. These visualizations show model sensitivity and do not prove that a result is correct.
- `BCC`, `MEL`, and `SCC` may be marked “Requires Clinical Review.” This is a dataset-label grouping, not a calibrated severity score.

Model training and analysis scripts are under `ml/`. The dataset is not distributed with the source repository. The documented training workflow expects PAD-UFES-20 in `data/PAD-UFES-20/` with `metadata.csv` and `images/`; consult [`ml/training/README.md`](../ml/training/README.md) and [`deliverables/dataset_sources.md`](../deliverables/dataset_sources.md) before preparing data.

## Accounts and access

The API defines these roles: `patient`, `clinician`, `researcher`, `ml_engineer`, and `admin`. Public registration creates patient accounts. Protected API operations use bearer tokens. Case and image access is checked against the user's role and case ownership. Administrators and ML engineers can access model-management operations; audit events record sensitive actions.

| Role | Typical access |
| --- | --- |
| Patient | Own cases, uploads, analysis results, reports, notifications, and reminders. |
| Clinician | Case review and clinician dashboard workflows. |
| Researcher | Aggregate analysis and research dashboard information. |
| ML engineer | Aggregate analysis, model registry, model evaluation, and activation. |
| Admin | Account administration, operational dashboard, and model administration. |

The app supports password authentication, JWT sessions, optional Google OAuth, and optional SMTP for reset emails. Keep secrets in environment variables and use de-identified data during development. Do not commit `.env`, user images, passwords, API keys, or access tokens.

## Persistence

| Data | Storage |
| --- | --- |
| Users, case metadata, analyses, reviews, notifications, registry, audit events | SQLite for local development by default; PostgreSQL when `DATABASE_URL` is set. |
| Original and processed image files | Files under `UPLOAD_DIR`; file bytes are not stored in the relational database. |
| Model checkpoints and metrics | Files under `MODEL_DIR`; model versions reference those files. |
| Local Docker database and uploads | Named volumes `pgdata` and `uploads`. `docker compose down` keeps them; `docker compose down -v` deletes them. |

The API initializes tables and performs small compatibility migrations at startup. For production upgrades, back up the database and upload volume before changing deployments.

## Running the application

### Docker Compose

From the repository root, use the step-by-step setup in [`README.md`](../README.md). With Docker Desktop running and a local `.env` created from `.env.example`, the main commands are:

```powershell
docker compose up --build -d
docker compose ps
docker compose logs -f
```

Open `http://localhost:3000`; check API and database health at `http://localhost:8000/api/health`. Stop or remove services with `docker compose stop` or `docker compose down`. Persistent volumes remain unless `-v` is added.

### Backend and frontends

- Backend setup and local SQLite behavior are documented in [`README.md`](../README.md). The interactive API reference is served at `http://localhost:8000/docs` while the API is running.
- The React client has its own notes in [`frontend/react/README.md`](../frontend/react/README.md).
- The native Expo client setup, API URL, camera/gallery behavior, and device build notes are in [`frontend/mobile/README.md`](../frontend/mobile/README.md). The mobile client runs separately; it is not a Compose service.
- The optional Streamlit research dashboard is under `ml/dashboard/` and also runs separately from Compose.

## Configuration

The Compose setup reads variables from the ignored local `.env`. `.env.example` documents the local values.

| Variable | Purpose |
| --- | --- |
| `SECRET_KEY` | JWT signing secret. Set a unique random value outside development. |
| `DB_PASSWORD` | Local PostgreSQL password for Compose. |
| `FRONTEND_PORT`, `API_PORT`, `DB_PORT` | Host ports for the web app, API, and local database. |
| `WITH_TORCH` | Build-time switch for CPU PyTorch inference dependencies. Defaults to `1` locally; the Render template uses `0`. |
| `MAX_UPLOAD_MB`, `LOW_CONFIDENCE`, `TOKEN_MINUTES` | Upload cap and application thresholds/session duration. |
| `ADMIN_EMAIL`, `ADMIN_PASSWORD` | Optional one-time bootstrap administrator credentials. |
| `SMTP_*`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` | Optional email and Google sign-in integration. |
| `CHAT_API_BASE_URL`, `CHAT_API_KEY`, `CHAT_MODEL`, `CHAT_TIMEOUT_SECONDS` | Optional external text-assistant provider configuration. |
| `DATABASE_URL`, `UPLOAD_DIR`, `MODEL_DIR`, `BASE_URL`, `PORT` | Backend connection, file locations, public URL, and deployment port. |

Never copy real secrets from `.env` into documentation, source control, or support logs. Rotate credentials that have been exposed.

## API overview

All application endpoints use the `/api` prefix. See [`backend/API.md`](../backend/API.md) for the endpoint families and common workflows. FastAPI provides the full OpenAPI schema at `/openapi.json` and interactive docs at `/docs` on the API service.

| Route family | Purpose |
| --- | --- |
| `/api/health` | API, database, and inference readiness. |
| `/api/auth/*` | Registration, login, profile/session management, password reset, and optional Google OAuth. |
| `/api/cases/*` | Case metadata, uploads, source/processed images, and case notes. |
| `/api/analysis/*` | Taxonomy, quality checks, classification, history, comparisons, clinician review, image and report exports. |
| `/api/dashboard/*`, `/api/notifications/*`, `/api/admin/*` | Role-specific summaries, inbox, reminders, and user administration. |
| `/api/models/*` | Model registry, evaluation metadata, and model activation. |
| `/api/assistant/*` | Assistant provider status and text chat. |

## Verification and CI

Python API tests are in `backend/tests/`; ML tests are in `ml/tests/`; browser/mobile workflow tests and build instructions are documented alongside their clients. The GitHub Actions workflow runs the backend tests first, then builds the backend Docker image if tests pass. Use `docker compose ps` and `/api/health` to check a local Compose deployment.

## Deployment

- `render.yaml` defines Docker services for the API and React frontend plus managed PostgreSQL. It is a Blueprint template and still needs to be applied in Render and configured with the frontend URL and any optional integration credentials.
- The Render API template disables PyTorch by default and uses a persistent disk. To enable model inference, provision a suitable plan, place compatible checkpoints and metadata in its model directory, enable `WITH_TORCH=1`, and check memory needs.
- `infra/aws/` contains a Terraform template for AWS resources. Follow its README and inspect the plan/costs before provisioning. Creating the template does not deploy or operate AWS infrastructure.

## Known limitations

- This is a research prototype, not a validated clinical product or autonomous diagnostic system.
- PAD-UFES-20 is small, imbalanced, and not representative of all populations, devices, or capture conditions. Its results do not establish clinical performance.
- The six supported labels do not include normal skin or every skin disease.
- Candidate region proposals and quality thresholds are not validated lesion detection or clinically calibrated image-quality measurements. A trained segmentation checkpoint requires expert mask labels.
- Checkpoints and datasets are not guaranteed to be present in a fresh clone or deployment. Inference requires compatible, accessible model files.
- Deployment templates require environment-specific setup, secrets, data, storage, and operational review before use.
