# DermAI — REST API Documentation

> **Base URL (Local):** `http://127.0.0.1:8000` | **Interactive Docs:** `http://127.0.0.1:8000/docs`
> **Auth Scheme:** Bearer JWT (`HS256`, `Authorization: Bearer <token>`)

---

## 1. Health & Telemetry

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| `GET` | `/health` | Public | Liveness check (`status`, `database`, `model_loaded`, `model_version`, `inference_telemetry`). |
| `GET` | `/admin/system-health` | Admin | Detailed DB health, user/case/prediction counts, storage size, `uptime_seconds`, and live AI latency telemetry. |

---

## 2. Authentication & Profile

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| `POST` | `/auth/register` | Public | Create `patient`, `clinician`, `researcher`, or `ml_engineer` account (`admin` forbidden). |
| `POST` | `/auth/login` | Public | JSON login returning JWT `access_token` (`bcrypt` verified). |
| `POST` | `/auth/token` | Public | OAuth2 password-form login for Swagger UI. |
| `POST` | `/auth/google` | Public | Google ID token sign-in (requires `GOOGLE_CLIENT_ID`). |
| `GET` | `/auth/me` | Bearer | Current authenticated user profile. |
| `PATCH` | `/auth/profile` | Bearer | Update own `full_name` / profile metadata. |
| `POST` | `/auth/reset-password`, `/auth/quick-login` | Disabled | Permanently return `403 Forbidden` (security hardening). |

---

## 3. Cases, Uploads, IQA & Lesion Localization

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| `POST` | `/cases`, `/cases/` | Bearer | Create a new skin lesion screening case. |
| `GET` | `/cases`, `/cases/` | Bearer | List cases scoped to user ownership (patient) or all (admin). |
| `GET` | `/cases/{case_id}` | Owner / Assigned Clinician / Admin | Retrieve single case record. |
| `PATCH` | `/cases/{case_id}` | Owner / Admin | Update case `title` / `notes`. |
| `DELETE` | `/cases/{case_id}` | Owner / Admin | Delete case, associated predictions, notifications, and uploaded artifacts. |
| `POST` | `/cases/{case_id}/image` | Owner / Admin | Upload image (`JPEG/PNG/WEBP`, `<=10 MB`, `64..8192 px`), run IQA, preprocess 224×224 PNG, and run heuristic lesion localization. |
| `GET` | `/cases/{case_id}/quality` | Owner / Assigned Clinician / Admin | Detailed multi-metric IQA scores (`overall_quality`, blur, luminance, contrast, exposure). |
| `GET` | `/cases/{case_id}/localization` | Owner / Assigned Clinician / Admin | Experimental bounding box, mask/overlay/ROI filenames, and non-clinical disclaimer. |
| `GET` | `/uploads/{filename}` | Bearer (Role/Owner/Assignment) | Authenticated image delivery with path-traversal protection and researcher raw-image block (`403`). |

---

## 4. AI Inference, Multi-Run History, Reports & Notifications

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| `POST` | `/predict` | Bearer | Run `EfficientNet-B0` inference on `case_id` (`<=10 MB` image or existing upload); returns `predicted_class`, `confidence`, `class_probabilities`, `top_predictions` (top-3), `model_version`, `inference_ms`, and optional `quality_warning`. Triggers `analysis_completed`. |
| `POST` | `/ai/gradcam` | Bearer | Generate Grad-CAM attention overlay PNG (base64 data URI), `top_predictions`, `model_version`, and `target_layer`. |
| `GET` | `/cases/{case_id}/prediction` | Owner / Assigned Clinician / Admin | Latest prediction record for a case. |
| `GET` | `/cases/{case_id}/predictions` | Owner / Assigned Clinician / Admin | Full multi-run chronological prediction history for comparison. |
| `GET` | `/cases/{case_id}/report` | Owner / Assigned Clinician / Admin | Protected Case Report export (`?format=json` or `?format=csv`); logs `CASE_REPORT_GENERATED` and triggers `report_generated`. Frontend also builds client-side PDF via `jsPDF`. |
| `GET` | `/notifications` | Bearer | List user notifications (`?unread_only=false&limit=30`). Events: `analysis_completed`, `poor_image_quality`, `clinician_review_completed`, `report_generated`. |
| `PATCH` | `/notifications/{notif_id}/read` | Bearer | Mark a notification read. |
| `PATCH` | `/notifications/read-all` | Bearer | Mark all user notifications read. |

---

## 5. Role-Specific Portals

- **Clinician (`clinician` or `admin`):**
  - `GET /clinician/cases` (only assigned cases for clinicians), `GET /clinician/cases/{case_id}`, `PATCH /clinician/cases/{case_id}/review` (logs `CLINICAL_REVIEW_SUBMITTED` and notifies patient `clinician_review_completed`).
- **Researcher (`researcher` or `admin`):**
  - `GET /researcher/datasets`, `GET /researcher/padufes/images`, `GET /researcher/padufes/image/{image_id}`, `GET /researcher/cases` (`ANON-CASE-XXXXX`, raw images stripped), `POST /researcher/export`.
- **ML Engineer (`ml_engineer` or `admin`):**
  - `GET /ml/pipeline/status`, `GET /ml/experiments` (`baseline`, `mobilenet_v3`, `swin_t`, `ensemble`, `resnet50`), `GET /ml/artifacts/{artifact_name}` (authenticated PNG visualizations), `GET /ml/metrics`.
- **Administrator (`admin`):**
  - `GET /admin/analytics`, `GET /admin/stats`, `GET/POST /admin/users`, `PATCH /admin/users/{user_id}/role`, `PATCH /admin/users/{user_id}/status`, `GET /admin/audit-logs`, `GET /admin/cases`, `PATCH /admin/cases/{case_id}/assign`, `GET /admin/storage`.
