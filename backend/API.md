# DermAI API Reference

The API is provided by FastAPI under the `/api` prefix. When the backend is running, `GET /docs` serves Swagger UI and `/openapi.json` serves the generated OpenAPI document. Unless noted otherwise, protected routes require `Authorization: Bearer <access-token>`.

The endpoints below summarize route families. Request schemas and response fields are defined by the running OpenAPI document and the route implementations under `backend/app/routers/`.

## Health

| Method | Path | Access | Purpose |
| --- | --- | --- | --- |
| GET | `/api/health` | Public | Returns API status, database status, model version, demo state, and whether inference is available. Returns HTTP 503 when the database is unavailable. |

## Authentication: `/api/auth`

| Method | Path | Access | Purpose |
| --- | --- | --- | --- |
| GET | `/bootstrap/status` | Public | Check whether first-admin bootstrap is available. |
| POST | `/bootstrap` | Public, one-time | Create the initial admin when bootstrap conditions permit. |
| POST | `/register` | Public | Register a patient account. |
| POST | `/login` | Public | Authenticate and issue session tokens. |
| GET / PATCH | `/me` | Authenticated | Read or update the current profile. |
| POST | `/password` | Authenticated | Change the current password. |
| POST | `/logout` | Authenticated | Revoke the current session token version. |
| POST | `/refresh` | Authenticated | Refresh an access token. |
| POST | `/forgot-password`, `/reset-password` | Public | Request and complete password reset, using configured mail when available. |
| GET | `/providers` | Public | List enabled sign-in providers. |
| GET | `/google/login`, `/google/callback` | Public | Optional Google OAuth flow when credentials are configured. |

## Cases: `/api/cases`

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/upload` | Upload a case image and associated metadata. Requires the appropriate patient or clinician role. |
| POST / GET | `/` | Create a case or list cases visible to the current role. |
| GET | `/patients` | List patient choices for authorized clinician workflows. |
| GET / PATCH | `/{case_id}` | Read or update a case subject to role and ownership checks. |
| GET | `/{case_id}/images/{image_id}` | Retrieve a stored source image after access checks. |
| GET | `/{case_id}/images/{image_id}/processed` | Retrieve the processed preview. |
| GET | `/{case_id}/images/{image_id}/tensor` | Retrieve preprocessing tensor data for authorized workflows. |
| PATCH | `/{case_id}/notes` | Update case notes. |

## Analysis: `/api/analysis`

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/taxonomy` | List supported lesion labels and their descriptions. |
| POST | `/quality-check` | Validate and assess an image before analysis. This step does not store the image or run classification. |
| POST | `/` | Run model inference for an accepted image and create an analysis record. Returns HTTP 503 if no compatible classifier checkpoint is loaded. |
| GET | `/` | List analyses visible to the current role. |
| GET | `/compare` | Compare accessible analysis results. |
| GET | `/{analysis_id}` | Read an analysis and its result details. |
| PATCH | `/{analysis_id}/review` | Record a clinician's review. |
| GET | `/{analysis_id}/image` | Retrieve the analysis image, subject to access checks. |
| GET | `/{analysis_id}/report.{fmt}` | Export the report as `pdf`, `csv`, or `json`. |

`POST /api/analysis/quality-check` accepts multipart image upload and optional visual-review/ROI fields. `POST /api/analysis` accepts an image plus case metadata and the user's occlusion confirmation. A `Poor` quality result must be recaptured before analysis. The classifier only supports labels defined by its checkpoint; the current PAD-UFES-20 label set does not include a normal-skin class.

## Dashboards and notifications

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/dashboard/me` | Current user's dashboard summary. |
| GET | `/api/dashboard/clinician` | Clinician case and review summary. |
| GET | `/api/dashboard/admin` | Admin operational summary. |
| GET | `/api/notifications` | List current user's notifications. |
| POST | `/api/notifications/read` | Mark notifications as read. |
| POST | `/api/notifications/reminders` | Create a user follow-up reminder. |
| GET | `/api/admin/users` | Admin user listing. |
| PATCH | `/api/admin/users/{user_id}` | Admin account management. |

## Model registry: `/api/models`

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | List registered model versions. |
| GET | `/{model_id}/evaluation` | Read model evaluation metadata. |
| POST | `/` | Register a compatible model in the configured model directory. |
| POST | `/{model_id}/activate` | Activate a validated model version. |

Model-management routes are restricted to authorized admin and ML-engineer roles. Checkpoint paths must remain inside the configured model directory.

## Assistant: `/api/assistant`

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/status` | Report whether the optional text-assistant provider is configured. |
| POST | `/chat` | Send a text-only assistant request. The mobile app does not upload images to chat. |

## Common errors

| Status | Meaning |
| --- | --- |
| 401 | Missing, expired, or invalid authentication token. |
| 403 | The role is not allowed to perform the operation. |
| 404 | The requested case, image, or analysis is unavailable to the current user. |
| 413 | Upload exceeds the configured image-size limit. |
| 415 / 422 | Unsupported image type, invalid image, malformed input, or failed quality/confirmation requirement. |
| 503 | Database unavailable or no compatible trained checkpoint available for inference. |
