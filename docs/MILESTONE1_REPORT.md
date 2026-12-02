# DermAI — Milestone 1 Progress & Audit Report

## 1. Project Objective & Scope
DermAI is a **research, screening, and clinical decision-support prototype** for skin lesion image analysis using deep learning. It is **not** an autonomous medical diagnosis system.

Milestone 1 (Weeks 1 & 2) covers:
1. Project initialization and multi-role workflow definition
2. PAD-UFES-20 dataset verification (6 classes: `ACK`, `BCC`, `MEL`, `NEV`, `SCC`, `SEK`)
3. Exploratory Data Analysis (EDA) and patient-level dataset splitting verification
4. System architecture, database schema, and UI wireframe documentation
5. Full-stack React + FastAPI + SQLite setup and Docker containerization
6. JWT authentication, 5-role RBAC, case CRUD, image upload validation, and initial 224×224 preprocessing

---

## 2. Dataset & EDA Summary (PAD-UFES-20)
- **Metadata:** `2,298` records, `26` columns, `2,298` unique `img_id`, `1,373` unique `patient_id`, `0` invalid labels.
- **Class Distribution:** `BCC` (`845`, `36.77%`), `ACK` (`730`, `31.77%`), `NEV` (`244`, `10.62%`), `SEK` (`235`, `10.23%`), `SCC` (`192`, `8.36%`), `MEL` (`52`, `2.26%`). Imbalance ratio: `16.25:1`.
- **Image Quality:** `2,298 / 2,298` PNG images readable (`0` missing, `0` corrupted); resolutions `147×147` to `3474×3476` (median `779.5×779.5`).
- **Patient-Level Splits:** `train=1640` (`978` patients), `val=329` (`198` patients), `test=329` (`197` patients). Zero patient overlap and zero image overlap across all split pairs.
- **Safety Fix Applied:** Removed the unsafe image-level random split fallback in `analysis/eda_and_preprocessing.py`; missing, null, or blank `patient_id` values now raise `ValueError`.

---

## 3. System, Database & Preprocessing Design
- **Backend:** FastAPI + SQLAlchemy ORM + SQLite (`dermai.db`), with PostgreSQL migration requirements documented in `docs/DATABASE_SCHEMA.md`.
- **Authentication & RBAC:** `HS256` JWT + `bcrypt` (cost 12) across 5 roles (`patient`, `clinician`, `researcher`, `ml_engineer`, `admin`). Public `admin` registration is blocked; disabled `quick-login` and `reset-password` endpoints remain locked (`403`); Google OAuth (`/auth/google`) validates tokens when configured and rejects mock tokens (`403`).
- **Clinician Case Assignment & Authorization:** `cases.assigned_clinician_id` (nullable FK -> `users.id`, indexed, with `PRAGMA foreign_keys=ON`) is managed exclusively by administrators via `PATCH /admin/cases/{case_id}/assign` and the Administrator Dashboard. Clinicians can only list, view, review, and retrieve images/predictions for their assigned cases in both development and production modes; `reviewed_by_id` remains separate for review attribution.
- **Researcher Privacy:** `/researcher/cases` omits `raw_image_url` and all PII (`owner_name`, `owner_email`, `notes`), exposing only `ANON-CASE-XXXXX` records and preprocessed image references.
- **Case & Image Upload:** Supports `POST /cases`, `GET /cases`, `GET /cases/{id}`, `PATCH /cases/{id}` (newly added), `DELETE /cases/{id}`, `POST /cases/{id}/image`, and authenticated `GET /uploads/{filename}`. Validates MIME type, actual Pillow format (`JPEG/PNG/WEBP`), resolution (`64×64` to `8192×8192`), decompression bombs, and cleans up temporary files on failure.
- **Preprocessing Distinction:**
  - *Display preprocessing (`process_and_save_image`):* EXIF transpose -> RGB -> Lanczos aspect-ratio-preserving thumbnail -> 224×224 white-canvas padding (`*_preprocessed.png`).
  - *Model preprocessing (`train.py`, `ai_model.py`, `gradcam.py`):* EXIF transpose -> RGB -> `transforms.Resize((224, 224))` -> ImageNet normalization. Kept consistent across training, evaluation, live prediction, and Grad-CAM.

---

## 4. Known Limitations
- SQLite is used instead of PostgreSQL (migration plan documented; not migrated yet).
- Clinician endpoints currently list all patient cases rather than per-clinician assigned cohorts; researcher endpoints expose `raw_image_url` in metadata even though `/uploads/{filename}` blocks raw image access for researchers.
- Dataset redistribution licensing is unverified; raw dataset files remain excluded from Git.
