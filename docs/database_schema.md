# DermAI: Database Schema & Relational Data Model Specification

> **Academic Project Reference**: B.Tech CSE Internship Project  
> **Topic**: Skin Disease Detector from Mobile Images Using Deep Learning  
> **Document Status**: Milestone 1 Specification (Initial Draft)

---

## 1. Relational Entity-Relationship (ER) Overview

The DermAI persistence tier is designed to track clinical consultations, ensure full auditability of uploaded mobile images, and archive all deep-learning model inferences. 

The schema is organized around four core entities:
1. `users`: System users (researchers, student evaluators, clinical observers, or guest accounts).
2. `cases`: Consultations or tracking sessions grouping one or more images under anonymized patient metadata.
3. `uploaded_images`: Metadata for raw photographs uploaded to the platform (stored securely in file storage, referenced by path).
4. `predictions`: Detailed inference results, class probabilities, confidence scores, and Grad-CAM artifact references.

```mermaid
erDiagram
    USERS ||--o{ CASES : "creates / manages"
    CASES ||--|{ UPLOADED_IMAGES : "contains"
    UPLOADED_IMAGES ||--o{ PREDICTIONS : "evaluated by"

    USERS {
        uuid id PK "Primary Key (UUIDv4)"
        varchar username UK "Unique username"
        varchar email UK "User email address"
        varchar password_hash "Argon2 / bcrypt password hash"
        varchar full_name "Full name or researcher ID"
        varchar role "Role: admin / researcher / student / guest"
        boolean is_active "Account status flag"
        datetime created_at "Account creation timestamp"
        datetime updated_at "Profile last update timestamp"
    }

    CASES {
        uuid id PK "Primary Key (UUIDv4)"
        uuid user_id FK "References users(id) [Nullable for guest cases]"
        varchar case_reference UK "Human-friendly reference code (e.g. CAS-2026-001)"
        varchar patient_identifier "Anonymized token (e.g. PAT-9821), NO PII"
        integer patient_age "Reported age in years [Optional]"
        varchar patient_gender "Biological sex (male / female / other / unknown)"
        varchar anatomical_site "Lesion location (e.g., face, neck, back, arm)"
        varchar clinical_notes "Observer notes or symptoms"
        varchar status "Case status: pending / processed / archived"
        datetime created_at "Case inception timestamp"
        datetime updated_at "Case modification timestamp"
    }

    UPLOADED_IMAGES {
        uuid id PK "Primary Key (UUIDv4)"
        uuid case_id FK "References cases(id)"
        varchar file_path "Relative filesystem path or storage URI"
        varchar original_filename "Sanitized original upload name"
        varchar file_hash "SHA-256 cryptographic hash for deduplication"
        varchar mime_type "e.g. image/jpeg, image/png"
        bigint file_size_bytes "File size in bytes"
        integer image_width "Pixel width"
        integer image_height "Pixel height"
        varchar capture_device "Device info stripped of identifiers"
        boolean exif_stripped "Flag confirming EXIF/GPS removal"
        datetime uploaded_at "Timestamp of upload"
    }

    PREDICTIONS {
        uuid id PK "Primary Key (UUIDv4)"
        uuid image_id FK "References uploaded_images(id)"
        varchar model_name "Architecture name (e.g. EfficientNet-B0)"
        varchar model_version "Trained model checkpoint tag (e.g. v1.0.0)"
        varchar predicted_class "Top predicted class code (BCC/SCC/MEL/ACK/NEV/SEK)"
        numeric confidence_score "Top-1 confidence probability (0.0000 to 1.0000)"
        jsonb class_probabilities "Full 6-class probability distribution JSON"
        varchar gradcam_image_path "Path to generated Grad-CAM heatmap overlay"
        integer inference_time_ms "Inference duration in milliseconds"
        boolean reviewed_by_clinician "Flag indicating expert review"
        varchar clinician_feedback "Agreement/disagreement notes"
        datetime created_at "Inference timestamp"
    }
```

---

## 2. Detailed Table Specifications

### 2.1 Table: `users`
Stores credentials and role privileges for researchers, interns, and supervisors interacting with the system.

| Column | Data Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY`, Default `gen_random_uuid()` | Unique user identifier. |
| `username` | `VARCHAR(50)` | `NOT NULL`, `UNIQUE` | User login handle. |
| `email` | `VARCHAR(255)` | `NOT NULL`, `UNIQUE` | Contact email address. |
| `password_hash` | `VARCHAR(255)` | `NOT NULL` | One-way salted hash (bcrypt/argon2). |
| `full_name` | `VARCHAR(100)` | `NULLABLE` | Optional display name. |
| `role` | `VARCHAR(30)` | `NOT NULL`, Default `'student'` | Access role (`admin`, `researcher`, `student`, `guest`). |
| `is_active` | `BOOLEAN` | `NOT NULL`, Default `TRUE` | Account active toggle. |
| `created_at` | `TIMESTAMP WITH TIME ZONE` | `NOT NULL`, Default `NOW()` | Record creation timestamp. |
| `updated_at` | `TIMESTAMP WITH TIME ZONE` | `NOT NULL`, Default `NOW()` | Last modification timestamp. |

---

### 2.2 Table: `cases`
Represents an individual clinical inquiry or consultation session. Anonymizes patient information to comply with health data standards.

| Column | Data Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY`, Default `gen_random_uuid()` | Unique case identifier. |
| `user_id` | `UUID` | `FOREIGN KEY (users.id)`, `NULLABLE` | Creator/owner of the case. |
| `case_reference` | `VARCHAR(64)` | `NOT NULL`, `UNIQUE` | Human-readable tracking code (e.g., `DERM-2026-X01`). |
| `patient_identifier` | `VARCHAR(64)` | `NULLABLE` | Pseudonymized token; strictly **no** personal names or IDs. |
| `patient_age` | `INTEGER` | `NULLABLE`, `CHECK (patient_age >= 0 AND patient_age <= 125)` | Patient age (useful for demographic risk profiling). |
| `patient_gender` | `VARCHAR(20)` | `NULLABLE` | Biological sex (`male`, `female`, `other`, `unknown`). |
| `anatomical_site` | `VARCHAR(50)` | `NULLABLE` | Anatomical location (e.g. `face`, `torso`, `arm`, `leg`). |
| `clinical_notes` | `TEXT` | `NULLABLE` | Subjective observations (e.g., itching, bleeding, evolution). |
| `status` | `VARCHAR(30)` | `NOT NULL`, Default `'pending'` | Current state (`pending`, `analyzed`, `archived`). |
| `created_at` | `TIMESTAMP WITH TIME ZONE` | `NOT NULL`, Default `NOW()` | Timestamp when the case was initiated. |
| `updated_at` | `TIMESTAMP WITH TIME ZONE` | `NOT NULL`, Default `NOW()` | Timestamp of last update. |

---

### 2.3 Table: `uploaded_images`
Maintains an immutable record of raw image files uploaded to the platform.

| Column | Data Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY`, Default `gen_random_uuid()` | Unique image record identifier. |
| `case_id` | `UUID` | `FOREIGN KEY (cases.id) ON DELETE CASCADE` | Associated case. |
| `file_path` | `VARCHAR(512)` | `NOT NULL` | Local filesystem path or object store key. |
| `original_filename` | `VARCHAR(255)` | `NOT NULL` | Sanitized upload filename. |
| `file_hash` | `VARCHAR(64)` | `NOT NULL` | SHA-256 hash to detect duplicate uploads. |
| `mime_type` | `VARCHAR(50)` | `NOT NULL` | Media type (`image/jpeg`, `image/png`, `image/webp`). |
| `file_size_bytes` | `BIGINT` | `NOT NULL` | Storage size in bytes. |
| `image_width` | `INTEGER` | `NOT NULL` | Original pixel width. |
| `image_height` | `INTEGER` | `NOT NULL` | Original pixel height. |
| `capture_device` | `VARCHAR(100)` | `NULLABLE` | General phone model description (if provided). |
| `exif_stripped` | `BOOLEAN` | `NOT NULL`, Default `FALSE` | Set to `TRUE` once metadata/GPS is purged. |
| `uploaded_at` | `TIMESTAMP WITH TIME ZONE` | `NOT NULL`, Default `NOW()` | Ingestion timestamp. |

---

### 2.4 Table: `predictions`
Persists the inference output generated by the deep learning pipeline, enabling historical review and model auditing.

| Column | Data Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | `PRIMARY KEY`, Default `gen_random_uuid()` | Unique prediction identifier. |
| `image_id` | `UUID` | `FOREIGN KEY (uploaded_images.id) ON DELETE CASCADE` | Image evaluated. |
| `model_name` | `VARCHAR(100)` | `NOT NULL` | Model architecture (e.g., `EfficientNet-B0`). |
| `model_version` | `VARCHAR(50)` | `NOT NULL` | Training checkpoint version (e.g., `v1.0-padufes`). |
| `predicted_class` | `VARCHAR(10)` | `NOT NULL` | Top predicted class (`BCC`, `SCC`, `MEL`, `ACK`, `NEV`, `SEK`). |
| `confidence_score` | `NUMERIC(6, 4)` | `NOT NULL`, `CHECK (confidence_score BETWEEN 0.0 AND 1.0)` | Probability of top class (e.g., `0.8745`). |
| `class_probabilities` | `JSONB` / `TEXT` | `NOT NULL` | Key-value dictionary of all 6 class probabilities. |
| `gradcam_image_path` | `VARCHAR(512)` | `NULLABLE` | Relative path to saved Grad-CAM visual heatmap overlay. |
| `inference_time_ms` | `INTEGER` | `NOT NULL` | Total forward-pass latency in milliseconds. |
| `reviewed_by_clinician`| `BOOLEAN` | `NOT NULL`, Default `FALSE` | Decision support feedback flag. |
| `clinician_feedback` | `TEXT` | `NULLABLE` | Free-form notes from human medical review. |
| `created_at` | `TIMESTAMP WITH TIME ZONE` | `NOT NULL`, Default `NOW()` | Timestamp of prediction generation. |

---

## 3. Class Probabilities JSON Format

The `class_probabilities` column in `predictions` stores the complete probability distribution across all six reported lesion classes. This enables the frontend to render complete confidence bar charts:

```json
{
  "BCC": 0.8124,
  "SCC": 0.0842,
  "MEL": 0.0415,
  "ACK": 0.0381,
  "NEV": 0.0152,
  "SEK": 0.0086
}
```

---

## 4. Privacy, Security, and Compliance Measures

1. **Strict De-Identification**: No Patient Health Information (PHI) such as full names, social security/national identity numbers, or residential addresses are stored in this schema.
2. **Cryptographic Deduplication**: The `file_hash` attribute allows the system to identify if the same file is submitted multiple times, preventing redundant inference compute.
3. **Automated EXIF Sanitization**: Images uploaded to the backend will be rewritten to strip camera serial numbers, GPS geolocation tags, and date/time metadata. The `exif_stripped` column tracks compliance.
4. **Cascade Integrity**: Foreign key constraints ensure that deleting a test case cleanly removes associated images and predictions without leaving orphan records.

---

## 5. Migration & Implementation Strategy

- **Development Environment**: The schema will initially be implemented in Python using **SQLAlchemy 2.0** ORM models connected to a local **SQLite** database (`backend/dermai.db`).
- **Migration Tooling**: Database schema changes and versioning will be managed using **Alembic**, providing reproducible up/down migration scripts.
- **Production Readiness**: The models will use standard PostgreSQL-compatible types (`UUID`, `TIMESTAMP WITH TIME ZONE`, `JSONB`) so the system can transition to a hosted PostgreSQL instance without code refactoring.
