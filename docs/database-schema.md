# DermAI — PostgreSQL Database Schema Specification

**Database Engine**: PostgreSQL 17  
**Database Name**: `dermai_db`  
**ORM Framework**: SQLAlchemy 2.0+ Declarative Mapping  
**Connection Driver**: `psycopg` (psycopg 3) with connection pooling (`pool_pre_ping=True`)

---

## 1. Entity Relationship (ER) Diagram

```mermaid
erDiagram
    skin_cases ||--o{ case_images : "contains"
    skin_cases ||--o{ prediction_results : "yields"
    case_images ||--o{ prediction_results : "analyzed_by"

    skin_cases {
        int id PK
        varchar(64) case_code UK
        float patient_age
        varchar(16) patient_sex
        varchar(64) anatomical_site
        text clinical_notes
        varchar(32) status
        timestamptz created_at
        timestamptz updated_at
    }

    case_images {
        int id PK
        int case_id FK
        varchar(255) filename UK
        varchar(512) relative_storage_path
        varchar(255) original_filename
        int file_size_bytes
        varchar(64) mime_type
        int image_width
        int image_height
        int channels
        boolean is_preprocessed
        timestamptz created_at
    }

    prediction_results {
        int id PK
        int case_id FK
        int image_id FK
        varchar(128) model_name
        varchar(32) model_version
        varchar(32) status
        varchar(64) predicted_class
        float confidence_score
        json class_probabilities
        text disclaimer
        timestamptz created_at
    }
```

---

## 2. Table Specifications

### A. Table: `skin_cases`
Stores screening consultations and patient demographic context.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | `PRIMARY KEY`, `AUTO_INCREMENT` | Internal synthetic primary key |
| `case_code` | `VARCHAR(64)` | `UNIQUE`, `NOT NULL`, `INDEX` | Human-readable identifier (e.g. `DERM-8C2A1E9F`) |
| `patient_age` | `FLOAT` | `NULLABLE` | Patient age at consultation (0 to 125) |
| `patient_sex` | `VARCHAR(16)` | `DEFAULT 'unknown'` | Biological sex (`male`, `female`, `unknown`) |
| `anatomical_site`| `VARCHAR(64)` | `NULLABLE` | Body site of lesion (e.g. `back`, `face`, `lower extremity`) |
| `clinical_notes` | `TEXT` | `NULLABLE` | Optional clinical observations or symptoms |
| `status` | `VARCHAR(32)` | `DEFAULT 'submitted'`, `INDEX`| Workflow state (`submitted`, `image_uploaded`, `ready_for_analysis`) |
| `created_at` | `TIMESTAMPTZ` | `DEFAULT now()`, `NOT NULL` | Record insertion timestamp |
| `updated_at` | `TIMESTAMPTZ` | `DEFAULT now()`, `NOT NULL` | Last record update timestamp |

### B. Table: `case_images`
Maintains verified lesion image file references and physical image properties.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | `PRIMARY KEY`, `AUTO_INCREMENT` | Internal primary key |
| `case_id` | `INTEGER` | `FOREIGN KEY (skin_cases.id)`, `CASCADE` | Owning case identifier |
| `filename` | `VARCHAR(255)`| `UNIQUE`, `NOT NULL`, `INDEX` | Collision-resistant UUID filename |
| `relative_storage_path` | `VARCHAR(512)`| `NOT NULL` | Storage path relative to project root (`uploads/...`) |
| `original_filename` | `VARCHAR(255)`| `NOT NULL` | Filename provided by user during upload |
| `file_size_bytes` | `INTEGER` | `NOT NULL` | Exact byte length of image file |
| `mime_type` | `VARCHAR(64)` | `NOT NULL` | Standardized MIME type (`image/jpeg`, `image/png`) |
| `image_width` | `INTEGER` | `NOT NULL` | Pixel width verified by PIL |
| `image_height` | `INTEGER` | `NOT NULL` | Pixel height verified by PIL |
| `channels` | `INTEGER` | `DEFAULT 3`, `NOT NULL` | Color channels (standard 3 for RGB) |
| `is_preprocessed` | `BOOLEAN` | `DEFAULT FALSE`, `NOT NULL` | True once 224×224 normalized tensor is produced |
| `created_at` | `TIMESTAMPTZ` | `DEFAULT now()`, `NOT NULL` | Ingestion timestamp |

### C. Table: `prediction_results`
Logs model inferences and pipeline analysis status with mandatory research disclaimers.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | `PRIMARY KEY`, `AUTO_INCREMENT` | Internal primary key |
| `case_id` | `INTEGER` | `FOREIGN KEY (skin_cases.id)`, `CASCADE` | Linked case |
| `image_id` | `INTEGER` | `FOREIGN KEY (case_images.id)`, `CASCADE` | Linked image |
| `model_name` | `VARCHAR(128)`| `DEFAULT 'MobileNetV3-Small-Baseline'` | Model architecture identifier |
| `model_version` | `VARCHAR(32)` | `DEFAULT 'v1.0-milestone1'` | Model checkpoint / iteration tag |
| `status` | `VARCHAR(32)` | `DEFAULT 'inference_pending'`, `INDEX` | Processing status |
| `predicted_class` | `VARCHAR(64)` | `NULLABLE` | Predicted diagnostic class code (`nv`, `mel`, etc.) |
| `confidence_score`| `FLOAT` | `NULLABLE` | Softmax probability score $[0.0, 1.0]$ |
| `class_probabilities` | `JSON` | `NULLABLE` | Full probability distribution across all 7 classes |
| `disclaimer` | `TEXT` | `NOT NULL` | Educational research disclaimer banner |
| `created_at` | `TIMESTAMPTZ` | `DEFAULT now()`, `NOT NULL` | Analysis timestamp |

---

## 3. Schema Lifecycle & Migration Guidelines

- **Local Development**: Schema is automatically created safely using `Base.metadata.create_all(bind=engine)`. It creates non-existent tables without modifying or dropping existing tables or data.
- **Production Migration Note**: In enterprise and production environments, database changes should always be applied via **Alembic** migration scripts (`alembic revision --autogenerate` and `alembic upgrade head`) to support schema rollbacks and version-controlled DDL alterations.
