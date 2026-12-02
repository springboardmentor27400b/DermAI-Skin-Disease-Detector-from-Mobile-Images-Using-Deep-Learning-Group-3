# DermAI — Database Schema & Migration Notes

## 1. Current Implementation (SQLite + SQLAlchemy ORM)

Defined in [backend/app/models.py](file:///c:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/backend/app/models.py), [backend/app/database.py](file:///c:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/backend/app/database.py), and [backend/app/init_db.py](file:///c:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/backend/app/init_db.py).

- **Engine:** SQLite (`sqlite:///./dermai.db` locally; `sqlite:////app/data/dermai.db` in Docker).
- **Note on Mentor PDF:** The mentor PDF specifies **PostgreSQL**, whereas the current project uses **SQLite** for local/containerized development. No database migration has been executed; see Section 4 for PostgreSQL migration requirements.

---

## 2. Entity-Relationship Diagram

```mermaid
erDiagram
    USERS ||--o{ CASES : "owns (owner_id)"
    USERS ||--o{ CASES : "assigned (assigned_clinician_id)"
    USERS ||--o{ CASES : "reviews (reviewed_by_id)"
    CASES ||--o{ PREDICTIONS : "has (case_id)"
    USERS ||--o{ PREDICTIONS : "requests (user_id)"

    USERS {
        int id PK
        string email UK "NOT NULL, indexed"
        string full_name "NOT NULL"
        string hashed_password "NOT NULL (bcrypt)"
        string role "NOT NULL, default 'patient'"
        boolean is_active "NOT NULL, default true"
        datetime created_at "NOT NULL"
    }

    CASES {
        int id PK
        string title "NOT NULL"
        text notes "default ''"
        string image_filename "nullable"
        string processed_filename "nullable"
        string image_quality_status "default 'not_assessed'"
        datetime created_at "NOT NULL"
        int owner_id FK "NOT NULL -> users.id"
        int assigned_clinician_id FK "nullable, indexed -> users.id"
        string clinical_status "NOT NULL, default 'pending_review'"
        text clinician_notes "nullable"
        int reviewed_by_id FK "nullable -> users.id"
        datetime reviewed_at "nullable"
    }

    PREDICTIONS {
        int id PK
        int case_id FK "NOT NULL, indexed -> cases.id"
        int user_id FK "NOT NULL, indexed -> users.id"
        string model_name "NOT NULL, default 'EfficientNet-B0'"
        string predicted_class "NOT NULL"
        float confidence "NOT NULL"
        json class_probabilities "NOT NULL"
        datetime created_at "NOT NULL"
    }

    AUDIT_LOGS {
        int id PK
        datetime timestamp "NOT NULL, indexed"
        int user_id "nullable (no FK constraint)"
        string user_email "nullable"
        string role "nullable"
        string action "NOT NULL, indexed"
        text details "default ''"
        string ip_address "nullable"
    }
```

---

## 3. Table Specifications & Constraints

### `users`
- `id`: `Integer`, Primary Key, indexed
- `email`: `String(255)`, Unique, indexed, `NOT NULL`
- `full_name`: `String(120)`, `NOT NULL`
- `hashed_password`: `String(255)`, `NOT NULL`
- `role`: `String(30)`, `NOT NULL`, default `"patient"` (valid roles: `patient`, `clinician`, `researcher`, `ml_engineer`, `admin`)
- `is_active`: `Boolean`, `NOT NULL`, default `True`
- `created_at`: `DateTime`, `NOT NULL`, default `datetime.utcnow`

### `cases`
- `id`: `Integer`, Primary Key, indexed
- `title`: `String(160)`, `NOT NULL`
- `notes`: `Text`, default `""`
- `image_filename`: `String(255)`, nullable
- `processed_filename`: `String(255)`, nullable
- `image_quality_status`: `String(40)`, default `"not_assessed"`
- `created_at`: `DateTime`, `NOT NULL`, default `datetime.utcnow`
- `owner_id`: `Integer`, Foreign Key -> `users.id`, `NOT NULL` (enforces patient ownership)
- `assigned_clinician_id`: `Integer`, Foreign Key -> `users.id`, nullable, indexed (`ix_cases_assigned_clinician_id`) — enforces clinician case assignment (`NULL` = unassigned)
- `clinical_status`: `String(50)`, `NOT NULL`, default `"pending_review"`
- `clinician_notes`: `Text`, nullable
- `reviewed_by_id`: `Integer`, Foreign Key -> `users.id`, nullable (tracks clinical review attribution separately from assignment)
- `reviewed_at`: `DateTime`, nullable

> **SQLite Foreign Key Enforcement:** `backend/app/database.py` enables `PRAGMA foreign_keys=ON` on every SQLite connection, and `init_db.py` executes an idempotent `ALTER TABLE cases ADD COLUMN assigned_clinician_id INTEGER REFERENCES users(id)` + index creation without altering existing records.

### `predictions`
- `id`: `Integer`, Primary Key, indexed
- `case_id`: `Integer`, Foreign Key -> `cases.id`, `NOT NULL`, indexed
- `user_id`: `Integer`, Foreign Key -> `users.id`, `NOT NULL`, indexed
- `model_name`: `String(100)`, `NOT NULL`, default `"EfficientNet-B0"`
- `predicted_class`: `String(20)`, `NOT NULL`
- `confidence`: `Float`, `NOT NULL`
- `class_probabilities`: `JSON`, `NOT NULL`
- `created_at`: `DateTime`, `NOT NULL`, default `datetime.utcnow`

### `audit_logs`
- `id`: `Integer`, Primary Key, indexed
- `timestamp`: `DateTime`, `NOT NULL`, indexed
- `user_id`: `Integer`, nullable (stored without FK so logs persist even if a user record is absent)
- `user_email`: `String(255)`, nullable
- `role`: `String(30)`, nullable
- `action`: `String(100)`, `NOT NULL`, indexed
- `details`: `Text`, default `""`
- `ip_address`: `String(60)`, nullable

---

## 4. SQLite vs. PostgreSQL Migration Requirements

1. **Driver & Connection:** Add `psycopg2-binary` (or `psycopg[binary]`) to `backend/requirements.txt` and configure `DATABASE_URL=postgresql+psycopg2://...` (removing SQLite-only `check_same_thread` connect args, already guarded in `database.py`).
2. **Schema Migrations:** Replace SQLite `PRAGMA table_info(...)` checks in `backend/app/init_db.py` with **Alembic** migrations or PostgreSQL `information_schema.columns` inspection.
3. **JSON & Boolean Types:** `class_probabilities` (`JSON` -> `JSONB` recommended in PostgreSQL) and `is_active` (`BOOLEAN` -> `TRUE/FALSE` instead of `1/0` in raw SQL `ALTER TABLE`).
4. **Foreign Key Enforcement:** SQLite does not enforce `FOREIGN KEY` constraints unless `PRAGMA foreign_keys=ON` is set per connection; PostgreSQL enforces all FKs strictly by default.
5. **Data Migration:** Export existing `users`, `cases`, `predictions`, and `audit_logs` from SQLite and reset PostgreSQL sequences (`setval`) after import.
