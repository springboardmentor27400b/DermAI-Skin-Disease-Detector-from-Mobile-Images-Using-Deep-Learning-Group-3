# DermAI — System Architecture

> **Medical Safety Disclaimer:** DermAI is a research, screening, and clinical decision-support prototype. It is **not** an autonomous medical diagnosis system.

---

## 1. High-Level System Architecture

DermAI follows a containerized client-server architecture with a React/Vite SPA frontend, a FastAPI REST backend, SQLite persistence (configurable via `DATABASE_URL`), local filesystem image storage, and PyTorch EfficientNet-B0 + Grad-CAM inference.

```mermaid
flowchart TB
    subgraph Client["Client Layer (Browser / Mobile)"]
        UI["React 18 + Vite SPA (port 8080 / 5173)"]
        P1["Patient Portal (/patient/*)"]
        P2["Clinician Portal (/clinician/*)"]
        P3["Researcher Portal (/researcher/*)"]
        P4["ML Engineer Portal (/ml-engineer/*)"]
        P5["Administrator Portal (/admin/*)"]
        UI --> P1 & P2 & P3 & P4 & P5
    end

    subgraph Proxy["Nginx / API Gateway (dermai-frontend)"]
        NGX["Static Assets + /api Proxy"]
    end

    subgraph Backend["FastAPI Backend (dermai-backend, port 8000)"]
        AUTH["Auth & RBAC (JWT HS256, bcrypt, 5 Roles)"]
        CASES["Case Management (/cases)"]
        UPLOAD["Image Validation & Display Preprocessing\n(64..8192px, EXIF, RGB, 224x224 Lanczos Pad)"]
        AI["AI Inference (/predict)\nEfficientNet-B0 v1.0.0 (Top-3 + Latency Telemetry)"]
        GCAM["Explainability (/ai/gradcam)\nGrad-CAM Overlay (features[-1])"]
        PORTALS["Clinician / Researcher / ML / Admin APIs\n(Includes Swin-T & Soft Ensemble Registry)"]
        REPORT["Protected Reports, History & Notifications\n(JSON/CSV/PDF + 4 Notification Events)"]
    end

    subgraph Storage["Persistence & Model Artifacts"]
        DB[("SQLite Database\n(dermai.db: users, cases, predictions,\naudit_logs, notifications)")]
        FS["Authenticated Upload Storage\n(/app/backend/uploads)"]
        CKPT["Model Checkpoints & Evaluation Artifacts\n(efficientnet_b0_best.pth + M2/M3 PNG/JSON)"]
        PAD["PAD-UFES-20 Dataset\n(Read-Only Mount)"]
    end

    Client --> NGX --> Backend
    AUTH --> DB
    CASES --> DB
    UPLOAD --> FS
    AI --> CKPT
    AI --> DB
    GCAM --> CKPT
    PORTALS --> DB
    PORTALS --> PAD
    FS -. "GET /uploads/{filename}\n(JWT + Role/Owner Check)" .-> Client
```

---

## 2. Application Workflow

```mermaid
flowchart LR
    A["1. Landing & Role Portal (/login)"] --> B["2. Register / Login\n(JWT + bcrypt)"]
    B --> C{"Verified Role"}

    C -->|patient| D["Create Case (POST /cases)"]
    D --> E["Upload Image (POST /cases/{id}/image)\nMIME + Pillow + 64..8192px + EXIF + 224x224 Pad"]
    E --> F["Run AI Prediction (POST /predict)\nEfficientNet-B0 -> 6 Class Probabilities"]
    F --> G["Generate Grad-CAM (POST /ai/gradcam)\nVisual Attention Overlay"]
    G --> H["View History & Export Report"]

    C -->|clinician| I["Assigned Cases Only\n(GET /clinician/cases, /uploads, /prediction)"]
    I --> J["Submit Clinical Notes & Status\n(PATCH /clinician/cases/{id}/review)"]

    C -->|researcher| K["De-identified Cohort & PAD-UFES-20\n(GET /researcher/cases, /researcher/datasets)"]
    K --> L["Audited Export (POST /researcher/export)"]

    C -->|ml_engineer| M["Pipeline Telemetry & Model Metrics\n(/ml/pipeline/status, /ml/experiments, /ml/metrics)"]

    C -->|admin| N["User/Role Governance, Case Assignment & Audit Logs\n(/admin/users, /admin/cases/{id}/assign, /admin/audit-logs)"]
```

---

## 3. Component Responsibilities

| Component | Implementation | Key Details |
|---|---|---|
| **Frontend SPA** | `frontend/src/` (React 18, Vite, React Router v7) | Five dedicated role portals, `RequireRole` route guard, `SecureImage` authenticated image loader, jsPDF/ExcelJS exports. |
| **Backend API** | `backend/app/main.py` (FastAPI + Uvicorn) | REST endpoints for auth, cases, uploads, clinical review, de-identified research, ML telemetry, admin governance, prediction, and Grad-CAM. |
| **Authentication & RBAC** | `backend/app/security.py`, `main.py` | `HS256` JWT tokens (`ACCESS_TOKEN_EXPIRE_MINUTES=60`), `bcrypt` (cost 12), `5` roles (`patient`, `clinician`, `researcher`, `ml_engineer`, `admin`). Public `/auth/register` blocks `admin`. |
| **Database** | `backend/app/database.py`, `models.py`, `init_db.py` | SQLAlchemy ORM over SQLite (`dermai.db`), auto-migration on startup, demo seeding in development mode. |
| **Image Storage** | `UPLOAD_DIR` + `GET /uploads/{filename}` | UUID-named original and preprocessed PNG files; never exposed via unauthenticated static serving. |
| **Display Preprocessing** | `process_and_save_image` in `main.py` | Validates size (`<=10 MB`), Pillow format (`JPEG/PNG/WEBP`), resolution (`64×64` to `8192×8192`), EXIF transpose, RGB, Lanczos aspect-preserving resize + 224×224 white padding. |
| **AI Inference & Grad-CAM** | `backend/app/ai_model.py`, `gradcam.py` | Loads `training/outputs/efficientnet_b0_best.pth`; applies `transforms.Resize((224, 224))` + ImageNet normalization; computes 6-class softmax and Grad-CAM overlay. |
| **Docker Integration** | `docker-compose.yml`, `docker-compose.recovery.yml`, `docker-compose.dataset.yml` | Runs `dermai-backend` (`127.0.0.1:8000`) and `dermai-frontend` (`127.0.0.1:8080`) on `dermai-network` with read-only model/dataset mounts. |
