# DermAI — End-to-End System Architecture

**Project**: DermAI — Skin Disease Detector from Mobile Images Using Deep Learning  
**Internship**: Infosys Springboard  
**Phase**: Milestone 1 Implementation Architecture  

---

## 1. High-Level Architectural Diagram

```mermaid
graph TB
    subgraph ClientLayer ["Client Presentation Layer (React 18 + Vite + Three.js)"]
        UI[3D Interactive Web UI]
        NAV[Navigation & Telemetry]
        UPL[Drag-and-Drop Image Ingestion]
        DASH[Live Recharts Telemetry Dashboard]
        GAL[Benchmark Sample Gallery (Raw vs 224x224)]
    end

    subgraph APILayer ["FastAPI Application Gateway (Python 3.11.9)"]
        CORS[CORS Middleware: Port 5173 / Localhost]
        VAL[Deep Image Validator & Magic Byte Checker]
        ROUTER_CASES[Case & Upload Endpoints (/api/cases)]
        ROUTER_DATA[Dataset Status & Media Endpoints (/api/dataset)]
        HEALTH[Health & DB Readiness Probes (/health, /db-health)]
    end

    subgraph DataStorageLayer ["Persistence & Storage Layer"]
        PG[(PostgreSQL 17 Database: dermai_db)]
        FS_UPLOADS[Local Storage: data/uploads/]
        FS_RAW[Authentic Benchmark Images: data/raw/images/]
        FS_PROCESSED[224x224 Preprocessed Images: data/processed/images/]
        FS_SPLITS[Reproducible Manifests: data/splits/]
        FS_REPORTS[High-Resolution Charts: reports/]
    end

    UI -->|REST API Requests| CORS
    CORS --> ROUTER_CASES
    CORS --> ROUTER_DATA
    CORS --> HEALTH

    ROUTER_CASES --> VAL
    VAL -->|Save Clean JPEG| FS_UPLOADS
    ROUTER_CASES -->|ORM Session Pool| PG
    ROUTER_DATA -->|Serve Media & Telemetry| FS_RAW
    ROUTER_DATA -->|Serve Processed Tensors| FS_PROCESSED
    ROUTER_DATA -->|Query Summary| FS_REPORTS
    HEALTH -->|SELECT 1 Connection Test| PG
```

---

## 2. Subsystem Breakdown

### 1. Frontend Layer (`frontend/`)
- **Core Runtime**: React 18 with TypeScript and Vite bundler.
- **3D Visualization**: Native Three.js canvas featuring optical aperture simulation, concentric microscopy rings, floating cellular particles, and mouse-tracked parallax. Includes automatic CSS fallback if WebGL is unsupported.
- **Analytics Visualization**: Recharts SVG charts displaying real class distributions, anatomical site frequencies, and zero-leakage split proportions.
- **Color Architecture**: Clinical research theme utilizing warm ivory surfaces (`#FAF8F5`), lilac/violet accents (`#7048E8`), deep plum, and subtle rose highlights. Full dark/light mode toggle.

### 2. Backend Application Layer (`backend/app/`)
- **Framework**: FastAPI (asynchronous ASGI framework).
- **Security & Validation Guardrails**:
  - Validates image magic bytes via PIL bitstream decoding (`img.verify()`).
  - Strict size bounds ($100 \text{ B} \le \text{size} \le 20 \text{ MB}$).
  - Path traversal protection using sanitized filenames (`uuid.uuid4().hex`).
  - CORS middleware configured for local origins.
  - Zero hard-coded credentials; PostgreSQL parameters managed through `.env`.

### 3. Database Layer (`backend/app/database.py` & `models.py`)
- **Database Engine**: PostgreSQL 17 running on localhost:5432 (`dermai_db`).
- **Connection Management**: SQLAlchemy 2.0 ORM with `psycopg` driver and `pool_pre_ping=True` liveness testing.
- **Relational Tables**:
  - `skin_cases`: Screening consultations and patient demographic records.
  - `case_images`: Verified physical image metadata, dimensions, and relative storage paths.
  - `prediction_results`: Model execution logs, probabilities, and educational disclaimers.

### 4. Machine Learning & Preprocessing Layer (`backend/app/ml/`)
- **Dataset Ingestion** (`dataset.py`): Ingests 10,015 authentic HAM10000 records; downloads authentic benchmark images from official ISIC Archive S3 storage.
- **Exploratory Data Analysis** (`eda.py`): Computes exact class distributions, demographics, and missing values; generates publication-quality charts.
- **Aspect-Ratio Preserving Preprocessing** (`preprocessing.py`): Applies camera EXIF orientation transposition, RGB standardization, and Lanczos center-crop to 224×224 px, preventing lesion shape distortion.
- **Zero-Leakage Splitting** (`split.py`): Implements lesion-aware grouped stratification on 7,470 unique lesions, guaranteeing 0% overlap between train (6,981), val (1,532), and test (1,502) partitions.
