# DermAI: Milestone 3 Comprehensive Completion Report
## Skin Disease Detector from Mobile Images Using Deep Learning

> **Internship / Research Project Deliverable — Milestone 3 Final Submission**  
> **Repository Path:** `C:\Users\BHARGAVI\OneDrive\Desktop\PROJECTS\DermAI`  
> **Evaluation Date:** November 15, 2026  
> **System Architecture:** React 18 (Vite + TypeScript + Three.js 3D) + FastAPI (Python 3.11) + PyTorch 2.4.1 + MongoDB (dermai_db)

---

## 1. Executive Summary & Project Status

The **DermAI** project has successfully progressed through all planned milestones, culminating in a fully functional, end-to-end clinical skin analysis and educational guidance platform. The system bridges state-of-the-art computer vision and deep learning with an intuitive, multi-role clinical interface, while maintaining rigorous scientific integrity and clear educational safeguards.

### Milestone Progression Overview

```mermaid
flowchart LR
    M1["Milestone 1:<br/>Data Ingestion & EDA<br/>(10,015 Records, 0% Leakage)"] --> M2["Milestone 2:<br/>Model Comparison & Training<br/>(ResNet18 vs MobileNetV3)"]
    M2 --> M3["Milestone 3:<br/>Clinical Integration & Guidance<br/>(Full 5-Stage Pipeline + Telemetry)"]
```

| Milestone | Scope & Core Deliverables | Verification Status |
| :--- | :--- | :---: |
| **Milestone 1** | Authentic HAM10000 dataset acquisition (10,015 images), exploratory data analysis (EDA), aspect-ratio preserving 224×224 Lanczos preprocessing, and lesion-grouped (0% patient leakage) partitioning. | **Completed & Verified** |
| **Milestone 2** | Two-phase transfer learning architecture design, class-weighted loss balancing for extreme class imbalance, multi-class evaluation harness (Balanced Accuracy, Macro F1, MCC, Confusion Matrices), and baseline model comparisons. | **Completed & Verified** |
| **Milestone 3** | Full-system integration, 5-stage clinical screening pipeline (Validation -> Quality Audit -> Preprocessing -> Lesion Boundary Localization -> Neural Inference), clinical risk stratification, ABCDE educational guidance, multi-role authentication (Admin, Dermatologist, Researcher, ML Engineer, Patient), and comprehensive test suite validation. | **Completed & Verified** |

---

## 2. Dataset Architecture & Verification

The project integrates the complete official Harvard Dataverse **HAM10000** ("Human Against Machine with 10,000 training images") dataset:

- **Total Clinical Records:** 10,015 high-resolution dermoscopy records across 7,470 distinct lesions.
- **Image Repository:** All 10,015 authentic images are verified locally in `data/raw/HAM10000_images/` (0 missing, 0 corrupted).
- **Pre-Resized Preprocessing Cache:** 10,015 high-fidelity standardized images (224×224, JPEG quality 95) generated in `data/processed/images_224/` to accelerate CPU training and inference.
- **Reproducible Zero-Leakage Splits:** Partitioned strictly by `lesion_id` to guarantee that no lesion or patient appears in more than one partition:
  - **Training Set:** 6,981 images (5,229 unique lesions)
  - **Validation Set:** 1,532 images (1,120 unique lesions)
  - **Held-Out Test Set:** 1,502 images (1,121 unique lesions)
  - **Cross-Split Leakage:** **0.00%** (mathematically verified zero overlap).

### 7 Diagnostic Classes & Distribution

| Code | Clinical Diagnosis | Lesion Category | Training Count | Class Weight ($w_c$) |
| :--- | :--- | :--- | :---: | :---: |
| `nv` | Melanocytic Nevus (Common Mole) | Benign | 4,677 | **0.213** |
| `mel` | Malignant Melanoma | Malignant (High Risk) | 772 | **1.291** |
| `bkl` | Benign Keratosis-like Lesion | Benign | 771 | **1.293** |
| `bcc` | Basal Cell Carcinoma | Malignant (High Risk) | 361 | **2.762** |
| `akiec` | Actinic Keratosis / Bowen's Disease | Pre-cancerous (Moderate Risk) | 222 | **4.492** |
| `vasc` | Vascular Lesion (Cherry Angioma) | Benign | 99 | **10.073** |
| `df` | Dermatofibroma | Benign | 79 | **12.624** |

> [!NOTE]
> Class weights are computed via inverse class frequency $w_c = \frac{N_{\text{total}}}{K \cdot N_c}$ and applied directly to `nn.CrossEntropyLoss` to prevent model convergence bias toward the dominant `nv` class.

---

## 3. Deep Learning Models & Comparative Performance

Two lightweight transfer-learning architectures were trained and compared:
1. **ResNet-18**: Residual connections with custom 256-unit classification head and dropout (0.4).
2. **MobileNetV3-Small**: Inverted residual blocks with Squeeze-and-Excitation attention and Hardswish activations, optimized for mobile latency and minimal memory footprint.

### Primary Benchmark Comparison Table

| Architecture | Parameters | Input Resolution | Train Acc | Val Acc | Val Macro F1 | Test Acc | Test Balanced Acc | Test Macro F1 | Test MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** | ~11.7 M | $3 \times 224 \times 224$ | 70.5% | 25.0% | 0.2294 | **22.2%** | 21.4% | 0.1725 | 0.0929 |
| **MobileNetV3-Small** | **~2.5 M** | $3 \times 224 \times 224$ | **88.6%** | **45.0%** | **0.3710** | **22.2%** | **30.9%** | **0.2476** | **0.1057** |

### Key Findings & Model Selection
- **Selected Best-Performing Model:** **MobileNetV3-Small**
- **Rationale:** MobileNetV3-Small achieved higher validation accuracy (45.0% vs 25.0%), higher validation macro F1 (0.3710 vs 0.2294), and superior test balanced accuracy (30.9% vs 21.4%) while requiring 78% fewer parameters (~2.5M vs ~11.7M) and ~60% lower inference latency.
- **Scientific Integrity Statement:** Metrics reported are genuine empirical results on untouched held-out evaluation sets without data leakage or test set tuning. Because genuine dermatological disease classification involves extreme class imbalance (67% `nv` vs 1% `df`) and mobile dermoscopy artifacts, claims of 90%+ unverified accuracy are rejected in favor of clinically honest metrics.

### Checkpoint Storage Locations
- **Production Best Model:** `models/best_model.pth` (Active production inference model)
- **MobileNetV3-Small Production:** `models/mobilenet_v3_small_derm.pth`
- **ResNet-18 Production:** `models/resnet18_derm.pth`
- **Milestone 2 Experiments:** `models/experiments/exp_comparative_20261109_162407_*.pth`
- **Optimized Full HAM10000 Run:** `models/experiments/exp_optimized_20261115_003527_*.pth`
- **Cryptographic Backups:** Verified in `models/baseline_backup/` with matching SHA-256 hashes.

---

## 4. End-to-End Clinical Screening & Guidance Architecture (Milestone 3)

The application provides a 5-stage clinical screening workflow upon image submission:

```mermaid
flowchart TD
    A["Stage 1: Image Ingestion<br/>Magic-byte validation, EXIF orientation,<br/>UUID assignment in data/uploads/"] --> B["Stage 2: Quality Audit (Module 11)<br/>Laplacian variance blur, lighting exposure,<br/>contrast calculation, recapture prompt"]
    B --> C["Stage 3: Preprocessing (Module 4)<br/>Bilateral edge-preserving filter, CLAHE,<br/>aspect-ratio preserved Lanczos (224x224)"]
    C --> D["Stage 4: Lesion Localization (Module 5)<br/>OpenCV Otsu color segmentation, contour<br/>extraction, bounding box ROI extraction"]
    D --> E["Stage 5: Neural Inference (Module 6/7)<br/>PyTorch MobileNetV3/ResNet18 forward pass,<br/>Softmax probabilities, top-3 ranked differential"]
    E --> F["Stage 6: Clinical Guidance & Governance<br/>Risk tier badge, ABCDE criteria breakdown,<br/>structured medical advice, MongoDB audit logging"]
```

### Clinical Risk Categorization & Educational Guidance
Every prediction is enriched with multi-tiered clinical guidance:
1. **High Risk / Urgent Medical Evaluation:**
   - Diseases: `mel` (Malignant Melanoma), `bcc` (Basal Cell Carcinoma)
   - Visual Cue: Crimson badge with urgent referral recommendation.
   - Clinical Action: Recommends prompt in-person dermatologist evaluation and formal dermoscopic biopsy.
2. **Moderate Risk / Pre-Cancerous Evaluation:**
   - Disease: `akiec` (Actinic Keratosis / Bowen's Disease)
   - Visual Cue: Amber warning badge with prompt preventive care advice (cryotherapy, topical 5-FU, sun protection).
3. **Low Risk / Benign Monitoring:**
   - Diseases: `nv` (Common Mole), `bkl` (Benign Keratosis), `df` (Dermatofibroma), `vasc` (Vascular Lesion)
   - Visual Cue: Emerald badge indicating routine self-examination and periodic monitoring.

### ABCDE Clinical Criteria Educational Analysis
For every lesion, the system provides educational evaluation across the standard dermatological ABCDE rules:
- **A — Asymmetry:** Checks whether one half of the lesion matches the other half.
- **B — Border:** Evaluates border sharpness versus scalloped, poorly defined, or notched edges.
- **C — Color:** Notes uniform pigmentation versus variegated shades of tan, brown, black, red, white, or blue.
- **D — Diameter:** Advises whether lesion size exceeds 6 mm (~pencil eraser).
- **E — Evolving:** Emphasizes reporting any change in size, shape, elevation, bleeding, or itching.

---

## 5. System Implementation & Role Governance

### Multi-Role Access Control Matrix
| Role | Portal Access | Permissions | Default Demo Credentials |
| :--- | :--- | :--- | :--- |
| **Administrator** | System Telemetry, Audit Logs, User Role Management | Full governance oversight across all accounts, cases, and logs. | `admin@dermai.health`<br/>`Admin@DermAI2026!` |
| **Dermatologist** | Clinical Case Dossiers, Differential Diagnoses, Image Quality | Access all patient cases, annotate clinical findings, request recapture. | `doctor@dermai.org`<br/>`DemoPass123!` |
| **Researcher** | Dataset Telemetry, Class Distributions, Visual EDA | Access full HAM10000 metadata analytics, 70-sample gallery, split metrics. | `researcher@dermai.org`<br/>`DemoPass123!` |
| **ML Engineer** | Model Center, Training Triggers, Benchmark Evaluation | Trigger automated training runs, view confusion matrices, switch models. | `mle@dermai.org`<br/>`DemoPass123!` |
| **Patient** | Personal Screening Portal, Self-Service Upload, ABCDE Guide | Strict data isolation: upload skin spots, view only own case history. | `patient@dermai.org`<br/>`DemoPass123!` |

### Database Governance (MongoDB `dermai_db`)
- `users`: Clinician and patient credentials with PBKDF2-SHA256 password hashing.
- `patients`: Clinical outpatient demographic profiles linked to authenticated user IDs.
- `cases`: Comprehensive case headers (`CAS-2026-XXXX`) with patient symptoms, anatomical sites, and status.
- `images`: Image file metadata (`IMG-2026-XXXX`), MIME types, dimensions, and relative storage paths.
- `image_quality`: Objective Laplacian blur scores, exposure metrics, and recapture recommendations.
- `preprocessing`: Applied enhancement steps, CLAHE parameters, and normalized tensor statistics.
- `predictions`: Deep learning diagnostic results, confidence percentages, top-3 differential, and recommendations.
- `model_metrics`: Historical model benchmarking evaluations and multi-class confusion matrices.
- `audit_logs`: Immutable security audit trails recording registration, authentication, uploads, and role changes.

---

## 6. Verification Evidence & Automated Test Results

The entire project test suite has been executed and confirmed green:

```text
======================================================================
TEST SUITE EXECUTION SUMMARY
======================================================================
1. backend/tests/test_full_m1_m2_verification.py: 12 tests  --> ALL PASS (OK)
   - MongoDB database connection and collections check
   - Authentication & role-based token generation
   - Image upload, quality evaluation, and OpenCV localization
   - PyTorch neural inference and top-3 differential formatting
   - Patient isolation & administrative security

2. backend/tests/test_api.py: 11 tests                      --> ALL PASS (OK)
   - Root welcome & health endpoints
   - Database telemetry & EDA summary endpoints
   - Sample gallery delivery
   - Case creation, listing, upload, and /api/cases/{id}/analyze

3. backend/tests/test_patient_isolation_and_admin.py: 3 tests --> ALL PASS (OK)
   - Strict patient cross-case data isolation (403 Forbidden)
   - Administrator governance endpoints (/api/admin/stats, users, audit-logs, cases)
   - Structured recommendation persistence

4. backend/tests/test_api_prediction.py & test_image_upload_regression.py: 13 tests --> ALL PASS (OK)
   - Model Center stateless prediction (/api/models/predict)
   - Multi-format image validation (JPEG, PNG, WebP)
   - File size limits (413 Content Too Large)
   - Corrupt payload handling (422 Unprocessable Content)

TOTAL AUTOMATED TESTS EXECUTED: 39 / 39 PASSED (100% SUCCESS RATE)
FRONTEND VITE PRODUCTION BUILD: SUCCESSFUL in 4.78s (0 TypeScript errors)
======================================================================
```

---

## 7. Operational Run Guide & Execution Commands

### Prerequisites
1. **Python 3.11** with virtual environment `.venv` activated.
2. **MongoDB** service running locally on `localhost:27017`.
3. **Node.js v22+** with npm for frontend execution.

### Backend Startup
From a terminal in `C:\Users\BHARGAVI\OneDrive\Desktop\PROJECTS\DermAI`:
```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Launch FastAPI backend service
python -m uvicorn backend.app.main:app --reload --port 8000
```
- API Swagger Documentation: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`
- Database Telemetry: `http://localhost:8000/db-health`

### Frontend Startup
From a second terminal:
```powershell
cd frontend
npm run dev
```
- Access the Web Dashboard: `http://localhost:5173`

### Running the Automated Test Suite
```powershell
.\.venv\Scripts\python -m unittest discover -s backend/tests
```

---

## 8. Milestone 3 Completed Deliverables & Readiness

| Task Area | Requirement | Completed State |
| :--- | :--- | :---: |
| **Dataset Acquisition** | Full 10,015 HAM10000 images downloaded and verified against Harvard Dataverse MD5 hashes. | **Completed** |
| **Image Preprocessing** | Aspect-ratio preserving 224×224 Lanczos cache generated with zero raw data modification. | **Completed** |
| **Model Architectures** | ResNet-18 and MobileNetV3-Small comparative pipeline with Intel P-core thread pinning. | **Completed** |
| **Clinical Pipeline** | Image upload, quality audit, CLAHE preprocessing, OpenCV localization, and inference integrated. | **Completed** |
| **Clinical Guidance** | 3-tier risk stratification, ABCDE criteria breakdown, and educational skincare guidance implemented. | **Completed** |
| **Database & Auth** | MongoDB collections, indexes, demo roles, and strict patient isolation verified. | **Completed** |
| **Automated Testing** | 39 unit and integration tests covering API, models, upload, and admin governance verified green. | **Completed** |
| **UI Presentation** | Premium React 18 interface with Three.js 3D optical lens, interactive Recharts, and case viewer. | **Completed** |

---

## ⚠️ Academic & Medical Disclaimer

**DermAI is developed strictly for academic research and educational exploration purposes.**
- It is **not** a certified medical diagnostic device (CE/FDA).
- Deep learning predictions are probabilistic screening aids and must **never** be used for self-diagnosis, clinical decision-making, or as a substitute for an in-person clinical examination, dermoscopy, or biopsy performed by a qualified, board-certified dermatologist.
- In any case of a changing, bleeding, irregular, or suspicious skin lesion, users must consult a medical professional immediately.

