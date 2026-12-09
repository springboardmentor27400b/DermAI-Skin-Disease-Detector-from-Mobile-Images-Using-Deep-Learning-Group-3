# DermAI - Milestone 4 Initial Project & Architecture Audit

**Repository:** `C:\Users\BHARGAVI\OneDrive\Desktop\PROJECTS\DermAI`  
**Audit Date:** November 17, 2026  
**Auditor:** DermAI AI/ML & Systems Engineering Team  
**Focus:** Advanced Model Accuracy Optimization, Generalization Analysis, and Premium UI/UX Redesign  

---

## 1. Executive Overview & System Status

DermAI has successfully completed Milestone 3 with all core features active:
- **Backend:** FastAPI (Python 3.11/3.13), PyTorch 2.4+ (CPU runtime), MongoDB (`dermai_db` on port 27017).
- **Frontend:** React 18 (Vite + TypeScript + Three.js + Lucide Icons).
- **Core AI Modules:** ResNet-18, MobileNetV3-Small, EfficientNet-B0, DenseNet-121, ViT-B/16, Swin-T, Soft-Voting Ensemble, Grad-CAM attention engine, Module 11 image quality audit, multi-format clinical reports (PDF, CSV, JSON).
- **Current Quality Status:** 86 / 86 automated backend tests passing; frontend TypeScript build passing with 0 errors.

---

## 2. Complete Architectural Audit

### 2.1 Backend Architecture
- **Framework:** FastAPI with modular routers:
  - `backend/app/routes/cases.py`: Clinical case creation, image ingestion, quality validation, neural inference orchestration, Grad-CAM generation, and multi-format report streaming (`/report/pdf`, `/report/csv`, `/report/json`).
  - `backend/app/routes/auth.py`: JWT-based authentication with PBKDF2-SHA256 password hashing.
  - `backend/app/routes/admin.py`: Role-based administrative dashboard, user management, and system-wide case auditing.
  - `backend/app/routes/models.py`: Model inspection and experimental inference endpoints.
  - `backend/app/routes/dataset.py`: EDA summaries, dataset metrics, and sample image gallery.
- **Database Layer (`backend/app/database.py`):**
  - MongoDB integration via PyMongo.
  - Collections: `users`, `cases`, `images`, `image_quality`, `preprocessing`, `predictions`, `audit_logs`.
  - Case isolation: Enforced via `patient_id` verification (403 Forbidden on cross-patient access).
- **AI/ML Engine (`backend/app/ml/`):**
  - `inference.py`: Factory pattern supporting ResNet-18, MobileNetV3-Small, EfficientNet-B0, DenseNet-121, ViT-B/16, Swin-T, and dynamic ensemble inference.
  - `gradcam.py`: PyTorch hook-based Grad-CAM implementation capturing activations and gradients from target convolutional layers (`layer4[-1]` for ResNet, `features[-1]` for MobileNet/EfficientNet), Jet colorizing, and alpha-blended overlay synthesis.
  - `preprocessing.py`: Image validation, bilateral filtering, CLAHE contrast enhancement, and standardized 224×224 tensor preparation.
  - `image_quality.py`: Module 11 automated audit (Laplacian sharpness, exposure assessment, contrast verification).

### 2.2 Frontend Architecture
- **Framework:** React 18, Vite, TypeScript.
- **Component Hierarchy:**
  - `App.tsx`: Central state machine managing authentication, active navigation tabs, case selection, and global notifications.
  - `TopHeader.tsx` & `Navbar.tsx`: Persistent navigation and user session state.
  - `DashboardSection.tsx`: Summary metrics, latest screening condition, quick-launch action buttons.
  - `UploadSection.tsx`: Multi-stage image ingestion (file drag-and-drop or webcam capture), lesion location, clinical notes, and animated 5-stage analysis pipeline.
  - `ResultsSection.tsx`: Diagnostic condition display, confidence percentage, top-3 differential diagnosis cards, clinical risk stratification (Benign, Pre-cancerous, Malignant), 4-way interactive image viewer (Original, 224×224 Tensor, Lesion Boundary Contour, Grad-CAM Heatmap Overlay), Module 11 quality scorecard, and ReportLab PDF/CSV/JSON download triggers.
  - `CaseHistorySection.tsx`: Historical case table with search filtering.
  - `ModelCenterSection.tsx` & `DatabaseSection.tsx`: Research exploration of models and dataset analytics.

---

## 3. Dataset Integrity & Manifest Audit

### 3.1 HAM10000 Dataset Status
- **Total Metadata Records:** 10,015 dermoscopy images across 7,470 distinct lesions.
- **Image Repository:** All 10,015 authentic images are verified locally in `data/raw/HAM10000_images/` (0 corrupted, 0 missing).
- **Preprocessing Cache:** 10,015 standardized 224×224 pre-resized images cached in `data/processed/images_224/`.
- **Class Taxonomy (7 Classes):**
  1. `nv`: Melanocytic Nevi (Common Mole) — 6,705 images (66.9%)
  2. `mel`: Malignant Melanoma — 1,113 images (11.1%)
  3. `bkl`: Benign Keratosis-like Lesions — 1,099 images (11.0%)
  4. `bcc`: Basal Cell Carcinoma — 514 images (5.1%)
  5. `akiec`: Actinic Keratoses / Bowen's Disease — 327 images (3.3%)
  6. `vasc`: Vascular Lesions — 142 images (1.4%)
  7. `df`: Dermatofibroma — 115 images (1.1%)

### 3.2 Partition Manifests & Zero-Leakage Audit
Manifests located in `data/splits/`:
- `train_manifest.csv`: 6,981 images (5,229 unique lesions).
- `val_manifest.csv`: 1,532 images (1,120 unique lesions).
- `test_manifest.csv`: 1,502 images (1,121 unique lesions).
- **Leakage Verification:**
  $$\text{Train} \cap \text{Val} = \emptyset, \quad \text{Train} \cap \text{Test} = \emptyset, \quad \text{Val} \cap \text{Test} = \emptyset$$
  - Strict lesion-level separation is **100% verified** (`leakage_check_passed: true`). No patient or lesion appears in more than one partition.

---

## 4. Current Baseline Model Performance & Bottleneck Analysis

### 4.1 Independent Held-Out Test Evaluation (1,502 Images)

| Model | Test Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | MCC | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV3-Small** | 45.74% | 30.18% | 0.3742 | 0.3018 | 0.2122 | 0.5203 | 0.2507 | **18.8 ms** |
| **ResNet-18** | **52.20%** | 34.41% | 0.2409 | 0.3441 | 0.2432 | 0.5589 | 0.2925 | 38.1 ms |
| **50/50 Soft Ensemble** | 51.93% | **35.07%** | **0.2902** | **0.3507** | **0.2509** | **0.5732** | **0.2961** | 77.0 ms |

### 4.2 Root Causes of Generalization Bottlenecks

1. **Extreme Class Imbalance Imposition:**
   - In training data, `nv` has 4,683 samples, while `df` has only 71 samples (66:1 ratio).
   - Standard inverse-frequency weighting ($w_c = N / (C \cdot N_c)$) assigns `df` a weight of 12.62 and `nv` a weight of 0.21. In mini-batches without minority samples, this causes severe gradient variance; when a single minority error occurs, the extreme penalty destabilizes feature representations of other classes.
2. **Lack of Focal Loss Hard-Example Mining:**
   - Standard Cross Entropy treats well-classified easy negative examples with the same gradient decay as hard ambiguous lesions. Focal Loss with dynamic modulation $(1 - p_t)^\gamma$ downweights easy examples and forces the network to concentrate on difficult boundary cases.
3. **Suboptimal Data Augmentation Diversity:**
   - Previous pipeline used only basic horizontal/vertical flips and subtle rotation (±25°).
   - Dermatoscopic artifacts (hair, ruler marks, gel bubbles, peripheral vignetting) require CutMix/MixUp spatial regularization and RandomResizedCrop to prevent the CNN from memorizing local peripheral patches.
4. **Equal 50/50 Soft-Voting Suboptimality:**
   - MobileNetV3-Small has lower overall test accuracy (45.74%) and lower melanoma sensitivity (32.93%) compared to ResNet-18 (52.20% accuracy, 65.27% melanoma sensitivity).
   - An uncalibrated 50/50 probability average dilutes ResNet-18's strong feature detections.
5. **Absence of Temperature Scaling & Probability Calibration:**
   - Deep neural networks post-Softmax are notoriously overconfident or miscalibrated under class-weighted loss. Temperature scaling ($T > 0$) calibrated strictly on the validation set aligns predicted probabilities with true empirical correctness.

---

## 5. UI/UX Usability Audit & Improvement Scope

1. **Dashboard Section:**
   - Current dashboard has static metric cards; lacks a clinical risk distribution breakdown (Benign vs Pre-cancerous vs Malignant ratio) across the user's cases.
   - Lacks an integrated Model Performance Overview card showing active model architectures and latency.
2. **Image Upload Experience:**
   - Upload drop zone can be enhanced with clearer drag-active visual states, format badges (JPG, PNG, WebP), file size limit notices (max 15MB), and an instant high-resolution thumbnail preview with clear "Remove / Replace" controls.
3. **Results Section:**
   - The diagnosis header needs stronger visual hierarchy: a prominent diagnostic status badge, a visual circular/linear confidence meter, and a clear callout distinguishing AI screening predictions from formal medical histopathology.
   - The 4-way switcher (Original, Preprocessed, Contour, Grad-CAM) works well, but benefits from improved button ergonomics, tooltip explanations, and side-by-side zoom capability.
4. **Case History & Filtering:**
   - Currently only supports text search. Users cannot filter by Risk Category (Benign / Pre-cancerous / Malignant) or Date Range.
   - Reference in text mentions PostgreSQL despite the live database being MongoDB.
5. **Responsive Design:**
   - On tablet/mobile screens (<768px), horizontal tables and large side-by-side cards create horizontal scrollbar friction. Flex-wrap and responsive grid stacking must be optimized.

---

## 6. Milestone 4 Implementation Plan

```mermaid
flowchart TD
    A["Phase 1: Project & Dataset Audit"] --> B["Phase 2: Training Engine & ML Enhancements"]
    B --> C["Phase 3: Loss Function & Calibration Module (Focal Loss, Temperature Scaling, Optimal Ensemble)"]
    C --> D["Phase 4: Controlled Model Experiments & Evaluation"]
    D --> E["Phase 5: Premium UI/UX Redesign (Dashboard, Upload, Results, History)"]
    E --> F["Phase 6: Integration, Testing & Verification (86+ Tests, Build)"]
    F --> G["Phase 7: Comprehensive Documentation & Submission"]
```

### Proposed Action Items:
1. **ML Module (`backend/app/ml/`):**
   - Implement `losses.py`: Focal Loss (multi-class with $\alpha_c$ weighting and $\gamma=2.0$), Class-Balanced Loss (effective number of samples $\beta = 0.999$), and Label Smoothing.
   - Implement `calibration.py`: Temperature scaling optimizer and validation-based ensemble weighting (searching grid $\alpha \in [0.1, 0.9]$ on validation split).
   - Update `inference.py` to seamlessly apply temperature scaling and optimized ensemble weights.
2. **Data Augmentation:**
   - Add RandomResizedCrop, RandomAffine, ColorJitter, and MixUp/CutMix utilities to the training pipeline for improved invariant representation.
3. **Frontend Redesign (`frontend/src/components/`):**
   - Modernize `DashboardSection.tsx`: Add Risk Distribution pill chart, active model health card, and streamlined navigation.
   - Upgrade `UploadSection.tsx`: Refined drag-and-drop zone, file size/format badges, clear preview, and cancel/replace buttons.
   - Enhance `ResultsSection.tsx`: Prominent confidence visual meter, educational ABCDE breakdown, risk badge, and smooth 4-way visualizer.
   - Upgrade `CaseHistorySection.tsx`: Add Risk Category filter, date sorting, and fix database reference to MongoDB.
4. **Testing & Documentation:**
   - Ensure 100% test pass rate on existing + new tests.
   - Deliver `MILESTONE_4_INITIAL_AUDIT.md`, `MILESTONE_4_IMPLEMENTATION_REPORT.md`, `MODEL_EXPERIMENT_COMPARISON.md`, and `UI_UX_IMPROVEMENTS.md`.
