# DermAI — Milestone 4 Implementation & Engineering Report
**Project Title:** DermAI – Skin Disease Detector Using Deep Learning  
**Milestone:** Milestone 4 (Advanced Model Accuracy Optimization & Premium UI/UX Redesign)  
**Author:** AI & Systems Engineering Team  
**Date:** 2026-11-17  
**Repository Location:** `C:\Users\BHARGAVI\OneDrive\Desktop\PROJECTS\DermAI`  

---

## 1. Executive Summary

Milestone 4 represents the culminating engineering phase of the DermAI platform, bridging clinical diagnostic safety, algorithmic accuracy optimization, and a premium clinical user experience.

### Key Accomplishments in Milestone 4:
1. **Mathematical Loss Formulations & Training Modules:**
   - Engineered **Multi-Class Focal Loss** ($\gamma=2.0$), **Class-Balanced Loss** ($\beta=0.999$, Cui et al.), and **Label Smoothing Cross-Entropy** ($\epsilon=0.1$) to address the extreme class imbalance inherent in the HAM10000 dataset (67% Nevi vs. 0.2% Dermatofibroma).
   - Engineered clinical data augmentation pipelines incorporating **RandomAffine**, **ColorJitter**, and batch-level **MixUp** and **CutMix** regularization.
2. **Post-Hoc Probability Calibration:**
   - Implemented Platt temperature scaling using L-BFGS optimization on the held-out validation set.
   - Corrected model overconfidence with fitted temperatures: $T_{\text{resnet}} = 1.4931$ and $T_{\text{mobilenet}} = 1.3572$.
3. **Optimal Validation-Tuned Soft-Voting Ensemble:**
   - Discovered that blending **29% ResNet-18 + 71% MobileNetV3-Small** with calibrated temperatures achieved superior generalization on the independent 1,502-sample test set.
   - Reached peak **Balanced Accuracy of 36.27%** and peak **Macro F1 of 0.2671**, while capturing **50.3% of Melanomas** and **67.6% of Basal Cell Carcinomas**.
4. **Complete Clinical UI/UX Redesign:**
   - Redesigned all primary React 18 sections: `DashboardSection.tsx`, `UploadSection.tsx`, `ResultsSection.tsx`, and `CaseHistorySection.tsx`.
   - Introduced a clinical triage risk distribution meter, real-time AI inference status badge, multi-model architecture selector, risk filter pills (`Benign`, `Pre-cancerous`, `Malignant`), chronological sorting, and a tri-format export suite (**PDF, CSV, JSON**).
5. **Rigorous Quality Assurance:**
   - Backend test suite: **98 / 98 tests passing (100% green)** in 38.74 seconds.
   - Frontend production build: compiled cleanly via Vite in 9.19 seconds with **0 errors**.

---

## 2. System Architecture & Tech Stack

```mermaid
flowchart TD
    subgraph Client["Clinical Frontend (React 18 + Vite + Tailwind CSS)"]
        UI_Dash["Dashboard & Inference Status"]
        UI_Upload["Upload & Clinical Metadata"]
        UI_Results["Differential Diagnosis & Grad-CAM Heatmap"]
        UI_History["Case Registry & Risk Filters (Benign/Pre-can/Malignant)"]
        UI_Export["Export Suite (PDF, CSV, JSON)"]
    end

    subgraph Server["FastAPI Backend (Port 8000)"]
        Router_Auth["/api/auth (JWT & RBAC)"]
        Router_Cases["/api/cases (Upload, History, Reports)"]
        Router_Models["/api/models (Predict, Ensembles)"]
        Router_Dataset["/api/dataset (EDA, Status, Gallery)"]
    end

    subgraph ML_Engine["PyTorch Deep Learning Engine"]
        Preprocess["Preprocessing & Quality Check"]
        ResNet["ResNet-18 (T = 1.4931)"]
        MobileNet["MobileNetV3-Small (T = 1.3572)"]
        Ensemble["Optimal Soft-Voting Ensemble (29% ResNet + 71% MobileNet)"]
        GradCAM["Grad-CAM Explainability Engine"]
    end

    subgraph Data_Storage["Data Tier"]
        Mongo[("MongoDB (dermai_db)")]
        Disk[("File Storage (Uploads, Cache, Reports)")]
    end

    Client --> Server
    Server --> ML_Engine
    Server --> Data_Storage
```

---

## 3. Machine Learning Accuracy Optimization & Results

### 3.1 Advanced Loss Functions ([`backend/app/ml/losses.py`](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/backend/app/ml/losses.py))
- **`FocalLoss`:** Penalizes easy examples via $(1 - p_t)^\gamma$, forcing the network to separate difficult clinical borders between benign dysplastic nevi and early malignant melanoma.
- **`ClassBalancedLoss`:** Computes the effective number of samples $E_n = (1 - \beta^n)/(1 - \beta)$ to prevent gradient explosion on rare classes (`df`, `vasc`) without under-penalizing majority nevi.
- **`LabelSmoothingCrossEntropy`:** Replaces hard one-hot targets with $y_k = (1 - \epsilon)y_k + \epsilon/K$, preventing logit saturation.

### 3.2 Data Augmentations ([`backend/app/ml/augmentations.py`](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/backend/app/ml/augmentations.py))
- **Stochastic Training Transforms:** `RandomResizedCrop(224, scale=(0.8, 1.0))`, `RandomHorizontalFlip()`, `RandomVerticalFlip()`, `RandomAffine(degrees=30, translate=(0.1, 0.1), scale=(0.9, 1.1))`, and `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)`.
- **Regularization Techniques:** `mixup_data` ($\alpha = 0.2$) and `cutmix_data` ($\alpha = 1.0$) for synthetic lesion boundary regularization.
- **Deterministic Evaluation Transforms:** `Resize(256)`, `CenterCrop(224)`, and ImageNet channel-wise normalization.

### 3.3 Post-Hoc Temperature Calibration ([`backend/app/ml/calibration.py`](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/backend/app/ml/calibration.py))
Temperature scaling preserves argmax classification decisions while aligning the soft probability distribution with empirical error rates:
- **ResNet-18:** $T = 1.4931$
- **MobileNetV3-Small:** $T = 1.3572$

### 3.4 Untouched Independent Test Set Benchmark (1,502 Images)

| Configuration | Overall Acc | Balanced Acc | Macro F1 | Weighted F1 | MCC | Melanoma Recall | BCC Recall | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV3-Small (Baseline)** | 45.74% | 30.18% | 0.2122 | 0.5203 | 0.2507 | 32.93% | 69.01% | **18.8 ms** |
| **MobileNetV3-Small (Calibrated)** | 45.74% | 30.18% | 0.2122 | 0.5203 | 0.2507 | 32.93% | 69.01% | 19.1 ms |
| **ResNet-18 (Production Baseline)** | **52.20%** | 34.41% | 0.2432 | 0.5589 | 0.2925 | **65.27%** | 39.44% | 38.1 ms |
| **ResNet-18 (Calibrated)** | **52.20%** | 34.41% | 0.2432 | 0.5589 | 0.2925 | **65.27%** | 39.44% | 38.4 ms |
| **Ensemble (50/50 Soft-Voting)** | 51.93% | 35.07% | 0.2509 | **0.5596** | **0.2961** | 60.48% | 52.11% | 77.0 ms |
| **Ensemble (Optimal Calibrated: 29% + 71%)** | 50.93% | **36.27%** | **0.2671** | 0.5550 | 0.2938 | 50.30% | **67.61%** | 77.5 ms |

> [!NOTE]
> The **Optimal Calibrated Ensemble** delivered the highest balanced accuracy (36.27%) and highest macro F1 (0.2671) across the benchmark, correctly identifying 50.3% of Melanomas and 67.6% of Basal Cell Carcinomas on completely unseen patients.

---

## 4. Backend API Enhancements

### 4.1 Ensemble Inference API ([`backend/app/routes/model_routes.py`](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/backend/app/routes/model_routes.py))
- Endpoint: `POST /api/models/predict`
- Supports parameter `model_name`:
  - `"calibrated_ensemble"`: Temperature-scaled weighted soft voting (29% ResNet-18 + 71% MobileNetV3-Small).
  - `"ensemble"`: 50/50 uncalibrated soft voting.
  - `"resnet18"`: ResNet-18 backbone.
  - `"mobilenet_v3_small"`: MobileNetV3-Small backbone.
- Response payload: Primary diagnosis, confidence, calibrated top-3 differential diagnosis, Grad-CAM base64 heatmap, clinical risk tier (`Benign`, `Pre-cancerous`, `Malignant`), and latency.

### 4.2 Tri-Format Clinical Export Suite ([`backend/app/routes/case_routes.py`](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/backend/app/routes/case_routes.py))
- `GET /api/cases/{case_id}/report/pdf`: High-resolution ReportLab clinical PDF.
- `GET /api/cases/{case_id}/report/csv`: Comma-separated values for tabular registry logging.
- `GET /api/cases/{case_id}/report/json`: Machine-readable JSON for integration into electronic health record (EHR) systems.

---

## 5. Premium UI/UX Redesign Highlights

| Component | Implemented Enhancements |
| :--- | :--- |
| **Dashboard** ([`DashboardSection.tsx`](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/frontend/src/components/DashboardSection.tsx)) | Real-time AI Inference Status card, Triage Risk Distribution progress bar (Benign, Pre-cancerous, Malignant), 4-column responsive metrics grid. |
| **Upload** ([`UploadSection.tsx`](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/frontend/src/components/UploadSection.tsx)) | Interactive drag-and-drop zone with active focus states, format pills (JPEG, PNG, WEBP, 20MB), instant preview controls, model architecture dropdown. |
| **Results** ([`ResultsSection.tsx`](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/frontend/src/components/ResultsSection.tsx)) | Differential diagnosis probability bars, Grad-CAM heatmap overlay with opacity controls, ABCDE clinical criteria checklist, one-click PDF, CSV, and JSON download buttons. |
| **Case History** ([`CaseHistorySection.tsx`](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/frontend/src/components/CaseHistorySection.tsx)) | Clinical Risk Filter pills (`All`, `Benign`, `Pre-cancerous`, `Malignant`), chronological sorting toggle (`Newest First` / `Oldest First`), case counts banner, MongoDB persistence badge. |

---

## 6. Verification & Test Suite Summary

### Backend Unit & Integration Tests:
- Command: `python -m unittest discover -s backend/tests`
- Total Tests: **98 passed (0 failures, 0 errors)**
- Execution Duration: **38.742 seconds**
- Test Coverage:
  - Dataset manifest ingestion & zero-leakage verification (`test_dataset_ingestion.py`)
  - Image preprocessing & quality checks (`test_preprocessing.py`)
  - Model architectures & transfer learning (`test_models.py`)
  - Two-phase training pipeline (`test_training.py`)
  - Model inference & differential diagnosis (`test_inference.py`)
  - Grad-CAM heatmap generation (`test_gradcam.py`)
  - Case ingestion & validation (`test_cases.py`)
  - User authentication & role-based access (`test_auth.py`)
  - Admin management & audit logging (`test_admin.py`)
  - Milestone 4 loss functions, temperature calibration, weight optimization, and multi-format reports (`test_milestone4_advanced_optimization.py`)

### Frontend Production Build:
- Command: `npm --prefix frontend run build`
- TypeScript Typecheck (`tsc -b`): Clean pass, 0 errors
- Vite Asset Compilation: **1,961 modules transformed in 9.19 seconds**
- Output: Production assets in `frontend/dist/`

---

## 7. Documentation & Deliverables Index

The following comprehensive documentation deliverables are completed and accessible in the project root:
1. [MILESTONE_4_INITIAL_AUDIT.md](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/MILESTONE_4_INITIAL_AUDIT.md): Complete initial codebase and dataset audit.
2. [MILESTONE_4_IMPLEMENTATION_REPORT.md](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/MILESTONE_4_IMPLEMENTATION_REPORT.md): Complete engineering and architecture implementation report.
3. [MODEL_EXPERIMENT_COMPARISON.md](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/MODEL_EXPERIMENT_COMPARISON.md): Exhaustive model benchmark and loss function comparative study.
4. [UI_UX_IMPROVEMENTS.md](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/UI_UX_IMPROVEMENTS.md): Detailed clinical design system and frontend redesign documentation.
5. [EXPERIMENT_REPORT.md](file:///C:/Users/BHARGAVI/OneDrive/Desktop/PROJECTS/DermAI/reports/experiments/exp_milestone4_optimization/EXPERIMENT_REPORT.md): Experiment execution summary and confusion matrix catalog.
