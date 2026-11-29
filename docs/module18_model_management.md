# DermAI Module 18: Model Management & Versioning

## Specification Compliance & Technical Architecture

**Authoritative Specification:** Official Infosys Springboard DermAI Project — Module 18: Model Management & Versioning  
**Implementation Date:** November 22, 2026  
**Implementation Mode:** Controlled implementation with persistent JSON registry manifest, cryptographic verification, dry-run deployment/rollback pipelines, and safety policy enforcement.

---

## 1. Overview of the Eight Official Requirements

| # | Official Requirement | Implementation Status | Technical Artifact / Endpoint |
|---|---|---|---|
| **1** | **Model Registration** | **COMPLETE** | `backend/model_registry.py`<br>`backend/models/model_registry.json`<br>`POST /api/v1/ml/models` (Admin-only) |
| **2** | **Model Versioning** | **COMPLETE** | Canonical Production Version: `1.0.0-resnet18-baseline`<br>Harmonized across `predict.py`, `main.py`, `report_generator.py`, and Dashboards.<br>Historical records preserved with zero regression. |
| **3** | **Model Comparison** | **COMPLETE** | Integrated with `backend/benchmark_engine.py` leaderboard ($N=327$ validation split, 6 classes, MCC, ROC-AUC, PR-AUC). |
| **4** | **Model Deployment** | **COMPLETE (Dry-Run)** | `POST /api/v1/admin/models/deploy/validate` (Preflight dry-run)<br>`POST /api/v1/admin/models/deploy` (Policy-enforced block; actual deployment disabled). |
| **5** | **Model Rollback** | **COMPLETE (Dry-Run)** | `POST /api/v1/admin/models/rollback/validate` (Preflight dry-run)<br>`POST /api/v1/admin/models/rollback` (Policy-enforced block; actual rollback disabled).<br>Rollback Target: `0.9.0-weighted-resnet18`. |
| **6** | **Training History** | **COMPLETE** | `GET /api/v1/ml/models/{version}/training-history`<br>Visual SVG learning curves (Loss Convergence & Macro-F1 progression) in `DataScientistDashboard.jsx`. |
| **7** | **Dataset Version Tracking** | **COMPLETE** | `GET /api/v1/ml/dataset-splits`<br>PAD-UFES-20: 1,604 train / 327 val / 367 holdout test (zero patient overlap).<br>Strict holdout protection: `test.csv` is NEVER evaluated. |
| **8** | **Performance Tracking** | **COMPLETE** | Distinct tracking of validation split metrics, historical test metrics, model confidence scores, and clinical risk levels. |

---

## 2. Model Checkpoint Inventory & Cryptographic Integrity

All checkpoints remain read-only and preserved on disk with verified SHA-256 hashes:

| Checkpoint File | File Size (Bytes) | SHA-256 Cryptographic Hash | Architecture | Registry Role |
|---|---|---|---|---|
| `backend/models/best_model.pth` | 44,796,235 | `650972cbf6b85861bc83cc5e7cc9a77d84a4a601ea2f5c270ab0986d5ed4b1bb` | Standard ResNet-18 | Production Champion (`1.0.0-resnet18-baseline`) |
| `backend/models/resnet18_weighted.pth` | 44,797,131 | `f0b72dc59f0e6d710193ebbe22ea9cc179fd91afb2f1aaf6e874e3acc33fe01d` | Class-Weighted ResNet-18 | Designated Rollback Target (`0.9.0-weighted-resnet18`) |
| `backend/experiments/phase7_8/resnet18_cbam.pth` | 44,831,147 | `ea3071a38a959f49bcaa3618236ac3507232af45840802b6f5782db5685f4f3e` | ResNet-18 + CBAM Attention | Research Candidate (`1.1.0-resnet18-cbam`) |

---

## 3. Persistent Model Registry Architecture

To ensure zero risk of modifying or corrupting the live database, model governance uses an ACID-safe persistent JSON manifest at `backend/models/model_registry.json` managed through `backend/model_registry.py`.

### Registered Model Schema Fields
- `model_id`: String identifier (e.g. `model_resnet18_baseline`)
- `name`: Human-readable model display name
- `version`: Strict SemVer string (e.g. `1.0.0-resnet18-baseline`)
- `architecture`: Network topology (`ResNet-18`, `ResNet-18-CBAM`)
- `description`: Model provenance description
- `checkpoint_path`: Controlled relative path to weights
- `sha256`: Cryptographic SHA-256 hash verified against file
- `file_size_bytes`: Integer byte count
- `registration_date`: ISO 8601 UTC timestamp
- `registered_by`: User email or full name
- `status`: Lifecycle status (`active`, `candidate`, `experimental`, `deprecated`)
- `is_production`: Boolean flag indicating active champion
- `is_rollback_target`: Boolean flag indicating rollback candidate
- `dataset_provenance`: Source dataset split manifest
- `evaluation_provenance`: Split and phase of benchmark evaluation
- `num_classes`: Integer (must be exactly 6)
- `classes`: Diagnostic classes `["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]`
- `input_resolution`: Expected tensor input dimensions `[224, 224, 3]`
- `metrics`: Dictionary of recorded validation metrics (`val_accuracy`, `val_macro_f1`, `val_loss`)
- `training_history_file`: Relative path to training log JSON
- `deployment_status`: Deployment readiness flag (`deployed`, `ready_candidate`, `experimental`)

---

## 4. Deployment & Rollback Safety Policy Guardrails

1. **Preflight Validation Dry-Run:**
   - Both `/api/v1/admin/models/deploy/validate` and `/api/v1/admin/models/rollback/validate` verify:
     - Checkpoint file exists on disk.
     - SHA-256 integrity hash matches registered artifact.
     - Output class count is 6 and matches canonical PAD-UFES-20 labels.
     - Tensor input shape is `[224, 224, 3]` sRGB.
2. **Policy-Enforced Deployment & Rollback Blocks:**
   - Calls to `/api/v1/admin/models/deploy` and `/api/v1/admin/models/rollback` execute the preflight checks.
   - Upon successful verification, they return `HTTP 403 Forbidden` with an explicit policy enforcement payload:
     `"detail": "Actual model deployment/rollback is disabled by safety policy. The current production champion 1.0.0-resnet18-baseline (ResNet-18) remains active."`
   - Every attempt is permanently recorded in the system audit log with actions `model.deployment.blocked_by_policy` or `model.rollback.blocked_by_policy`.

---

## 5. UI Integration

### Admin Dashboard (`AdminDashboard.jsx`)
- **Sub-Tab Navigation:** Added "Model Governance" tab with `CpuIcon`.
- **Production Champion Card:** Highlights active model `1.0.0-resnet18-baseline` (ResNet-18), verified SHA-256 (`650972cb...`), truthful unverified metric provenance status ("Not verified"), and input shape.
- **Candidate Catalog:** Table of registered models with preflight check triggers.
- **Dry-Run Validation Box:** Shows preflight checklist status.
- **Safety Policy Badges:** Explicit alerts explaining that actual deployment and rollback are disabled by policy.

### Data Scientist Dashboard (`DataScientistDashboard.jsx`)
- **Harmonized Specs:** Production champion displayed as `1.0.0-resnet18-baseline` (ResNet-18).
- **Section 5: Training History & Learning Curves:**
  - Dropdown to select model (`1.0.0-resnet18-baseline`, `0.9.0-weighted-resnet18`, `1.1.0-resnet18-cbam`).
  - Hyperparameter grid (Epochs, Batch Size, LR, Fine-tuning, Best Epoch, Best Val F1).
  - SVG Loss Convergence Curve (Train Loss vs Val Loss across epochs).
  - SVG Macro-F1 Progression Curve (Train F1 vs Val F1 across epochs).
  - Epoch progression table with highlighted best validation checkpoint.

---

## 6. Verification and Regression Test Coverage

- **Backend Test Suite (`backend/tests/test_module18_model_management.py`):** 25 automated tests covering all 8 requirements, error handling, duplicate rejection, SHA-256 checks, training history API, preflight dry-runs, safety blocks, RBAC, and test set protection.
- **Report & Notification Suite (`backend/tests/test_reports_and_notifications.py`):** 5 automated tests verifying version harmonization and report generation.
- **Frontend Test Suite (`frontend-react/test-module18-frontend.cjs`):** 6 tests verifying Admin Model Governance tab, Data Scientist learning curves, SVG charts, and policy banners.
- **Production Build:** `npm.cmd --prefix frontend-react run build` built successfully with zero errors.
