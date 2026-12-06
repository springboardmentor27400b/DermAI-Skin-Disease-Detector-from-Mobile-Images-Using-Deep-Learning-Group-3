# DermAI

DermAI is an Infosys Springboard internship project exploring skin-image quality assessment, preprocessing, case workflows and research-oriented skin disease classification. It is not a diagnostic service.

Project architecture, implementation notes, known limitations, and setup guidance are in [DERMAI_FINAL_PROJECT_DOCUMENTATION.md](DERMAI_FINAL_PROJECT_DOCUMENTATION.md). Historical model experiments are summarized in [MILESTONE2_REPORT.md](MILESTONE2_REPORT.md).

The [task-oriented user guide](DERMAI_USER_GUIDE.md) covers the main application workflows. The project documentation records implementation details, limitations, and setup guidance.

[DEPLOYMENT.md](DEPLOYMENT.md) describes local Compose limits and a recommended Render setup, with exact manual steps; [production.env.example](production.env.example) contains provider-neutral placeholders only. The project is not currently hosted.

## Application architecture

- **Frontend:** React 19 and Vite in `frontend/`. Public pages are `/` (Home), `/about`, `/login` and `/register`. Authenticated workspace routes include role-specific dashboard, cases, history, notifications, profile, analysis and dataset views.
- **Backend:** FastAPI in `backend/app/`, SQLAlchemy persistence and PostgreSQL, JWT authentication with logout revocation, audit logging and backend-enforced role permissions.
- **Image workflow:** Authenticated standalone Image Upload & Preprocessing in the Image Workbench, plus separate image upload and association in Cases. Upload validation, EXIF orientation, RGB conversion, aspect-preserving 512×512 white-letterbox preprocessing and technical quality checks are shared.
- **ML:** Training and evaluation live in `backend/ml/`; these are separate from normal API startup. Inference loads a local checkpoint only when configured. No checkpoint means prediction returns a clear unavailable response.

## Roles and workflows

Public registration provisions patient accounts. The existing roles are patient, clinician, researcher, data scientist and administrator. The dashboard sidebar has a role-specific History item. Patients also have a database-backed inbox for clinician follow-up events on their own cases. Inbox records are persistent and markable as read; no email, SMS, or scheduled reminders are sent. Protected API access remains enforced by the backend. Follow-up status is stored separately from analysis status and cannot create a diagnosis.

The standalone preprocessing workbench supports image preview and editing with a free-form crop frame, eight resize handles, a rule-of-thirds guide, keyboard movement/resizing, rotation and touch/mouse input. Applying a crop creates a derivative for processing while the selected source file is retained byte-for-byte as a separate private upload artifact; the original is not overwritten. The same crop/source pairing is supported by case uploads. When a compatible classifier checkpoint is configured, prediction returns ranked class scores and a Grad-CAM activation preview. The preview is qualitative and does not represent lesion segmentation, a clinical explanation, or a diagnosis. Case access, history and notes remain governed by existing server permissions.

## Image processing and localization

Uploads accept the existing supported formats and limits, validate dimensions and decodability, and retain both the byte-identical selected source and the processed crop derivative when a crop was applied. Without a crop, the existing original-image storage path remains in use. Image-quality checks report resolution, brightness, glare, contrast and sharpness indicators with warnings and recommendations. These are technical photography heuristics, not clinical suitability checks; warnings do not automatically reject an otherwise valid image.

The model input pipeline applies EXIF transpose, RGB conversion, aspect-preserving fit within 512×512 on a white canvas, then a 224×224 resize and ImageNet channel normalization. Training-only flips and small affine transformations are applied during training; validation, test and inference use deterministic preprocessing.

Color/contrast-based lesion localization and ROI crop/mask outputs are experimental visual proposals. They are not trained segmentation and are not validated lesion boundaries. Grad-CAM highlights model activations for a predicted class; it is not a lesion mask or proof of causal reasoning. The dataset audit found no mask or bounding-box annotations, so supervised lesion detection, IoU and mAP cannot be reported. Ground-truth lesion masks or boxes with documented provenance and a validated annotation protocol are needed for that work.

## Dataset and label mapping

The local dataset is the Mendeley skin-lesion dataset (dataset files are excluded from Git). `dataset/metadata.csv` contains 2,298 rows with `img_id`, `diagnostic`, `patient_id` and other fields; the audit matched all 2,298 images, found no corrupt images and no missing patient or lesion IDs. Labels in the source metadata are `ACK`, `BCC`, `MEL`, `NEV`, `SCC` and `SEK`. Training sorts these labels lexicographically to produce a reproducible mapping: `ACK: 0`, `BCC: 1`, `MEL: 2`, `NEV: 3`, `SCC: 4`, `SEK: 5`.

Measured source label counts: ACK 730, BCC 845, MEL 52, NEV 244, SCC 192, SEK 235. The audit detected 15 excess byte-identical copies, none crossing patient IDs. Splits group by connected patient and exact-image content to prevent leakage. The small MEL class and patient-grouped evaluation should be considered when interpreting future metrics.

## Models and status

The configuration-driven model factory supports a baseline CNN, ResNet18, DenseNet121, EfficientNet-B0, MobileNetV3-Small, ConvNeXt-Tiny, ViT-B/16 and Swin-T; DeiT-Tiny uses the `timm` dependency in `requirements-ml.txt`. These are software architecture options, not claims that each model has been trained or evaluated. Training defaults to class-weighted cross-entropy with weights computed from training data only; an optional multiclass focal loss is available through the training configuration. The best checkpoint is selected using validation macro-F1 (validation loss breaks ties) with early stopping. Held-out test evaluation reports accuracy, macro/weighted precision, recall and F1, per-class metrics, confusion matrix, ROC-AUC when defined, and training curves. Model comparison requires identical test manifests and selects using validation results.

See [MILESTONE2_REPORT.md](MILESTONE2_REPORT.md) for verified implementation status, actual training/evaluation results and any remaining blockers. No clinical validation or diagnostic performance claim is made.

Image upload and preprocessing behavior is documented in the project documentation and user guide.

One-epoch, seed-42 comparison on the shared patient-grouped 357-image test split:

| Model | Validation macro-F1 | Test accuracy | Test macro-F1 | Test weighted F1 |
| --- | ---: | ---: | ---: | ---: |
| Baseline CNN | 0.2076 | 0.3613 | 0.2092 | 0.3228 |
| ResNet18 (pretrained) | **0.3983** | 0.4454 | 0.3556 | 0.4261 |
| EfficientNet-B0 (pretrained) | 0.3595 | 0.5014 | 0.3856 | 0.4865 |

ResNet18 is the provisional selected model by validation macro-F1; EfficientNet-B0's higher test metrics did not determine selection. All runs were only one epoch and require longer training before drawing performance conclusions. The selected local checkpoint is `backend/models/resnet18_run2/best_model.pt` (ignored by Git).

## Setup and run

Install backend dependencies in the existing `backend/.venv` using `backend/requirements.txt`. Install frontend dependencies in `frontend/` with `npm install` if needed. After updating the backend, run `create_tables.py` once to add any missing tables. It uses SQLAlchemy `create_all` and does not reset existing rows; the follow-up, workflow-notification, and model-registration tables are additive. No existing database was updated during this completion sprint.

```powershell
# Backend
Push-Location backend
& .\.venv\Scripts\python.exe create_tables.py
& .\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
Pop-Location

# Frontend (separate terminal)
Push-Location frontend
npm run dev
Pop-Location
```

Set `VITE_API_BASE_URL` in the frontend environment when the API is not at `http://127.0.0.1:8000` (for example, `VITE_API_BASE_URL=https://api.example.test`). The local URL is the development fallback.

### Optional local Docker demo

Local Compose files are provided for PostgreSQL, the API, and the production frontend. They were not built or launched in the current environment because Docker/Compose is unavailable here. Copy `.env.example` to `.env`, replace the local PostgreSQL password and JWT secret, then run `docker compose config` and `docker compose up --build`. Open `http://localhost:5173`. The Compose stack binds to loopback and is not production deployment configuration. Its named database and image-storage volumes persist across normal restarts; do not remove them if their data must be kept. The container image intentionally excludes the local dataset, checkpoints, and EDA artifacts.

For ML, use the separate `backend/.venv-ml`; keep it separate from normal backend startup. The environment needs compatible PyTorch/torchvision plus the packages in `backend/requirements-ml.txt`. CUDA is optional; training falls back to CPU where feasible. First inspect dataset, disk and GPU availability before training.

```powershell
# Audit data and annotations (writes ignored aggregate artifacts to backend/eda_outputs)
& .\backend\.venv-ml\Scripts\python.exe -m backend.ml.audit_dataset --metadata dataset\metadata.csv --images dataset\images --output backend\eda_outputs

# Training defaults to corrected Phase A metadata and the hash-pinned Phase B shared splits.
# Use a new, empty output directory for each model; existing checkpoints are never overwritten.
& .\backend\.venv-ml\Scripts\python.exe -m backend.ml.train --architecture baseline_cnn --output backend\models\experiments\baseline_cnn_run1 --seed 42 --epochs 10 --patience 3 --batch-size 2
& .\backend\.venv-ml\Scripts\python.exe -m backend.ml.train --architecture resnet18 --output backend\models\experiments\resnet18_run1 --seed 42 --epochs 10 --patience 3 --batch-size 2
& .\backend\.venv-ml\Scripts\python.exe -m backend.ml.train --architecture efficientnet_b0 --output backend\models\experiments\efficientnet_b0_run1 --seed 42 --epochs 10 --patience 3 --batch-size 2
# Optional, memory-intensive Transformer experiment. Start with a small batch and a new output directory.
& .\backend\.venv-ml\Scripts\python.exe -m backend.ml.train --architecture vit_b_16 --output backend\models\experiments\vit_b_16_run1 --seed 42 --epochs 10 --patience 3 --batch-size 2

# Evaluation requires an explicit checkpoint and always uses the hash-pinned Phase B test split.
& .\backend\.venv-ml\Scripts\python.exe -m backend.ml.evaluate --checkpoint backend\models\experiments\resnet18_run1\best_model.pt --output backend\models\experiments\resnet18_run1\evaluation
```

Repeat evaluation with each explicit checkpoint. Training writes checkpoints, class mapping, configuration, provenance and history under `backend/models/`; the Phase A/B manifests remain shared, read-only inputs. Set `DERMAI_MODEL_PATH` to a selected checkpoint when starting the API to enable inference.

## Checks

```powershell
& .\backend\.venv\Scripts\python.exe -m pytest --basetemp=backend\.pytest-temp backend\tests -q -rs
Push-Location frontend; npm test; npm run lint; npm run build; Pop-Location
& .\backend\.venv-ml\Scripts\python.exe -m compileall -q backend\ml backend\app\routers\images.py backend\app\core\image_quality.py backend\app\core\image_processing.py
```

Latest verification on 6 December 2026: backend full suite **261 passed, 0 failed, 3 skipped** (36.84 seconds; two warnings); frontend tests **17 passed, 0 failed**; lint, Python compilation, migration checks, whitespace checks, and production build passed. The skips require optional local model/image artifacts or an approved real-inference image. The migration suite verifies the widened model-version columns on fresh and existing SQLite schemas. These checks use isolated databases and mocked prediction paths; they did not use a trained model for real-image inference. Live camera capture and PDF report viewing have previously been confirmed by the user. Crop gesture/zoom, responsive layout, signed-media browser refresh, and other live authenticated browser workflows remain unverified. Docker configuration is prepared but unverified because Docker is unavailable. See the project documentation and [deployment guide](DEPLOYMENT.md) for implementation scope and deployment limits.

Processed images and profile photos are now returned through scoped 15-minute signed media URLs; direct static paths are removed and covered by backend tests. Treat a signed URL as a temporary bearer link. The EDA static route must contain only approved, non-sensitive aggregate/demo assets.

## Responsible use

Image quality feedback is preliminary and cannot determine whether an image is medically adequate. ROI localization is experimental. Any classifier prediction is research output only, may be wrong or uncalibrated, and must not be used as a diagnosis or substitute for professional medical evaluation.
