# DermAI project notes

DermAI is an authenticated image-upload and case-review prototype. It stores original uploads, keeps processed previews separately, provides image-quality guidance, and exposes case and history APIs. It is not a medical diagnostic system.

## Dataset and model state

PAD-UFES-20 is the only dataset, kept locally at `../data/PAD-UFES-20/`. It has six source labels: ACK, BCC, MEL, NEV, SCC, and SEK. Four PAD-only classifier architectures are available, along with extended ResNet50 and EfficientNet-B0 candidates; see the [baseline report](pad_ufes20_training/REPORT.md), [extended ResNet50 report](pad_ufes20_training_extended/REPORT.md), [extended EfficientNet-B0 report](pad_ufes20_training_efficientnet_extended/REPORT.md), and [`dataset_sources.md`](dataset_sources.md).

The backend supports uploads and quality checks without inference. At startup it discovers compatible checkpoints from `backend/models/`; `POST /api/analysis` returns HTTP 503 if none can be loaded. Predictions cover only the six PAD-UFES-20 labels.

## Classification evaluation and ensemble (Module 12)

Run `..\.ml-venv\Scripts\python.exe ml\evaluate_pad_ufes20_ensemble.py` from the project root to evaluate a soft-voting ensemble. It selects the validation-best checkpoint for each architecture, then selects an equal-weight member subset by validation macro-F1; the test split is reporting-only. It verifies the PAD-UFES-20 metadata/split/class fingerprints and writes class-wise TP/TN/FP/FN, sensitivity, specificity, ROC-AUC, MCC, confusion matrices, predictions, and plots to [`pad_ufes20_ensemble/REPORT.md`](pad_ufes20_ensemble/REPORT.md). It also writes a loadable candidate configuration to `backend/models/pad_ufes20_ensemble.ensemble.json`. On backend restart, the registry discovers the candidate; an admin or ML engineer can inspect `/api/models/{id}/evaluation` and activate it with `/api/models/{id}/activate` if appropriate. The ensemble is not selected automatically when another valid model is already active.

## Application architecture

```mermaid
flowchart LR
  B[Browser] --> FE[Web UI]
  FE --> API[FastAPI]
  API --> AUTH[Authentication and access checks]
  API --> IMG[Image validation and quality review]
  IMG --> STORE[Original and processed files]
  API --> DB[(Users, cases, image metadata and analysis history)]
  API --> INF[Optional model-backed inference]
  INF --> REG[PAD-UFES-20 checkpoints in backend/models]
```

Uploads are validated before storage. The original image is preserved, and orientation-corrected RGB previews and normalized tensors are stored separately. Quality measurements are heuristic warnings; they do not establish whether an image is medically suitable. The lesion-region proposal is untrained and is not used as a diagnosis or as a classifier crop.

## Run locally

From the project root on Windows, run the `start_backend.bat` file. Alternatively, from `backend/`, install `requirements-dev.txt` into `.ml-venv` and run:

```powershell
..\.ml-venv\Scripts\python.exe -m pip install -r requirements-dev.txt
..\.ml-venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000/docs` for the API. See [`../backend/API.md`](../backend/API.md) for upload and retrieval routes. No model is needed for upload or quality review.

## Limits

PAD-UFES-20 is from one Brazilian center and is class-imbalanced; the broad NEV label does not identify a nevus subtype. The project has trained classifiers but no lesion-mask model. The held-out split contains only 10 MEL cases. External validation, bias analysis, consent, privacy controls, and clinical review would be required before any clinical use.
