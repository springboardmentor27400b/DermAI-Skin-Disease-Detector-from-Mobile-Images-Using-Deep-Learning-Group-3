# DermAI

Springboard Capstone Project - Group 3

DermAI is a skin-lesion image upload and review application. It is not a medical diagnostic system.

See the [project documentation](docs/PROJECT_DOCUMENTATION.md) for the architecture, data flow, configuration, limitations, and deployment notes. The [API reference](backend/API.md) summarizes endpoint families; the live FastAPI schema is available at `/docs` while the backend is running.

The web application includes role-based accounts, patient and clinician dashboards, case history, mobile browser camera/gallery upload, image quality review, model explanations, PDF/CSV/JSON reports, notifications, user-scheduled reminders, and an admin/ML-engineer model registry. See [`deliverables/MODULE_CHECKLIST.md`](deliverables/MODULE_CHECKLIST.md) for the complete 19-module status and the external evidence still needed.

## Project layout

- `frontend/` contains the React web client, native mobile client, legacy web client, and uploader.
- `backend/` contains the FastAPI application, API tests, deployable checkpoints, and database configuration.
- `backend/database/` is the local SQLite location. Docker Compose uses PostgreSQL instead.
- `ml/training/` contains classifier and segmentation training entry points; shared ML code and evaluation tools live in `ml/`.
- `ml/dashboard/` contains the research and training dashboard. ML tests live in `ml/tests/` and API tests in `backend/tests/`.
- `data/` is for local datasets, `deliverables/` for generated reports and experiment outputs, and `infra/` for deployment templates.

## Dataset

The project uses **PAD-UFES-20 only**. Keep the extracted dataset at `data/PAD-UFES-20/` with its `metadata.csv` and `images/` directory. The dataset has six labels: ACK, BCC, MEL, NEV, SCC, and SEK. No other lesion dataset is included.

The PAD-UFES-20 source record is [Mendeley Data](https://data.mendeley.com/datasets/zr7vgbcyr2/1). The source images are not redistributed by this project.

## Run the backend

From the parent project folder, start the API on Windows with:

```powershell
.\start_backend.bat
```

Or from `dermai/backend`, install the backend dependencies and run Uvicorn:

```powershell
..\.ml-venv\Scripts\python.exe -m pip install -r requirements-dev.txt
..\.ml-venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Open `http://localhost:8000` for the app and `http://localhost:8000/docs` for the API. Set `SECRET_KEY` and the optional administrator credentials through environment variables for local or deployed use.

The local SQLite database is created at `backend/database/dermai.db` regardless of the launch directory. Test databases are stored under `backend/tests/.data/`; both locations are ignored by Git.

## Run the project with Docker

Docker Compose starts PostgreSQL, the FastAPI backend, and the React frontend. The backend also keeps serving the legacy UI at `http://localhost:8000/` and the React UI at `http://localhost:8000/uploader/`; the standalone React frontend is at `http://localhost:3000/`.

1. Install and start Docker Desktop, then open a terminal in the project root.
2. Create the ignored local environment file and generate fresh secrets:

   ```powershell
   if (-not (Test-Path .env)) { Copy-Item .env.example .env }
   python -c "from pathlib import Path; import secrets; p=Path('.env'); t=p.read_text(); t=t.replace('replace-with-a-random-secret', secrets.token_urlsafe(48)); t=t.replace('replace-with-a-url-safe-random-password', secrets.token_urlsafe(32)); p.write_text(t)"
   ```

   Set `ADMIN_EMAIL` and `ADMIN_PASSWORD` in `.env` only if you want the backend to seed an administrator at startup. `WITH_TORCH=1` enables CPU model inference when local checkpoints are present in `backend/models`; set it to `0` for a smaller image when running without checkpoints.
3. Build and start all services:

   ```powershell
   docker compose up --build -d
   ```
4. Open `http://localhost:3000`. Check API health at `http://localhost:8000/api/health` and view service logs with `docker compose logs -f`.
5. Stop the containers with `docker compose stop`. Restart with `docker compose restart`. Rebuild after Dockerfile or dependency changes with `docker compose up --build -d`. Remove containers and the network with `docker compose down`; named database and upload volumes remain. `docker compose down -v` also deletes those persistent volumes.

The Compose file stores PostgreSQL data in `pgdata` and uploaded images in `uploads`; neither is removed by `docker compose down`. PostgreSQL is bound to localhost only. Docker ignores local datasets, virtual environments, caches, and `.pt`/`.pth` checkpoints. Compose mounts your local `backend/models` read-only for inference. Optional SMTP, Google OAuth, and chat-provider settings can be added to `.env` locally or to the Render API service environment without putting credentials in source control.

## Deploy on Render

The root `render.yaml` defines a Docker API service, a Docker frontend service, and managed PostgreSQL. In Render, create a Blueprint from this repository and select the `Prasanna` branch. Render supplies the database URL and signing secret and routes frontend API calls over its private network. Enter the frontend service URL as `BASE_URL`, plus `ADMIN_EMAIL` and `ADMIN_PASSWORD` if you want an administrator seeded; set SMTP or OAuth credentials in the API service environment when enabling those features.

The API service has a persistent disk at `/app/data` for uploads. Persistent disks and durable Postgres plans are paid Render resources; review the plan and disk size before applying the Blueprint. The source repository does not contain model checkpoints because `.pt` and `.pth` files are ignored. The Render Blueprint therefore omits PyTorch by default and runs the existing demo mode until you place checkpoint files and their matching metadata under `/app/data/models` on the attached disk and enable `WITH_TORCH=1`. Increase the API plan if model inference needs more memory. Render free web services do not support persistent disks, so uploaded images require the paid API plan configured in `render.yaml`.

## Native mobile app

The Expo Android/iOS client lives in [`frontend/mobile`](frontend/mobile/README.md). It includes patient and clinician sign-in, photo capture/gallery selection, image quality confirmation, analysis results with explainability maps, history, case browsing, and the text-only assistant. Set `EXPO_PUBLIC_API_URL` in `frontend/mobile/.env` to the backend's HTTPS `/api` origin before launching it with Expo. Android and iOS JavaScript bundle exports are documented there; store signing and submission are separate steps.

## AWS deployment template

`infra/aws/` contains Terraform for an HTTPS Application Load Balancer, ECR, ECS Fargate, PostgreSQL RDS, encrypted EFS uploads, Secrets Manager credentials, CloudWatch logs/alarms, and CPU autoscaling. It is a deployment template, not an already provisioned service. Review the plan and estimated AWS charges in your account before applying it. Follow [`infra/aws/README.md`](infra/aws/README.md); the first Terraform apply creates the empty registry and infrastructure with zero tasks, then you build and push the model-enabled image and apply again with a task count above zero.

## Model status

Four ImageNet-initialized CNN architectures have been fine-tuned on PAD-UFES-20: ResNet50, DenseNet121, EfficientNet-B0, and MobileNetV3-Large. The training comparison also includes Swin-T by default and supports optional ConvNeXt-Tiny, ResNet50 multi-scale feature fusion, and ViT-B/16, plus focal loss and tunable learning rates, weight decay, and label smoothing. Extended ResNet50 and EfficientNet-B0 candidates are also saved as `backend/models/resnet50_extended.pt` and `backend/models/efficientnet_b0_extended.pt`; the backend discovers compatible checkpoints at startup. The baseline comparison is in [`deliverables/pad_ufes20_training/REPORT.md`](deliverables/pad_ufes20_training/REPORT.md), with extended-run reports for [ResNet50](deliverables/pad_ufes20_training_extended/REPORT.md) and [EfficientNet-B0](deliverables/pad_ufes20_training_efficientnet_extended/REPORT.md). The deployable soft-voting ensemble uses validation-selected compatible checkpoints. Swin-T enters that ensemble after a checkpoint is trained and the evaluator is run; see [`ml/SWIN_ENSEMBLE.md`](ml/SWIN_ENSEMBLE.md). These small, imbalanced PAD-UFES-20 results are research metrics, not diagnostic performance. The classifiers have no normal-skin class.

To reproduce training from the `dermai` project directory, install `ml/requirements.txt` into a Python 3.12 environment, then run:

```powershell
.\.ml-venv\Scripts\python.exe -m pip install -r ml\requirements.txt
.\.ml-venv\Scripts\python.exe ml\training\train_pad_ufes20.py --epochs 4 --patience 2 --batch-size 16
```

Launch the optional research dashboard with `.\.ml-venv\Scripts\python.exe -m streamlit run ml/dashboard/app.py`.

Run backend API tests from `backend/` with `..\.ml-venv\Scripts\python.exe -m pytest tests`, or ML tests from the project directory with `.\.ml-venv\Scripts\python.exe -m pytest ml\tests`.

To tune one architecture, pass `--tune --models efficientnet_b0`. The sweep uses validation macro-F1 to select among a small set of learning-rate, loss, and label-smoothing settings, then retrains the selected configuration before evaluating the held-out test split. Tuning writes a trial summary under `deliverables/pad_ufes20_training/` and can take several training runs.

Each PAD-UFES-20 run also writes validation and held-out test metrics to JSON, per-class precision, sensitivity/recall, specificity, F1, one-vs-rest ROC-AUC and support to `test_classification_report.csv`, test probabilities to `test_predictions.csv`, and numeric/image confusion matrices. `test_class_confusion_matrices.csv` and the Streamlit dashboard expose one-vs-rest TP/TN/FP/FN matrices for each class. The cross-model comparison CSV and report include macro precision, sensitivity/recall, specificity, F1, ROC-AUC, accuracy, balanced accuracy, and Matthews correlation coefficient. These reports use the held-out test split only for final reporting; model and tuning selection use validation macro-F1.

Image quality is assessed by the backend before a photo is saved; poor-quality or visibly obscured images are sent back for recapture. Quality review and storage do not require a classifier checkpoint. `POST /api/analysis` returns HTTP 503 if no compatible checkpoint can be loaded.

For upload routes and response details, see [`backend/API.md`](backend/API.md). Dataset limitations and provenance are in [`deliverables/dataset_sources.md`](deliverables/dataset_sources.md).
