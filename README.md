# DermAI: skin-lesion screening from smartphone images

Screening and clinical decision-support tool. **Not a medical diagnostic system.** Built on the
[PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1) smartphone dataset (6 classes: ACK, BCC, MEL, NEV, SCC, SEK).

## What is in the box
| Area | Where | Status |
|---|---|---|
| Auth: register, login, JWT with sliding refresh, server-side logout (token revocation), password change, forgot/reset password (single-use email link), 5 roles, RBAC, audit log (incl. failed logins) | `backend/app/routers/auth.py`, `deps.py` | Done and tested |
| Google sign-in (OAuth2 authorization-code flow) | `routers/auth.py` | Written, **not tested against Google** (needs your client ID/secret); Apple sign-in not implemented |
| Cases (age, gender, history, allergies, notes, body location), create-case form, follow-up scans on an existing case, image ID, capture date, analysis status (processing/completed/failed) | `routers/cases.py`, `routers/analysis.py`, `frontend/` | Done and tested (API + real-browser test) |
| Image capture and upload: camera/gallery, preview, **crop and rotate editor**, EXIF orientation fix, format/size/resolution validation, **pre-upload quality check with user confirmation**, blur/exposure/contrast/lesion-visible/framing/lesion-cut-off checks | `services/quality.py`, `frontend/` | Done and tested; thresholds need calibration on your data |
| Lesion region (classical baseline), ROI crop, colour normalisation, resize | `services/segment.py`, `preprocess.py` | Baseline; no masks in this dataset, so no U-Net |
| Classification: ResNet50, DenseNet121, EfficientNet-B0, MobileNetV3, ConvNeXt-T, ViT-B/16, Swin-T | `app/ml/archs.py`, `ml/train.py` | **Written, not run** (needs torch + dataset) |
| Class imbalance: weighted CE, focal loss, oversampling; patient-level split; temperature-scaled confidence | `ml/train.py`, `ml/dataset.py` | Split and metrics tested on synthetic data |
| Metrics: acc, balanced acc, macro F1, sensitivity, specificity, AUC-OvR, MCC, per-class TP/TN/FP/FN, confusion matrix | `ml/evaluate.py` | Tested on synthetic data |
| Model comparison + registry, deploy and rollback | `ml/compare.py`, `routers/registry.py` | Done and tested |
| Explainability: Grad-CAM (CNNs), saliency (transformers), lesion overlay | `services/explain.py` | Placeholder map until real weights are loaded |
| Reports: PDF, JSON, CSV with disclaimer | `services/report.py` | Done and tested |
| Dashboards: user, clinician, admin/ML/researcher; notifications | `routers/dashboard.py`, `frontend/` | Done and tested |
| Docker, Compose (Postgres), CI | `backend/Dockerfile`, `docker-compose.yml`, `.github/` | Written, not run here |

Until a checkpoint exists in `models/`, the API runs a **simulated model** (clearly flagged in the UI, reports and `/api/health`).

## Tests
```bash
cd backend && python -m pytest -q            # API tests
pip install playwright && playwright install chromium
BASE=http://localhost:8000 python tests/e2e_browser.py   # drives the real UI (server must be running)
```

## Run it locally (no GPU, simulated model)
```bash
cd backend && pip install -r requirements-dev.txt
ADMIN_EMAIL=admin@example.com ADMIN_PASSWORD='choose-a-strong-one' uvicorn app.main:app --reload
# UI: http://localhost:8000   API docs: http://localhost:8000/docs
python -m pytest -q          # tests
```

## Configuration (environment variables)
| Variable | Purpose |
|---|---|
| `SECRET_KEY` | JWT signing key (required in production) |
| `DATABASE_URL` | e.g. `postgresql://user:pass@host/db` (default: local SQLite) |
| `BASE_URL` | Public URL, used in reset-password emails and Google redirects |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM` | Reset-password email. If `SMTP_HOST` is unset, the email is **printed to the server log** (development) |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` | Enables "Continue with Google". Add `$BASE_URL/api/auth/google/callback` as an authorised redirect URI |
| `ADMIN_EMAIL`, `ADMIN_PASSWORD` | Creates the first administrator |

Schema changes in this version (`users.token_version`, `analyses.image_id`, `analyses.captured`): delete the dev SQLite file, or `ALTER TABLE` on an existing database.

## Train real models
```bash
pip install -r ml/requirements.txt
# 1. download PAD-UFES-20 from the Mendeley link and unzip: folder with metadata.csv + imgs_part_1..3
for a in resnet50 efficientnet_b0 mobilenet_v3_large densenet121 convnext_tiny vit_b_16; do
  python ml/train.py --data /path/to/pad-ufes-20 --arch $a --epochs 25 --loss focal --sampler --out backend/models
done
python ml/compare.py --models backend/models        # table + comparison.csv, best by macro-F1
cd backend && MODEL_DIR=./models uvicorn app.main:app   # best macro-F1 checkpoint is auto-activated
```
Then restart the API (or use the Platform page to deploy/rollback). Check **melanoma sensitivity** before choosing a model:
MEL has only ~52 images, so accuracy and even macro-F1 can hide poor melanoma recall.

## Deploy
```bash
export SECRET_KEY=$(openssl rand -hex 32) ADMIN_EMAIL=you@example.com ADMIN_PASSWORD='...' WITH_TORCH=1
docker compose up --build
```
For AWS/Azure: push the image to ECR/ACR, run on ECS/App Service or Kubernetes, use managed Postgres, put images on S3/Blob
(swap the file writes in `routers/analysis.py`), and terminate TLS at the load balancer.

## Known gaps (be upfront about these in your report)
- **No trained model was produced here.** I could not download the dataset or install torch in my sandbox. Expect to tune and
  validate; do not quote accuracy numbers until you have your own test-split results.
- **PAD-UFES-20 is small (2,298 images) and from one Brazilian centre.** Expect weak generalisation to other populations,
  phones and skin tones; report per-class metrics and Fitzpatrick-stratified results.
- Not implemented: Apple sign-in, rate limiting / account lockout, live in-app camera stream (the phone camera opens through the browser), S3 storage, Redis cache,
  Kubernetes manifests, Prometheus/Grafana, metadata-fusion model (age/location as extra input), a trained lesion segmenter,
  and a React Native app (the web UI is responsive and uses the phone camera via `capture`).
- Quality thresholds in `services/quality.py` are starting values.
- Use de-identified or consented images only. Review data-protection rules (e.g. GDPR/HIPAA/India DPDP) before real patient use.
