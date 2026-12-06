# DermAI Deployment Guide

## Status and supported target

The checked-in `compose.yaml` is a **local integration/demo stack**, not a cloud deployment. It starts PostgreSQL, the FastAPI API, and a production-built frontend behind Nginx. Ports bind to loopback. Docker was unavailable in the development workspace, so Compose parsing, image builds, startup and health checks are still unverified. No cloud provider, account, credentials, domain or live URL is configured.

The container setup must not be used with real patient information until HTTPS, private storage, database migrations, backups, access controls, logging/retention and the institution's privacy/security review are complete.

## Local Compose setup

Prerequisites: Docker Desktop with Compose, a supported Docker host, and the repository.

1. Review `.env.example`; create a root `.env` only if one does not already exist. Generate unique `POSTGRES_PASSWORD` and `JWT_SECRET_KEY` values and keep `.env` out of Git.
2. Set `CORS_ORIGINS` to the exact browser origin. For this local Compose setup, `http://localhost:5173` is the default.
3. The API image installs CPU-only PyTorch and torchvision for the EfficientNet-B0 checkpoint. Ensure `backend/models/efficientnet_b0_phase_a_b_seed42_run1/best_model.pt` exists, or set `DERMAI_MODEL_PATH` and mount the selected private checkpoint read-only. CPU inference is supported; no GPU is required.
4. From the repository root, run:

   ```powershell
   docker compose config
   docker compose up --build -d
   docker compose ps
   docker compose exec db pg_isready -U dermai -d dermai
   Invoke-RestMethod http://127.0.0.1:8000/health
   Invoke-WebRequest http://127.0.0.1:5173/ -UseBasicParsing
   docker compose exec backend python -m alembic current
   docker compose logs --tail 100 db backend frontend
   ```

5. Smoke-test registration/login, a synthetic image upload, a missing-checkpoint response, role restrictions and reports using synthetic data only. Stop the stack with `docker compose stop`. Do not run `docker compose down -v` when data in named volumes must be retained.

The named PostgreSQL and `/app/storage` volumes persist local data. The media volume must remain private and must be included in backup/restore planning. The application stores uploaded files on a filesystem; cloud object storage is not implemented. Configure a durable private volume mounted at `/app/storage` or implement and verify a private object-storage adapter before using a cloud service.

Compose runs a one-off `migrate` service before starting the API. On a fresh database, it applies all migrations. On an existing unversioned schema, it first compares the schema to the recorded legacy baseline and stamps it only if there are no unexpected table, column, type or index differences; then it applies additive migrations. Take and verify a database backup before first startup against any existing data. A mismatch stops startup without altering the schema.

## Production configuration template

`production.env.example` contains placeholders only. Copy values into the hosting provider's secret/configuration manager; do not commit a populated file. Use:

- `DATABASE_URL`: TLS-protected managed PostgreSQL URL with a least-privilege application user.
- `JWT_SECRET_KEY`: generated high-entropy secret, kept in the provider's secrets manager and rotated under an operational plan.
- `CORS_ORIGINS`: comma-separated exact HTTPS frontend origins. The API rejects wildcards and values containing paths.
- `DERMAI_MODEL_PATH`: path to a privately provisioned, provenance-checked checkpoint inside an ML-enabled API image/volume. A missing or incompatible checkpoint must leave inference unavailable; never substitute mock predictions.
- `VITE_API_BASE_URL`: public HTTPS API URL baked into the frontend build.
- Persistent private media: mount the provider's durable encrypted storage at `/app/storage`, with backups and retention controls. Do not expose this path through a public static server.

The template is provider-neutral and intentionally does not invent a cloud service, bucket, domain, secret or credential. Pick a provider and confirm that its filesystem/networking/security behavior matches the app before provisioning.

## Recommended first hosted research demo: Render

For a synthetic-data or otherwise institution-approved research demo, Render is the most direct fit for the current Dockerized FastAPI API, Vite static frontend, PostgreSQL database, and filesystem-backed uploads. Render supports Docker web services, static sites, managed PostgreSQL, TLS, and persistent disks. Check current [Render service types](https://render.com/docs/service-types), [FastAPI deployment guide](https://render.com/docs/deploy-fastapi), [persistent disk limits](https://render.com/docs/disks), and [pricing](https://render.com/pricing) before creating paid resources. Pricing changes; budget for a paid API instance, database, and disk. The persistent disk requires a paid service, binds the API to one instance, and removes zero-downtime deploys. Start with at least 2 GB RAM for the PyTorch API and load-test it before relying on the chosen size.

This is a deployment convenience recommendation, not approval to store real patient information. Obtain the institution's privacy/security approval and verify contractual, regional, encryption, access, retention, backup, and incident-response requirements first. The project has not implemented cloud object storage; the disk is a single-instance storage design and needs a separate backup/restore plan. The classifier checkpoint is not in the repository or API image. Keep predictions unavailable until an approved checkpoint is provisioned privately and tested; do not commit a checkpoint or substitute mock results.

### Render dashboard setup

1. Ensure the reviewed project is available in a private GitHub repository and contains the current changes. Create a Render account and connect that repository. Do not publish the repository or commit `.env`, user data, checkpoints, or credentials.
2. Create a **PostgreSQL** service in the same region as the API. Set a database name and user. Use its **internal** connection URL. In the API environment, set `DATABASE_URL` to that URL with the SQLAlchemy driver prefix `postgresql+psycopg://` (the application requirements install psycopg). Keep TLS required for any connection that leaves the provider's private network.
3. Create a **Web Service** from the repository. Choose **Docker**, Dockerfile path `backend/Dockerfile`, and repository-root build context. Set the health check path to `/health`. Set a paid instance with at least 2 GB RAM to start. Add a persistent disk mounted at `/app/storage`; confirm the plan's disk size and single-instance/deploy behavior before saving.
4. Add these API environment variables in Render's Environment page. Enter secrets through the dashboard, not in Git:

   ```text
   DATABASE_URL=postgresql+psycopg://<db-user>:<url-encoded-password>@<internal-host>:5432/<db-name>
   JWT_SECRET_KEY=<unique high-entropy secret>
   JWT_ALGORITHM=HS256
   ACCESS_TOKEN_EXPIRE_MINUTES=30
   CORS_ORIGINS=https://<frontend-service>.onrender.com
   DERMAI_STORAGE_ROOT=/app/storage
   DERMAI_MODEL_PATH=/app/models/<privately-provisioned-checkpoint>/best_model.pt
   DERMAI_SEGMENTATION_MODEL_PATH=/app/models/isic2018_task1_unet_cpu/best_model.pt
   ```

   Generate a secret locally with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. The model paths above only work after a separately reviewed private artifact provisioning method exists; unset them when the artifacts are absent so the API reports inference unavailable. Do not mount patient media or model files into a public path.
5. In the API service's **Pre-Deploy Command**, enter `python migrate.py`. Confirm a verified database backup exists before applying migrations to an existing database. Migration errors must stop the release; do not use `create_tables.py` as a production migration.
6. Create a **Static Site** from the same repository. Set the root directory to `frontend`, build command to `npm ci && npm run build`, and publish directory to `dist`. Set build-time environment variable `VITE_API_BASE_URL=https://<api-service>.onrender.com`. Add a rewrite rule `/*` → `/index.html` with action **Rewrite** for client-side workspace routes. Use the resulting exact HTTPS origin as the API's `CORS_ORIGINS` value, then redeploy the API if it changed.
7. Add a custom domain only after choosing and configuring DNS. Enable the provider-managed TLS certificate, set the exact custom frontend origin in API `CORS_ORIGINS`, and rebuild/redeploy the frontend with the final `VITE_API_BASE_URL`.

### After deployment

Run these commands from PowerShell after replacing the example URLs with the service URLs shown in the Render dashboard:

```powershell
$api = "https://<api-service>.onrender.com"
$web = "https://<frontend-service>.onrender.com"
Invoke-RestMethod "$api/health"
Invoke-WebRequest "$web/" -UseBasicParsing
```

Then inspect the Render API and database logs, confirm the current Alembic revision in the service shell with `python -m alembic current`, register a synthetic patient account, verify login/logout, and test authorization denials using synthetic records. Upload a synthetic image, confirm it remains available after an API restart, exercise case/history/notifications/reports/admin analytics, and verify the no-checkpoint prediction state. Keep a copy of deployment logs without tokens, passwords, patient content, or signed media URLs. Take a PostgreSQL backup and separately back up `/app/storage`; run a restore drill before treating either as recoverable.

There is no live URL today. Do not point public users at this prototype until the browser/device QA, model artifact decision, provider security review, database backup/restore, and live smoke tests are complete.

## Schema and release process

Schema changes are versioned under `backend/alembic/versions/`. The initial revision records the legacy core schema; a second revision adds workflow, follow-up, notification and model-registry tables. `backend/create_tables.py` remains for local compatibility and is not used by Compose.

### Database backup and rollback

Before a release, make a consistent PostgreSQL backup (for example `pg_dump --format=custom`) and verify it can be restored to a disposable database. Back up the private `/app/storage` volume separately. Record the current Alembic revision with `alembic current`. Apply the release and check the target revision and application health. Restore the database and media backup together to roll back data. The baseline downgrade drops legacy tables, so production rollback should restore a backup or use a reviewed forward migration; do not run `alembic downgrade base` against production data.

Deploy the frontend and API behind HTTPS with a reverse proxy/WAF and restricted origins. Keep PostgreSQL and media storage private. Limit administrative access, configure backups and restore drills, redact sensitive data from logs, set retention/deletion rules, and monitor errors, resource use, database connections and storage capacity. Add a readiness check that verifies required dependencies; the current `/health` endpoint only confirms that the API process responds.

The API image now includes CPU PyTorch/torchvision and Compose defaults to the locally verified EfficientNet-B0 checkpoint path. Docker was unavailable during implementation, so image build, container checkpoint load, Compose startup and container inference remain unverified here. The checkpoint artifact is currently supplied from the host via a read-only bind mount; distribute it through a private artifact channel and never publish it publicly.

## ISIC 2018 Task 1 segmentation

The repository includes `backend/ml/train_segmentation.py`, which audits one-to-one Task 1 image/mask pairs, rejects dimension or binary-mask errors and exact-duplicate image leakage, makes deterministic 70/15/15 splits, trains a compact U-Net on CPU, selects its threshold on validation masks, and reports Dice/IoU only against the held-out Task 1 test masks. It never reads Task 3 class labels. The downloaded dataset remains outside Git; retain its upstream license/attribution files. See `backend/ml/ISIC_2018_TASK1_ATTRIBUTION.md` for license and citation details.

Example after downloading and extracting the official archives:

```powershell
python -m backend.ml.train_segmentation `
  --image-dir dataset/external/isic_2018_task1/images `
  --mask-dir dataset/external/isic_2018_task1/masks `
  --output-dir backend/models/isic2018_task1_unet_cpu `
  --epochs 6 --batch-size 4 --base-channels 8 --cpu-threads 4
```

This produces `best_model.pt`, split manifests, training history and actual test metrics under the ignored model artifact directory. With the standard output path above, local inference discovers the checkpoint automatically; Compose also mounts it read-only and defaults to that path. For a custom checkpoint, set `DERMAI_SEGMENTATION_MODEL_PATH` explicitly and keep the checkpoint private.

Validated run in this workspace: 2,594 audited pairs (1,815 train / 389 validation / 390 test), CPU U-Net, 8 base channels, 256 × 256 input, six epochs, seed 42. The best validation checkpoint (epoch 6, threshold 0.4) reached Dice 0.8337 / IoU 0.7453; the untouched 390-image test split reached Dice 0.8447 / IoU 0.7607. A held-out image also passed application inference and produced saved mask, overlay and ROI artifacts. These are research metrics, not clinical validation. If no compatible checkpoint is present, the API uses its clearly labelled heuristic fallback.

## Deployment verification checklist

- [ ] Select provider, region, domain, data residency and account owner.
- [ ] Set DNS and HTTPS/TLS; configure exact `CORS_ORIGINS` and `VITE_API_BASE_URL`.
- [ ] Provision private managed PostgreSQL, durable encrypted media storage, secrets manager, backup/restore and monitoring.
- [x] Create and test versioned schema migrations against fresh and legacy disposable SQLite databases.
- [ ] Build frontend and API images; scan dependencies/images; verify the ML runtime and approved checkpoint in Docker.
- [ ] Confirm `/health` and database readiness, database connectivity, media persistence across restart, and logs without secrets or patient content.
- [ ] Smoke-test synthetic-data patient, clinician, researcher/data-scientist and admin journeys; confirm authorization failures as well as success paths.
- [ ] Confirm Top 1, 3 and 6 saved predictions, unavailable-model behavior, report parity, signed-media expiry/access, and notification/follow-up state in Docker.
- [ ] Review backups, restoration, retention/deletion, incident response and access audit with the responsible organization.
- [ ] Record sanitized logs, screenshots, image digests, migration revision, test evidence, deployment date and live URL.

Do not describe the system as hosted or deployed until these checks pass against the live service. No GPU training, cloud provisioning or live deployment was performed as part of the current work.
