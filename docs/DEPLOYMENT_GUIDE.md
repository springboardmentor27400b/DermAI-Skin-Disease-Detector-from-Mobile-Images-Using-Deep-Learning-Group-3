# DermAI — Deployment Guide (Local & Docker)

> **Medical Safety Disclaimer:** DermAI is a **research, screening, and clinical decision-support prototype**. It is **not** an autonomous medical diagnosis system or certified clinical device.

---

## 1. Architecture & Container Services

DermAI runs via Docker Compose using two application containers on an internal bridge network (`dermai-network`):

| Service | Container | Port Binding | Base / Build |
|---|---|---|---|
| **Backend API** | `dermai-backend` | `127.0.0.1:8000` -> `8000` | `backend/Dockerfile` (`python:3.13-slim`, Uvicorn + FastAPI) |
| **Frontend SPA** | `dermai-frontend` | `127.0.0.1:8080` -> `80` | `frontend/Dockerfile` (`node:20-alpine` -> `nginx:alpine`) |

### Preserved Compose Overlays
- `docker-compose.yml`: Core backend and frontend services with named/bind volumes (`./backend/uploads`, SQLite DB volume/bind, `.env.docker`).
- `docker-compose.recovery.yml`: Recovery/preserved checkpoint and DB overlay.
- `docker-compose.dataset.yml`: Read-only mount for local PAD-UFES-20 dataset metadata and extracted images.

> **Important:** Do **not** run `docker compose down -v` if you want to preserve database records or uploaded patient images.

---

## 2. Backend Docker Build Dependencies (`backend/requirements.docker.txt`)

- Added `scipy==1.18.1` (compatible with Python `>=3.12` and `numpy==2.5.2`) to resolve `ModuleNotFoundError: No module named 'scipy'` triggered by `backend/app/iqa.py` (`import scipy.ndimage as ndi`).
- Includes `fastapi==0.143.2`, `uvicorn==0.44.0`, `sqlalchemy==2.0.49`, `torch==2.14.1+cpu`, `torchvision==0.29.1+cpu`, `pillow==12.3.0`, `passlib[bcrypt]`, `python-jose[cryptography]`, and `python-multipart`.
- `.dockerignore` and `backend/Dockerfile` explicitly copy non-checkpoint evaluation artifacts (`evaluation_summary.json`, `test_classification_report.csv`, `training/outputs/model_comparison/`, `mobilenet_v3_5epoch` curves/history, `swin_t` curves/history, and `experiment1` curves) into `/app/training/outputs/...` while excluding `**/*.pth`, `**/*.db`, and `uploads/`.

---

## 3. Exact Docker Rebuild & Start Commands

Run these commands from `DermAI/` in a terminal where the Docker daemon is accessible (PowerShell / Docker Desktop / WSL user in `docker` group):

```powershell
# 1. Inspect current container state (non-destructive)
docker compose -f docker-compose.yml -f docker-compose.recovery.yml -f docker-compose.dataset.yml ps

# 2. Rebuild images with updated dependencies and ML visualization artifacts
docker compose -f docker-compose.yml -f docker-compose.recovery.yml -f docker-compose.dataset.yml build backend frontend

# 3. Recreate containers without deleting volumes (-v is NEVER used)
docker compose -f docker-compose.yml -f docker-compose.recovery.yml -f docker-compose.dataset.yml up -d

# 4. Verify container health and API endpoints
docker compose -f docker-compose.yml -f docker-compose.recovery.yml -f docker-compose.dataset.yml logs --tail=60 backend
```

### Live Container Smoke Checks (After Rebuild)
```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-WebRequest http://127.0.0.1:8000/docs -UseBasicParsing | Select-Object StatusCode
Invoke-WebRequest http://127.0.0.1:8080 -UseBasicParsing | Select-Object StatusCode
```

---

## 4. Environment Configuration & Production Hardening Checklist

1. **Secrets (`.env.docker` / `.env`):**
   - Set a strong random `SECRET_KEY` (never commit `.env` or `.env.docker`).
   - Set `APP_ENV=production` when deploying outside local demos to disable demo credential seeding.
2. **CORS (`CORS_ORIGINS`):**
   - Defaults to `http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080,http://127.0.0.1:8080`.
   - Restrict to your deployed frontend origin(s) in production.
3. **Database:**
   - Prototype uses SQLite (`dermai.db` with `PRAGMA foreign_keys=ON` and auto-migration on startup).
   - For multi-worker production scaling, migrate to PostgreSQL per `docs/DATABASE_SCHEMA.md`.
4. **TLS / Reverse Proxy:**
   - Terminate HTTPS in front of `dermai-frontend` and `dermai-backend` before exposing beyond `127.0.0.1`.
