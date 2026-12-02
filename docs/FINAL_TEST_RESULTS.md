# DermAI — Consolidated Final Test & Verification Results (2026-12-02)

---

## 1. Consolidated Automated Test Summary

| Suite / Check | Passed | Failed / Blocked | Scope | Exit Code |
|---|---:|---:|---|---|
| **Python Bytecode Compilation (`compileall`)** | All targets | 0 | `backend/app/`, `training/`, all `verify_*.py` | `0` |
| **Frontend Production Build (`vite build`)** | Clean bundle | 0 | `frontend/` (`2,159` modules, `3.04 s`) | `0` |
| **`verify_milestone1.py`** | **32** | **3 (Docker localhost)** | Auth, `bcrypt`, JWT, 5-role RBAC, CRUD, upload, clinician assignment, researcher privacy, live TestClient prediction/Grad-CAM; 3 Docker URLs `[WinError 10061]` | `1` *(3 Docker URLs)* |
| **`verify_milestone2.py`** | **12** | 0 | Splits, IQA, 224×224 preproc, localization, checkpoints, E2E predict + Grad-CAM, Phase 4 metrics, ML APIs/artifacts, security, audit logs | `0` |
| **`verify_milestone2_phase2.py`** | **23** | 0 | IQA blur/exposure/contrast/corrupt/tiny, EXIF, grayscale, 224×224 padding, bbox/mask/overlay/ROI, vignette & blank graceful fail, security, disclaimers | `0` |
| **`verify_milestone2_phase3.py`** | **19** | 0 | Preserved EffNet-B0 + MV3 checkpoints/hashes, 5-epoch MV3 logs/history, splits, baseline selection by Val Macro F1, Deferred ResNet-50, `/ml/experiments` RBAC | `0` |
| **`verify_milestone3.py`** | **8** | 0 | Swin-T checkpoint strict load, baseline + Exp 1–3 history intact, Swin-T & Soft Ensemble 329-image metrics, `/predict` top-3 + `model_version`, `/ai/gradcam` + `target_layer`, `/ml/artifacts/*` for Swin-T & Ensemble | `0` |
| **`verify_milestone4.py`** | **6** | 0 | Multi-run `/cases/{id}/predictions`, protected JSON/CSV reports (`403` unassigned vs `200` assigned), all 4 notification events + mark-read, `/health` & `/admin/system-health` latency telemetry, audit logs (`CASE_REPORT_GENERATED`, `CLINICAL_REVIEW_SUBMITTED`) | `0` |
| **Combined Totals** | **100** | **3 (Docker localhost)** | **All 100 isolated backend/ML checks pass; 3 local Docker daemon checks blocked** | — |

---

## 2. Preserved Model Checkpoint SHA-256 Hashes

| Checkpoint File | SHA-256 Digest | Status |
|---|---|---|
| `training/outputs/efficientnet_b0_best.pth` | `9259C28FAB8195B6FCBE5B8186D295FC50ADF3376F66945FE55D1F48B6EB9AFE` | Unchanged (Active Baseline) |
| `training/outputs/mobilenet_v3_5epoch/mobilenet_v3_5epoch_best.pth` | `ED9CF9CA06D7E61816026A9839EA980C3A6D00B5EEEE8F4ED10CDC0C1B310473` | Unchanged |
| `training/outputs/swin_t/swin_t_best.pth` | `CA0FFFAAC0760D9F0C471D37387577076059A3F8546E5054D3EECAACFDA55492` | Verified |

---

## 3. Blocked Live Docker Checks & Exact Manual Commands

- **Root Cause:** Local terminal has `No Windows docker.exe on PATH` and WSL `docker ps` returns `permission denied while trying to connect to the docker API at unix:///var/run/docker.sock`. Thus the 3 live localhost checks (`127.0.0.1:8000/health`, `127.0.0.1:8000/docs`, `127.0.0.1:8080/`) are marked **BLOCKED** pending manual execution from Docker Desktop / an authorized shell.

Run from `DermAI/`:
```powershell
docker compose -f docker-compose.yml -f docker-compose.recovery.yml -f docker-compose.dataset.yml build backend frontend
docker compose -f docker-compose.yml -f docker-compose.recovery.yml -f docker-compose.dataset.yml up -d
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-WebRequest http://127.0.0.1:8000/docs -UseBasicParsing | Select-Object StatusCode
Invoke-WebRequest http://127.0.0.1:8080 -UseBasicParsing | Select-Object StatusCode
```
