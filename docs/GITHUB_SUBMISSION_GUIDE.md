# DermAI — Clean Mentor GitHub Submission Guide

Follow this checklist before pushing code to a mentor evaluation repository so secrets, local databases, patient uploads, virtual environments, and multi-megabyte `.pth` weights are **never** accidentally committed.

---

## 1. Safety Rules Enforced by `.gitignore`

`DermAI/.gitignore` excludes:
- **Secrets & Environment Files:** `.env`, `.env.*`, `*.pem`, `*.key` (`.env.docker` is excluded; only `.env.example` may be tracked).
- **Local Databases:** `*.db`, `*.db-*`, `*.sqlite*`, `dermai.db`, `dermai_recovered.db`.
- **Patient Images & Uploads:** `uploads/`.
- **Large Checkpoints & Intermediate Caches:** `*.pth`, `*.pt`, `*.onnx`, `*.npz`, `splits/`, `**/test_predictions*.csv`, `training/outputs/archived_interrupted_mobilenet_v3/`, `training/outputs/resnet50/`.
- **Backups & Temporary Test Artifacts:** `*backup*`, `database_backup*/`, `/docker_recovery/`, `/Dockerfile.context-audit`, `/docker-compose.recovery.yml`, `/docker-compose.dataset.yml`, `/recover_dermai.py`, `/backend/test_skin.*`, `/backend/gradcam_output.png`.
- **Environments & Build Caches:** `.venv*/`, `venv/`, `__pycache__/`, `*.pyc`, `node_modules/`, `dist/`, `*.log`.

### Included for Reproducibility & Grading
- `backend/` source code, `requirements.txt`, `requirements.docker.txt`, `Dockerfile`
- `frontend/src/`, `package.json`, `Dockerfile`, `nginx.conf`
- `docker-compose.yml`, `.dockerignore`
- `analysis/*.py` & aggregate `analysis/output/*`
- `training/*.py` scripts & aggregate evaluation JSON/CSV/PNG reports under `training/outputs/`
- `verify_milestone1.py`, `verify_milestone2.py`, `verify_milestone2_phase2.py`, `verify_milestone2_phase3.py`, `verify_milestone3.py`, `verify_milestone4.py`
- `README.md`, `README_Milestone2.md`, `README_M3.md`, `docs/*.md`

---

## 2. Exact Safe Verification & Submission Commands

> **Do NOT commit, push, or merge to `main` until you review `git status` and confirm the target remote URL and branch with your mentor.**

Run from `DermAI/`:

```powershell
# 1. Verify current branch and remote
git branch
git remote -v

# 2. Preview what git would track (confirm zero .env, .db, .pth, uploads/, .venv/)
git status --short
git ls-files --others --exclude-standard | Select-String -Pattern "\.(env|db|pth|pt|npz)$|uploads|dermai\.db"

# 3. Stage clean project files and review staged list BEFORE committing
git add -A
git status --short

# 4. Double-check staged files do not include any secrets or checkpoints
git diff --cached --name-only | Select-String -Pattern "\.(env|db|pth|pt|npz)$|uploads"

# 5. Commit when ready
git commit -m "Complete DermAI Milestones 1-4: M2 Phase 4, Swin-T & Ensemble M3, M4 features & docs"

# 6. Push ONLY to the mentor-approved branch (example: cloud-deployment or mentor submission branch)
# git push -u <remote-name> <branch-name>
```
