# DermAI — Milestone 1 Test Results

## 1. Automated Verification (`verify_milestone1.py`)

Executed in an isolated temporary SQLite database and temporary upload directory (`backend\.venv\Scripts\python.exe verify_milestone1.py`), plus read-only checks against the running Docker containers:

- **Backend `/health` (TestClient):** `PASS` (`status=200`)
- **Swagger `/docs` (TestClient):** `PASS` (`status=200`)
- **Docker Backend `/health` (`http://127.0.0.1:8000/health`):** `PASS` (`HTTP 200`)
- **Docker Swagger `/docs` (`http://127.0.0.1:8000/docs`):** `PASS` (`HTTP 200`)
- **Docker Frontend `/` (`http://localhost:8080/`):** `PASS` (`HTTP 200`)
- **User registration (patient default):** `PASS` (`status=200, role=patient`)
- **Admin self-registration blocked:** `PASS` (`status=422`)
- **Password hashing (bcrypt):** `PASS`
- **Valid login & JWT issuance:** `PASS`
- **Invalid credentials rejected:** `PASS` (`status=401`)
- **Expired JWT rejected:** `PASS` (`status=401`)
- **Disabled quick-login & reset-password:** `PASS` (`403` / `403`)
- **Google OAuth status:** `PASS` (`mock=403, invalid_or_unconfigured=401`)
- **5-role RBAC enforcement:** `PASS`
- **Deactivated account blocked:** `PASS` (`status=403`)
- **Case CRUD (create/list/get/update):** `PASS`
- **Cross-patient case/prediction/upload blocked:** `PASS` (`get=403, patch=403, pred=403, upload=403`)
- **Invalid/corrupted/tiny image rejected (0 orphan files):** `PASS` (`mime=415, corrupt=400, tiny=400, orphans=0`)
- **Valid image upload & 224×224 RGB preprocessing:** `PASS` (`size=(224, 224), mode=RGB`)
- **Authenticated & cross-patient image access:** `PASS` (`anon=401, owner=200, other_patient=404`)
- **Audit logging persistence:** `PASS` (`USER_REGISTER`, `LOGIN_SUCCESS`, `CASE_CREATED`, `CASE_UPDATED`, `IMAGE_UPLOADED`, `ADMIN_USER_DEACTIVATED`, `SYSTEM_INIT`)
- **EfficientNet-B0 model loading:** `PASS` (`['ACK', 'BCC', 'MEL', 'NEV', 'SCC', 'SEK']`)
- **Regression — Live prediction (`/predict`):** `PASS` (`status=200, pred=SEK, conf=0.973995`)
- **Regression — Prediction history (`/cases/{id}/prediction`):** `PASS` (`status=200`)
- **Regression — Grad-CAM heatmap (`/ai/gradcam`):** `PASS` (`status=200, model=EfficientNet-B0`)
- **Regression — Clinician/Researcher/ML/Admin APIs:** `PASS` (`[200, 200, 200, 200, 200]`)
- **Researcher `/researcher/cases` omits `raw_image_url` & PII:** `PASS` (`checked 2 records`)
- **Unassigned case inaccessible to clinicians:** `PASS` (`get=403, img=404`)
- **Non-admin assignment & clinician self-assign blocked:** `PASS` (`[403, 403, 403, 403]`)
- **Invalid/inactive/non-clinician assignment rejected:** `PASS` (`invalid=404, inactive=400, non_clinician=400`)
- **Clinician A assigned access (case, images, prediction, review):** `PASS` (`[200, 200, 200, 200, 200, 200]`)
- **Unassigned Clinician B blocked (case, image, prediction, review):** `PASS` (`get=403, img=404, pred=403, rev=403`)
- **Reassignment revokes Clinician A & preserves review history:** `PASS` (`ca_get=403, ca_img=404, cb_get=200, reviewed_by_id=2`)
- **Unassignment revokes access & assignment audit logs recorded:** `PASS` (`cb_get=403, audit_ok=True`)
- **Case deletion (with FK prediction cleanup):** `PASS` (`delete=200, get_after=404`)
- **Total `verify_milestone1.py`:** **35/35 checks passed.**

## 2. Dataset, EDA, Migration, Build & Docker Freshness Checks

- **EDA (`analysis/eda.py`):** `2,298` records, `2,298/2,298` readable images, `0` missing, `0` corrupted, `0` duplicates, `0` invalid labels.
- **Split Verification (`training/check_patient_overlap.py`):** `train=1640`, `val=329`, `test=329`, `0` patient overlap, `0` image overlap, `2298/2298` images found.
- **Database Migration (Isolated Copy + Recovered `docker_recovery/data/dermai.db`):** `PASS` — `PRAGMA foreign_keys=1`, FK `assigned_clinician_id -> users(id)` and index `ix_cases_assigned_clinician_id` verified, `0` FK violations, counts preserved (`users: 20, cases: 40, predictions: 9, audit_logs: 62`), `0` auto-assigned cases.
- **Frontend Production Build (`npm run build`):** `PASS` (`✓ built in 8.77s`).
- **Python Compilation (`py_compile`):** `PASS` (all modified files compiled with exit code 0).
- **Docker Container Freshness Check:** Pending manual rebuild by user using all three compose files (`docker-compose.yml`, `docker-compose.recovery.yml`, `docker-compose.dataset.yml`).
