# DermAI — Consolidated Final Test & Verification Results (2026-12-02)

> Results below clearly distinguish **automated Python/TestClient verification**, **manual Docker host verification**, and **manual browser UI verification**.

---

## 1. Automated Verification Suites (100 / 100 Automated Checks Passed)

| Suite / Build Check | Automated Passed | Automated Scope Result | Notes | Exit Code |
|---|---:|---|---|---|
| **Python Bytecode Compilation (`compileall`)** | Clean | `backend/app/`, `training/`, all `verify_*.py` | Post-cleanup & final code verified | `0` |
| **Frontend Production Build (`vite build`)** | Clean | `frontend/` Vite bundle (`0` errors) | Production bundle compiled cleanly | `0` |
| **`verify_milestone1.py`** | **32 / 32** automated | Auth, `bcrypt`, JWT, 5-role RBAC, CRUD, upload, clinician assignment, researcher privacy, TestClient `/predict` & Grad-CAM | The 3 remaining `localhost` Docker URL checks in this script require host Docker Desktop and are verified manually below | `1` *(in sandbox w/o Docker socket)* |
| **`verify_milestone2.py`** | **12 / 12** | Splits (`1640/329/329`, `0` overlap), IQA, 224×224 preproc, localization, checkpoints, E2E predict + Grad-CAM, Phase 4 metrics, ML APIs/artifacts, security, audit logs | Automated TestClient suite | `0` |
| **`verify_milestone2_phase2.py`** | **23 / 23** | IQA blur/exposure/contrast/corrupt/tiny, EXIF, grayscale, 224×224 padding, bbox/mask/overlay/ROI, vignette & blank graceful fail, security, disclaimers | Automated TestClient suite | `0` |
| **`verify_milestone2_phase3.py`** | **19 / 19** | Preserved EffNet-B0 + MV3 checkpoints/hashes, 5-epoch MV3 logs/history, splits, baseline selection by Val Macro F1, Deferred ResNet-50, `/ml/experiments` RBAC | Automated TestClient suite | `0` |
| **`verify_milestone3.py`** | **8 / 8** | Swin-T checkpoint strict load, baseline + Exp 1–3 history intact, Swin-T & Soft Ensemble 329-image metrics, `/predict` top-3 + `model_version`, `/ai/gradcam` + `target_layer`, `/ml/artifacts/*` for Swin-T & Ensemble | Automated TestClient suite | `0` |
| **`verify_milestone4.py`** | **6 / 6** | Multi-run `/cases/{id}/predictions`, protected JSON/CSV reports (`403` unassigned vs `200` assigned), all 4 notification events + mark-read, `/health` & `/admin/system-health` latency telemetry, audit logs (`CASE_REPORT_GENERATED`, `CLINICAL_REVIEW_SUBMITTED`) | Automated TestClient suite | `0` |
| **Total Automated Checks** | **100 / 100** | All in-process automated API, security, ML, and DB checks passed | — | — |

---

## 2. Manual Docker Host Verification (3 / 3 Passed — Combined 103 / 103)

Executed directly on the user's host environment after container rebuild with all three Docker Compose overlays (`docker-compose.yml`, `docker-compose.recovery.yml`, `docker-compose.dataset.yml`):

| Manual Check | Target | Confirmed Result |
|---|---|---|
| **Backend Health** | `http://127.0.0.1:8000/health` | **PASS** (`OK`) |
| **Swagger UI** | `http://127.0.0.1:8000/docs` | **PASS** (`HTTP 200`) |
| **Frontend Container** | `http://127.0.0.1:8080/` | **PASS** (`HTTP 200`) |
| **Combined Suite + Docker** | **100** automated + **3** manual Docker | **103 / 103 PASSED** |

---

## 3. Manual End-to-End Browser Verification (10 / 10 Passed)

| Step | Verified Workflow | Result |
|---|---|---|
| 1 | Patient Login (`/login/patient`) | **PASS** |
| 2 | Case Creation (`POST /cases`) | **PASS** |
| 3 | Image Upload (`POST /cases/{id}/image`) | **PASS** |
| 4 | Image Quality Assessment (`IQA`) | **PASS** |
| 5 | Lesion Localization *(functional pipeline operation)* | **PASS** *(research-only heuristic; see limitations below)* |
| 6 | AI Prediction (`EfficientNet-B0`, 6 classes) | **PASS** |
| 7 | Grad-CAM Explainability Overlay | **PASS** |
| 8 | Prediction History & Multi-Run Comparison | **PASS** |
| 9 | Protected Case PDF Report Export | **PASS** |
| 10 | In-App Notifications (`Bell` UI + read state) | **PASS** |

---

## 4. Preserved Model Checkpoint SHA-256 Hashes

| Checkpoint File | SHA-256 Digest | Role |
|---|---|---|
| `training/outputs/efficientnet_b0_best.pth` | `9259C28FAB8195B6FCBE5B8186D295FC50ADF3376F66945FE55D1F48B6EB9AFE` | Active Single Baseline |
| `training/outputs/mobilenet_v3_5epoch/mobilenet_v3_5epoch_best.pth` | `ED9CF9CA06D7E61816026A9839EA980C3A6D00B5EEEE8F4ED10CDC0C1B310473` | 5-Epoch CNN Benchmark |
| `training/outputs/swin_t/swin_t_best.pth` | `CA0FFFAAC0760D9F0C471D37387577076059A3F8546E5054D3EECAACFDA55492` | Vision Transformer Benchmark |

---

## 5. Documented Limitations

1. **Experimental Lesion Localization:** Functional bounding-box/mask/overlay/ROI generation passes runtime checks (`PASS`), but formal localization accuracy remains unvalidated (`PARTIAL`) because PAD-UFES-20 does not include ground-truth segmentation masks.
2. **Clinical Validation Boundary:** DermAI is an academic research and clinical decision-support **prototype**, not a medically certified diagnostic system.
3. **Architecture & Compute:** `ResNet-50` stays **Deferred** due to CPU limits; `Swin-T` uses a frozen ImageNet backbone with a trainable linear head (`1,043.52 s` on 4 CPU threads).
4. **Cloud Deployment:** Local Docker Compose and host verification are complete; public cloud deployment and PostgreSQL migration remain **Pending** (not executed without approval).
