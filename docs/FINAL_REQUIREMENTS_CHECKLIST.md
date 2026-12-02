# DermAI — Milestone 1–4 Final Requirements Checklist

> Audit conducted directly against codebase, PAD-UFES-20 dataset, trained checkpoints, automated test suites, and local environment. Statuses: **PASS**, **PARTIAL**, **BLOCKED**.

| Milestone | Requirement Area | Implementation Evidence | Verification Method | Status | Notes / Honest Boundaries |
|---|---|---|---|---|---|
| **M1** | Project Framing & 6 Classes (`ACK, BCC, MEL, NEV, SCC, SEK`) | `README.md`, `ai_model.py`, UI pages | Code inspection + test suites | **PASS** | Explicit non-diagnostic prototype disclaimers throughout |
| **M1** | PAD-UFES-20 EDA & Patient-Disjoint Splits (`1640/329/329`) | `analysis/eda.py`, `training/check_patient_overlap.py` | Executed EDA & overlap checks (`0` overlap) | **PASS** | Identifier-level separation verified; SQLite prototype DB |
| **M1** | Auth, `bcrypt`, `HS256` JWT & 5 Role Portals | `main.py`, `security.py`, `DashboardLayout.jsx` | `verify_milestone1.py` | **PASS** | Clinician isolated to assigned cases; Researcher blocked from raw images |
| **M1** | Case CRUD & Secure Image Upload / Delivery | `POST/GET/PATCH/DELETE /cases`, `GET /uploads/{filename}` | `verify_milestone1.py` | **PASS** | Rejects invalid MIME, corrupt bytes, tiny images, traversal |
| **M2** | Multi-Metric Image Quality Assessment (IQA) | `backend/app/iqa.py`, `GET /cases/{id}/quality` | `verify_milestone2_phase2.py` | **PASS** | Experimental heuristic thresholds (`scipy==1.18.1` pinned for Docker) |
| **M2** | Standardized 224×224 Preprocessing Pipeline | `process_and_save_image()`, `ai_model.py` | `verify_milestone2_phase2.py` | **PASS** | EXIF transpose + RGB + 224×224 PNG / ImageNet transform |
| **M2** | Experimental Lesion Localization | `backend/app/lesion_detector.py`, `GET /cases/{id}/localization` | `verify_milestone2_phase2.py` | **PARTIAL** | Mask/overlay/ROI generated; **PARTIAL** as PAD-UFES-20 has no ground-truth segmentation masks |
| **M2** | CNN Benchmarking (`EfficientNet-B0` vs `MobileNet-V3-Large`) | `evaluate_phase4.py`, `benchmark_phase4.py`, `compare_models.py` | `verify_milestone2_phase3.py` (`19/19`) | **PASS** | `ResNet-50` documented **Deferred** (`train_resnet50.py` preserved) |
| **M3** | Hyperparameter Optimization (`Baseline`, `Exp 1–3`) | `train.py`, `train_experiment1-3.py`, `README_M3.md` | `verify_milestone3.py` | **PASS** | Selected `EfficientNet-B0 Baseline` by highest Val Macro F1 (`0.6586`) |
| **M3** | Vision Transformer Experiment (`Swin-T`) | `training/train_swin_transformer.py`, `swin_t_best.pth` | `verify_milestone3.py` (`8/8`) | **PASS** | Frozen Swin-T + linear head on CPU (`0.5430` Test Macro F1) |
| **M3** | Validation-Weighted Soft-Voting Ensemble | `training/evaluate_milestone3.py` (`EffNet + MV3 + Swin-T`) | `verify_milestone3.py` (`8/8`) | **PASS** | Test Acc `72.34%`, Macro F1 `0.6844`, OvR Macro AUC `0.9303` |
| **M3** | Explainability (`Grad-CAM`) & Top-N / Version Telemetry | `ai_model.py`, `gradcam.py`, `/ml/experiments`, `/ml/artifacts/*` | `verify_milestone3.py` (`8/8`) | **PASS** | Returns `top_predictions` (top-3), `model_version`, `target_layer`, `inference_ms` |
| **M4** | Multi-Run Prediction Comparison & Date Filtering | `GET /cases/{id}/predictions`, `HistoryPage.jsx`, `CaseDetailModal.jsx` | `verify_milestone4.py` (`6/6`) + Vite build | **PASS** | Chronological runs + From/To date filters |
| **M4** | Protected Case Reports (`PDF`, `CSV`, `JSON`) | `GET /cases/{id}/report`, `CaseDetailModal.jsx` (`jsPDF`) | `verify_milestone4.py` (`6/6`) + Vite build | **PASS** | RBAC + disclaimer + `CASE_REPORT_GENERATED` audit log |
| **M4** | In-App Notifications (4 Required Events) | `Notification` model, `/notifications*`, `DashboardLayout.jsx` | `verify_milestone4.py` (`6/6`) | **PASS** | `analysis_completed`, `poor_image_quality`, `clinician_review_completed`, `report_generated` |
| **M4** | Monitoring, Logging, Security & Audit Trail | `/health`, `/admin/system-health`, `5xx` middleware, `audit_logs` | `verify_milestone4.py` (`6/6`) | **PASS** | Exposes uptime, DB status, `inference_telemetry` |
| **M4** | Live Docker Rebuild & 3 Localhost Container Checks | `backend/Dockerfile`, `.dockerignore`, `requirements.docker.txt` | WSL `docker.sock` permission denied | **BLOCKED** | Build/compose files verified; live container test awaiting manual host PowerShell run |
| **M4** | Cloud Hosting & Mentor GitHub Submission | `.gitignore`, `mentor` remote fetched (`Arasu-Kumar-S` prep) | Safe worktree prep pending final push approval | **PARTIAL** | Public cloud deployment not run (explicitly prohibited without approval) |
