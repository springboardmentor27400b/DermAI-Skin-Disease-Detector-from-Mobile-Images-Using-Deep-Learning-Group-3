# DermAI — Milestone 2 Test & Benchmark Results

## 1. Automated Verification Suites (Isolated Temporary SQLite DB & Uploads)

| Suite | Command | Passed | Failed | Blocked | Scope & Notes |
|---|---|---:|---:|---:|---|
| [`verify_milestone2.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/verify_milestone2.py) | `python verify_milestone2.py` | **12** | **0** | 0 | Dataset splits, IQA, EXIF/RGB/224×224 preprocessing, lesion localization, both CNN checkpoints, full workflow (`/auth/login`→`/cases`→upload→`/predict`→Grad-CAM→history), detailed metrics, ML APIs/artifacts, security/RBAC/audit |
| [`verify_milestone2_phase3.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/verify_milestone2_phase3.py) | `python verify_milestone2_phase3.py` | **19** | **0** | 0 | Checkpoint preservation, clean 5-epoch MobileNet-V3 logs/resumability, model comparison charts/reports, baseline selection, deferred ResNet-50, `/ml/experiments` RBAC |
| [`verify_milestone2_phase2.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/verify_milestone2_phase2.py) | `python verify_milestone2_phase2.py` | **23** | **0** | 0 | Controlled blur/exposure/contrast/corrupt IQA, EXIF & padding, Otsu localization + vignette/blank failure, RBAC, prediction preservation |
| [`verify_milestone1.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/verify_milestone1.py) | `python verify_milestone1.py` | **32** | **0 code/API** | **3 Docker** | All 32 TestClient/API/DB/JWT/RBAC/clinician-assignment/Grad-CAM checks pass; 3 Docker HTTP checks (`127.0.0.1:8000`, `localhost:8080`) unreachable due to local WSL Docker permission block |
| Backend & Training Compilation | `python -m compileall -q backend/app training` | **PASS** | — | — | Exit code `0` |
| Frontend Production Build | `npm run build` (`vite build`) | **PASS** | — | — | Built in `4.89s`, `0` errors (`2159` modules) |

---

## 2. Latency Benchmark Results ([`phase4_latency_benchmark.json`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/outputs/model_comparison/phase4_latency_benchmark.json))

**Conditions:** Windows 10, Intel64 (`4` logical CPUs), `torch_num_threads = 4`, CPU inference, `800×600` JPEG test image, isolated temp DB & uploads.

| Component / Endpoint | Mean (ms) | Median (ms) | Min–Max (ms) | Notes |
|---|---:|---:|---:|---|
| IQA (`assess_image_quality`) | `64.39` | `61.92` | `50.32–86.65` | 10 iters + 2 warm-ups |
| Display Preprocessing (`process_and_save_image`) | `109.64` | `86.18` | `66.26–315.82` | EXIF + Lanczos + PNG write |
| Heuristic Localization (`detect_lesion`) | `711.35` | `293.93` | `274.28–2526.93` | Otsu + morphology + PNG/JPEG outputs |
| Single-Image EfficientNet-B0 Inference (`predict_skin_image`) | `113.70` | `113.90` | `103.87–119.13` | Warm model; single-image direct call |
| Batch-16 Test Inference Amortized (`compare_models.py`) | `297.96` / `196.37` | — | — | EfficientNet-B0 / MobileNet-V3-Large across 329 test images incl. DataLoader/disk decode |
| `POST /cases/{id}/image` (Upload + IQA + Preproc + Loc) | `490.96` | `413.63` | `372.60–676.61` | Full HTTP upload pipeline |
| `POST /predict` | `146.80` | `144.39` | `135.41–168.58` | Classification + DB persistence |
| `POST /ai/gradcam` | `562.05` | `559.49` | `543.05–597.20` | Forward + backward hook + heatmap PNG encode |
| `GET /ml/experiments` | `17.82` | `17.17` | `16.45–21.09` | JSON registry response |
| `GET /ml/artifacts/comparison_chart` | `17.11` | `17.01` | `16.23–17.82` | Authenticated PNG stream |

---

## 3. Docker Verification & Manual Commands

During automated execution, WSL Docker returned:
`permission denied while trying to connect to the docker API at unix:///var/run/docker.sock`.  
Per safety rules, Docker socket permissions were not altered and live container tests are marked **BLOCKED** pending manual user execution. All three compose files (`docker-compose.yml`, `docker-compose.recovery.yml`, `docker-compose.dataset.yml`) remain preserved intact.

**Manual PowerShell Commands for Docker Rebuild & Live Verification (No Volumes Deleted):**
```powershell
cd C:\Users\Mr.Arasu` Kumar.S\Downloads\DermAI_Milestone1_Starter\DermAI
wsl -d Ubuntu -- bash -c "cd '/mnt/c/Users/Mr.Arasu Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI' && docker compose -f docker-compose.yml -f docker-compose.recovery.yml -f docker-compose.dataset.yml build backend frontend"
wsl -d Ubuntu -- bash -c "cd '/mnt/c/Users/Mr.Arasu Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI' && docker compose -f docker-compose.yml -f docker-compose.recovery.yml -f docker-compose.dataset.yml up -d"
.\.venv\Scripts\python.exe verify_milestone1.py
```
