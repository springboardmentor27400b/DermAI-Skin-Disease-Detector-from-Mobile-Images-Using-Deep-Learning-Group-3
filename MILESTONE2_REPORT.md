# DermAI Milestone 2 — implementation and measured progress

**Project:** Skin Disease Detector from Mobile Images Using Deep Learning
**Milestone:** Week 3–4 — Image Processing, Lesion Detection and Classification
**Report date:** 16 November 2026

## Executive summary

Existing project work was preserved. The repository already contained the FastAPI/React app, PostgreSQL/SQLAlchemy models, authentication and RBAC, case workflows, image processing and quality checks, ROI heuristics, and a three-architecture ML pipeline. This continuation added a permission-checked aggregate evaluation endpoint and a data-science comparison view, configurable top-N results in standalone analysis, an explicit unavailable clinical-risk state and recommendation, and reduced metadata exposed to data scientists. It also repaired pytest import paths and sanitized model/segmentation errors so they do not include local paths. The local dataset audit, resource-bounded model experiments, and checkpoint inference are recorded below.

The comparison selects **ResNet18** because its validation macro-F1 (0.3983) was highest. The runs were deliberately limited to one epoch each to bound this session; these are preliminary experiments and not converged training or clinical validation. EfficientNet-B0 had the highest one-epoch test accuracy and test macro-F1, but the held-out test set was not used to select the model.

## Preservation audit

Before edits, Git showed existing user changes in `.gitignore`, backend image processing/quality/routes, frontend workbench/API/UI, and new ML pipeline/tests, ROI localization, helper scripts and this report. These were treated as pre-existing user work. Nothing was reset, cleaned, or discarded. Database files, dataset, environments and storage were not recreated. No commit was made.

## Milestone 2 checklist

| Requirement | Status | Evidence / limitation |
| --- | --- | --- |
| Image quality assessment | **Implemented** | Format/size/dimension/decode validation plus resolution, brightness, glare, contrast and blur heuristics with warnings/recommendations. Technical-only, not medical suitability. |
| Shared image preprocessing | **Implemented** | EXIF orientation → RGB → aspect-preserving 512×512 white letterbox → 224×224 model input → ImageNet normalization. Training-only augmentation. |
| Lesion detection | **Partial / experimental** | Color/contrast localization and ROI crop/mask preview; no masks or boxes in the dataset, so no validated segmentation, IoU or mAP. |
| Baseline CNN | **Trained and evaluated, preliminary** | 1 epoch, seed 42, batch 2; actual validation and held-out metrics below. |
| Transfer learning (ResNet18) | **Trained and evaluated, preliminary** | 1 epoch with official pretrained weights, seed 42, batch 2. Selected by validation criterion. |
| Transfer learning (EfficientNet-B0) | **Trained and evaluated, preliminary** | 1 epoch with official pretrained weights, seed 42, batch 2. |
| Multiple model comparison | **Completed for these runs** | Shared patient/duplicate-image grouped split; comparison JSON/CSV ranks by validation macro-F1 and confirms identical test manifest hash. |
| Class imbalance and augmentation | **Implemented and used** | Training-only balanced class-weighted loss and training augmentation. MEL is notably underrepresented. |
| Prediction generation | **Exercised locally** | Selected ResNet18 checkpoint loaded; a real dataset image produced a top-3 experimental prediction. Backend `/images/predict` remains authenticated and checkpoint-backed. |
| Top-N results | **Implemented** | API validates 1–6; standalone workbench lets a user select the requested count. Case prediction retains the default top 3. |
| Explainability preview | **Implemented** | Optional Grad-CAM activation overlay is generated for the predicted class and displayed in the workbench. It is qualitative model activation, not lesion segmentation, a causal explanation, or a diagnosis. Prediction remains available if the preview fails. |
| Severity / clinical risk | **Unavailable by design** | Dataset has no validated severity/risk labels. Results state that risk classification is unavailable and recommend professional evaluation for concerning or changing lesions. No clinical thresholds are invented. |
| Classification reports and curves | **Generated** | Per-class report, confusion matrix and ROC-AUC where valid; evaluation writes confusion matrix PNG/CSV and training curves. |
| In-app model evaluation | **Implemented** | Data-science-only `/ml/evaluation` serves aggregate saved reports; the UI shows comparison metrics, per-class sensitivity/specificity/support, and confusion matrices. No image paths or sample-level prediction rows are included. |
| Public Home and About | **Implemented** | Responsive landing page, workflow, existing capability descriptions, research disclaimer, footer and dedicated `/about`. |
| Auth and role behavior | **Preserved in implementation** | Existing auth API calls, session token storage, role-specific dashboard state and logout revocation handler retained. Full current integration suite did not complete in this sandbox; see verification. |

## Dataset audit and label mapping

Command: `python -m backend.ml.audit_dataset --metadata dataset/metadata.csv --images dataset/images --output backend/eda_outputs`

- 2,298 metadata rows, 2,298 PNG images; 2,298 IDs matched, with zero unmatched or unreferenced files and zero corrupt images.
- Six source labels and counts: ACK 730, BCC 845, MEL 52, NEV 244, SCC 192, SEK 235.
- Reproducible sorted mapping used by all runs: `ACK=0`, `BCC=1`, `MEL=2`, `NEV=3`, `SCC=4`, `SEK=5`.
- 1,373 distinct patient IDs and 1,641 lesion IDs; no missing values for either identifier.
- 15 excess byte-identical image copies were found, with no duplicate group crossing patients. The split builder groups connected patient and identical-image records to prevent leakage.
- No mask, segmentation or annotation-like files were found. Supervised lesion detection cannot be evaluated from this dataset as supplied.

## Training and evaluation results

Each architecture was trained on the same deterministic patient/duplicate-image grouped split (seed 42), with batch size 2 and one requested epoch. There were no invalid/corrupt samples. The held-out test split contained 357 images, and the test manifest SHA-256 was identical across all reports (`c68a1f5ef8fcd1654bd45e3670d04ddef0be63f712c59f3b7c1a8aab0ef76fa3`). Training did not use test data for selection.

| Architecture | Pretrained | Validation macro-F1 | Validation loss | Test accuracy | Test macro-F1 | Test weighted F1 | Test macro OVR ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline CNN | No | 0.2076 | 1.6312 | 0.3613 | 0.2092 | 0.3228 | 0.5818 |
| ResNet18 | Yes | **0.3983** | **1.3250** | 0.4454 | 0.3556 | 0.4261 | 0.7775 |
| EfficientNet-B0 | Yes | 0.3595 | 1.4152 | **0.5014** | **0.3856** | **0.4865** | **0.8263** |

**Selection:** ResNet18 is the selected checkpoint for this experiment because the stated model-selection rule is highest validation macro-F1, with validation loss as tie-breaker. EfficientNet-B0's better held-out scores are reported descriptively and did not drive selection. The selection is provisional: all runs had only one epoch and should be repeated with a longer, planned training schedule before making model-performance claims.

Per-class test recall was low for some categories: ResNet18 SCC recall 0.025 and MEL recall 0.25 (12 examples); EfficientNet-B0 SCC recall 0.05 and MEL recall 0.083 (12 examples). Small class support and the short runs make the values unstable. These are not clinical metrics or a validated medical model.

## Model outputs and locations

Generated outputs are under Git-ignored `backend/models/`:

- Baseline checkpoint, history, split manifests, and evaluation: `backend/models/baseline_cnn/`.
- ResNet18 selected checkpoint and evaluation: `backend/models/resnet18_run2/best_model.pt` and `backend/models/resnet18_run2/evaluation/`.
- EfficientNet-B0 checkpoint and evaluation: `backend/models/efficientnet_b0_run1/`.
- Model comparison: `backend/models/comparison/model_comparison.json` and `.csv`.
- Dataset audit: `backend/eda_outputs/` (ignored aggregate outputs).
- Official downloaded pretrained weights are stored under ignored `backend/.torch-cache/`.

The inference loader was directly exercised with the selected ResNet18 checkpoint and a real dataset PNG. It returned a model version, three scored classes and an explicit uncalibrated research warning. The default optional API checkpoint now points at the selected local checkpoint; a fresh checkout without the generated model still returns the existing clear 503 response. Set `DERMAI_MODEL_PATH` to another checkpoint if desired.

## Frontend and application behavior

- `/` is the public Home page; `/about` is a dedicated public project page.
- `/login` and `/register` use the existing backend-integrated form, validation, token handling and redirect logic.
- `/workspace/dashboard`, `/workspace/cases`, `/workspace/analysis`, `/workspace/dataset`, and `/workspace/profile` map to the existing role-aware workspace views. The role's existing nav items and backend RBAC remain in place.
- Public pages remain available while signed in and include an Open workspace link. Public registration still creates patient accounts only.
- Cases and standalone Image Upload & Preprocessing remain distinct workflows. No dashboard was replaced with placeholder content.
- The frontend uses the same blue/white healthcare tokens across public, auth and workspace pages, with responsive public layouts, keyboard-visible navigation and semantic page sections.
- The workbench renders Grad-CAM when inference can generate the optional overlay. Top predictions, uncalibrated scores, model version and image quality warnings remain visible.
- The standalone workbench supports a user-selected top-N count. The data-science workspace displays saved model comparisons, per-class precision/recall/F1 and sensitivity/specificity, confusion matrices, run configuration, and training/validation loss history from the on-disk experiment reports.
- Data-science image metadata no longer returns case links, stored filenames, image URLs, or nested processing metadata. Aggregate evaluation responses omit sample paths and sample-level predictions.
- Classifier results state that a clinical risk category is unavailable because no validated severity labels exist and advise professional evaluation when appropriate.
- A live Chrome visual check at approximately 730 px wide verified Home, About and the patient dashboard. It exposed a dashboard welcome panel that squeezed its text beside fixed-width actions; the tablet breakpoint now stacks the panel and lets its actions wrap.

## Verification

Final implementation checks run on 1 November 2026:

- Backend focused image-quality, image-enhancement, localization, segmentation-engine, segmentation-model, and ML-pipeline run: **45 passed** in `backend/.venv-ml` after adding dashboard-history and risk-state checks.
- Backend Python compile check for changed routers and inference modules: **passed**.
- Selected checkpoint smoke check on the verified CUDA device: **passed**; a real held-out dataset image returned a top-3 result across ACK/BCC/MEL/NEV/SCC/SEK and a Grad-CAM PNG (335,706 bytes).
- Evaluation API data loader smoke check: **passed**; returned three saved model reports, per-class classification reports and one history row per run, with no path/sample fields in each model summary.
- Frontend unit tests: **6 passed** (`npm test`). Production build: **passed** (`npm run build`). Lint: **passed with 0 reported errors** (`npm run lint`).
- Python compile check: **passed** for `backend/ml` and `backend/app/routers/images.py`.
- `git diff --check`: **passed** (Git printed line-ending conversion notices only).
- Full backend/API test suite: **not completed in this sandbox session**. Default pytest temporary storage failed under the sandbox temp root. After rerunning with a project-local `--basetemp`, integration tests stalled while entering Starlette `TestClient`; those runs were interrupted and are not counted as passes or failures.
- Local backend health and Swagger: **passed** (`/health` returned `healthy`; `/docs` returned HTTP 200 with the OpenAPI link). Vite started, but the browser and local HTTP client timed out when connecting to `127.0.0.1:5173`; no live frontend or authenticated end-to-end workflow was verified. Temporary development servers were stopped after the check.

A prior run already recorded by the project reported **67 passed, 4 skipped** for the backend suite and **26 passed** for its targeted image/ML set, before the Grad-CAM change. These are historical results, not a rerun of the final implementation.

Still not verified:

- Login and registration visual comparison, researcher/data-scientist navigation, and frontend-driven case authorization. The live browser already had an authenticated patient session, and a fresh-tab action was blocked by the computer-use guard. The previous browser attempt also could not connect to the local Vite URL (`net::ERR_CONNECTION_TIMED_OUT`).
- End-to-end authenticated prediction with the local checkpoint and rendered Grad-CAM in a live browser. Inference and Grad-CAM were exercised separately; the integration tests stalled as above.
- Long-duration/converged training, multi-seed repeatability, or a clinical validation study.
- Validated lesion detection; no ground-truth annotations exist.

## Reproducibility commands

Use `backend/.venv` for backend tests/API and `backend/.venv-ml` for model training/evaluation. For repeated training, use new empty output directories (training refuses non-empty ones), increase epochs/patience as resources allow, and preserve the same split protocol. To reproduce the runs above, use the commands in README with `--epochs 1 --patience 1 --batch-size 2`; add `--no-pretrained` only for a deliberately from-scratch architecture. The ResNet/EfficientNet official weights are downloaded by torchvision if not cached.

Run evaluation with each checkpoint and its own test manifest, then `backend.ml.compare_models` on the three evaluation JSONs. The generated evaluation includes classification reports, confusion matrices, sensitivity/specificity and ROC-AUC where defined. Do not use test-set scores for tuning or selection.

## Follow-up verification — 12 November 2026

This follow-up supersedes the earlier sandbox-only statement that the full backend/API suite had not completed. In the project ML environment, the full suite completed with **109 passed** and one upstream Starlette/httpx deprecation warning. Frontend tests reported **6 passed**, lint passed, and the production build passed. Report generation reads saved rows and does not rerun inference. Export API tests cover JSON, CSV, PDF, private response caching, access control, and optional saved Grad-CAM embedding. See [DERMAI_FINAL_PROJECT_DOCUMENTATION.md](DERMAI_FINAL_PROJECT_DOCUMENTATION.md) for current implementation context.

The saved CNN/transfer-learning metrics above remain one-epoch historical results and were not retrained in this follow-up. Segmentation remains an unvalidated heuristic baseline without ground-truth masks. The user has manually confirmed live camera capture and PDF report viewing work; other live browser/mobile workflows remain unverified. See [DERMAI_FINAL_PROJECT_DOCUMENTATION.md](DERMAI_FINAL_PROJECT_DOCUMENTATION.md) for the current project context and limitations.

## Remaining work

1. Re-run backend integration tests in an environment where pytest can create fixture temp directories and Starlette `TestClient` can enter and service requests; verify role-specific redirects and protected case access end to end. The local browser environment must also be able to reach the Vite loopback port for visual and authenticated end-to-end verification.
2. Train for a justified multi-epoch schedule with validation early stopping, inspect learning curves and resource usage, then re-evaluate once on the locked test manifest.
3. Review class imbalance and small MEL support with the internship mentor; consider more data or a predeclared alternative evaluation plan before model claims.
4. Obtain documented lesion masks or boxes and validate an annotation protocol before claiming lesion detection.
5. Keep all classifier output labeled experimental and not a diagnosis.

## Final completion update — 16 November 2026

This section supersedes earlier “Remaining work” and test-status statements where they conflict with later verification. The project documentation summarizes the architecture and limitations; this report preserves the historical training results and dataset methodology.

### Final incremental changes

- Training now defaults to the corrected Phase A metadata and the existing frozen Phase B manifest and CSVs. It verifies the metadata file hash, recomputed canonical metadata/image index, manifest hash, every split hash and Phase A identity before fitting. Validation macro-F1 remains the checkpoint-selection metric; test scores remain evaluation-only.
- Training records its experiment name, configuration, Phase A/B provenance and split hashes in the checkpoint and training configuration. Evaluation requires an explicit checkpoint, validates the frozen Phase A/B inputs and refuses checkpoints without matching provenance, so older checkpoints cannot silently be presented as runs on the corrected experiment.
- The data-science dashboard shows experiment identity and recorded Phase B provenance where available, and clearly marks older runs that lack it. The frontend API base URL can be configured with `VITE_API_BASE_URL`.
- Added a frontend test for segmentation artifact object-URL cleanup. Existing camera stream shutdown and preview cleanup remain in place.

### Final verification

- Backend synthetic/unit tests: **67 passed**, one upstream Starlette/httpx deprecation warning. These include the ML pipeline and model selection/provenance checks, image processing/quality, localization and segmentation engine/model tests.
- Frontend tests: **7 passed**. Frontend lint and production build passed. Changed backend ML/API Python modules compiled successfully. `git diff --check` passed.
- A focused backend API test run stalled on its first Starlette `TestClient` request after ML pipeline tests passed. The run was interrupted and the API portion is not counted as verified. The historical **109-pass** result recorded on 12 November is not a rerun of the final code.
- No current browser/mobile authenticated end-to-end flow was run. No training, test evaluation or inference on real data was run during this completion task.
- SHA-256 checks before and after this task confirm the corrected Phase A metadata/provenance and Phase B manifest/split artifacts are unchanged.

Milestone 2 implementation is complete within the authorized scope. Current-run API integration and browser/device E2E remain verification limitations; validated lesion annotations, longer training and independent clinical validation remain research limitations. New training, evaluation or real-data inference requires separate explicit approval. No claim of clinical validation or medical reliability is made.

## Verification update — 18 November 2026

This update supersedes earlier current-run test totals above. No code or artifacts were reset. The focused backend runs from `backend` completed with **102 passed, 0 failed** across two commands: 93 quality/localization/segmentation/ML checks and 9 image-processing options/original-retention checks. Each pytest command emitted one Starlette/httpx deprecation warning. Commands and summaries:

```text
.\.venv-ml\Scripts\python.exe -m pytest -q tests/test_image_quality.py tests/test_image_enhancement.py tests/test_lesion_localization.py tests/test_segmentation_engine.py tests/test_segmentation_model.py tests/test_ml_pipeline.py --basetemp=.pytest-codex-focused-20261118
93 passed, 1 warning in 40.80s
```

```text
.\.venv-ml\Scripts\python.exe -m pytest -q tests/test_image_processing_options.py --basetemp=.pytest-codex-upload-unit-20261118
9 passed, 1 warning in 0.11s
```

The warning is the installed Starlette/httpx deprecation notice. The frontend run completed with **7 passed, 0 failed, 0 skipped** (`npm test`), lint passed (`npm run lint`), and the production build passed (`npm run build`, Vite 8.3.4).

The report-export test was investigated independently with `python -m pytest -vv -s -o faulthandler_timeout=15 tests/test_analysis_reports.py::test_saved_analysis_exports_json_csv_and_pdf`. It stalled during fixture setup before the test body, at `tests/conftest.py:73` entering `TestClient`. The captured stack shows AnyIO waiting for its background portal thread, which is blocked in Python 3.14 Windows Proactor event-loop initialization while `_make_self_pipe` calls `socket.accept`. Therefore the observed cause is a Windows/Python/Starlette-TestClient runner limitation; it does not establish an application bug or verify the export route. That test was interrupted and is neither passed nor failed.

The focused sets exercise synthetic ML/provenance and aggregate evaluation logic (including Grad-CAM unit paths), image quality/preprocessing, upload preprocessing and original retention, localization, and segmentation engine/model code. They do not exercise authenticated HTTP upload, case workflows, classification persistence, report exports, or history routes. No real inference, test-set evaluation, training, or browser flow was run. API tests and browser verification remain open. No commit/push was made and no frozen artifacts were changed.

### Continuation update — 18 November 2026

The upload workbench performs a true pixel crop into a processing derivative and carries the unchanged source file separately through standalone and case upload APIs. Frontend tests verify selected canvas pixels and source immutability; backend synthetic tests verify the exact source bytes are retained beside derivative metadata. The crop editor was later updated to a free-form, handle-based crop workflow as recorded in the 24 November verification update below. The analyzed crop and Grad-CAM are shown together in the classification views. Data Explore presents provenance-checked validation history by model family and restores available historical per-class metrics/confusion matrices. The training path now has an optional validation-loss `ReduceLROnPlateau` scheduler with scheduler settings in run provenance. No training was run.

Verification for this continuation:

- From `backend`, `.\.venv-ml\Scripts\python.exe -m pytest -q tests/test_image_quality.py tests/test_image_enhancement.py tests/test_image_processing_options.py tests/test_lesion_localization.py tests/test_segmentation_engine.py tests/test_segmentation_model.py tests/test_ml_pipeline.py --basetemp=.pytest-codex-final-20261118` — **107 passed, 0 failed**, one Starlette/httpx deprecation warning.
- From `backend`, `.\.venv-ml\Scripts\python.exe -m pytest -q tests/test_analysis_reports.py::test_report_generation_functions_without_http_client --basetemp=.pytest-codex-report-direct-final-20261118` — **1 passed, 0 failed**, one warning. This invokes saved report-generation functions directly (JSON, CSV, PDF, and role denial) and does not exercise HTTP routing.
- From `frontend`, `npm test -- --run` — **10 passed, 0 failed**; `npm run lint` — passed without warnings; `npm run build` — passed (Vite 8.3.4).
- Python compilation and OpenAPI schema smoke for optional `original_file` upload/case fields passed. This does not substitute for a live request.
- The exact report API test still stalls before app startup/test body, at `tests/conftest.py:73` during `TestClient.__enter__`. The captured stack is AnyIO portal startup waiting while Python 3.14 Windows Proactor event-loop self-pipe setup blocks in `_make_self_pipe` → `socket.accept`. This is an environment/TestClient limitation observed before the route executes, not a demonstrated application bug; the API test remains neither passed nor failed.
- A retry with `asyncio.WindowsSelectorEventLoopPolicy()` also stalled before app startup at the same fixture; its trace blocks in `asyncio.selector_events._fallback_socketpair` → `socket.accept`. The loop-policy change therefore did not bypass the runner's socket-pair startup limitation.

Authenticated upload, case, classification persistence, report HTTP export, history HTTP interaction, and browser/device workflows remain unverified. No real inference, test-set evaluation, training, frozen artifact modification, commit, or push occurred in this continuation.

### Verification update — 24 November 2026

The complete backend suite supersedes the `TestClient` startup limitation documented in the 18 November update:

```text
From backend:
.\.venv-ml\Scripts\python.exe -m pytest tests -q --basetemp=.pytest-codex-final-20261124
168 passed, 1 warning in 37.68s
```

The suite covers backend HTTP/API cases, including auth, ownership and role checks, upload validation, mocked prediction persistence, history, follow-up creation/status/idempotency, and JSON/CSV/PDF saved-analysis exports. One Starlette/httpx deprecation warning was emitted. Frontend: **11 tests passed**, lint passed, and production build passed. The crop editor was updated to free-form resize handles, keyboard controls, thirds grid and rotation-aware display; geometry and source retention are tested. The additive follow-up table is created with `backend/create_tables.py` and does not alter existing columns. Live camera capture and PDF report viewing are user-confirmed; responsive visual QA and other live browser workflows remain unverified. No training, test-set evaluation or real-image inference was run.

### Final audit addendum — 24 November 2026

Final rerun after the private media change: backend **171 passed** in 85.48 seconds with one Starlette/httpx deprecation warning; frontend **11 passed**; lint, build, Python compilation, and `git diff --check` passed. Docker configuration is prepared but unverified because Docker/Compose is unavailable. The project owner confirmed live camera capture and PDF report viewing; other live browser/mobile interaction remains unverified. No training, test-set evaluation, or real-image inference was run.

The root [DERMAI_FINAL_PROJECT_DOCUMENTATION.md](DERMAI_FINAL_PROJECT_DOCUMENTATION.md) consolidates implementation and milestone status. Processed images and profile photos now use tested, 15-minute signed media URLs; the old static mounts are removed. Browser expiry/refresh remains unverified. Follow-up plans do not send notifications/reminders.
