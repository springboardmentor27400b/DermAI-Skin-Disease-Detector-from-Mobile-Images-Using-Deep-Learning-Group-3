# DermAI — Milestone 2 Requirement & Outcome Audit Matrix

Every requirement and expected outcome from the mentor PDF and Phase 4 scope is audited against observed source files, artifacts, and automated tests.

---

## 1. Mentor Milestone 2 Requirements (11 Requirements)

| # | Requirement | Implementation Evidence | Source File(s) | Test / Artifact Evidence | Status | Remaining Limitations |
|---:|---|---|---|---|---|---|
| **1** | **Image quality assessment** | Multi-metric Laplacian blur, mean luminance, exposure ratios, contrast std dev, resolution & MIME checks; quality tiers (`good`/`acceptable`/`poor`), warnings, recapture guidance, DB JSON persistence | `backend/app/iqa.py`, `backend/app/main.py`, `frontend/src/components/CaseDetailModal.jsx`, `NewAnalysisPage.jsx` | `verify_milestone2_phase2.py` (Tests 1–10), `verify_milestone2.py` (Tests 2–4); mean `64.39 ms` | **PASS** | Experimental candidate heuristic thresholds; no labeled clinical IQA ground truth exists in PAD-UFES-20 |
| **2** | **Image preprocessing pipeline** | EXIF transpose, RGB standardization, 224×224 Lanczos aspect-preserving display canvas, and training-matched ImageNet tensor transform (`Resize(224,224)`) | `backend/app/main.py`, `backend/app/ai_model.py`, `backend/app/gradcam.py`, `training/train.py` | `verify_milestone2_phase2.py` (Tests 11–13), `verify_milestone2.py` (Test 5); mean `109.64 ms` | **PASS** | Display canvas uses white padding whereas model transform uses `Resize((224,224))` to match trained weights |
| **3** | **Lesion detection** | Experimental Morphological-Otsu CV localization generating bbox, binary mask, overlay, cropped ROI, border-artifact rejection, and graceful blank-image failure | `backend/app/lesion_detector.py`, `backend/app/main.py`, `CaseDetailModal.jsx`, `NewAnalysisPage.jsx` | `verify_milestone2_phase2.py` (Tests 14–18), `verify_milestone2.py` (Test 6); mean `711.35 ms` | **PARTIAL** | PAD-UFES-20 has no ground-truth masks/bboxes; heuristic region proposal is **not** a supervised segmentation model (no Dice/IoU claimed) and awaits mentor acceptance |
| **4** | **Baseline classification model** | `EfficientNet-B0` (`Linear(1280,6)`, `4,015,234` params), `72.04%` test acc, `0.6606` macro F1, `0.7197` weighted F1, `0.6252` MCC, `0.9034` OvR macro AUC | `training/train.py`, `backend/app/ai_model.py`, `training/outputs/efficientnet_b0_best.pth` | `verify_milestone2.py` (Tests 7–8), `evaluate_phase4.py`; SHA-256 verified untouched | **PASS** | Research prototype evaluated on single held-out PAD-UFES-20 test split (`n=329`) |
| **5** | **Transfer learning** | ImageNet pretrained backbones (`EfficientNet_B0_Weights.DEFAULT`, `MobileNet_V3_Large_Weights.DEFAULT`) adapted to 6 classes | `training/train.py`, `training/train_mobilenet_v3.py`, `training/train_resnet50.py` | Both trained checkpoints load strictly via `verify_milestone2.py` Test 7 & `verify_milestone2_phase3.py` Tests 6–7 | **PASS** | None |
| **6** | **Multiple CNN architectures** | Two distinct architectures trained & evaluated (`EfficientNet-B0` and `MobileNet-V3-Large`); third candidate (`ResNet-50`) script created/preserved but deferred | `training/train_mobilenet_v3.py`, `training/train_resnet50.py`, `training/compare_models.py` | `verify_milestone2_phase3.py` (Tests 1–8, 19); MobileNet-V3-Large achieved `69.91%` test acc, `0.6193` macro F1, `34.1%` faster batch latency | **PARTIAL** | `ResNet-50` (`23.52M` params) deferred due to local 4-vCPU runtime constraints; MobileNet-V3 trained 5 epochs vs 10 for baseline |
| **7** | **Class imbalance handling** | Inverse-frequency class weights (`N / (K * n_c)`) in `CrossEntropyLoss` + label smoothing (`0.05` in Exp1/MobileNetV3) | `training/train.py`, `training/train_experiment1.py`, `training/train_mobilenet_v3.py` | Logged class weights `[0.4533 .. 7.3874]`; verified in training logs & scripts | **PASS** | Rare `SCC` (`n=28` test) remains difficult (`F1=0.3929` EffNet, `0.2273` MV3); `MEL` test support is `n=7` |
| **8** | **Data augmentation** | Spatial & mild color augmentations applied only to `train_loader` (`RandomResizedCrop`, horizontal/vertical flips, rotation, mild `ColorJitter`) | `training/train_mobilenet_v3.py`, `training/train_experiment1.py`, `training/train.py` | Verified clean `eval_transform` on `val`/`test` with `0` overlap | **PASS** | None |
| **9** | **Prediction results** | End-to-end `/predict` (all 6 classes + confidence), `/ai/gradcam`, SQLite persistence, `/cases/{id}/prediction`, IQA quality warning, and UI display | `backend/app/main.py`, `backend/app/gradcam.py`, `NewAnalysisPage.jsx`, `HistoryPage.jsx` | `verify_milestone2.py` (Test 8), `verify_milestone1.py` (`PASS`), `POST /predict` mean `146.80 ms` | **PASS** | Clinical validation not established; research decision-support prototype only |
| **10** | **Model performance comparison** | Side-by-side validation & test comparison on identical 329-image splits, CPU latency benchmarks, validation macro-F1 baseline selection, ML Engineer dashboard | `training/compare_models.py`, `backend/app/main.py`, `MLEngineerDashboard.jsx`, `SecureImage.jsx` | `verify_milestone2_phase3.py` (Tests 10–18), `verify_milestone2.py` (Tests 9–10), `vite build` | **PASS** | ResNet-50 appears cleanly as `Deferred` (`null` metrics) |
| **11** | **Classification reports** | Accuracy, Balanced Acc, Macro/Weighted F1, MCC, Sensitivity, Specificity, Per-Class P/R/F1, OvR ROC-AUC, OvR ROC curves, confusion matrices | `training/evaluate_phase4.py`, `training/outputs/model_comparison/*` | `verify_milestone2_phase3.py` (Tests 14–15), `verify_milestone2.py` (Test 9), `phase4_detailed_evaluation.json` | **PASS** | Rare `MEL` (`n=7`) confidence intervals are inherently wide |

---

## 2. Six Expected Milestone 2 Outcomes

| # | Expected Outcome | Status | Verification Summary |
|---:|---|---|---|
| **1** | Image quality assessment operational | **PASS** | Real multi-metric IQA running on upload + `/cases/{id}/quality` + UI (`23/23` + `12/12` tests). |
| **2** | Preprocessing pipeline completed | **PASS** | EXIF, RGB, `224×224` Lanczos canvas & training-aligned model transform verified. |
| **3** | Lesion detection operational | **PARTIAL** | Experimental Otsu-morphological bbox/mask/overlay/ROI operational; lacks dataset ground-truth masks and clinical validation. |
| **4** | Classification model operational | **PASS** | Active `EfficientNet-B0` (`72.04%` test acc) + `/predict` + Grad-CAM + DB history verified. |
| **5** | Multiple deep learning models evaluated | **PASS** | Two distinct CNN architectures (`EfficientNet-B0` and `MobileNet-V3-Large`) evaluated identically; `ResNet-50` formally documented as deferred. |
| **6** | Best-performing baseline selected | **PASS** | `EfficientNet-B0` retained strictly via validation macro F1 (`0.6586` > `0.5989`). |

---

## 3. Infrastructure & Deployment Cross-Check

| Item | Status | Notes |
|---|---|---|
| **Live Docker Containers (`verify_milestone1.py` Docker checks)** | **BLOCKED** | WSL `docker` returned `unix:///var/run/docker.sock: permission denied`. Compose configs preserved; manual PowerShell rebuild/up commands provided in `docs/MILESTONE2_TEST_RESULTS.md`. |
| **Database & Patient Record Preservation** | **PASS** | Isolated temp DBs used for all tests; live `dermai.db`, uploads, checkpoints, and dataset splits untouched. |
