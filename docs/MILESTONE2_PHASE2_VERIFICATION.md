# DermAI — Milestone 2 Phase 2: Verification and Implementation Report

**Project Directory:** `C:\Users\Mr.Arasu Kumar.S\Downloads\DermAI_Milestone1_Starter\DermAI`  
**Current Branch:** `cloud-deployment`  
**Phase Completed:** Milestone 2 Phase 2 — Image Quality Assessment, Preprocessing & Lesion Localization  
**Automated Verification Suite:** `verify_milestone2_phase2.py` (23/23 Tests Passed)  
**Regression Status:** Milestone 1 Core Application (32/32 Passed, 0 Regressions)

---

## 1. Audit Resolution & Inconsistency Investigation

### A. Baseline Class-Wise Performance & Test Support Verification
During Phase 1, discrepancies in reported class-wise metrics were noted. Direct inspection of [training/outputs/test_classification_report.csv](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/outputs/test_classification_report.csv) and [training/outputs/evaluation_summary.json](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/training/outputs/evaluation_summary.json) verified the ground-truth baseline evaluation results:

| Class | Diagnostic Name | Precision | Recall | F1-Score | Test Support (Samples) |
|---|---|---|---|---|---|
| **ACK** | Actinic Keratosis | 0.7478 | 0.8269 | **0.7854** | 104 |
| **BCC** | Basal Cell Carcinoma | 0.8155 | 0.6942 | **0.7500** | 121 |
| **MEL** | Melanoma | 0.6667 | 0.5714 | **0.6154** | 7 |
| **NEV** | Nevus | 0.6905 | 0.8286 | **0.7532** | 35 |
| **SCC** | Squamous Cell Carcinoma | 0.3929 | 0.3929 | **0.3929** | 28 |
| **SEK** | Seborrheic Keratosis | 0.6571 | 0.6765 | **0.6667** | 34 |
| **Overall** | **Summary** | **Accuracy: 72.04%** | **Macro F1: 66.06%** | **Weighted F1: 71.97%** | **Total: 329** |

*Verification:* Total support is $104 + 121 + 7 + 35 + 28 + 34 = 329$ images. Macro F1 is $(0.785388 + 0.75 + 0.615385 + 0.753247 + 0.392857 + 0.666667) / 6 = 0.660591$ (matching `evaluation_summary.json`). The numbers previously cited in Phase 1 prose were erroneous transcript summaries; the underlying evaluation files are mathematically consistent and intact.

### B. EfficientNet-B0 Classifier Head Verification
All four checkpoints were inspected at the tensor level. Every checkpoint contains:
- `classifier.1.weight`: `torch.Size([6, 1280])`
- `classifier.1.bias`: `torch.Size([6])`

The classifier head is torchvision's default EfficientNet-B0 head where `classifier[1]` was replaced by `nn.Linear(1280, 6)`. It is **not** a two-layer MLP (`Linear(1280, 512) -> Dropout -> Linear(512, 6)`).

### C. Checkpoint Inventory and SHA256 Verification
| Checkpoint | File Size | SHA256 Hash |
|---|---|---|
| `training/outputs/efficientnet_b0_best.pth` | 16,359,301 bytes | `9259c28fab8195b6fcbe5b8186d295fc50adf3376f66945fe55d1f48b6eb9afe` |
| `training/outputs/experiment1/efficientnet_b0_experiment1_best.pth` | 16,364,141 bytes | `2b26cbb016feff9abf0018caf8398f36f28aa1faa3bdb41be4db27641aee8614` |
| `training/outputs/experiment2/efficientnet_b0_experiment2_best.pth` | 16,364,141 bytes | `2d7d286837f080c122d944551dbe1f6cc592f5431a44edae5450733ea708cd83` |
| `training/outputs/experiment3/efficientnet_b0_experiment3_best.pth` | 16,364,269 bytes | `4936bfec0b69fb779554867a247304181cd389ca4ad997ce6d3f65114400f566` |

### D. Risk Tiers Investigation
An exhaustive codebase and database search verified that **no risk tiers, risk thresholds, or clinical severity mappings exist** in the DermAI project. The claim in Phase 1 was a prior agent fabrication. In accordance with instructions, no artificial risk thresholds or claims of clinical severity have been introduced.

---

## 2. Image Quality Assessment (IQA) Implementation

**File:** [backend/app/iqa.py](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/backend/app/iqa.py)

### Implemented Metrics & Algorithms:
1. **Blur Detection:** Discrete Laplace convolution matrix $[[0, 1, 0], [1, -4, 1], [0, 1, 0]]$ via `scipy.ndimage.laplace(gray_arr)`. The blur score is calculated as $\text{Var}(\nabla^2 I)$.
2. **Reproducible Sizing:** Scoring is performed on a standardized analysis canvas (longest dimension normalized to $512\text{ px}$ preserving aspect ratio) to eliminate camera megapixel bias from Laplacian variance.
3. **Brightness & Exposure:** Mean grayscale luminance $\mu$, dark pixel ratio ($\% < 30$), and bright pixel ratio ($\% > 225$).
4. **Contrast:** Pixel intensity standard deviation $\sigma$.
5. **Resolution & Integrity:** Enforces $64\text{ px} \le \text{dimensions} \le 8192\text{ px}$, valid MIME types, and Pillow `verify()`.

### Candidate Heuristic Thresholds:
- Blur: $\tau_{\text{severe}} = 50.0$, $\tau_{\text{mild}} = 100.0$
- Brightness: $\tau_{\text{dark}} = 40.0$, $\tau_{\text{bright}} = 220.0$
- Contrast: $\tau_{\text{severe}} = 15.0$, $\tau_{\text{mild}} = 25.0$
- Dark/Bright Pixel Ratio: $> 50\%$ severe threshold

*Disclaimer:* These thresholds are clearly marked in API responses and UI components as **experimental research candidates** and are not clinically certified diagnostic standards.

---

## 3. Experimental Lesion Localization Implementation

**File:** [backend/app/lesion_detector.py](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/backend/app/lesion_detector.py)

### Algorithm Details (Computer Vision - Independent of Grad-CAM):
1. **Luminance & Color Saliency:** Converts EXIF-transposed RGB image to grayscale and applies resolution-scaled Gaussian smoothing ($\sigma \propto \min(W, H)/120$) to suppress skin pore and hair artifacts.
2. **Optimal Inter-Class Binarization:** Otsu's thresholding separates the darker foreground lesion from normal skin.
3. **Morphological Consolidation:** Hole-filling (`ndi.binary_fill_holes`), structuring-element opening (noise removal), and closing (consolidation).
4. **Connected Component Filtering:**
   - **Border-Artifact Rejection:** Discards any candidate component touching within $4\text{ px}$ of the frame boundaries (rejecting camera vignettes, shadows, and outer borders).
   - **Size Bounds:** Enforces $0.35\% \le \text{Area} \le 90\%$.
   - **Salience & Centrality Ranking:** Evaluates normalized Euclidean distance to image center and luminance contrast against surrounding skin.
5. **Output Generation:**
   - Candidate Bounding Box $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$ in original image pixel coordinates.
   - Binary Lesion Mask ($0$ background, $255$ lesion) saved as PNG.
   - Visual Overlay (original image + bounding box + translucent mask tint) saved as PNG.
   - Extracted Cropped ROI saved as JPEG.
   - Graceful failure handling: On blank, corrupted, or featureless images, reports `localization_status: "failed"` with `bbox: None` (zero fake outputs).

*Dataset Limitation Notice:* PAD-UFES-20 contains no ground-truth lesion segmentation masks or bounding boxes. This heuristic localization is explicitly documented and rendered as an experimental visual region proposal, not a supervised deep-learning segmentation model.

---

## 4. Backend & Database Integration

### A. Idempotent Database Migration ([backend/app/init_db.py](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/backend/app/init_db.py))
Safely migrated SQLite schema with additive, nullable columns:
- `image_quality_details`: JSON
- `localization_status`: VARCHAR(50) DEFAULT 'not_attempted'
- `lesion_bbox`: JSON
- `mask_filename`: VARCHAR(255)
- `overlay_filename`: VARCHAR(255)
- `roi_filename`: VARCHAR(255)

Historical cases retain their existing `image_quality_status = "preprocessed"` with zero fabricated historical scores.

### B. Upload Pipeline ([backend/app/main.py](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/backend/app/main.py))
`process_case_image(raw_bytes, filename)` executes:
1. `validate_image_content()` & resolution validation
2. `assess_image_quality()` -> saves IQA metrics
3. 224×224 Lanczos aspect-ratio preserving display canvas generation
4. `detect_lesion()` -> generates mask, overlay, and ROI

### C. Security & Authorization
- `GET /uploads/{filename}`: Enforces identical role-based protection for raw images, preprocessed images, masks, overlays, and ROIs.
  - Patients can only access their own cases.
  - Assigned clinicians can access their assigned cases; unassigned clinicians are blocked with HTTP 403.
  - Researchers cannot access raw patient images (HTTP 403).
  - Unauthenticated requests receive HTTP 401.
- Added endpoints:
  - `GET /cases/{case_id}/quality` (returns structured IQA report)
  - `GET /cases/{case_id}/localization` (returns localization bounding box & status)

### D. Model Inference Preservation
`POST /predict` continues to execute full-image EfficientNet-B0 inference without modifying the input distribution. If an image is flagged as `poor` quality, a warning is attached to the prediction response without breaking API compatibility.

---

## 5. Frontend UI Integration

1. **Case Detail Modal ([frontend/src/components/CaseDetailModal.jsx](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/frontend/src/components/CaseDetailModal.jsx)):**
   - Added **Image Quality Assessment Card** displaying overall quality badge, blur score, brightness score, contrast score, exposure status, warnings list, and recapture guidance.
   - Added **Lesion Localization Tab** alongside Preprocessed Canvas and Original Upload, displaying Bounding Box Overlay, Binary Mask thumbnail, Cropped ROI thumbnail, bounding box coordinates, and research disclaimer.
2. **New Analysis Page ([frontend/src/pages/NewAnalysisPage.jsx](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/frontend/src/pages/NewAnalysisPage.jsx)):**
   - Added IQA metrics breakdown card.
   - Added Experimental Lesion Localization gallery card.
   - Preserved Grad-CAM explainability in its own separate, distinct section.
3. **Frontend Compilation:**
   - `vite build` completed successfully with **0 errors**.

---

## 6. Automated Verification Results

`verify_milestone2_phase2.py` was executed with an isolated test database and temporary upload directory:

```text
======================================================================
DERMAI MILESTONE 2 PHASE 2 AUTOMATED VERIFICATION SUITE
======================================================================
[PASS] Test 01: Valid Image Quality Assessment - Quality: good, Blur: 376.7 ✓
[PASS] Test 02: Blurred Image Detection - Blur score: 0.6, Warnings: 1 ✓
[PASS] Test 03: Underexposed Image Detection - Brightness: 16.0, Dark ratio: 1.0 ✓
[PASS] Test 04: Overexposed Image Detection - Brightness: 245.0, Bright ratio: 1.0 ✓
[PASS] Test 05: Low-Contrast Image Detection - Contrast std: 0.0 ✓
[PASS] Test 06: Corrupted Image Rejection - is_valid: False ✓
[PASS] Test 07: Unsupported Format Rejection - Rejected cleanly: HTTPException ✓
[PASS] Test 08: Invalid Resolution Rejection (<64px) - Rejected: HTTPException ✓
[PASS] Test 09: IQA Result DB Persistence - Stored status: good ✓
[PASS] Test 10: Historical Case Record Compatibility - Legacy status preserved: preprocessed ✓
[PASS] Test 11: EXIF Orientation Transpose - Transposed: 100x200 ✓
[PASS] Test 12: Grayscale to RGB Standardization - Assessed successfully: PNG ✓
[PASS] Test 13: Preprocessing 224x224 Canvas & Padding - Output dimensions: 224x224 RGB ✓
[PASS] Test 14: Lesion Candidate Bounding Box - Bbox: [162, 115, 338, 285] ✓
[PASS] Test 15: Binary Mask Generation - Mask file size: 1068 bytes ✓
[PASS] Test 16: Bounding-Box Overlay & ROI - Overlay: 356281B, ROI: 10875B ✓
[PASS] Test 17: Border Artifact / Vignette Rejection - Status: failed ✓
[PASS] Test 18: Graceful Failure on Featureless Image - Status: failed, Bbox: None ✓
[PASS] Test 19: Patient Case Ownership Security - Other patient status: 403 ✓
[PASS] Test 20: Clinician Assignment Authorization - Assigned: 200, Unassigned: 403 ✓
[PASS] Test 21: Researcher Raw Image Restriction - Raw: 403, Processed: 200 ✓
[PASS] Test 22: EfficientNet-B0 Full-Image Prediction Preservation - Model: EfficientNet-B0, Class: NEV, Conf: 0.3208 ✓
[PASS] Test 23: Research Disclaimers & Non-Diagnostic Disclaimers - Explicit non-diagnostic disclaimer present across IQA, localization, and inference ✓
======================================================================
SUMMARY: 23/23 Automated Tests Passed
======================================================================
ALL MILESTONE 2 PHASE 2 VERIFICATION CHECKS COMPLETED SUCCESSFULLY.
```
