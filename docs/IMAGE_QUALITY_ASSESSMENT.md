# DermAI — Image Quality Assessment (IQA) & Preprocessing Pipeline

> **Research Notice:** All IQA thresholds in DermAI are **experimental research candidate heuristics**, not clinically certified image quality standards. No labeled quality ground truth exists in PAD-UFES-20, so no quality-classification accuracy metric is claimed.

---

## 1. Module & Endpoint Overview

- **Source Module:** [`backend/app/iqa.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/backend/app/iqa.py)
- **Integration Pipeline:** [`process_case_image()`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/backend/app/main.py#L390) called by `POST /cases/{case_id}/image` and `POST /cases`
- **Dedicated Endpoint:** `GET /cases/{case_id}/quality` (owner, assigned clinician, or admin)
- **Database Persistence (`cases` table):** `image_quality_status` (`good` / `acceptable` / `poor`) and `image_quality_details` (JSON)

---

## 2. Algorithmic Checks & Candidate Heuristic Thresholds

1. **File Integrity & Format Validation:**
   - Rejects empty files or files `> 10 MB`.
   - Verifies actual Pillow format (`JPEG`, `PNG`, `WEBP`) via `Image.verify()` before decoding.
   - Enforces resolution bounds `64 × 64` to `8192 × 8192` pixels and guards against decompression bombs.
2. **Standardized Analysis Canvas:**
   - Applies EXIF orientation transpose and converts to RGB (`PIL.ImageOps.exif_transpose` + `.convert("RGB")`).
   - Scales longest edge to `512 px` (`EVALUATION_MAX_DIM = 512`) so Laplacian blur variance is invariant to smartphone camera megapixel resolution.
3. **Blur Detection:**
   - Metric: `blur_score = Var(∇² I)` via `scipy.ndimage.laplace(gray_arr)`.
   - Mild blur warning `< 100.0` (`BLUR_THRESHOLD_MILD`), severe blur warning `< 50.0` (`BLUR_THRESHOLD_SEVERE`).
4. **Brightness & Exposure Assessment:**
   - Mean luminance (`brightness_score`): `< 40.0` indicates underexposure (`< 25.0` severe); `> 220.0` indicates overexposure (`> 235.0` severe).
   - Dark pixel ratio (`% < 30`) and bright pixel ratio (`% > 225`): `> 50%` flags severe exposure issues.
5. **Contrast Assessment:**
   - Grayscale standard deviation (`contrast_score`): `< 25.0` mild warning, `< 15.0` severe warning.
6. **Quality Classification & Guidance:**
   - Aggregates warnings into `"good"`, `"acceptable"`, or `"poor"` with actionable warnings and `recapture_recommendation`.
   - If `image_quality_status == "poor"`, `POST /predict` attaches a `quality_warning` banner while still allowing research inspection.

---

## 3. Preprocessing Pipeline Verification

Two distinct preprocessing stages operate safely side by side:
- **Display & Inspection Canvas (`process_and_save_image`):** EXIF transpose → RGB conversion → Lanczos aspect-ratio-preserving thumbnail (`224×224`) → centered white-canvas padding → lossless PNG (`*_preprocessed.png`).
- **Model Inference Tensor (`ai_model.py` & `gradcam.py`):** EXIF transpose → RGB conversion → `transforms.Resize((224, 224))` → `[0, 1]` tensor scaling → ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). Matches `training/train.py` and `training/compare_models.py` identically.

---

## 4. Controlled Synthetic Verification & Benchmark Latency

Verified in [`verify_milestone2_phase2.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/verify_milestone2_phase2.py) (23/23 passed) and [`verify_milestone2.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/verify_milestone2.py):
- Clean synthetic skin patch (`blur=376.7`): classified `good`.
- Gaussian-blurred patch (`blur=0.6`–`0.7`): flagged with blur warning.
- Dark (`brightness=16.0`) and bright (`brightness=245.0`) patches: classified `underexposed` / `overexposed` (`poor`).
- Low-contrast flat image (`contrast_score=0.0`): flagged `poor`.
- Corrupt bytes, tiny (`<64px`), and unsupported formats: cleanly rejected (`400` / `415`) with `0` orphan files.
- **Measured Single-Image CPU Latency (`800×600` JPEG, 4 threads):** IQA mean `64.39 ms` (`median 61.92 ms`), Preprocessing mean `109.64 ms` (`median 86.18 ms`).
