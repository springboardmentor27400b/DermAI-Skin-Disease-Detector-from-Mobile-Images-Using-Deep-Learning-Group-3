# DermAI — Milestone 1 Comprehensive Testing & Verification Report

**Date**: October 2026  
**Environment**: Windows 11, Python 3.11.9 (`.venv`), PostgreSQL 17, Node.js v22.20.0  
**Test Frameworks**: Python `unittest`, FastAPI `TestClient`, Vite & TypeScript Compiler (`tsc`)

---

## 1. Executive Testing Summary

All automated test suites, dataset integrity checks, database verifications, and frontend compilation builds succeeded with **100% pass rates**.

| Test Category | Suite File | Tests Executed | Passed | Failed | Duration | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Image Preprocessing** | `backend/tests/test_preprocessing.py` | 9 | 9 | 0 | 0.148s | ✅ **PASSED** |
| **API & Database Integration** | `backend/tests/test_api.py` | 9 | 9 | 0 | 0.754s | ✅ **PASSED** |
| **Data Leakage Verification** | `backend/app/ml/split.py` | 3 set intersection checks | 3 | 0 | 0.138s | ✅ **PASSED (0% Leakage)** |
| **Batch Preprocessor** | `backend/app/ml/preprocessing.py` | 70 authentic images | 70 | 0 | 5.336s | ✅ **PASSED** |
| **Frontend Production Build** | `npm run build` | 2,756 modules transformed | 2,756 | 0 | 3.300s | ✅ **PASSED** |

---

## 2. Unit Testing Breakdown (`test_preprocessing.py`)

```text
Ran 9 tests in 0.148s - OK
```

1. **`test_valid_jpeg_validation`**: Confirmed clean synthetic JPEG passes magic-byte verification and maintains correct $(100, 80)$ dimensions.
2. **`test_invalid_truncated_file`**: Verified that truncated payloads (<100 bytes or broken bitstreams) raise `PreprocessingError`.
3. **`test_invalid_format_rejection`**: Verified that plain text disguised as image files is strictly rejected.
4. **`test_rgba_to_rgb_conversion`**: Confirmed that transparent RGBA PNG images are cleanly alpha-composited onto a pure white background without artifacts.
5. **`test_grayscale_to_rgb_conversion`**: Confirmed single-channel grayscale (L) arrays are safely replicated to 3 identical RGB channels.
6. **`test_aspect_ratio_center_crop_resizing`**: Tested that clinical non-square images ($600 \times 450$) scale their shorter axis and center-crop to exactly $224 \times 224$ px without distorting lesion boundaries.
7. **`test_letterbox_resizing`**: Confirmed that letterboxing correctly preserves full field-of-view on rectangular canvases.
8. **`test_imagenet_normalization`**: Confirmed channel-wise mathematical scaling:
   $$\hat{x} = \frac{\frac{x}{255} - \mu}{\sigma}$$
   yielding float32 tensors with mean $\approx 0$ and standard deviation $\approx 1$.
9. **`test_full_pipeline_single_image`**: Confirmed end-to-end processing of in-memory image streams.

---

## 3. Integration Testing Breakdown (`test_api.py`)

```text
Ran 9 tests in 0.754s - OK
```

1. **`test_root_endpoint`**: `GET /` returns HTTP 200 with milestone status and research disclaimer.
2. **`test_health_endpoint`**: `GET /health` returns HTTP 200 `{"status": "healthy"}`.
3. **`test_db_health_endpoint`**: `GET /db-health` runs live `SELECT 1` on PostgreSQL and returns HTTP 200 `{"database": "connected"}`.
4. **`test_dataset_status_endpoint`**: `GET /api/dataset/status` returns accurate telemetry (10,015 metadata records, 70 raw images, 70 processed images, 6,981 train, 1,532 val, 1,502 test).
5. **`test_dataset_eda_summary`**: `GET /api/dataset/eda-summary` returns full 7-class breakdown from generated `eda_summary.json`.
6. **`test_sample_gallery`**: `GET /api/dataset/sample-gallery` returns list of authentic sample image records with both raw and processed URLs.
7. **`test_case_creation_and_listing`**: `POST /api/cases` inserts a case with unique `DERM-XXXXXXXX` code; `GET /api/cases` retrieves it.
8. **`test_image_upload_success`**: `POST /api/cases/upload` receives multipart image, validates content, writes to `data/uploads/`, persists records in `skin_cases`, `case_images`, and `prediction_results` in PostgreSQL, and returns HTTP 201.
9. **`test_image_upload_invalid_file`**: Uploading non-image binary payload returns HTTP 422 Unprocessable Entity and cleans up temporary resources.

---

## 4. Frontend Compilation & Type Verification

```text
> tsc -b && vite build
✓ 2756 modules transformed.
✓ built in 3.30s
dist/index.html                     1.43 kB │ gzip:   0.76 kB
dist/assets/index-CeufouoI.css      3.86 kB │ gzip:   1.36 kB
dist/assets/index-D5s5et_w.js   1,056.39 kB │ gzip: 285.10 kB
```

- Verified zero TypeScript type errors.
- Verified Three.js canvas mounts cleanly with fallback.
- Verified Recharts charts render with live backend payloads.
