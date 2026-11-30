# DermAI project scope

## Objective

Provide an authenticated workflow for uploading and reviewing lesion photographs, recording case metadata, checking image quality, and retrieving stored cases. The application is a research prototype, not a diagnostic system.

## Dataset scope

Use PAD-UFES-20 as the sole dataset at `data/PAD-UFES-20/`. Its six labels are ACK, BCC, MEL, NEV, SCC, and SEK. The broad NEV label remains unspecified. No other image dataset is part of this project.

## Current implementation

- FastAPI backend with authentication, role checks, case/image upload, quality checks, preprocessing, and history APIs.
- Responsive web interface for upload and case review.
- Local PAD-UFES-20 source files and source documentation.
- A PAD-only training script, training reports, cached initialization weights, four architecture checkpoints, and extended ResNet50 and EfficientNet-B0 candidates are present.

Uploads and image-quality checks work without inference. Compatible PAD-UFES-20 checkpoints are saved in `backend/models/` and discovered at backend startup. Analysis returns HTTP 503 if no compatible checkpoint can be loaded. The app must not fabricate a prediction.

See [`../README.md`](../README.md) for startup instructions, [`../backend/API.md`](../backend/API.md) for API details, and [`dataset_sources.md`](dataset_sources.md) for dataset provenance and limitations.
