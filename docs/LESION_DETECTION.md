# DermAI — Experimental Lesion Localization Documentation

> **Important Limitation & Requirement Status (`PARTIAL`):**  
> The PAD-UFES-20 dataset does **not** include ground-truth lesion segmentation masks or bounding boxes. Accordingly, DermAI's lesion localization module (`backend/app/lesion_detector.py`) is an **experimental heuristic computer-vision region-proposal algorithm**, **not** a supervised segmentation or detection model (e.g., U-Net / YOLO), and **not** clinically validated. **No Dice, IoU, or pixel-accuracy scores are fabricated or claimed.** This Milestone 2 requirement is marked **`PARTIAL`** pending mentor review or external ground-truth mask validation.

---

## 1. Distinction from Grad-CAM

- **Experimental Lesion Localization (`detect_lesion`):** Operates deterministically on input image pixel luminance/morphology prior to classification to propose a candidate bounding box, binary mask, overlay image, and cropped ROI.
- **Grad-CAM (`backend/app/gradcam.py`):** Post-hoc gradient-weighted class activation visualization showing convolutional feature attention inside EfficientNet-B0. Grad-CAM is **never** presented or used as lesion segmentation.

---

## 2. Algorithm Pipeline ([`backend/app/lesion_detector.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/backend/app/lesion_detector.py))

1. **Orientation & Grayscale Conversion:** EXIF transpose + RGB conversion + grayscale array extraction.
2. **Noise Suppression:** Resolution-scaled Gaussian smoothing (`σ ∝ min(W, H)/120`) to suppress fine skin pores and hair artifacts.
3. **Otsu Thresholding:** Maximizes inter-class variance (`_compute_otsu_threshold`) to separate darker lesion candidates from surrounding skin background.
4. **Morphological Refinement:** `scipy.ndimage.binary_fill_holes` + morphological opening & closing to remove speckles and consolidate interior regions.
5. **Connected Component Filtering & Candidate Selection:**
   - Rejects border-touching regions (`BORDER_MARGIN_PIXELS = 4`) to exclude vignetting, shadows, and dark edges.
   - Enforces size bounds `0.35% ≤ Area ≤ 90.0%`.
   - Scores surviving multiple candidates by center proximity and foreground/background luminance contrast to pick the primary candidate region.
6. **Generated Artifacts & Graceful Failure:**
   - Outputs bounding box `[xmin, ymin, xmax, ymax]`, normalized coordinates, binary mask PNG (`*_mask.png`), overlay PNG (`*_overlay.png`), and cropped ROI JPEG (`*_roi.jpg`) — all served strictly behind authenticated `GET /uploads/{filename}` with ownership and clinician-assignment checks.
   - On blank, uniform, or vignette-only images, returns `{"localization_status": "failed", "bbox": null}` cleanly without inventing bounding boxes.

---

## 3. Verified Behavior & Performance

- Verified in [`verify_milestone2_phase2.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/verify_milestone2_phase2.py) (Tests 14–18) and [`verify_milestone2.py`](file:///C:/Users/Mr.Arasu%20Kumar.S/Downloads/DermAI_Milestone1_Starter/DermAI/verify_milestone2.py) (Test 6):
  - Synthetic lesion patch produces valid `[xmin, ymin, xmax, ymax]`, binary mask, overlay, and cropped ROI.
  - Border-touching vignette and featureless blank patches both return `localization_status="failed"`, `bbox=None`.
  - Classification (`POST /predict`) continues to use the standardized full-image `224×224` input matching training rather than unvalidated ROI crops.
- **Measured Single-Image CPU Latency (`800×600` JPEG, 4 threads):** Mean `711.35 ms` (`median 293.93 ms`).
