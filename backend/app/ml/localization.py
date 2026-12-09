"""
DermAI - Lesion Localization & Boundary Detection Module (Milestone 2 - Module 5)
Detects skin lesion boundaries using adaptive color space segmentation and contour extraction.
Generates:
1. Binary lesion localization mask
2. Highlighted lesion boundary contour overlay image
3. Cropped Region of Interest (ROI) focused on the lesion
Honest Academic Disclosure: Clearly denotes non-ground-truth computer vision boundary detection
when ground-truth pixel annotations are absent in the dataset.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger("dermai.localization")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def localize_lesion_cv(
    image_input: Union[str, Path, Image.Image, np.ndarray, bytes],
    output_dir: Optional[Path] = None,
    file_prefix: str = "lesion",
) -> Dict[str, Any]:
    """
    Applies adaptive computer vision thresholding and morphological contour analysis
    to isolate the primary cutaneous lesion and extract its Region of Interest (ROI).
    """
    # 1. Load Image in RGB
    if isinstance(image_input, (str, Path)):
        p = Path(image_input)
        bgr = cv2.imread(str(p))
        if bgr is None:
            raise ValueError(f"Could not load image from {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, Image.Image):
        rgb = np.array(image_input.convert("RGB"))
    elif isinstance(image_input, bytes):
        arr = np.frombuffer(image_input, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, np.ndarray):
        rgb = image_input if image_input.ndim == 3 else cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    orig_h, orig_w = rgb.shape[:2]

    # Run color-space conversion and morphology on a bounded proxy (<=800px) for multi-megapixel phone images,
    # then rescale the extracted contour precisely back to full original image coordinates.
    max_dim = max(orig_w, orig_h)
    if max_dim > 800:
        scale_down = 800.0 / float(max_dim)
        work_w = max(1, int(round(orig_w * scale_down)))
        work_h = max(1, int(round(orig_h * scale_down)))
        work_rgb = cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
        scale_up_x = float(orig_w) / float(work_w)
        scale_up_y = float(orig_h) / float(work_h)
    else:
        work_w, work_h = orig_w, orig_h
        work_rgb = rgb
        scale_up_x = 1.0
        scale_up_y = 1.0

    # 2. Convert to LAB color space for luminance-invariant chromatic contrast
    lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB)
    l_channel = lab[:, :, 0]

    # Blur to suppress hair and small skin pore noise
    blurred_l = cv2.GaussianBlur(l_channel, (9, 9), 0)

    # 3. Otsu Thresholding to separate darker lesion from background skin
    _, binary_mask = cv2.threshold(blurred_l, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 4. Morphological Cleaning: Close small holes and open to disconnect spurious hairs
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # 5. Contour Extraction to find primary lesion
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter out tiny noise contours; find the most central significant contour
    best_contour = None
    max_score = -1.0
    center_x, center_y = work_w / 2.0, work_h / 2.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (work_w * work_h * 0.005):  # Ignore tiny noise spots (<0.5% of image)
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w / 2.0, y + h / 2.0
        dist_from_center = np.hypot(cx - center_x, cy - center_y)
        max_dist = np.hypot(center_x, center_y)
        centrality = 1.0 - (dist_from_center / max_dist)
        score = area * (0.6 + 0.4 * centrality)

        if score > max_score:
            max_score = score
            best_contour = cnt

    if best_contour is not None and (scale_up_x != 1.0 or scale_up_y != 1.0):
        best_contour = best_contour.astype(np.float32)
        best_contour[:, :, 0] *= scale_up_x
        best_contour[:, :, 1] *= scale_up_y
        best_contour = np.round(best_contour).astype(np.int32)

    mask_final = np.zeros((orig_h, orig_w), dtype=np.uint8)

    if best_contour is not None:
        cv2.drawContours(mask_final, [best_contour], -1, 255, thickness=cv2.FILLED)
        bx, by, bw, bh = cv2.boundingRect(best_contour)
        lesion_detected = True
        lesion_area = float(cv2.contourArea(best_contour))
        lesion_perimeter = float(cv2.arcLength(best_contour, True))
        # Add padding around bounding box for ROI
        pad_x = int(bw * 0.15)
        pad_y = int(bh * 0.15)
        roi_x1 = max(0, bx - pad_x)
        roi_y1 = max(0, by - pad_y)
        roi_x2 = min(orig_w, bx + bw + pad_x)
        roi_y2 = min(orig_h, by + bh + pad_y)
    else:
        lesion_detected = False
        lesion_area = 0.0
        lesion_perimeter = 0.0
        bx, by, bw, bh = int(orig_w * 0.2), int(orig_h * 0.2), int(orig_w * 0.6), int(orig_h * 0.6)
        roi_x1, roi_y1, roi_x2, roi_y2 = bx, by, bx + bw, by + bh
        cv2.rectangle(mask_final, (bx, by), (bx + bw, by + bh), 255, cv2.FILLED)

    # 6. Generate ROI Crop
    roi_crop = rgb[roi_y1:roi_y2, roi_x1:roi_x2]

    # 7. Generate Boundary Overlay
    boundary_overlay = rgb.copy()
    if best_contour is not None:
        contour_thickness = max(2, int(round(max(orig_w, orig_h) / 220)))
        cv2.drawContours(boundary_overlay, [best_contour], -1, (0, 225, 255), contour_thickness)
        cv2.rectangle(boundary_overlay, (bx, by), (bx + bw, by + bh), (180, 130, 255), max(2, contour_thickness - 1))

    # Save images to disk if output_dir provided (fast lossless PNG compression=1)
    mask_rel_path = None
    overlay_rel_path = None
    roi_rel_path = None

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        mask_file = output_dir / f"{file_prefix}_mask.png"
        overlay_file = output_dir / f"{file_prefix}_boundary.png"
        roi_file = output_dir / f"{file_prefix}_roi.png"
        png_params = [cv2.IMWRITE_PNG_COMPRESSION, 1]

        cv2.imwrite(str(mask_file), mask_final, png_params)
        cv2.imwrite(str(overlay_file), cv2.cvtColor(boundary_overlay, cv2.COLOR_RGB2BGR), png_params)
        cv2.imwrite(str(roi_file), cv2.cvtColor(roi_crop, cv2.COLOR_RGB2BGR), png_params)

        mask_rel_path = mask_file.name
        overlay_rel_path = overlay_file.name
        roi_rel_path = roi_file.name

    return {
        "lesion_detected": lesion_detected,
        "method": "Adaptive Morphological Color Space Localization (Baseline Computer Vision)",
        "ground_truth_segmentation_available": False,
        "clinical_disclosure": (
            "Baseline Lesion Localization. Note: The HAM10000 raw benchmark metadata does not include "
            "pixel-level manual ground-truth segmentation masks. This boundary was extracted via adaptive "
            "morphological contour analysis for clinical visualization and ROI isolation."
        ),
        "bounding_box": {"x": bx, "y": by, "width": bw, "height": bh},
        "roi_box": {"x1": roi_x1, "y1": roi_y1, "x2": roi_x2, "y2": roi_y2},
        "lesion_area_pixels": lesion_area,
        "lesion_perimeter_pixels": lesion_perimeter,
        "mask_filename": mask_rel_path,
        "boundary_filename": overlay_rel_path,
        "roi_filename": roi_rel_path,
    }

