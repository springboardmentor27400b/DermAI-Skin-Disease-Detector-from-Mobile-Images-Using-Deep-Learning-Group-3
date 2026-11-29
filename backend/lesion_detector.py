from pathlib import Path
import base64
import math
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps


LOCALIZATION_METHOD = "OpenCV Illumination-Compensated Morphological ROI Detection"
LOCALIZATION_DISCLAIMER = (
    "Experimental heuristic region-of-interest localization only. "
    "This contour is generated via computer vision contrast heuristics and is NOT "
    "a medically validated histopathological or ground-truth lesion boundary."
)


def _load_image_as_rgb(
    image_input: Union[str, Path, Image.Image, np.ndarray]
) -> Tuple[np.ndarray, int, int]:
    """
    Standardize various image input formats into an RGB NumPy array.
    Returns: (rgb_array, width, height)
    """
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            arr = np.array(pil_img)
    elif isinstance(image_input, Image.Image):
        pil_img = ImageOps.exif_transpose(image_input).convert("RGB")
        arr = np.array(pil_img)
    elif isinstance(image_input, np.ndarray):
        if image_input.ndim != 3 or image_input.shape[2] != 3:
            raise ValueError("Input array must be a 3-channel image array.")
        arr = image_input.copy()
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    height, width = arr.shape[:2]
    return arr, width, height


def detect_lesion_roi(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    return_overlay: bool = True,
    min_area_ratio: float = 0.005,
    max_area_ratio: float = 0.65,
    max_bbox_coverage: float = 0.70,
) -> Dict[str, Any]:
    """
    Heuristically locate a skin lesion region-of-interest (ROI) using OpenCV
    illumination-compensated contrast, adaptive thresholding, and morphological filtering.

    Prevents corner vignetting and body lighting gradients from falsely merging
    with lesions or expanding bounding boxes across the full frame.

    Args:
        image_input: File path, PIL Image, or RGB NumPy array.
        return_overlay: Whether to generate a base64 visualization image.
        min_area_ratio: Minimum fraction of total image area for a valid contour.
        max_area_ratio: Maximum fraction of total image area for a valid contour.
        max_bbox_coverage: Maximum fraction of image area a bounding box can span.

    Returns:
        Dict containing:
            - status: "contour_detected" | "no_reliable_contour_detected"
            - method: string description of algorithm
            - bounding_box: dict with pixel and normalized coordinates, or None
            - contour_points: simplified polygon vertices [[x, y], ...], or None
            - lesion_area_ratio: float fraction of image area (contour area / total)
            - bounding_box_coverage: float fraction of image area (bbox area / total)
            - extent: float ratio of contour area to bounding box area
            - aspect_ratio: float (width / height)
            - image_dimensions: {"width": int, "height": int}
            - overlay_image_base64: data URI string, or None
            - disclaimer: string medical disclaimer
            - message: status explanation message
    """
    rgb_image, width, height = _load_image_as_rgb(image_input)
    total_area = float(width * height)

    default_result: Dict[str, Any] = {
        "status": "no_reliable_contour_detected",
        "method": LOCALIZATION_METHOD,
        "bounding_box": None,
        "contour_points": None,
        "lesion_area_ratio": 0.0,
        "bounding_box_coverage": 0.0,
        "extent": 0.0,
        "aspect_ratio": 1.0,
        "image_dimensions": {"width": width, "height": height},
        "overlay_image_base64": None,
        "disclaimer": LOCALIZATION_DISCLAIMER,
        "message": "No distinct lesion boundary or region-of-interest detected with sufficient contrast.",
    }

    # 1. Grayscale & Contrast verification
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    pixel_std = float(np.std(gray))

    # Reject images with virtually no contrast or texture variance (e.g. solid color)
    if pixel_std < 8.0:
        default_result["message"] = (
            f"Image has insufficient contrast or texture variation (std={pixel_std:.2f}) "
            "to reliably detect a lesion boundary."
        )
        return default_result

    # 2. Illumination compensation:
    # Large Gaussian kernel estimates low-frequency background skin tone and vignetting
    kernel_size = max(31, (min(width, height) // 5) | 1)
    bg_estimate = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)

    # Local difference: subtract background to reveal focal contrast relative to surrounding skin
    # diff_dark: highlights darker lesions (BCC, MEL, NEV) relative to local neighborhood
    diff_dark = cv2.subtract(bg_estimate, gray)
    # diff_light: highlights erythematous or lighter lesions (ACK, SEK)
    diff_light = cv2.subtract(gray, bg_estimate)

    min_area = total_area * min_area_ratio
    max_area = total_area * max_area_ratio
    center_x = width / 2.0
    center_y = height / 2.0
    max_dist = math.hypot(center_x, center_y)

    structuring_elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    valid_candidates = []

    for diff_channel in [diff_dark, diff_light]:
        if np.std(diff_channel) < 4.0:
            continue

        # Adaptive Otsu threshold on the illumination-compensated channel
        _, thresh = cv2.threshold(
            diff_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # Morphological closing then opening to bridge internal gaps and prune isolated noise
        closed_mask = cv2.morphologyEx(
            thresh, cv2.MORPH_CLOSE, structuring_elem, iterations=2
        )
        opened_mask = cv2.morphologyEx(
            closed_mask, cv2.MORPH_OPEN, structuring_elem, iterations=1
        )

        contours, _ = cv2.findContours(
            opened_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area or area > max_area:
                continue

            bx, by, bw, bh = cv2.boundingRect(contour)
            bbox_area = float(bw * bh)
            bbox_cov = bbox_area / total_area

            # Guard against full-frame or overly sprawling bounding boxes
            if bbox_cov > max_bbox_coverage:
                continue

            # Penalize contours touching all or most frame borders
            border_touch_count = (
                (by <= 1) + ((by + bh) >= height - 1) +
                (bx <= 1) + ((bx + bw) >= width - 1)
            )
            if border_touch_count >= 3:
                continue

            # Compute centroid
            moments = cv2.moments(contour)
            if moments["m00"] > 0:
                cx = moments["m10"] / moments["m00"]
                cy = moments["m01"] / moments["m00"]
            else:
                cx = bx + bw / 2.0
                cy = by + bh / 2.0

            dist_from_center = math.hypot(cx - center_x, cy - center_y)
            center_factor = max(0.2, 1.0 - (dist_from_center / max_dist))

            # Border penalty for contours touching image edges
            border_penalty = 0.7 if border_touch_count > 0 else 1.0

            # Score emphasizes focal central lesions
            score = area * center_factor * border_penalty

            valid_candidates.append({
                "contour": contour,
                "area": area,
                "bbox": (bx, by, bw, bh),
                "bbox_cov": bbox_cov,
                "score": score,
            })

    if not valid_candidates:
        default_result["message"] = (
            "Detected regions were either too small (noise), too large (background frame), "
            "or lacked central lesion focus."
        )
        return default_result

    # Select candidate with highest central focus score
    best_candidate = max(valid_candidates, key=lambda c: c["score"])
    best_contour = best_candidate["contour"]
    raw_bx, raw_by, raw_bw, raw_bh = best_candidate["bbox"]

    # Clamp coordinates strictly to image bounds
    bx = max(0, min(width - 1, int(raw_bx)))
    by = max(0, min(height - 1, int(raw_by)))
    bw = max(1, min(width - bx, int(raw_bw)))
    bh = max(1, min(height - by, int(raw_bh)))

    lesion_area = best_candidate["area"]
    area_ratio = lesion_area / total_area
    bbox_coverage = (bw * bh) / total_area
    extent = area_ratio / bbox_coverage if bbox_coverage > 0 else 0.0
    aspect_ratio = bw / float(bh) if bh > 0 else 1.0

    # Normalized coordinates strictly within [0.0, 1.0]
    norm_x = round(bx / float(width), 4)
    norm_y = round(by / float(height), 4)
    norm_w = round(bw / float(width), 4)
    norm_h = round(bh / float(height), 4)

    # Simplify contour vertices for compact JSON payload (Douglas-Peucker algorithm)
    epsilon = 0.015 * cv2.arcLength(best_contour, True)
    approx_contour = cv2.approxPolyDP(best_contour, epsilon, True)
    contour_points = [[int(pt[0][0]), int(pt[0][1])] for pt in approx_contour]

    # Generate overlay visualization if requested
    overlay_base64 = None
    if return_overlay:
        overlay = rgb_image.copy()
        # Draw emerald green contour line
        cv2.drawContours(overlay, [best_contour], -1, (16, 185, 129), 2)
        # Draw sky blue bounding box
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (2, 132, 199), 2)

        # Convert RGB to BGR for JPEG encoding
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        success, buffer = cv2.imencode(".jpg", overlay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if success:
            overlay_base64 = (
                f"data:image/jpeg;base64,{base64.b64encode(buffer).decode('utf-8')}"
            )

    return {
        "status": "contour_detected",
        "method": LOCALIZATION_METHOD,
        "bounding_box": {
            "x": bx,
            "y": by,
            "width": bw,
            "height": bh,
            "normalized": {
                "x": norm_x,
                "y": norm_y,
                "width": norm_w,
                "height": norm_h,
            },
        },
        "contour_points": contour_points,
        "lesion_area_ratio": round(float(area_ratio), 4),
        "bounding_box_coverage": round(float(bbox_coverage), 4),
        "extent": round(float(extent), 4),
        "aspect_ratio": round(float(aspect_ratio), 2),
        "image_dimensions": {"width": width, "height": height},
        "overlay_image_base64": overlay_base64,
        "disclaimer": LOCALIZATION_DISCLAIMER,
        "message": "Lesion region-of-interest and boundary contour located successfully.",
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        target = sys.argv[1]
        res = detect_lesion_roi(target)
        print("Detection Status:", res["status"])
        print("Bounding Box:", res["bounding_box"])
        print("Area Ratio:", res["lesion_area_ratio"])
        print("BBox Coverage:", res.get("bounding_box_coverage"))
        print("Overlay available:", res["overlay_image_base64"] is not None)
    else:
        print("Usage: python backend/lesion_detector.py <path_to_image>")
