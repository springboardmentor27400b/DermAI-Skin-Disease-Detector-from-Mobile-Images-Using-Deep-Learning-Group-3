"""
backend/segmentation.py

DermAI Module 5 – Skin Lesion Detection & Segmentation Engine (Phase 1)
======================================================================
Provides an independent, reusable segmentation engine that generates estimated
binary lesion masks using classical computer vision (illumination compensation,
adaptive Otsu thresholding, morphological filtering) with optional GrabCut
iterative energy-minimization boundary refinement.

SAFETY & CLINICAL DISCLAIMER:
    This module provides estimated, non-diagnostic algorithmic skin lesion
    segmentation. These boundaries are generated via classical computer vision
    heuristics and do NOT constitute clinically validated margins, histological
    lesion boundaries, or proof of malignancy/benignancy.
"""

from pathlib import Path
import base64
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps


SEGMENTATION_METHOD_MORPHOLOGICAL = (
    "OpenCV Illumination-Compensated Morphological Thresholding"
)
SEGMENTATION_METHOD_GRABCUT = (
    "OpenCV Illumination-Compensated Morphological Thresholding + GrabCut Refinement"
)

SEGMENTATION_DISCLAIMER = (
    "Estimated, non-diagnostic algorithmic skin lesion segmentation. "
    "This boundary is generated via computer vision contrast heuristics and is NOT "
    "a clinically validated histopathological or ground-truth lesion margin."
)


def encode_mask_to_base64(mask: np.ndarray) -> str:
    """
    Encode a 2D uint8 binary mask array ({0, 255}) as a lossless PNG base64 data URI.

    Args:
        mask: 2D uint8 NumPy array of shape (H, W).

    Returns:
        String with format 'data:image/png;base64,...'
    """
    if not isinstance(mask, np.ndarray):
        raise TypeError(f"Mask must be a numpy ndarray, got {type(mask).__name__}")
    if mask.ndim != 2:
        raise ValueError(f"Mask must be a 2D array, got shape {mask.shape}")
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)

    # Guarantee strict binary values {0, 255}
    binary_mask = np.where(mask > 0, 255, 0).astype(np.uint8)

    success, buffer = cv2.imencode(".png", binary_mask)
    if not success:
        raise RuntimeError("Failed to encode binary mask to PNG format.")

    encoded_str = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/png;base64,{encoded_str}"


def decode_base64_to_mask(base64_str: str) -> np.ndarray:
    """
    Decode a base64 PNG or JPEG data URI back into a 2D uint8 binary mask ({0, 255}).

    Args:
        base64_str: String containing base64 data URI or raw base64 string.

    Returns:
        2D uint8 NumPy array where foreground pixels are 255 and background are 0.
    """
    if not isinstance(base64_str, str):
        raise TypeError(f"Input must be a string, got {type(base64_str).__name__}")

    # Strip URI header if present
    if "," in base64_str:
        payload = base64_str.split(",", 1)[1]
    else:
        payload = base64_str

    try:
        raw_bytes = base64.b64decode(payload)
    except Exception as exc:
        raise ValueError(f"Invalid base64 string: {exc}") from exc

    arr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise ValueError("Decoded image buffer could not be parsed as a valid image.")

    # Threshold cleanly to strict {0, 255}
    _, binary_mask = cv2.threshold(arr, 127, 255, cv2.THRESH_BINARY)
    return binary_mask.astype(np.uint8)


def overlay_mask_on_image(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.35,
    color: Tuple[int, int, int] = (16, 185, 129),
) -> np.ndarray:
    """
    Alpha-blend a binary mask onto an RGB image for visualization.

    Args:
        image: 3-channel RGB uint8 NumPy array of shape (H, W, 3).
        mask: 2D uint8 NumPy array of shape (H, W).
        alpha: Blend opacity in range [0.0, 1.0].
        color: RGB tuple for the mask color (default emerald green: (16, 185, 129)).

    Returns:
        Blended RGB uint8 NumPy array of shape (H, W, 3).
    """
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must be a 3D RGB array with 3 channels.")
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ValueError("Mask must be a 2D array.")
    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"Image dimensions {image.shape[:2]} must match mask dimensions {mask.shape}."
        )

    clamped_alpha = float(np.clip(alpha, 0.0, 1.0))
    blended = image.copy().astype(np.float32)

    fg_indices = mask > 0
    if np.any(fg_indices):
        color_arr = np.array(color, dtype=np.float32)
        blended[fg_indices] = (
            (1.0 - clamped_alpha) * blended[fg_indices] + clamped_alpha * color_arr
        )

    return np.clip(blended, 0, 255).astype(np.uint8)


class SkinLesionSegmenter:
    """
    DermAI Classical & Hybrid Skin Lesion Segmentation Engine.

    Features:
    - Input standardization for file paths, PIL Images, and NumPy arrays.
    - Illumination compensation via Gaussian background subtraction.
    - Dual-channel difference thresholding for dark and light lesions.
    - Explicit binary mask generation (strictly 0 and 255).
    - Optional GrabCut iterative energy minimization boundary refinement.
    - Guarded computation protecting against division by zero and numerical anomalies.
    - Complete input immutability (original images are never mutated in place).
    """

    def __init__(
        self,
        enable_grabcut: bool = False,
        grabcut_iterations: int = 5,
        max_processing_dim: Optional[int] = 512,
        min_area_ratio: float = 0.005,
        max_area_ratio: float = 0.65,
        max_bbox_coverage: float = 0.70,
        min_contrast_std: float = 8.0,
        fallback_on_grabcut_failure: bool = True,
    ):
        """
        Initialize the skin lesion segmenter.

        Args:
            enable_grabcut: Whether to apply GrabCut refinement (disabled by default).
            grabcut_iterations: Number of GrabCut GMM optimization iterations.
            max_processing_dim: Maximum spatial dimension for GrabCut execution (scales back safely).
            min_area_ratio: Minimum fraction of total image area for a valid lesion.
            max_area_ratio: Maximum fraction of total image area for a valid lesion.
            max_bbox_coverage: Maximum fraction of total image area a bounding box can occupy.
            min_contrast_std: Minimum standard deviation of grayscale pixels required.
            fallback_on_grabcut_failure: If True, falls back to morphological mask if GrabCut fails.
        """
        if grabcut_iterations < 1:
            raise ValueError("grabcut_iterations must be at least 1.")
        if not (0.0 < min_area_ratio < max_area_ratio <= 1.0):
            raise ValueError("Area ratios must satisfy 0.0 < min_area_ratio < max_area_ratio <= 1.0.")
        if not (0.0 < max_bbox_coverage <= 1.0):
            raise ValueError("max_bbox_coverage must be between 0.0 and 1.0.")

        self.enable_grabcut = bool(enable_grabcut)
        self.grabcut_iterations = int(grabcut_iterations)
        self.max_processing_dim = int(max_processing_dim) if max_processing_dim else None
        self.min_area_ratio = float(min_area_ratio)
        self.max_area_ratio = float(max_area_ratio)
        self.max_bbox_coverage = float(max_bbox_coverage)
        self.min_contrast_std = float(min_contrast_std)
        self.fallback_on_grabcut_failure = bool(fallback_on_grabcut_failure)

    @staticmethod
    def _load_image_as_rgb(
        image_input: Union[str, Path, Image.Image, np.ndarray]
    ) -> Tuple[np.ndarray, int, int]:
        """
        Standardize image inputs into an immutable RGB NumPy array.
        Guarantees input immutability: arrays are copied and PIL images are normalized.

        Returns:
            Tuple of (rgb_array, width, height)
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
            if image_input.size == 0:
                raise ValueError("Input NumPy array is empty.")
            if image_input.ndim != 3 or image_input.shape[2] != 3:
                raise ValueError(
                    f"Input array must be a 3-channel RGB image (shape (H, W, 3)), "
                    f"got shape {image_input.shape}."
                )
            if image_input.dtype != np.uint8:
                # Safe casting if normalized in [0, 1] or float
                if np.issubdtype(image_input.dtype, np.floating):
                    if image_input.max() <= 1.01:
                        arr = np.clip(image_input * 255.0, 0, 255).astype(np.uint8)
                    else:
                        arr = np.clip(image_input, 0, 255).astype(np.uint8)
                else:
                    arr = np.clip(image_input, 0, 255).astype(np.uint8)
            else:
                arr = image_input.copy()
        else:
            raise TypeError(
                f"Unsupported image input type: {type(image_input).__name__}. "
                "Expected file path (str, Path), PIL Image, or 3-channel NumPy array."
            )

        height, width = arr.shape[:2]
        if width < 16 or height < 16:
            raise ValueError(
                f"Image dimensions ({width} x {height}) are too small for reliable lesion segmentation. "
                "Minimum dimensions are 16 x 16 pixels."
            )

        return arr, width, height

    def _morphological_candidate(
        self,
        rgb_image: np.ndarray,
        width: int,
        height: int,
    ) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
        """
        Compute an initial lesion candidate using illumination compensation,
        dual-difference subtraction, and adaptive Otsu thresholding.

        Returns:
            Tuple of (candidate_mask, candidate_metadata_dict) or (None, None).
        """
        total_area = float(width * height)
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        pixel_std = float(np.std(gray))

        if pixel_std < self.min_contrast_std:
            return None, {
                "reason": (
                    f"Image has insufficient contrast or texture variation (std={pixel_std:.2f}) "
                    "to reliably detect a lesion boundary."
                )
            }

        # Illumination compensation via large Gaussian blur background estimation
        kernel_size = max(31, (min(width, height) // 5) | 1)
        bg_estimate = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)

        diff_dark = cv2.subtract(bg_estimate, gray)   # Dark lesions (BCC, MEL, NEV)
        diff_light = cv2.subtract(gray, bg_estimate)  # Light / erythematous lesions (ACK, SEK)

        min_area = total_area * self.min_area_ratio
        max_area = total_area * self.max_area_ratio
        center_x = width / 2.0
        center_y = height / 2.0
        max_dist = math.hypot(center_x, center_y)

        structuring_elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        valid_candidates = []

        for diff_channel in [diff_dark, diff_light]:
            if np.std(diff_channel) < 4.0:
                continue

            _, thresh = cv2.threshold(
                diff_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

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

                if bbox_cov > self.max_bbox_coverage:
                    continue

                border_touch_count = (
                    (by <= 1) + ((by + bh) >= height - 1) +
                    (bx <= 1) + ((bx + bw) >= width - 1)
                )
                if border_touch_count >= 3:
                    continue

                moments = cv2.moments(contour)
                if moments["m00"] > 0:
                    cx = moments["m10"] / moments["m00"]
                    cy = moments["m01"] / moments["m00"]
                else:
                    cx = bx + bw / 2.0
                    cy = by + bh / 2.0

                dist_from_center = math.hypot(cx - center_x, cy - center_y)
                center_factor = max(0.2, 1.0 - (dist_from_center / max_dist)) if max_dist > 0 else 1.0
                border_penalty = 0.7 if border_touch_count > 0 else 1.0
                score = area * center_factor * border_penalty

                valid_candidates.append({
                    "contour": contour,
                    "area": area,
                    "bbox": (bx, by, bw, bh),
                    "bbox_cov": bbox_cov,
                    "score": score,
                })

        if not valid_candidates:
            return None, {
                "reason": (
                    "Detected regions were either too small (noise), too large (frame background), "
                    "or lacked central lesion focus."
                )
            }

        best = max(valid_candidates, key=lambda c: c["score"])
        candidate_contour = best["contour"]
        raw_bx, raw_by, raw_bw, raw_bh = best["bbox"]

        # Clamp coordinates to frame bounds
        bx = max(0, min(width - 1, int(raw_bx)))
        by = max(0, min(height - 1, int(raw_by)))
        bw = max(1, min(width - bx, int(raw_bw)))
        bh = max(1, min(height - by, int(raw_bh)))

        # Create filled binary mask from contour
        candidate_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(candidate_mask, [candidate_contour], -1, 255, thickness=-1)

        metadata = {
            "contour": candidate_contour,
            "bbox": (bx, by, bw, bh),
            "area": best["area"],
            "bbox_cov": best["bbox_cov"],
            "score": best["score"],
        }
        return candidate_mask, metadata

    @staticmethod
    def _compute_iou_and_containment(
        bbox1: Tuple[int, int, int, int],
        bbox2: Tuple[int, int, int, int],
    ) -> Tuple[float, float]:
        """
        Compute Intersection-over-Union (IoU) and containment ratio between two bounding boxes.

        Args:
            bbox1: (x, y, w, h)
            bbox2: (x, y, w, h)

        Returns:
            Tuple of (iou, containment_ratio)
        """
        bx1, by1, bw1, bh1 = bbox1
        bx2, by2, bw2, bh2 = bbox2

        ix1 = max(bx1, bx2)
        iy1 = max(by1, by2)
        ix2 = min(bx1 + bw1, bx2 + bw2)
        iy2 = min(by1 + bh1, by2 + bh2)

        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        inter_area = float(iw * ih)

        area1 = float(bw1 * bh1)
        area2 = float(bw2 * bh2)

        union_area = area1 + area2 - inter_area
        iou = inter_area / union_area if union_area > 0 else 0.0

        min_area = min(area1, area2)
        containment = inter_area / min_area if min_area > 0 else 0.0

        return iou, containment

    def _find_all_candidates(
        self,
        rgb_image: np.ndarray,
        width: int,
        height: int,
    ) -> List[Dict[str, Any]]:
        """
        Extract all valid independent lesion candidate contours across both
        dark and light illumination-compensated difference channels.

        Applies area boundaries, bounding box coverage filters, border touch
        safeguards, and elongated artifact (hair/scratch) suppression.

        Returns:
            List of candidate dictionaries.
        """
        total_area = float(width * height)
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        pixel_std = float(np.std(gray))

        if pixel_std < self.min_contrast_std:
            return []

        # Illumination compensation via large Gaussian blur background estimation
        kernel_size = max(31, (min(width, height) // 5) | 1)
        bg_estimate = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)

        diff_dark = cv2.subtract(bg_estimate, gray)   # Dark lesions (BCC, MEL, NEV)
        diff_light = cv2.subtract(gray, bg_estimate)  # Light / erythematous lesions (ACK, SEK)

        min_area = max(32.0, total_area * self.min_area_ratio)
        max_area = total_area * self.max_area_ratio
        center_x = width / 2.0
        center_y = height / 2.0
        max_dist = math.hypot(center_x, center_y)

        structuring_elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        candidates: List[Dict[str, Any]] = []

        channels = [("dark", diff_dark), ("light", diff_light)]

        for channel_name, diff_channel in channels:
            if np.std(diff_channel) < 4.0:
                continue

            _, thresh = cv2.threshold(
                diff_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            closed_mask = cv2.morphologyEx(
                thresh, cv2.MORPH_CLOSE, structuring_elem, iterations=1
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

                raw_bx, raw_by, raw_bw, raw_bh = cv2.boundingRect(contour)
                bbox_area = float(raw_bw * raw_bh)
                bbox_cov = bbox_area / total_area

                if bbox_cov > self.max_bbox_coverage:
                    continue

                # Border touch count: reject regions spanning >= 3 borders (frame borders / vignetting)
                border_touch_count = (
                    (raw_by <= 1) + ((raw_by + raw_bh) >= height - 1) +
                    (raw_bx <= 1) + ((raw_bx + raw_bw) >= width - 1)
                )
                if border_touch_count >= 3:
                    continue

                # Artifact rejection: elongated thin line (hair, tape, scratch, ruler markings)
                min_dim = min(raw_bw, raw_bh)
                max_dim = max(raw_bw, raw_bh)
                aspect_ratio = max_dim / float(max(1, min_dim))
                extent = area / float(bbox_area) if bbox_area > 0 else 0.0

                if aspect_ratio >= 4.0:
                    continue
                if aspect_ratio >= 3.0 and (extent < 0.35 or min_dim <= 5):
                    continue

                # Centroid computation
                moments = cv2.moments(contour)
                if moments["m00"] > 0:
                    cx = moments["m10"] / moments["m00"]
                    cy = moments["m01"] / moments["m00"]
                else:
                    cx = raw_bx + raw_bw / 2.0
                    cy = raw_by + raw_bh / 2.0

                # Balanced center factor: retains >= 60% weight at extreme periphery
                dist_from_center = math.hypot(cx - center_x, cy - center_y)
                center_factor = max(0.60, 1.0 - 0.40 * (dist_from_center / max_dist)) if max_dist > 0 else 1.0
                border_penalty = 0.80 if border_touch_count > 0 else 1.0

                # Compute local mean contrast within contour
                mask_single = np.zeros((height, width), dtype=np.uint8)
                cv2.drawContours(mask_single, [contour], -1, 255, thickness=-1)
                mean_contrast = float(cv2.mean(diff_channel, mask=mask_single)[0])
                # Quadratic contrast scaling prioritizes genuine focal lesions over faint diffuse halos
                contrast_factor = max(0.1, (mean_contrast / 25.0) ** 2)

                score = area * center_factor * border_penalty * contrast_factor

                # Clamp bounding box coordinates to frame boundaries
                bx = max(0, min(width - 1, int(raw_bx)))
                by = max(0, min(height - 1, int(raw_by)))
                bw = max(1, min(width - bx, int(raw_bw)))
                bh = max(1, min(height - by, int(raw_bh)))

                candidates.append({
                    "contour": contour,
                    "bbox": (bx, by, bw, bh),
                    "area": float(area),
                    "bbox_cov": float(bbox_cov),
                    "score": float(score),
                    "centroid": (float(cx), float(cy)),
                    "channel": channel_name,
                    "mean_contrast": mean_contrast,
                })

        return candidates

    def _apply_nms_deduplication(
        self,
        candidates: List[Dict[str, Any]],
        iou_threshold: float = 0.35,
        containment_threshold: float = 0.75,
    ) -> List[Dict[str, Any]]:
        """
        Apply Non-Maximum Suppression (NMS) and containment deduplication to candidate regions.

        Preserves independent non-overlapping or adjacent candidates while eliminating
        redundant detections across difference channels or nested artifact duplicates.

        Args:
            candidates: List of candidate dictionaries containing 'bbox' and 'score'.
            iou_threshold: IoU overlap threshold to consider two regions duplicate.
            containment_threshold: Fraction of smaller box contained inside larger box.

        Returns:
            Deduplicated list of candidate dictionaries ordered by score descending.
        """
        if not candidates:
            return []

        # Sort by clinical score descending
        sorted_candidates = sorted(candidates, key=lambda c: c["score"], reverse=True)
        kept: List[Dict[str, Any]] = []

        for cand in sorted_candidates:
            duplicate = False
            for kept_cand in kept:
                iou, containment = self._compute_iou_and_containment(
                    cand["bbox"], kept_cand["bbox"]
                )
                if iou >= iou_threshold or containment >= containment_threshold:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)

        return kept

    def detect_candidates(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        max_candidates: int = 4,
        iou_threshold: float = 0.35,
        containment_threshold: float = 0.75,
    ) -> Dict[str, Any]:
        """
        Detect and rank multiple independent skin lesion candidates from one image.

        Args:
            image_input: File path, PIL Image, or RGB NumPy array.
            max_candidates: Maximum number of ranked candidates to return (default: 4, range 1-10).
            iou_threshold: Intersection-over-Union threshold for NMS deduplication (default: 0.35).
            containment_threshold: Containment threshold for inner duplicate suppression (default: 0.75).

        Returns:
            Dict containing:
                - status: 'success' | 'no_candidates_detected'
                - total_candidates: int count of accepted candidates
                - image_dimensions: {'width': int, 'height': int}
                - candidates: list of candidate dicts ordered by score descending
                - message: status explanation message
        """
        rgb_image, width, height = self._load_image_as_rgb(image_input)
        total_area = float(width * height)

        limit = max(1, min(10, int(max_candidates)))
        iou_thresh = float(np.clip(iou_threshold, 0.05, 0.95))
        cont_thresh = float(np.clip(containment_threshold, 0.05, 0.95))

        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        pixel_std = float(np.std(gray))

        default_result: Dict[str, Any] = {
            "status": "no_candidates_detected",
            "total_candidates": 0,
            "image_dimensions": {"width": width, "height": height},
            "candidates": [],
            "message": "No distinct lesion candidates detected with sufficient contrast.",
        }

        if pixel_std < self.min_contrast_std:
            default_result["message"] = (
                f"Image has insufficient contrast variation (std={pixel_std:.2f}) "
                "to reliably detect lesion candidates."
            )
            return default_result

        raw_candidates = self._find_all_candidates(rgb_image, width, height)
        if not raw_candidates:
            default_result["message"] = (
                "Detected regions were either too small (noise), too large (frame background), "
                "or lacked focal lesion boundaries."
            )
            return default_result

        deduped = self._apply_nms_deduplication(
            raw_candidates,
            iou_threshold=iou_thresh,
            containment_threshold=cont_thresh,
        )

        if not deduped:
            default_result["message"] = "All candidates were suppressed during deduplication."
            return default_result

        top_candidates = deduped[:limit]
        formatted_candidates: List[Dict[str, Any]] = []

        for i, cand in enumerate(top_candidates, start=1):
            bx, by, bw, bh = cand["bbox"]
            norm_x = round(bx / float(width), 4)
            norm_y = round(by / float(height), 4)
            norm_w = round(bw / float(width), 4)
            norm_h = round(bh / float(height), 4)

            formatted_candidates.append({
                "lesion_id": f"lesion_{i}",
                "index": i,
                "is_primary": (i == 1),
                "bbox": (bx, by, bw, bh),
                "normalized_bbox": {
                    "x": norm_x,
                    "y": norm_y,
                    "width": norm_w,
                    "height": norm_h,
                },
                "area_pixels": int(cand["area"]),
                "area_ratio": round(cand["area"] / total_area, 6),
                "bbox_coverage": round(cand["bbox_cov"], 4),
                "score": round(float(cand["score"]), 4),
                "centroid": (round(cand["centroid"][0], 2), round(cand["centroid"][1], 2)),
                "channel": cand.get("channel", "dark"),
                "contour": cand["contour"],
            })

        return {
            "status": "success",
            "total_candidates": len(formatted_candidates),
            "image_dimensions": {"width": width, "height": height},
            "candidates": formatted_candidates,
            "message": f"Successfully detected and ranked {len(formatted_candidates)} lesion candidate(s).",
        }

    def _apply_grabcut(
        self,
        rgb_image: np.ndarray,
        initial_mask: np.ndarray,
        bbox: Tuple[int, int, int, int],
        iterations: int,
    ) -> Tuple[Optional[np.ndarray], str]:
        """
        Execute GrabCut boundary refinement on a candidate lesion mask.

        Returns:
            Tuple of (refined_binary_mask, status_string).
        """
        orig_h, orig_w = rgb_image.shape[:2]
        bx, by, bw, bh = bbox

        # Downsample for GrabCut execution if image exceeds max_processing_dim
        scale = 1.0
        if self.max_processing_dim and max(orig_w, orig_h) > self.max_processing_dim:
            scale = float(self.max_processing_dim) / float(max(orig_w, orig_h))
            proc_w = max(16, int(round(orig_w * scale)))
            proc_h = max(16, int(round(orig_h * scale)))
            proc_img = cv2.resize(rgb_image, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            proc_mask_init = cv2.resize(initial_mask, (proc_w, proc_h), interpolation=cv2.INTER_NEAREST)
            scaled_bx = int(round(bx * scale))
            scaled_by = int(round(by * scale))
            scaled_bw = max(2, int(round(bw * scale)))
            scaled_bh = max(2, int(round(bh * scale)))
        else:
            proc_w, proc_h = orig_w, orig_h
            proc_img = rgb_image
            proc_mask_init = initial_mask
            scaled_bx, scaled_by, scaled_bw, scaled_bh = bx, by, bw, bh

        # Pad bounding box to ensure surrounding skin is designated as background
        pad_x = max(2, int(round(scaled_bw * 0.15)))
        pad_y = max(2, int(round(scaled_bh * 0.15)))
        rx = max(0, scaled_bx - pad_x)
        ry = max(0, scaled_by - pad_y)
        rw = min(proc_w - rx, scaled_bw + 2 * pad_x)
        rh = min(proc_h - ry, scaled_bh + 2 * pad_y)

        if rw < 3 or rh < 3:
            return None, "failed_bounding_region_too_small"

        # Initialize GrabCut mask
        # 0 = GC_BGD, 1 = GC_FGD, 2 = GC_PR_BGD, 3 = GC_PR_FGD
        gc_mask = np.zeros((proc_h, proc_w), dtype=np.uint8)
        gc_mask[ry:ry + rh, rx:rx + rw] = cv2.GC_PR_BGD

        # Inner morphological candidate set to probable foreground
        fg_indices = (proc_mask_init > 0) & (gc_mask == cv2.GC_PR_BGD)
        if np.count_nonzero(fg_indices) == 0:
            return None, "failed_no_foreground_seed_pixels"
        gc_mask[fg_indices] = cv2.GC_PR_FGD

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        try:
            cv2.grabCut(
                proc_img,
                gc_mask,
                None,
                bgd_model,
                fgd_model,
                iterations,
                mode=cv2.GC_INIT_WITH_MASK,
            )
        except Exception as exc:
            return None, f"failed_grabcut_exception: {exc}"

        # Extract foreground binary mask: definite or probable foreground
        refined_proc = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
            255,
            0
        ).astype(np.uint8)

        # Scale back to original resolution if downsampled
        if scale != 1.0:
            refined_mask = cv2.resize(
                refined_proc,
                (orig_w, orig_h),
                interpolation=cv2.INTER_NEAREST,
            )
        else:
            refined_mask = refined_proc

        # Guarantee strict binary values {0, 255}
        refined_mask = np.where(refined_mask > 0, 255, 0).astype(np.uint8)

        # Validation: check non-zero pixel count and frame coverage
        fg_pixels = int(np.count_nonzero(refined_mask))
        total_pixels = float(orig_w * orig_h)
        area_ratio = fg_pixels / total_pixels if total_pixels > 0 else 0.0

        if fg_pixels == 0:
            return None, "failed_empty_mask_after_grabcut"
        if area_ratio < self.min_area_ratio:
            return None, "failed_mask_too_small_after_grabcut"
        if area_ratio > self.max_bbox_coverage:
            return None, "failed_mask_overflowed_frame_coverage"

        # Light post-processing to clean isolated single-pixel noise
        kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_CLOSE, kernel_clean, iterations=1)

        return refined_mask, "applied"

    def segment(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        enable_grabcut: Optional[bool] = None,
        grabcut_iterations: Optional[int] = None,
        return_base64: bool = True,
    ) -> Dict[str, Any]:
        """
        Segment a skin lesion from the input image.

        Args:
            image_input: Path, PIL Image, or RGB NumPy array.
            enable_grabcut: Override instance default for GrabCut refinement.
            grabcut_iterations: Override instance default iteration count.
            return_base64: Whether to populate mask_base64 and overlay_base64 fields.

        Returns:
            Dict containing:
                - status: 'success' | 'no_reliable_lesion_detected'
                - method: algorithm description
                - binary_mask: 2D uint8 NumPy array of {0, 255}
                - mask_dimensions: {'width': int, 'height': int}
                - bounding_box: dict with pixel and normalized coordinates, or None
                - contour_points: simplified polygon vertices [[x, y], ...], or None
                - lesion_area_pixels: int non-zero pixel count
                - lesion_area_ratio: float fraction of image area
                - bounding_box_coverage: float fraction of image area
                - extent: float lesion area / bounding box area
                - aspect_ratio: float bbox width / height
                - grabcut_applied: bool
                - grabcut_status: str
                - mask_base64: PNG base64 data URI string or None
                - overlay_base64: JPEG base64 data URI string or None
                - disclaimer: clinical advisory
                - message: human-readable status explanation
        """
        rgb_image, width, height = self._load_image_as_rgb(image_input)
        total_area = float(width * height)

        use_grabcut = self.enable_grabcut if enable_grabcut is None else bool(enable_grabcut)
        gc_iters = self.grabcut_iterations if grabcut_iterations is None else int(grabcut_iterations)

        default_result: Dict[str, Any] = {
            "status": "no_reliable_lesion_detected",
            "method": SEGMENTATION_METHOD_MORPHOLOGICAL,
            "binary_mask": np.zeros((height, width), dtype=np.uint8),
            "mask_dimensions": {"width": width, "height": height},
            "bounding_box": None,
            "contour_points": None,
            "lesion_area_pixels": 0,
            "lesion_area_ratio": 0.0,
            "bounding_box_coverage": 0.0,
            "extent": 0.0,
            "aspect_ratio": 1.0,
            "grabcut_applied": False,
            "grabcut_status": "disabled" if not use_grabcut else "skipped_no_initial_candidate",
            "mask_base64": None,
            "overlay_base64": None,
            "disclaimer": SEGMENTATION_DISCLAIMER,
            "message": "No distinct lesion boundary or region-of-interest detected with sufficient contrast.",
        }

        # Step 1: Compute candidate mask using illumination-compensated thresholding
        candidate_mask, candidate_meta = self._morphological_candidate(rgb_image, width, height)

        if candidate_mask is None:
            if candidate_meta and "reason" in candidate_meta:
                default_result["message"] = candidate_meta["reason"]
            if return_base64:
                default_result["mask_base64"] = encode_mask_to_base64(default_result["binary_mask"])
            return default_result

        final_mask = candidate_mask
        method_name = SEGMENTATION_METHOD_MORPHOLOGICAL
        grabcut_applied = False
        grabcut_status = "disabled"

        # Step 2: Optional GrabCut Refinement
        if use_grabcut:
            refined_mask, gc_status = self._apply_grabcut(
                rgb_image,
                candidate_mask,
                candidate_meta["bbox"],
                gc_iters,
            )

            if refined_mask is not None:
                final_mask = refined_mask
                method_name = SEGMENTATION_METHOD_GRABCUT
                grabcut_applied = True
                grabcut_status = "applied"
            else:
                if self.fallback_on_grabcut_failure:
                    final_mask = candidate_mask
                    method_name = SEGMENTATION_METHOD_MORPHOLOGICAL
                    grabcut_applied = False
                    grabcut_status = f"fallback_to_morphological ({gc_status})"
                else:
                    default_result["status"] = "failed"
                    default_result["grabcut_status"] = gc_status
                    default_result["message"] = f"GrabCut refinement failed: {gc_status}"
                    if return_base64:
                        default_result["mask_base64"] = encode_mask_to_base64(default_result["binary_mask"])
                    return default_result

        # Step 3: Extract boundary contour and geometry from the final mask
        contours, _ = cv2.findContours(
            final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            default_result["message"] = "No external contours extracted from the final segmentation mask."
            return default_result

        best_contour = max(contours, key=cv2.contourArea)
        raw_bx, raw_by, raw_bw, raw_bh = cv2.boundingRect(best_contour)

        bx = max(0, min(width - 1, int(raw_bx)))
        by = max(0, min(height - 1, int(raw_by)))
        bw = max(1, min(width - bx, int(raw_bw)))
        bh = max(1, min(height - by, int(raw_bh)))

        fg_pixels = int(np.count_nonzero(final_mask))
        area_ratio = fg_pixels / total_area if total_area > 0 else 0.0
        bbox_coverage = (bw * bh) / total_area if total_area > 0 else 0.0
        extent = fg_pixels / float(bw * bh) if (bw * bh) > 0 else 0.0
        aspect_ratio = bw / float(bh) if bh > 0 else 1.0

        norm_x = round(bx / float(width), 4)
        norm_y = round(by / float(height), 4)
        norm_w = round(bw / float(width), 4)
        norm_h = round(bh / float(height), 4)

        # Polygon simplification for contour vertices (Douglas-Peucker)
        epsilon = 0.015 * cv2.arcLength(best_contour, True)
        approx_contour = cv2.approxPolyDP(best_contour, epsilon, True)
        contour_points = [[int(pt[0][0]), int(pt[0][1])] for pt in approx_contour]

        # Base64 encodings
        mask_b64 = None
        overlay_b64 = None

        if return_base64:
            mask_b64 = encode_mask_to_base64(final_mask)

            overlay = rgb_image.copy()
            # Draw semi-transparent green mask fill
            overlay = overlay_mask_on_image(overlay, final_mask, alpha=0.30, color=(16, 185, 129))
            # Draw distinct contour outline and sky blue bounding box
            cv2.drawContours(overlay, [best_contour], -1, (16, 185, 129), 2)
            cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (2, 132, 199), 2)

            overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
            ok_ov, buf_ov = cv2.imencode(".jpg", overlay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if ok_ov:
                overlay_b64 = f"data:image/jpeg;base64,{base64.b64encode(buf_ov).decode('utf-8')}"

        return {
            "status": "success",
            "method": method_name,
            "binary_mask": final_mask,
            "mask_dimensions": {"width": width, "height": height},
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
            "lesion_area_pixels": fg_pixels,
            "lesion_area_ratio": round(float(area_ratio), 4),
            "bounding_box_coverage": round(float(bbox_coverage), 4),
            "extent": round(float(extent), 4),
            "aspect_ratio": round(float(aspect_ratio), 2),
            "grabcut_applied": grabcut_applied,
            "grabcut_status": grabcut_status,
            "mask_base64": mask_b64,
            "overlay_base64": overlay_b64,
            "disclaimer": SEGMENTATION_DISCLAIMER,
            "message": "Skin lesion boundary and binary mask generated successfully.",
        }

    def segment_mask(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        enable_grabcut: Optional[bool] = None,
        grabcut_iterations: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Convenience method returning (binary_mask, info_dict).
        """
        res = self.segment(
            image_input,
            enable_grabcut=enable_grabcut,
            grabcut_iterations=grabcut_iterations,
            return_base64=False,
        )
        return res["binary_mask"], res

    def extract_roi(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        padding_ratio: float = 0.10,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> Optional[np.ndarray]:
        """
        Extract the cropped lesion region-of-interest (ROI) from the image.

        Args:
            image_input: Image file, PIL image, or RGB NumPy array.
            padding_ratio: Fractional padding to include surrounding tissue.
            target_size: Optional (width, height) to resize the cropped patch.

        Returns:
            Cropped RGB NumPy array or None if no lesion was detected.
        """
        rgb_image, width, height = self._load_image_as_rgb(image_input)
        res = self.segment(rgb_image, return_base64=False)

        if res["status"] != "success" or res["bounding_box"] is None:
            return None

        bbox = res["bounding_box"]
        bx, by, bw, bh = bbox["x"], bbox["y"], bbox["width"], bbox["height"]

        pad_x = int(round(bw * padding_ratio))
        pad_y = int(round(bh * padding_ratio))

        x1 = max(0, bx - pad_x)
        y1 = max(0, by - pad_y)
        x2 = min(width, bx + bw + pad_x)
        y2 = min(height, by + bh + pad_y)

        cropped = rgb_image[y1:y2, x1:x2].copy()

        if target_size is not None:
            cropped = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)

        return cropped

    # =========================================================================
    # Phase 5.2: Multiple Binary Mask Generation & Composite Mask Engine
    # =========================================================================

    def generate_candidate_mask(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        candidate: Union[Dict[str, Any], Tuple[int, int, int, int], List[int]],
        enable_grabcut: Optional[bool] = None,
        grabcut_iterations: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Generate an independent binary mask for a single lesion candidate.

        Constrains segmentation strictly to the candidate's localized region
        to prevent nearby or adjacent lesions from bleeding into the mask.

        Args:
            image_input: File path, PIL Image, or RGB NumPy array.
            candidate: Candidate dictionary (from detect_candidates) or 4-tuple (x, y, w, h).
            enable_grabcut: Override instance default for GrabCut refinement.
            grabcut_iterations: Override iteration count for GrabCut.

        Returns:
            Dict containing:
                - status: 'success' | 'failed' | 'invalid_candidate'
                - lesion_id: candidate identifier string (e.g. 'lesion_1')
                - binary_mask: 2D uint8 NumPy array of {0, 255} matching image dimensions
                - mask_dimensions: {'width': int, 'height': int}
                - bbox: tuple of (bx, by, bw, bh) pixel coordinates
                - area_pixels: non-zero foreground pixel count
                - area_ratio: fraction of total image area
                - grabcut_applied: bool indicating whether GrabCut ran
                - grabcut_status: string status of refinement
                - message: status explanation message
        """
        rgb_image, width, height = self._load_image_as_rgb(image_input)
        total_area = float(width * height)

        lesion_id = "lesion_candidate"
        contour = None
        bbox = None
        channel = "dark"

        if isinstance(candidate, dict):
            lesion_id = str(candidate.get("lesion_id", "lesion_candidate"))
            contour = candidate.get("contour", None)
            bbox = candidate.get("bbox", None)
            channel = candidate.get("channel", "dark")
        elif isinstance(candidate, (tuple, list)) and len(candidate) == 4:
            bbox = tuple(candidate)
        else:
            return {
                "status": "invalid_candidate",
                "lesion_id": lesion_id,
                "binary_mask": np.zeros((height, width), dtype=np.uint8),
                "mask_dimensions": {"width": width, "height": height},
                "bbox": None,
                "area_pixels": 0,
                "area_ratio": 0.0,
                "grabcut_applied": False,
                "grabcut_status": "unsupported_candidate_type",
                "message": (
                    f"Unsupported candidate input type: {type(candidate).__name__}. "
                    "Expected dict or 4-tuple (x, y, w, h)."
                ),
            }

        if bbox is None or len(bbox) != 4:
            return {
                "status": "invalid_candidate",
                "lesion_id": lesion_id,
                "binary_mask": np.zeros((height, width), dtype=np.uint8),
                "mask_dimensions": {"width": width, "height": height},
                "bbox": None,
                "area_pixels": 0,
                "area_ratio": 0.0,
                "grabcut_applied": False,
                "grabcut_status": "missing_bbox",
                "message": "Candidate must specify a 4-element bounding box (x, y, w, h).",
            }

        try:
            bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        except (ValueError, TypeError):
            return {
                "status": "invalid_candidate",
                "lesion_id": lesion_id,
                "binary_mask": np.zeros((height, width), dtype=np.uint8),
                "mask_dimensions": {"width": width, "height": height},
                "bbox": None,
                "area_pixels": 0,
                "area_ratio": 0.0,
                "grabcut_applied": False,
                "grabcut_status": "non_integer_coordinates",
                "message": f"Bounding box coordinates must be integers, got {bbox}.",
            }

        if bw <= 0 or bh <= 0:
            return {
                "status": "invalid_candidate",
                "lesion_id": lesion_id,
                "binary_mask": np.zeros((height, width), dtype=np.uint8),
                "mask_dimensions": {"width": width, "height": height},
                "bbox": (bx, by, bw, bh),
                "area_pixels": 0,
                "area_ratio": 0.0,
                "grabcut_applied": False,
                "grabcut_status": "non_positive_dimensions",
                "message": f"Bounding box dimensions must be positive, got width={bw}, height={bh}.",
            }

        # Check if bounding box is completely outside the image
        if bx >= width or by >= height or (bx + bw) <= 0 or (by + bh) <= 0:
            return {
                "status": "invalid_candidate",
                "lesion_id": lesion_id,
                "binary_mask": np.zeros((height, width), dtype=np.uint8),
                "mask_dimensions": {"width": width, "height": height},
                "bbox": (bx, by, bw, bh),
                "area_pixels": 0,
                "area_ratio": 0.0,
                "grabcut_applied": False,
                "grabcut_status": "out_of_bounds",
                "message": (
                    f"Candidate bounding box ({bx}, {by}, {bw}, {bh}) lies completely "
                    f"outside image dimensions ({width} x {height})."
                ),
            }

        # Clamp bounding box coordinates to image boundaries
        clamped_bx = max(0, min(width - 1, bx))
        clamped_by = max(0, min(height - 1, by))
        clamped_bw = max(1, min(width - clamped_bx, (bx + bw) - clamped_bx))
        clamped_bh = max(1, min(height - clamped_by, (by + bh) - clamped_by))
        safe_bbox = (clamped_bx, clamped_by, clamped_bw, clamped_bh)

        morph_mask = np.zeros((height, width), dtype=np.uint8)

        if contour is not None and isinstance(contour, np.ndarray) and len(contour) >= 3:
            # Draw pre-detected candidate contour
            cv2.drawContours(morph_mask, [contour], -1, 255, thickness=-1)
        else:
            # Segment lesion within the candidate region of interest
            gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
            kernel_size = max(31, (min(width, height) // 5) | 1)
            bg_estimate = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)

            diff_dark = cv2.subtract(bg_estimate, gray)
            diff_light = cv2.subtract(gray, bg_estimate)

            roi_dark = diff_dark[clamped_by:clamped_by + clamped_bh, clamped_bx:clamped_bx + clamped_bw]
            roi_light = diff_light[clamped_by:clamped_by + clamped_bh, clamped_bx:clamped_bx + clamped_bw]

            chosen_diff = roi_dark if (channel == "dark" or np.std(roi_dark) >= np.std(roi_light)) else roi_light

            if np.std(chosen_diff) < 2.0:
                # Flat patch fallback: inscribe ellipse inside the bounding box
                cv2.ellipse(
                    morph_mask,
                    (clamped_bx + clamped_bw // 2, clamped_by + clamped_bh // 2),
                    (max(1, clamped_bw // 2), max(1, clamped_bh // 2)),
                    0, 0, 360, 255, -1,
                )
            else:
                _, thresh = cv2.threshold(chosen_diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                structuring_elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, structuring_elem, iterations=1)
                opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, structuring_elem, iterations=1)

                contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    best_c = max(contours, key=cv2.contourArea)
                    shifted_c = best_c + np.array([[[clamped_bx, clamped_by]]])
                    cv2.drawContours(morph_mask, [shifted_c], -1, 255, thickness=-1)
                else:
                    cv2.ellipse(
                        morph_mask,
                        (clamped_bx + clamped_bw // 2, clamped_by + clamped_bh // 2),
                        (max(1, clamped_bw // 2), max(1, clamped_bh // 2)),
                        0, 0, 360, 255, -1,
                    )

        # Strictly restrict morphological mask to candidate region
        # (with small 2px margin) to prevent bleed into nearby lesions
        constraint_mask = np.zeros((height, width), dtype=np.uint8)
        c_x1 = max(0, clamped_bx - 2)
        c_y1 = max(0, clamped_by - 2)
        c_x2 = min(width, clamped_bx + clamped_bw + 2)
        c_y2 = min(height, clamped_by + clamped_bh + 2)
        constraint_mask[c_y1:c_y2, c_x1:c_x2] = 255
        morph_mask = cv2.bitwise_and(morph_mask, constraint_mask)

        fg_pixels_init = int(np.count_nonzero(morph_mask))
        if fg_pixels_init == 0:
            return {
                "status": "failed",
                "lesion_id": lesion_id,
                "binary_mask": morph_mask,
                "mask_dimensions": {"width": width, "height": height},
                "bbox": safe_bbox,
                "area_pixels": 0,
                "area_ratio": 0.0,
                "grabcut_applied": False,
                "grabcut_status": "empty_morphological_mask",
                "message": f"Candidate '{lesion_id}' produced no foreground mask pixels.",
            }

        # Step 2: Optional GrabCut Refinement
        use_gc = self.enable_grabcut if enable_grabcut is None else bool(enable_grabcut)
        gc_iters = self.grabcut_iterations if grabcut_iterations is None else int(grabcut_iterations)

        final_mask = morph_mask
        grabcut_applied = False
        grabcut_status = "disabled"

        if use_gc:
            refined_mask, gc_status = self._apply_grabcut(
                rgb_image,
                morph_mask,
                safe_bbox,
                iterations=gc_iters,
            )

            if refined_mask is not None:
                # Keep only connected component that overlaps with morphological seed
                num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(refined_mask)
                best_label = 0
                best_overlap = 0
                for lbl in range(1, num_labels):
                    overlap = int(np.count_nonzero((labels == lbl) & (morph_mask > 0)))
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_label = lbl

                if best_label > 0:
                    refined_mask = np.where(labels == best_label, 255, 0).astype(np.uint8)
                    final_mask = refined_mask
                    grabcut_applied = True
                    grabcut_status = "applied"
                else:
                    if self.fallback_on_grabcut_failure:
                        final_mask = morph_mask
                        grabcut_applied = False
                        grabcut_status = "fallback_to_morphological (no_component_overlap)"
                    else:
                        return {
                            "status": "failed",
                            "lesion_id": lesion_id,
                            "binary_mask": np.zeros((height, width), dtype=np.uint8),
                            "mask_dimensions": {"width": width, "height": height},
                            "bbox": safe_bbox,
                            "area_pixels": 0,
                            "area_ratio": 0.0,
                            "grabcut_applied": False,
                            "grabcut_status": "no_component_overlap",
                            "message": f"GrabCut output for candidate '{lesion_id}' did not overlap initial seed.",
                        }
            else:
                if self.fallback_on_grabcut_failure:
                    final_mask = morph_mask
                    grabcut_applied = False
                    grabcut_status = f"fallback_to_morphological ({gc_status})"
                else:
                    return {
                        "status": "failed",
                        "lesion_id": lesion_id,
                        "binary_mask": np.zeros((height, width), dtype=np.uint8),
                        "mask_dimensions": {"width": width, "height": height},
                        "bbox": safe_bbox,
                        "area_pixels": 0,
                        "area_ratio": 0.0,
                        "grabcut_applied": False,
                        "grabcut_status": gc_status,
                        "message": f"GrabCut refinement failed for candidate '{lesion_id}': {gc_status}",
                    }

        # Guarantee strict binary values {0, 255} and original image shape
        final_mask = np.where(final_mask > 0, 255, 0).astype(np.uint8)
        fg_pixels = int(np.count_nonzero(final_mask))
        area_ratio = fg_pixels / total_area if total_area > 0 else 0.0

        return {
            "status": "success",
            "lesion_id": lesion_id,
            "binary_mask": final_mask,
            "mask_dimensions": {"width": width, "height": height},
            "bbox": safe_bbox,
            "area_pixels": fg_pixels,
            "area_ratio": round(area_ratio, 6),
            "grabcut_applied": grabcut_applied,
            "grabcut_status": grabcut_status,
            "message": f"Binary mask generated successfully for candidate '{lesion_id}'.",
        }

    def generate_all_masks(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        candidates: Optional[Union[List[Dict[str, Any]], Dict[str, Any]]] = None,
        enable_grabcut: Optional[bool] = None,
        grabcut_iterations: Optional[int] = None,
        max_candidates: int = 4,
    ) -> Dict[str, Any]:
        """
        Generate independent binary masks for all candidates and a combined composite mask.

        Args:
            image_input: File path, PIL Image, or RGB NumPy array.
            candidates: Optional candidate list or detection result dict. If None,
                        detect_candidates() is invoked automatically.
            enable_grabcut: Override GrabCut refinement flag.
            grabcut_iterations: Override GrabCut iterations.
            max_candidates: Max candidates when detect_candidates() is invoked automatically.

        Returns:
            Dict containing:
                - status: 'success' | 'partial_success' | 'failed' | 'no_candidates'
                - total_candidates: count of candidates evaluated
                - successful_masks: count of successfully generated masks
                - failed_masks: count of failed masks
                - image_dimensions: {'width': int, 'height': int}
                - candidate_masks: list of candidate mask result dictionaries
                - composite_mask: combined binary union mask (height, width, uint8)
                - message: summary status message
        """
        rgb_image, width, height = self._load_image_as_rgb(image_input)

        if candidates is None:
            det_res = self.detect_candidates(rgb_image, max_candidates=max_candidates)
            candidate_list = det_res.get("candidates", [])
        elif isinstance(candidates, dict) and "candidates" in candidates:
            candidate_list = candidates["candidates"]
        elif isinstance(candidates, list):
            candidate_list = candidates
        else:
            candidate_list = []

        if not candidate_list:
            zero_composite = np.zeros((height, width), dtype=np.uint8)
            return {
                "status": "no_candidates",
                "total_candidates": 0,
                "successful_masks": 0,
                "failed_masks": 0,
                "image_dimensions": {"width": width, "height": height},
                "candidate_masks": [],
                "composite_mask": zero_composite,
                "message": "No lesion candidates provided or detected.",
            }

        candidate_masks: List[Dict[str, Any]] = []

        for idx, cand in enumerate(candidate_list, start=1):
            if isinstance(cand, dict):
                cand_copy = dict(cand)
                if not cand_copy.get("lesion_id"):
                    cand_copy["lesion_id"] = f"lesion_{idx}"
            else:
                cand_copy = {
                    "lesion_id": f"lesion_{idx}",
                    "bbox": cand,
                }

            target_id = cand_copy["lesion_id"]
            try:
                res = self.generate_candidate_mask(
                    rgb_image,
                    cand_copy,
                    enable_grabcut=enable_grabcut,
                    grabcut_iterations=grabcut_iterations,
                )
            except Exception as exc:
                res = {
                    "status": "failed",
                    "lesion_id": target_id,
                    "binary_mask": np.zeros((height, width), dtype=np.uint8),
                    "mask_dimensions": {"width": width, "height": height},
                    "bbox": cand_copy.get("bbox", None),
                    "area_pixels": 0,
                    "area_ratio": 0.0,
                    "grabcut_applied": False,
                    "grabcut_status": "exception",
                    "message": f"Exception generating mask for '{target_id}': {exc}",
                }

            # Strictly validate mask geometry and binary values
            mask = res.get("binary_mask")
            if not isinstance(mask, np.ndarray) or mask.shape != (height, width):
                res["status"] = "failed"
                res["binary_mask"] = np.zeros((height, width), dtype=np.uint8)
                res["message"] = f"Generated mask for '{target_id}' had invalid shape or type."

            candidate_masks.append(res)

        successful_masks = sum(1 for m in candidate_masks if m["status"] == "success")
        failed_masks = len(candidate_masks) - successful_masks

        composite_mask = self.generate_composite_mask(
            candidate_masks,
            image_shape=(height, width),
        )

        if successful_masks == len(candidate_masks):
            status = "success"
            message = f"Successfully generated all {successful_masks} candidate binary mask(s)."
        elif successful_masks > 0:
            status = "partial_success"
            message = (
                f"Generated {successful_masks} candidate mask(s) successfully; "
                f"{failed_masks} candidate(s) failed validation."
            )
        else:
            status = "failed"
            message = f"All {len(candidate_masks)} candidate mask generation attempts failed."

        return {
            "status": status,
            "total_candidates": len(candidate_list),
            "successful_masks": successful_masks,
            "failed_masks": failed_masks,
            "image_dimensions": {"width": width, "height": height},
            "candidate_masks": candidate_masks,
            "composite_mask": composite_mask,
            "message": message,
        }

    def generate_composite_mask(
        self,
        masks: Union[List[np.ndarray], List[Dict[str, Any]], Dict[str, Any]],
        image_shape: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        Combine multiple binary lesion masks into a single composite binary union mask.

        Args:
            masks: List of 2D uint8 NumPy arrays, list of candidate result dicts,
                   or generate_all_masks result dictionary.
            image_shape: Optional expected (height, width) tuple.

        Returns:
            2D uint8 NumPy array of {0, 255} representing the binary union.
        """
        raw_items: List[Any] = []
        if isinstance(masks, dict):
            if "composite_mask" in masks and isinstance(masks["composite_mask"], np.ndarray):
                return masks["composite_mask"].copy()
            if "candidate_masks" in masks:
                raw_items = masks["candidate_masks"]
            elif "binary_mask" in masks:
                raw_items = [masks["binary_mask"]]
        elif isinstance(masks, list):
            raw_items = masks
        elif isinstance(masks, np.ndarray):
            raw_items = [masks]

        extracted_masks: List[np.ndarray] = []
        for item in raw_items:
            if isinstance(item, dict):
                if item.get("status") == "success" and "binary_mask" in item:
                    bm = item["binary_mask"]
                    if isinstance(bm, np.ndarray) and bm.ndim == 2:
                        extracted_masks.append(bm)
            elif isinstance(item, np.ndarray) and item.ndim == 2:
                extracted_masks.append(item)

        if not extracted_masks:
            if image_shape is not None:
                return np.zeros(image_shape, dtype=np.uint8)
            return np.zeros((0, 0), dtype=np.uint8)

        expected_shape = image_shape if image_shape is not None else extracted_masks[0].shape
        eh, ew = expected_shape

        composite = np.zeros((eh, ew), dtype=np.uint8)

        for m in extracted_masks:
            if m.shape != (eh, ew):
                raise ValueError(
                    f"Mask dimension mismatch: got {m.shape}, expected {(eh, ew)}."
                )
            binary_m = np.where(m > 0, 255, 0).astype(np.uint8)
            composite = cv2.bitwise_or(composite, binary_m)

        return composite

    def overlay_composite_mask(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        masks_or_result: Union[np.ndarray, List[np.ndarray], List[Dict[str, Any]], Dict[str, Any]],
        color: Tuple[int, int, int] = (16, 185, 129),
        alpha: float = 0.35,
        draw_contours: bool = True,
        draw_boxes: bool = True,
        draw_labels: bool = True,
    ) -> np.ndarray:
        """
        Render a visualization overlay of all candidate masks on the original image.

        Preserves the original image unmodified. Treat this as an exploratory
        visualization aid, NOT a clinical diagnosis.

        Args:
            image_input: Original image input.
            masks_or_result: Composite mask array, candidate list, or generate_all_masks dict.
            color: RGB color tuple for mask overlay and contour outlines.
            alpha: Semi-transparency blending weight (0.0 to 1.0).
            draw_contours: Whether to outline lesion boundaries.
            draw_boxes: Whether to draw bounding boxes around candidates.
            draw_labels: Whether to render lesion IDs above candidates.

        Returns:
            RGB NumPy array of identical shape with overlays drawn.
        """
        rgb_image, width, height = self._load_image_as_rgb(image_input)
        overlay = rgb_image.copy()

        candidate_list: List[Dict[str, Any]] = []
        if isinstance(masks_or_result, dict):
            if "candidate_masks" in masks_or_result:
                candidate_list = masks_or_result["candidate_masks"]
            composite = self.generate_composite_mask(masks_or_result, image_shape=(height, width))
        elif isinstance(masks_or_result, list):
            if masks_or_result and isinstance(masks_or_result[0], dict):
                candidate_list = masks_or_result
            composite = self.generate_composite_mask(masks_or_result, image_shape=(height, width))
        elif isinstance(masks_or_result, np.ndarray):
            composite = np.where(masks_or_result > 0, 255, 0).astype(np.uint8)
        else:
            return overlay

        if composite.shape != (height, width):
            composite = cv2.resize(composite, (width, height), interpolation=cv2.INTER_NEAREST)

        # Blend semi-transparent mask color
        overlay = overlay_mask_on_image(overlay, composite, alpha=alpha, color=color)

        # Draw individual candidate boundaries and annotations
        if candidate_list:
            for cand in candidate_list:
                if not isinstance(cand, dict) or cand.get("status") != "success":
                    continue
                cand_mask = cand.get("binary_mask")
                bbox = cand.get("bbox")
                lesion_id = cand.get("lesion_id", "")

                if draw_contours and cand_mask is not None:
                    cnts, _ = cv2.findContours(cand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(overlay, cnts, -1, color, 2)

                if bbox and len(bbox) == 4:
                    bx, by, bw, bh = bbox
                    if draw_boxes:
                        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (2, 132, 199), 2)
                    if draw_labels and lesion_id:
                        text_pos = (bx, max(12, by - 6))
                        cv2.putText(
                            overlay,
                            lesion_id,
                            text_pos,
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (2, 132, 199),
                            1,
                            cv2.LINE_AA,
                        )
        elif draw_contours:
            cnts, _ = cv2.findContours(composite, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, cnts, -1, color, 2)

        return overlay

