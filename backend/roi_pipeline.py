"""
backend/roi_pipeline.py

DermAI Module 5 – Skin Lesion Detection & Segmentation Engine (Phase 3)
======================================================================
Provides an independent, reusable Region-of-Interest (ROI) extraction engine
coordinating the Phase 1 segmentation engine (SkinLesionSegmenter) and Phase 2
morphometrics engine (LesionMorphometrics).

Extracts the estimated lesion region from the original mobile image, applies
configurable boundary-clamped padding, preserves image quality and aspect ratio,
and provides structured ROI payloads for downstream analytical consumers.

SAFETY & CLINICAL DISCLAIMER:
    This module provides algorithmic lesion region extraction for decision support
    and experimental analysis. Extracted boundaries are heuristic estimates and
    do NOT constitute clinically verified surgical or histological margins.
"""

from pathlib import Path
import base64
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

from segmentation import (
    SkinLesionSegmenter,
    encode_mask_to_base64,
    decode_base64_to_mask,
    SEGMENTATION_DISCLAIMER,
)
from lesion_morphometrics import (
    LesionMorphometrics,
    MORPHOMETRICS_DISCLAIMER,
)


ROI_DISCLAIMER = (
    "Experimental algorithmic lesion region-of-interest extraction only. "
    "Cropped boundaries reflect computer vision contrast heuristics and do NOT "
    "represent certified clinical margins or histological excision boundaries."
)


def encode_image_to_base64(
    image_arr: np.ndarray,
    format: str = "JPEG",
    quality: int = 90,
) -> str:
    """
    Encode an RGB NumPy array as a base64 data URI.

    Args:
        image_arr: 3-channel RGB uint8 array of shape (H, W, 3).
        format: 'JPEG' or 'PNG'.
        quality: Compression quality for JPEG (1-100).

    Returns:
        String with format 'data:image/{format};base64,...'
    """
    if not isinstance(image_arr, np.ndarray) or image_arr.ndim != 3 or image_arr.shape[2] != 3:
        raise ValueError("image_arr must be a 3-channel RGB NumPy array.")

    fmt_lower = format.lower()
    if fmt_lower in ("jpeg", "jpg"):
        ext = ".jpg"
        mime = "image/jpeg"
        bgr = cv2.cvtColor(image_arr, cv2.COLOR_RGB2BGR)
        params = [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(quality, 1, 100))]
    elif fmt_lower == "png":
        ext = ".png"
        mime = "image/png"
        bgr = cv2.cvtColor(image_arr, cv2.COLOR_RGB2BGR)
        params = [cv2.IMWRITE_PNG_COMPRESSION, 4]
    else:
        raise ValueError(f"Unsupported image format: {format}. Use 'JPEG' or 'PNG'.")

    success, buffer = cv2.imencode(ext, bgr, params)
    if not success:
        raise RuntimeError(f"Failed to encode image to {format}.")

    b64_str = base64.b64encode(buffer).decode("utf-8")
    return f"data:{mime};base64,{b64_str}"


def decode_base64_to_image(base64_str: str) -> np.ndarray:
    """
    Decode a base64 JPEG or PNG data URI back into a 3-channel RGB uint8 array.

    Args:
        base64_str: String containing data URI or raw base64.

    Returns:
        3-channel RGB uint8 NumPy array.
    """
    if not isinstance(base64_str, str):
        raise TypeError(f"Input must be a string, got {type(base64_str).__name__}.")

    payload = base64_str.split(",", 1)[1] if "," in base64_str else base64_str

    try:
        raw_bytes = base64.b64decode(payload)
    except Exception as exc:
        raise ValueError(f"Invalid base64 payload: {exc}") from exc

    bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Decoded buffer could not be parsed as an image.")

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class LesionROIPipeline:
    """
    DermAI Region-of-Interest (ROI) Extraction & Coordination Pipeline.

    Coordinates:
    - Phase 1 SkinLesionSegmenter: Mask generation and boundary bounding box.
    - Context-preserving boundary padding with clamping.
    - Lossless and high-fidelity aspect-ratio preserving crop extraction.
    - Phase 2 LesionMorphometrics: Full-image and cropped-image morphometric analysis.
    - Quality preservation and downstream analytical packaging.
    """

    def __init__(
        self,
        segmenter: Optional[SkinLesionSegmenter] = None,
        morphometrics_engine: Optional[LesionMorphometrics] = None,
        default_padding_ratio: float = 0.10,
    ):
        """
        Initialize the ROI extraction pipeline.

        Args:
            segmenter: Instance of SkinLesionSegmenter (created if None).
            morphometrics_engine: Instance of LesionMorphometrics (created if None).
            default_padding_ratio: Default margin added around the lesion bounding box.
        """
        if not (0.0 <= default_padding_ratio <= 0.50):
            raise ValueError("default_padding_ratio must be between 0.0 and 0.50.")

        self.segmenter = segmenter or SkinLesionSegmenter(enable_grabcut=False)
        self.morphometrics_engine = morphometrics_engine or LesionMorphometrics()
        self.default_padding_ratio = float(default_padding_ratio)

    @staticmethod
    def _standardize_image_input(
        image_input: Union[str, Path, Image.Image, np.ndarray]
    ) -> Tuple[np.ndarray, int, int]:
        """Load and standardize image inputs into an immutable RGB NumPy array."""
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
                raise ValueError("Input NumPy image array is empty.")
            if image_input.ndim != 3 or image_input.shape[2] != 3:
                raise ValueError(
                    f"Input array must be a 3-channel RGB image (shape (H, W, 3)), "
                    f"got shape {image_input.shape}."
                )
            if image_input.dtype != np.uint8:
                if np.issubdtype(image_input.dtype, np.floating) and image_input.max() <= 1.01:
                    arr = np.clip(image_input * 255.0, 0, 255).astype(np.uint8)
                else:
                    arr = np.clip(image_input, 0, 255).astype(np.uint8)
            else:
                arr = image_input.copy()
        else:
            raise TypeError(
                f"Unsupported image input type: {type(image_input).__name__}."
            )

        h, w = arr.shape[:2]
        if w < 16 or h < 16:
            raise ValueError(
                f"Image dimensions ({w} x {h}) are too small for ROI extraction (minimum 16 x 16 px)."
            )

        return arr, w, h

    @staticmethod
    def _compute_padded_roi_coordinates(
        bbox: Dict[str, Any],
        img_w: int,
        img_h: int,
        padding_ratio: float,
    ) -> Tuple[int, int, int, int, Dict[str, Any]]:
        """
        Compute padded ROI cropping bounds strictly clamped to image edges.

        Returns:
            (x1, y1, x2, y2, padding_info_dict)
        """
        bx = int(bbox["x"])
        by = int(bbox["y"])
        bw = int(bbox["width"])
        bh = int(bbox["height"])

        pad_x = int(round(bw * padding_ratio))
        pad_y = int(round(bh * padding_ratio))

        raw_x1 = bx - pad_x
        raw_y1 = by - pad_y
        raw_x2 = bx + bw + pad_x
        raw_y2 = by + bh + pad_y

        x1 = max(0, min(img_w - 1, raw_x1))
        y1 = max(0, min(img_h - 1, raw_y1))
        x2 = max(x1 + 1, min(img_w, raw_x2))
        y2 = max(y1 + 1, min(img_h, raw_y2))

        clamped = (
            raw_x1 < 0 or raw_y1 < 0 or raw_x2 > img_w or raw_y2 > img_h
        )

        padding_info = {
            "padding_ratio": round(float(padding_ratio), 4),
            "pad_x_px": pad_x,
            "pad_y_px": pad_y,
            "clamped_to_boundaries": clamped,
        }

        return x1, y1, x2, y2, padding_info

    def extract_roi(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        padding_ratio: Optional[float] = None,
        target_size: Optional[Tuple[int, int]] = None,
        preserve_aspect_ratio: bool = True,
        include_morphometrics: bool = True,
        pixels_per_mm: Optional[float] = None,
        enable_grabcut: Optional[bool] = None,
        segmentation_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Extract the estimated lesion region-of-interest from the input image.

        Args:
            image_input: Original RGB image (Path, PIL Image, or NumPy array).
            padding_ratio: Fractional padding around lesion (0.0 to 0.50).
            target_size: Optional (width, height) tuple to resize cropped patch.
            preserve_aspect_ratio: If True, uses letterbox padding to maintain aspect ratio on resize.
            include_morphometrics: If True, computes Phase 2 ABCDE morphometrics.
            pixels_per_mm: Optional calibration factor for physical measurements.
            enable_grabcut: Override segmenter GrabCut setting if desired.
            segmentation_result: Optional pre-computed Phase 1 result to avoid re-segmenting.

        Returns:
            Dict containing:
                - status: 'success' | 'no_lesion_detected' | 'failed'
                - original_dimensions: {'width': int, 'height': int}
                - roi_bounding_box: {'x': int, 'y': int, 'width': int, 'height': int, 'normalized': {...}}
                - roi_dimensions: {'width': int, 'height': int, 'area_px': int}
                - padding: {'padding_ratio': float, 'pad_x_px': int, 'pad_y_px': int, 'clamped_to_boundaries': bool}
                - roi_crop_array: 3D uint8 NumPy array (H_crop, W_crop, 3) or None
                - roi_mask_array: 2D uint8 NumPy array (H_crop, W_crop) or None
                - roi_image_base64: JPEG base64 data URI string or None
                - roi_mask_base64: PNG base64 data URI string or None
                - segmentation: Phase 1 summary information
                - morphometrics: Phase 2 morphometrics dict (with coordinate system distinction)
                - disclaimer: Mandatory medical advisory
                - message: Human-readable status description
        """
        # Validate padding ratio
        pad_ratio = self.default_padding_ratio if padding_ratio is None else float(padding_ratio)
        if not (0.0 <= pad_ratio <= 0.50):
            raise ValueError(f"padding_ratio must be between 0.0 and 0.50, got {pad_ratio}.")

        # Validate target size if supplied
        if target_size is not None:
            if (
                not isinstance(target_size, (tuple, list))
                or len(target_size) != 2
                or target_size[0] < 16
                or target_size[1] < 16
            ):
                raise ValueError(
                    f"target_size must be a tuple of (width, height) with values >= 16, got {target_size}."
                )
            target_w, target_h = int(target_size[0]), int(target_size[1])
        else:
            target_w, target_h = None, None

        # Step 1: Standardize image input
        rgb_image, img_w, img_h = self._standardize_image_input(image_input)

        default_result: Dict[str, Any] = {
            "status": "no_lesion_detected",
            "original_dimensions": {"width": img_w, "height": img_h},
            "roi_bounding_box": None,
            "roi_dimensions": None,
            "padding": {
                "padding_ratio": round(pad_ratio, 4),
                "pad_x_px": 0,
                "pad_y_px": 0,
                "clamped_to_boundaries": False,
            },
            "roi_crop_array": None,
            "roi_mask_array": None,
            "roi_image_base64": None,
            "roi_mask_base64": None,
            "segmentation": None,
            "morphometrics": None,
            "disclaimer": ROI_DISCLAIMER,
            "message": "No reliable lesion detected to extract region of interest.",
        }

        # Step 2: Obtain segmentation result from Phase 1
        if segmentation_result is not None:
            seg_res = segmentation_result
        else:
            seg_res = self.segmenter.segment(
                rgb_image,
                enable_grabcut=enable_grabcut,
                return_base64=True,
            )

        if seg_res.get("status") != "success" or seg_res.get("bounding_box") is None:
            default_result["segmentation"] = {
                "status": seg_res.get("status", "failed"),
                "method": seg_res.get("method", "Unknown"),
                "message": seg_res.get("message", "Segmentation failed."),
            }
            default_result["message"] = (
                f"ROI extraction aborted: {seg_res.get('message', 'No valid lesion contour detected.')}"
            )
            return default_result

        binary_mask = seg_res["binary_mask"]
        lesion_bbox = seg_res["bounding_box"]

        # Step 3: Compute padded ROI bounds clamped to original image edges
        x1, y1, x2, y2, pad_info = self._compute_padded_roi_coordinates(
            lesion_bbox, img_w, img_h, pad_ratio
        )

        crop_w = x2 - x1
        crop_h = y2 - y1

        if crop_w < 8 or crop_h < 8:
            default_result["message"] = (
                f"Extracted ROI dimensions ({crop_w} x {crop_h} px) are too small for analysis."
            )
            return default_result

        # Step 4: Extract the cropped patch and matching cropped binary mask
        roi_crop = rgb_image[y1:y2, x1:x2].copy()
        roi_mask = binary_mask[y1:y2, x1:x2].copy()

        # Step 5: Optional Aspect-Ratio Preserving Resizing
        if target_w is not None and target_h is not None:
            if preserve_aspect_ratio:
                # Letterbox scaling: fits inside target dimensions without stretching
                scale = min(target_w / float(crop_w), target_h / float(crop_h))
                new_w = max(1, int(round(crop_w * scale)))
                new_h = max(1, int(round(crop_h * scale)))

                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
                scaled_crop = cv2.resize(roi_crop, (new_w, new_h), interpolation=interp)
                scaled_mask = cv2.resize(roi_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

                # Centered placement on canvas
                canvas_img = np.zeros((target_h, target_w, 3), dtype=np.uint8)
                canvas_mask = np.zeros((target_h, target_w), dtype=np.uint8)
                dx = (target_w - new_w) // 2
                dy = (target_h - new_h) // 2

                canvas_img[dy:dy + new_h, dx:dx + new_w] = scaled_crop
                canvas_mask[dy:dy + new_h, dx:dx + new_w] = scaled_mask

                final_crop = canvas_img
                final_mask = np.where(canvas_mask > 0, 255, 0).astype(np.uint8)
                final_w, final_h = target_w, target_h
            else:
                # Direct stretch resize
                final_crop = cv2.resize(roi_crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
                final_mask = cv2.resize(roi_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
                final_mask = np.where(final_mask > 0, 255, 0).astype(np.uint8)
                final_w, final_h = target_w, target_h
        else:
            final_crop = roi_crop
            final_mask = roi_mask
            final_w, final_h = crop_w, crop_h

        # Step 6: Encode cropped image and mask to base64
        roi_img_b64 = encode_image_to_base64(final_crop, format="JPEG", quality=92)
        roi_mask_b64 = encode_mask_to_base64(final_mask)

        # Step 7: Normalized coordinates relative to original image
        norm_x1 = round(x1 / float(img_w), 4)
        norm_y1 = round(y1 / float(img_h), 4)
        norm_w = round(crop_w / float(img_w), 4)
        norm_h = round(crop_h / float(img_h), 4)

        roi_bbox_struct = {
            "x": x1,
            "y": y1,
            "width": crop_w,
            "height": crop_h,
            "normalized": {
                "x": norm_x1,
                "y": norm_y1,
                "width": norm_w,
                "height": norm_h,
            },
        }

        roi_dims_struct = {
            "width": final_w,
            "height": final_h,
            "area_px": int(final_w * final_h),
            "unscaled_width": crop_w,
            "unscaled_height": crop_h,
        }

        # Step 8: Optional Phase 2 Morphometrics Analysis
        morph_payload = None
        if include_morphometrics:
            # Morphometrics on full image (original coordinate frame)
            full_morph = self.morphometrics_engine.analyze(
                rgb_image,
                binary_mask,
                pixels_per_mm=pixels_per_mm,
            )

            # Morphometrics on cropped patch (local ROI coordinate frame)
            crop_morph = self.morphometrics_engine.analyze(
                final_crop,
                final_mask,
                pixels_per_mm=pixels_per_mm,
            )

            morph_payload = {
                "full_image_morphometrics": full_morph,
                "roi_morphometrics": crop_morph,
                "coordinate_system_note": (
                    "full_image_morphometrics coordinates are relative to the original photo (0, 0). "
                    "roi_morphometrics coordinates are relative to the cropped ROI patch (0, 0) "
                    f"with full-image origin offset at (x={x1}, y={y1})."
                ),
            }

        return {
            "status": "success",
            "original_dimensions": {"width": img_w, "height": img_h},
            "roi_bounding_box": roi_bbox_struct,
            "roi_dimensions": roi_dims_struct,
            "padding": pad_info,
            "roi_crop_array": final_crop,
            "roi_mask_array": final_mask,
            "roi_image_base64": roi_img_b64,
            "roi_mask_base64": roi_mask_b64,
            "segmentation": {
                "status": seg_res["status"],
                "method": seg_res["method"],
                "lesion_area_ratio": seg_res.get("lesion_area_ratio", 0.0),
                "bounding_box_coverage": seg_res.get("bounding_box_coverage", 0.0),
                "grabcut_applied": seg_res.get("grabcut_applied", False),
                "mask_base64": seg_res.get("mask_base64"),
                "overlay_base64": seg_res.get("overlay_base64"),
            },
            "morphometrics": morph_payload,
            "disclaimer": ROI_DISCLAIMER,
            "message": "Region of interest extracted successfully with context padding.",
        }

    # =========================================================================
    # Phase 5.3: Multiple ROI Extraction and Individual Morphometrics
    # =========================================================================

    def extract_multiple_rois(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        padding_ratio: Optional[float] = None,
        target_size: Optional[Tuple[int, int]] = None,
        preserve_aspect_ratio: bool = True,
        include_morphometrics: bool = True,
        pixels_per_mm: Optional[float] = None,
        enable_grabcut: Optional[bool] = None,
        max_candidates: int = 4,
        candidates: Optional[Union[List[Dict[str, Any]], Dict[str, Any]]] = None,
        segmentation_results: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Extract independent Regions of Interest (ROIs) for multiple detected skin lesions.

        For each candidate lesion:
        - Extracts the contextual padded ROI image crop.
        - Extracts the matching individual binary mask crop.
        - Preserves strict image-to-mask alignment and original frame coordinates.
        - Calculates independent ABCDE morphometrics.
        - Provides per-lesion error isolation (failures in one do not abort others).

        Args:
            image_input: Original RGB image (Path, PIL Image, or NumPy array).
            padding_ratio: Fractional margin added around each lesion (0.0 to 0.50).
            target_size: Optional (width, height) to resize each cropped ROI patch.
            preserve_aspect_ratio: Whether to maintain aspect ratio via letterboxing.
            include_morphometrics: Whether to compute independent ABCDE metrics.
            pixels_per_mm: Optional spatial calibration factor for physical units.
            enable_grabcut: Override segmenter GrabCut setting.
            max_candidates: Maximum number of lesions to process.
            candidates: Optional pre-detected candidates from detect_candidates().
            segmentation_results: Optional pre-generated mask results from generate_all_masks().

        Returns:
            Dict containing:
                - status: 'success' | 'partial_success' | 'failed' | 'no_candidates'
                - total_lesions: int count of candidate lesions evaluated
                - successful_extractions: int count of successfully cropped ROIs
                - failed_extractions: int count of failed ROI extractions
                - original_dimensions: {'width': int, 'height': int}
                - rois: list of individual lesion ROI dictionaries
                - composite_mask: combined binary union mask array (H, W) of uint8
                - disclaimer: Mandatory medical advisory
                - message: Human-readable summary
        """
        # Validate padding ratio
        pad_ratio = self.default_padding_ratio if padding_ratio is None else float(padding_ratio)
        if not (0.0 <= pad_ratio <= 0.50):
            raise ValueError(f"padding_ratio must be between 0.0 and 0.50, got {pad_ratio}.")

        # Validate target size if supplied
        if target_size is not None:
            if (
                not isinstance(target_size, (tuple, list))
                or len(target_size) != 2
                or target_size[0] < 16
                or target_size[1] < 16
            ):
                raise ValueError(
                    f"target_size must be a tuple of (width, height) with values >= 16, got {target_size}."
                )
            target_w, target_h = int(target_size[0]), int(target_size[1])
        else:
            target_w, target_h = None, None

        # Step 1: Standardize image input
        rgb_image, img_w, img_h = self._standardize_image_input(image_input)

        # Step 2: Obtain multi-candidate masks
        if segmentation_results is not None:
            seg_multi = segmentation_results
        else:
            seg_multi = self.segmenter.generate_all_masks(
                rgb_image,
                candidates=candidates,
                enable_grabcut=enable_grabcut,
                max_candidates=max_candidates,
            )

        candidate_masks = seg_multi.get("candidate_masks", [])
        composite_mask = seg_multi.get("composite_mask")
        if composite_mask is None or not isinstance(composite_mask, np.ndarray):
            composite_mask = np.zeros((img_h, img_w), dtype=np.uint8)

        if not candidate_masks:
            return {
                "status": "no_candidates",
                "total_lesions": 0,
                "successful_extractions": 0,
                "failed_extractions": 0,
                "original_dimensions": {"width": img_w, "height": img_h},
                "rois": [],
                "composite_mask": composite_mask,
                "disclaimer": ROI_DISCLAIMER,
                "message": "No lesion candidates detected or provided for multi-ROI extraction.",
            }

        # Step 3: Process each candidate independently
        rois_list: List[Dict[str, Any]] = []

        for idx, cand_res in enumerate(candidate_masks, start=1):
            lesion_id = cand_res.get("lesion_id", f"lesion_{idx}")
            cand_status = cand_res.get("status", "failed")
            cand_mask = cand_res.get("binary_mask")
            bbox_tuple = cand_res.get("bbox")

            # Check if candidate segmentation succeeded
            if cand_status != "success" or cand_mask is None or bbox_tuple is None:
                rois_list.append({
                    "lesion_id": lesion_id,
                    "index": idx,
                    "status": "failed",
                    "lesion_bounding_box": None,
                    "roi_bounding_box": None,
                    "roi_dimensions": None,
                    "padding": None,
                    "roi_crop_array": None,
                    "roi_mask_array": None,
                    "roi_image_base64": None,
                    "roi_mask_base64": None,
                    "morphometrics": None,
                    "error_message": cand_res.get("message", "Candidate segmentation failed."),
                })
                continue

            bx, by, bw, bh = bbox_tuple
            if bw <= 0 or bh <= 0 or bx >= img_w or by >= img_h or (bx + bw) <= 0 or (by + bh) <= 0:
                rois_list.append({
                    "lesion_id": lesion_id,
                    "index": idx,
                    "status": "failed",
                    "lesion_bounding_box": None,
                    "roi_bounding_box": None,
                    "roi_dimensions": None,
                    "padding": None,
                    "roi_crop_array": None,
                    "roi_mask_array": None,
                    "roi_image_base64": None,
                    "roi_mask_base64": None,
                    "morphometrics": None,
                    "error_message": f"Candidate bounding box ({bx}, {by}, {bw}, {bh}) is invalid or out of bounds.",
                })
                continue

            # Candidate lesion bounding box struct
            lesion_bbox_struct = {
                "x": bx,
                "y": by,
                "width": bw,
                "height": bh,
                "normalized": {
                    "x": round(bx / float(img_w), 4),
                    "y": round(by / float(img_h), 4),
                    "width": round(bw / float(img_w), 4),
                    "height": round(bh / float(img_h), 4),
                },
            }

            # Compute padded ROI bounds clamped to original image edges
            x1, y1, x2, y2, pad_info = self._compute_padded_roi_coordinates(
                lesion_bbox_struct, img_w, img_h, pad_ratio
            )

            crop_w = x2 - x1
            crop_h = y2 - y1

            if crop_w < 4 or crop_h < 4:
                rois_list.append({
                    "lesion_id": lesion_id,
                    "index": idx,
                    "status": "failed",
                    "lesion_bounding_box": lesion_bbox_struct,
                    "roi_bounding_box": None,
                    "roi_dimensions": None,
                    "padding": pad_info,
                    "roi_crop_array": None,
                    "roi_mask_array": None,
                    "roi_image_base64": None,
                    "roi_mask_base64": None,
                    "morphometrics": None,
                    "error_message": f"Extracted ROI dimensions ({crop_w} x {crop_h} px) are too small.",
                })
                continue

            # Extract cropped image patch and matching cropped binary mask
            roi_crop = rgb_image[y1:y2, x1:x2].copy()
            roi_mask = cand_mask[y1:y2, x1:x2].copy()

            # Optional Aspect-Ratio Preserving Resizing
            if target_w is not None and target_h is not None:
                if preserve_aspect_ratio:
                    scale = min(target_w / float(crop_w), target_h / float(crop_h))
                    new_w = max(1, int(round(crop_w * scale)))
                    new_h = max(1, int(round(crop_h * scale)))

                    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
                    scaled_crop = cv2.resize(roi_crop, (new_w, new_h), interpolation=interp)
                    scaled_mask = cv2.resize(roi_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

                    canvas_img = np.zeros((target_h, target_w, 3), dtype=np.uint8)
                    canvas_mask = np.zeros((target_h, target_w), dtype=np.uint8)
                    dx = (target_w - new_w) // 2
                    dy = (target_h - new_h) // 2

                    canvas_img[dy:dy + new_h, dx:dx + new_w] = scaled_crop
                    canvas_mask[dy:dy + new_h, dx:dx + new_w] = scaled_mask

                    final_crop = canvas_img
                    final_mask = np.where(canvas_mask > 0, 255, 0).astype(np.uint8)
                    final_w, final_h = target_w, target_h
                else:
                    final_crop = cv2.resize(roi_crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
                    final_mask = cv2.resize(roi_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
                    final_mask = np.where(final_mask > 0, 255, 0).astype(np.uint8)
                    final_w, final_h = target_w, target_h
            else:
                final_crop = roi_crop
                final_mask = roi_mask
                final_w, final_h = crop_w, crop_h

            # Base64 encodings
            roi_img_b64 = encode_image_to_base64(final_crop, format="JPEG", quality=92)
            roi_mask_b64 = encode_mask_to_base64(final_mask)

            norm_x1 = round(x1 / float(img_w), 4)
            norm_y1 = round(y1 / float(img_h), 4)
            norm_crop_w = round(crop_w / float(img_w), 4)
            norm_crop_h = round(crop_h / float(img_h), 4)

            roi_bbox_struct = {
                "x": x1,
                "y": y1,
                "width": crop_w,
                "height": crop_h,
                "normalized": {
                    "x": norm_x1,
                    "y": norm_y1,
                    "width": norm_crop_w,
                    "height": norm_crop_h,
                },
            }

            roi_dims_struct = {
                "width": final_w,
                "height": final_h,
                "area_px": int(final_w * final_h),
                "unscaled_width": crop_w,
                "unscaled_height": crop_h,
            }

            # Individual ABCDE morphometrics calculation
            morph_payload = None
            if include_morphometrics:
                try:
                    full_morph = self.morphometrics_engine.analyze(
                        rgb_image,
                        cand_mask,
                        pixels_per_mm=pixels_per_mm,
                    )
                    crop_morph = self.morphometrics_engine.analyze(
                        final_crop,
                        final_mask,
                        pixels_per_mm=pixels_per_mm,
                    )
                    morph_payload = {
                        "status": "success",
                        "full_image_morphometrics": full_morph,
                        "roi_morphometrics": crop_morph,
                        "coordinate_system_note": (
                            f"full_image_morphometrics coordinates are relative to the original photo (0, 0). "
                            f"roi_morphometrics coordinates are relative to the cropped ROI patch (0, 0) "
                            f"with full-image origin offset at (x={x1}, y={y1})."
                        ),
                    }
                except Exception as morph_exc:
                    morph_payload = {
                        "status": "failed",
                        "error_message": f"Morphometrics computation failed for '{lesion_id}': {morph_exc}",
                        "full_image_morphometrics": None,
                        "roi_morphometrics": None,
                    }

            rois_list.append({
                "lesion_id": lesion_id,
                "index": idx,
                "status": "success",
                "lesion_bounding_box": lesion_bbox_struct,
                "roi_bounding_box": roi_bbox_struct,
                "roi_dimensions": roi_dims_struct,
                "padding": pad_info,
                "roi_crop_array": final_crop,
                "roi_mask_array": final_mask,
                "roi_image_base64": roi_img_b64,
                "roi_mask_base64": roi_mask_b64,
                "morphometrics": morph_payload,
                "error_message": None,
            })

        successful_extractions = sum(1 for r in rois_list if r["status"] == "success")
        failed_extractions = len(rois_list) - successful_extractions

        if successful_extractions == len(rois_list):
            aggregate_status = "success"
            msg = f"Successfully extracted {successful_extractions} lesion region(s) of interest."
        elif successful_extractions > 0:
            aggregate_status = "partial_success"
            msg = (
                f"Extracted {successful_extractions} lesion ROI(s) successfully; "
                f"{failed_extractions} candidate(s) failed extraction."
            )
        else:
            aggregate_status = "failed"
            msg = f"All {len(rois_list)} lesion ROI extractions failed."

        return {
            "status": aggregate_status,
            "total_lesions": len(rois_list),
            "successful_extractions": successful_extractions,
            "failed_extractions": failed_extractions,
            "original_dimensions": {"width": img_w, "height": img_h},
            "rois": rois_list,
            "composite_mask": composite_mask,
            "disclaimer": ROI_DISCLAIMER,
            "message": msg,
        }


# Singleton pipeline instance for shared in-process reuse
_global_roi_pipeline: Optional[LesionROIPipeline] = None


def get_roi_pipeline() -> LesionROIPipeline:
    """Return a shared singleton LesionROIPipeline instance."""
    global _global_roi_pipeline
    if _global_roi_pipeline is None:
        _global_roi_pipeline = LesionROIPipeline()
    return _global_roi_pipeline

