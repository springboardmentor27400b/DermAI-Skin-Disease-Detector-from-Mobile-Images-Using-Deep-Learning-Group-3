
"""Experimental, optional image preprocessing for DermAI.

Images must be RGB uint8 NumPy arrays.
These functions do not modify the input image.
"""

import cv2
import numpy as np


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.dtype != np.uint8:
        raise ValueError("image must use uint8 values")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must have shape (height, width, 3)")
    if image.shape[0] < 32 or image.shape[1] < 32:
        raise ValueError("image must be at least 32x32 pixels")


def remove_hair_artifacts(
    image: np.ndarray,
    max_mask_fraction: float = 0.025,
) -> np.ndarray:
    """Conservatively reduce thin, dark, elongated structures.

    Returns a new RGB image. If the detected mask is too large or
    unsuitable, returns an unchanged copy instead.
    """
    _validate_image(image)

    if not 0 < max_mask_fraction <= 0.10:
        raise ValueError("max_mask_fraction must be between 0 and 0.10")

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (9, 9)
    )
    blackhat = cv2.morphologyEx(
        gray, cv2.MORPH_BLACKHAT, kernel
    )

    _, candidates = cv2.threshold(
        blackhat, 10, 255, cv2.THRESH_BINARY
    )

    candidates = cv2.morphologyEx(
        candidates,
        cv2.MORPH_OPEN,
        np.ones((2, 2), dtype=np.uint8),
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidates, connectivity=8
    )

    hair_mask = np.zeros(gray.shape, dtype=np.uint8)

    for index in range(1, count):
        x, y, width, height, area = stats[index]
        shorter = max(1, min(width, height))
        longer = max(width, height)

        if area >= 3 and longer / shorter >= 2.0:
            hair_mask[labels == index] = 255

    hair_mask = cv2.dilate(
        hair_mask,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (3, 3)
        ),
        iterations=1,
    )

    mask_fraction = np.count_nonzero(hair_mask) / hair_mask.size

    if mask_fraction == 0 or mask_fraction > max_mask_fraction:
        return image.copy()

    result = cv2.inpaint(
        image,
        hair_mask,
        inpaintRadius=2,
        flags=cv2.INPAINT_TELEA,
    )

    return result


def extract_lesion_roi(
    image: np.ndarray,
    padding: float = 0.12,
) -> dict:
    """Return an experimental lesion-region crop proposal.

    This is not a trained segmentation model or a validated mask.
    """
    _validate_image(image)

    if not 0 <= padding <= 0.5:
        raise ValueError("padding must be between 0 and 0.5")

    height, width = image.shape[:2]
    empty_mask = np.zeros((height, width), dtype=np.uint8)

    fallback = {
        "image": image.copy(),
        "bbox": (0, 0, width, height),
        "mask": empty_mask,
        "detected": False,
    }

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    border_size = max(2, min(height, width) // 10)

    border_pixels = np.concatenate(
        [
            lab[:border_size, :, :].reshape(-1, 3),
            lab[-border_size:, :, :].reshape(-1, 3),
            lab[:, :border_size, :].reshape(-1, 3),
            lab[:, -border_size:, :].reshape(-1, 3),
        ],
        axis=0,
    )

    background_colour = np.median(
        border_pixels, axis=0
    ).astype(np.float32)

    difference = np.linalg.norm(
        lab.astype(np.float32) - background_colour,
        axis=2,
    )

    difference = np.clip(
        difference, 0, 255
    ).astype(np.uint8)

    difference = cv2.GaussianBlur(
        difference, (5, 5), 0
    )

    _, candidate_mask = cv2.threshold(
        difference,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)
    )

    candidate_mask = cv2.morphologyEx(
        candidate_mask, cv2.MORPH_CLOSE, kernel
    )
    candidate_mask = cv2.morphologyEx(
        candidate_mask, cv2.MORPH_OPEN, kernel
    )

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        candidate_mask, connectivity=8
    )

    min_area = max(20, int(height * width * 0.01))
    max_area = int(height * width * 0.70)

    best_index = -1
    best_area = 0

    for index in range(1, count):
        x, y, box_width, box_height, area = stats[index]
        center_x, center_y = centroids[index]

        inside_central_region = (
            0.05 * width <= center_x <= 0.95 * width
            and 0.05 * height <= center_y <= 0.95 * height
        )

        if (
            min_area <= area <= max_area
            and inside_central_region
            and area > best_area
        ):
            best_index = index
            best_area = area

    if best_index == -1:
        return fallback

    x, y, box_width, box_height, _ = stats[best_index]

    pad_x = int(box_width * padding)
    pad_y = int(box_height * padding)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(width, x + box_width + pad_x)
    y2 = min(height, y + box_height + pad_y)

    selected_mask = np.zeros(
        (height, width), dtype=np.uint8
    )
    selected_mask[labels == best_index] = 255

    return {
        "image": image[y1:y2, x1:x2].copy(),
        "bbox": (x1, y1, x2, y2),
        "mask": selected_mask,
        "detected": True,
    }


def detect_skin_region(image: np.ndarray) -> dict:
    """Estimate the visible skin region using experimental colour segmentation.

    Input must be an RGB uint8 image.

    Returns:
        mask: Binary skin-region mask.
        image: Cropped RGB skin-region proposal.
        bbox: (x1, y1, x2, y2).
        detected: Whether a plausible region was found.

    This is a heuristic, not a trained or clinically validated model.
    """
    _validate_image(image)

    height, width = image.shape[:2]

    fallback = {
        "mask": np.zeros((height, width), dtype=np.uint8),
        "image": image.copy(),
        "bbox": (0, 0, width, height),
        "detected": False,
    }

    ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    y, cr, cb = cv2.split(ycrcb)
    h, s, v = cv2.split(hsv)

    ycrcb_mask = (
        (cr >= 125) & (cr <= 185) &
        (cb >= 65) & (cb <= 150) &
        (y >= 35)
    )

    hsv_mask = (
        ((h <= 25) | (h >= 170)) &
        (s >= 15) &
        (v >= 35)
    )

    candidate = (
        ycrcb_mask & hsv_mask
    ).astype(np.uint8) * 255

    kernel_open = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)
    )
    kernel_close = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (9, 9)
    )

    candidate = cv2.morphologyEx(
        candidate, cv2.MORPH_OPEN, kernel_open
    )
    candidate = cv2.morphologyEx(
        candidate, cv2.MORPH_CLOSE, kernel_close
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate, connectivity=8
    )

    best_index = -1
    best_area = 0
    min_area = int(height * width * 0.03)

    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]

        if area >= min_area and area > best_area:
            best_index = index
            best_area = area

    if best_index == -1:
        return fallback

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[labels == best_index] = 255

    fraction = np.count_nonzero(mask) / mask.size

    if fraction > 0.98:
        return fallback

    # Fill enclosed holes without filling the external background.
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    filled_mask = np.zeros(
        (height, width), dtype=np.uint8
    )

    cv2.drawContours(
        filled_mask,
        contours,
        -1,
        255,
        thickness=cv2.FILLED,
    )

    points = cv2.findNonZero(filled_mask)

    if points is None:
        return fallback

    x, y, box_width, box_height = cv2.boundingRect(points)

    x2 = x + box_width
    y2 = y + box_height

    return {
        "mask": filled_mask,
        "image": image[y:y2, x:x2].copy(),
        "bbox": (x, y, x2, y2),
        "detected": True,
    }
