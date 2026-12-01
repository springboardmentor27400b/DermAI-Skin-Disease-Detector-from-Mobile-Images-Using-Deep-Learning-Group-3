import cv2
import numpy as np


def detect_lesion_boundary(lesion_mask, original_image):
    """
    Detects the boundary of a possible lesion from its binary mask.
    """

    if lesion_mask is None or original_image is None:
        raise ValueError("Input image or lesion mask is missing.")

    if len(lesion_mask.shape) != 2:
        raise ValueError("Expected a single-channel binary lesion mask.")

    # Find external contours in the lesion mask.
    contours, _ = cv2.findContours(
        lesion_mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Copy original image for boundary visualization.
    boundary_image = original_image.copy()

    detected_contours = []

    for contour in contours:
        area = cv2.contourArea(contour)

        # Ignore very small regions.
        if area > 100:
            detected_contours.append(contour)

    # Draw detected lesion boundaries.
    if detected_contours:
        cv2.drawContours(
            boundary_image,
            detected_contours,
            -1,
            (0, 255, 0),
            2
        )

    return {
        "boundary_image": boundary_image,
        "contours": detected_contours,
        "boundary_count": len(detected_contours)
    }