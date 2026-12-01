import cv2
import numpy as np


def generate_lesion_mask(lesion_mask):
    """
    Generates a clean binary mask for the possible lesion region.
    White (255) represents the detected region.
    Black (0) represents everything else.
    """

    if lesion_mask is None:
        raise ValueError("Lesion mask is missing.")

    if len(lesion_mask.shape) != 2:
        raise ValueError("Expected a single-channel mask.")

    # Ensure the mask is binary.
    _, binary_mask = cv2.threshold(
        lesion_mask,
        127,
        255,
        cv2.THRESH_BINARY
    )

    # Find external contours.
    contours, _ = cv2.findContours(
        binary_mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Create an empty mask.
    final_mask = np.zeros_like(binary_mask)

    # Keep detected regions larger than 100 pixels.
    for contour in contours:
        if cv2.contourArea(contour) > 100:
            cv2.drawContours(
                final_mask,
                [contour],
                -1,
                255,
                thickness=cv2.FILLED
            )

    return final_mask