import cv2
import numpy as np


def separate_lesion_background(image, lesion_mask):
    """
    Separates the detected candidate lesion region
    from the surrounding image area.
    """

    if image is None or lesion_mask is None:
        raise ValueError("Image or lesion mask is missing.")

    if len(image.shape) != 3:
        raise ValueError("Expected a color image.")

    if len(lesion_mask.shape) != 2:
        raise ValueError("Expected a single-channel binary mask.")

    if image.shape[:2] != lesion_mask.shape:
        raise ValueError("Image and mask dimensions must match.")

    # Ensure the mask is binary.
    _, binary_mask = cv2.threshold(
        lesion_mask,
        127,
        255,
        cv2.THRESH_BINARY
    )

    # Apply the mask to the original image.
    separated_image = cv2.bitwise_and(
        image,
        image,
        mask=binary_mask
    )

    return separated_image