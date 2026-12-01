
import cv2
import numpy as np


def detect_skin_region(image):
    """
    Detects possible skin regions in an image.

    Args:
        image: Input image in OpenCV BGR format.

    Returns:
        Dictionary containing the skin mask and detected skin area.
    """

    if image is None:
        raise ValueError("Invalid or empty image.")

    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Expected a 3-channel color image.")

    # Convert BGR image to YCrCb color space.
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

    # Define approximate skin color ranges.
    lower_skin = np.array([0, 133, 77], dtype=np.uint8)
    upper_skin = np.array([255, 173, 127], dtype=np.uint8)

    # Create a binary skin mask.
    skin_mask = cv2.inRange(ycrcb, lower_skin, upper_skin)

    # Remove small noise.
    kernel = np.ones((7, 7), np.uint8)
    skin_mask = cv2.morphologyEx(
        skin_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=2
)

# Fill small gaps in detected regions.
    skin_mask = cv2.morphologyEx(
        skin_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
)

# Smooth the detected mask.
    skin_mask = cv2.GaussianBlur(
        skin_mask,
        (5, 5),
        0
)

# Convert the mask back to binary.
    _, skin_mask = cv2.threshold(
        skin_mask,
        127,
        255,
        cv2.THRESH_BINARY
)

    # Calculate detected skin area.
    total_pixels = skin_mask.size
    skin_pixels = cv2.countNonZero(skin_mask)

    skin_percentage = (skin_pixels / total_pixels) * 100

    return {
        "skin_mask": skin_mask,
        "skin_percentage": round(skin_percentage, 2)
    }
