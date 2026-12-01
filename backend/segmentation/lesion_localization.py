import cv2
import numpy as np


def localize_lesion(image,skin_mask=None):
    """
    Detects multiple possible lesion candidate regions using
    preliminary OpenCV processing.

    This is a heuristic method, not a trained AI model.
    Candidate regions are not confirmed lesions.
    """

    if image is None:
        raise ValueError("Invalid or empty image.")

    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Expected a 3-channel color image.")

    # 1. Resize image.
    image = cv2.resize(image, (512, 512))

    # 2. Detect approximate skin-colored regions.

# 2. Use the skin mask supplied by the pipeline.
    if skin_mask is not None:
        if len(skin_mask.shape) == 3:
            skin_mask = cv2.cvtColor(
                skin_mask,
                cv2.COLOR_BGR2GRAY
        )

        skin_mask = cv2.resize(
            skin_mask,
            (512, 512),
            interpolation=cv2.INTER_NEAREST
        )

        _, skin_mask = cv2.threshold(
            skin_mask,
            127,
            255,
            cv2.THRESH_BINARY
        )

    else:
        # Generate an approximate skin mask if none is supplied.
        ycrcb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2YCrCb
        )

        lower_skin = np.array(
            [0, 133, 77],
            dtype=np.uint8
        )

        upper_skin = np.array(
            [255, 173, 127],
            dtype=np.uint8
    )

        skin_mask = cv2.inRange(
            ycrcb,
            lower_skin,
            upper_skin
    )


    # 3. Extract image lightness.
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0]

    blurred = cv2.GaussianBlur(
        lightness,
        (5, 5),
        0
    )

    # 4. Identify darker candidate regions.
    candidate_mask = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        51,
        5
    )

    # 5. Restrict candidate regions to approximate skin areas.
    candidate_mask = cv2.bitwise_and(
        candidate_mask,
        skin_mask
    )

    # 6. Remove small noise and clean candidate regions.
    opening_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    candidate_mask = cv2.morphologyEx(
        candidate_mask,
        cv2.MORPH_OPEN,
        opening_kernel
    )

    closing_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    candidate_mask = cv2.morphologyEx(
        candidate_mask,
        cv2.MORPH_CLOSE,
        closing_kernel
    )

    # 7. Find separate candidate contours.
    contours, _ = cv2.findContours(
        candidate_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    localized_image = image.copy()
    final_mask = np.zeros((512, 512), dtype=np.uint8)

    detected_lesions = []

    image_area = 512 * 512
    minimum_area = 150
    maximum_area = image_area * 0.12
    maximum_box_area = image_area * 0.25
    border_margin = 3

    # 8. Filter candidate regions.
    for contour in contours:

        area = cv2.contourArea(contour)

        if area < minimum_area or area > maximum_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        # Ignore regions touching the image boundary.
        # This may also exclude genuine edge lesions.
        if (
            x <= border_margin
            or y <= border_margin
            or x + w >= 512 - border_margin
            or y + h >= 512 - border_margin
        ):
            continue

        box_area = w * h

        if box_area > maximum_box_area:
            continue

        if w < 8 or h < 8:
            continue

        aspect_ratio = w / float(h)

        if aspect_ratio < 0.25 or aspect_ratio > 4.0:
            continue

        # Reject extremely sparse, irregular candidate boxes.
        fill_ratio = area / float(box_area)

        if fill_ratio < 0.08:
            continue

        # 9. Keep the filtered candidate in the final mask.
        cv2.drawContours(
            final_mask,
            [contour],
            -1,
            255,
            thickness=cv2.FILLED
        )

        # 10. Draw its bounding box.
        cv2.rectangle(
            localized_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        lesion_number = len(detected_lesions) + 1

        cv2.putText(
            localized_image,
            f"Candidate {lesion_number}",
            (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

        detected_lesions.append({
            "id": lesion_number,
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "area": float(area)
        })

    return {
        "lesion_mask": final_mask,
        "localized_image": localized_image,
        "detected_lesions": detected_lesions,
        "lesion_count": len(detected_lesions)
    }
