
import cv2
import os


def extract_lesion_rois(
    image,
    detected_lesions,
    lesion_mask=None,
    output_dir="segmentation_outputs/rois",
    padding_ratio=0.15
):
    """
    Extract individual candidate lesion regions.

    These are candidate ROIs, not confirmed lesions.
    """

    if image is None:
        raise ValueError("Invalid input image.")

    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Expected a 3-channel image.")

    image_height, image_width = image.shape[:2]

    if lesion_mask is not None:
        if lesion_mask.shape[:2] != (image_height, image_width):
            raise ValueError(
                "Image and lesion mask dimensions do not match."
            )

    os.makedirs(output_dir, exist_ok=True)

    extracted_rois = []

    for lesion in detected_lesions:

        x = int(lesion["x"])
        y = int(lesion["y"])
        w = int(lesion["width"])
        h = int(lesion["height"])

        # Add padding around the candidate.
        pad_x = int(w * padding_ratio)
        pad_y = int(h * padding_ratio)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(image_width, x + w + pad_x)
        y2 = min(image_height, y + h + pad_y)

        if x2 <= x1 or y2 <= y1:
            continue

        # Crop the candidate region.
        roi = image[y1:y2, x1:x2].copy()

        # Apply the corresponding mask to this crop.
        if lesion_mask is not None:

            roi_mask = lesion_mask[y1:y2, x1:x2]

            roi = cv2.bitwise_and(
                roi,
                roi,
                mask=roi_mask
            )

        if roi.size == 0:
            continue

        lesion_id = lesion["id"]

        filename = f"roi_candidate_{lesion_id}.png"
        filepath = os.path.join(output_dir, filename)

        if not cv2.imwrite(filepath, roi):
            raise IOError(f"Could not save ROI: {filepath}")

        extracted_rois.append({
            "id": lesion_id,
            "filename": filename,
            "path": filepath,
            "x": x1,
            "y": y1,
            "width": x2 - x1,
            "height": y2 - y1
        })

    return {
        "roi_count": len(extracted_rois),
        "rois": extracted_rois
    }
