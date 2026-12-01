import cv2
import numpy as np

from io import BytesIO
from PIL import Image, ImageOps, UnidentifiedImageError


# --------------------------------------------------
# IMAGE VALIDATION SETTINGS
# --------------------------------------------------

MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_PIXELS = 40_000_000

MIN_WIDTH = 224
MIN_HEIGHT = 224

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}


# --------------------------------------------------
# FOCUS QUALITY ASSESSMENT
# --------------------------------------------------

def assess_focus_quality(gray_image):
    """
    Estimate sharpness using Laplacian variance,
    Sobel gradient magnitude and regional sharpness.

    These are image-quality indicators, not clinical
    measurements of lesion focus.
    """

    laplacian = cv2.Laplacian(
        gray_image,
        cv2.CV_64F
    )

    blur_score = float(laplacian.var())

    gradient_x = cv2.Sobel(
        gray_image,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    gradient_y = cv2.Sobel(
        gray_image,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    gradient_magnitude = np.sqrt(
        gradient_x ** 2 + gradient_y ** 2
    )

    gradient_score = float(
        np.mean(gradient_magnitude)
    )

    height, width = gray_image.shape
    regional_scores = []

    for row in range(2):
        for col in range(2):
            y1 = row * height // 2
            y2 = (row + 1) * height // 2

            x1 = col * width // 2
            x2 = (col + 1) * width // 2

            region = gray_image[y1:y2, x1:x2]

            if region.size == 0:
                continue

            score = cv2.Laplacian(
                region,
                cv2.CV_64F
            ).var()

            regional_scores.append(float(score))

    return {
        "blur_score": round(blur_score, 2),
        "gradient_score": round(gradient_score, 2),
        "regional_focus_mean": round(
            float(np.mean(regional_scores)), 2
        ) if regional_scores else 0.0,
        "regional_focus_std": round(
            float(np.std(regional_scores)), 2
        ) if regional_scores else 0.0,
    }


# --------------------------------------------------
# BACKGROUND INTERFERENCE INDICATOR
# --------------------------------------------------


def assess_background_interference(gray_image):
    """
    Estimate visual complexity near image borders.

    Uses edge density and grayscale variation.
    This is a heuristic, not actual background removal
    or lesion segmentation.
    """

    gray_image = np.asarray(gray_image, dtype=np.uint8)

    height, width = gray_image.shape

    if height < 10 or width < 10:
        return {
            "border_edge_density": 0.0,
            "border_intensity_variation": 0.0,
            "background_complexity": "Unable to assess"
        }

    # Step 1: Detect edges
    edges = cv2.Canny(gray_image, 100, 200)

    # Step 2: Create border region (15% of image)
    border_y = max(1, int(height * 0.15))
    border_x = max(1, int(width * 0.15))

    border_mask = np.zeros((height, width), dtype=np.uint8)

    border_mask[:border_y, :] = 1
    border_mask[-border_y:, :] = 1
    border_mask[:, :border_x] = 1
    border_mask[:, -border_x:] = 1

    # Step 3: Calculate edge density
    border_edges = edges[border_mask == 1]

    edge_density = (
        float(np.mean(border_edges > 0) * 100)
        if border_edges.size else 0.0
    )

    # Step 4: Calculate grayscale intensity variation
    border_pixels = gray_image[border_mask == 1]

    intensity_variation = (
        float(np.std(border_pixels))
        if border_pixels.size else 0.0
    )

    # Step 5: Estimate visual complexity
    if edge_density < 5 and intensity_variation < 35:
        complexity = "Low"
    elif edge_density < 15 and intensity_variation < 65:
        complexity = "Moderate"
    else:
        complexity = "High"

    return {
        "border_edge_density": round(edge_density, 2),
        "border_intensity_variation": round(
            intensity_variation, 2
        ),
        "background_complexity": complexity
    }


# --------------------------------------------------
# MAIN IMAGE VALIDATION AND QUALITY ASSESSMENT
# --------------------------------------------------

def validate_and_assess_image(image_bytes):
    """
    Validate an uploaded image and assess basic visual quality.

    valid:
        The file is technically valid and meets format,
        size and minimum-resolution requirements.

    suitable_for_analysis:
        The image passed the configured heuristic quality checks.
        This is not a clinical suitability determination.
    """

    result = {
        "valid": False,
        "suitable_for_analysis": False,
        "quality_status": "Not assessed",
        "errors": [],
        "warnings": [],
        "quality": {},
        "metrics": {},
    }

    # 1. Check empty input
    if not image_bytes:
        result["errors"].append("Image is empty.")
        return result

    # Ensure input is bytes-like
    if not isinstance(image_bytes, (bytes, bytearray)):
        result["errors"].append(
            "Invalid image data."
        )
        return result

    image_bytes = bytes(image_bytes)

    # 2. Check file size
    if len(image_bytes) > MAX_IMAGE_SIZE:
        result["errors"].append(
            "Image must be 10 MB or smaller."
        )
        return result

    # 3. Check image format, dimensions and completeness
    try:
        with Image.open(BytesIO(image_bytes)) as pil_image:
            image_format = pil_image.format

            if image_format not in SUPPORTED_FORMATS:
                result["errors"].append(
                    "Only JPG, PNG and WebP images are supported."
                )
                return result

            width, height = pil_image.size

            result["metrics"]["width"] = width
            result["metrics"]["height"] = height
            result["metrics"]["format"] = image_format

            if width <= 0 or height <= 0:
                result["errors"].append(
                    "Image dimensions are invalid."
                )
                return result

            if width * height > MAX_IMAGE_PIXELS:
                result["errors"].append(
                    "Image dimensions are too large to process safely."
                )
                return result

            if width < MIN_WIDTH or height < MIN_HEIGHT:
                result["errors"].append(
                    "Image resolution is too low. "
                    "Minimum required resolution is 224 x 224 pixels."
                )
                return result

            # Verify file integrity
            pil_image.verify()

        # Reopen and fully decode after verify()
        with Image.open(BytesIO(image_bytes)) as pil_image:
            pil_image.load()

            # Apply EXIF orientation before assessment
            corrected_image = ImageOps.exif_transpose(
                pil_image
            ).convert("RGB")

            rgb_array = np.asarray(corrected_image)

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ):
        result["errors"].append(
            "Image is corrupted, incomplete or cannot be processed."
        )
        return result

    # 4. Convert to grayscale
    gray = cv2.cvtColor(
        rgb_array,
        cv2.COLOR_RGB2GRAY
    )

    # 5. Focus and blur assessment
    focus_metrics = assess_focus_quality(gray)
    result["metrics"].update(focus_metrics)

    blur_score = focus_metrics["blur_score"]

    if blur_score < 50:
        result["warnings"].append(
            "Image may be blurred. Capture a sharper image."
        )

    # 6. Brightness assessment
    brightness = float(np.mean(gray))

    underexposed_ratio = float(
        np.mean(gray <= 10) * 100
    )

    overexposed_ratio = float(
        np.mean(gray >= 250) * 100
    )

    result["metrics"].update({
        "brightness": round(brightness, 2),
        "underexposed_percentage": round(
            underexposed_ratio, 2
        ),
        "overexposed_percentage": round(
            overexposed_ratio, 2
        ),
    })

    if brightness < 45:
        result["warnings"].append(
            "Image is too dark. Improve the lighting."
        )
    elif brightness > 220:
        result["warnings"].append(
            "Image may be overexposed. Reduce the lighting."
        )

    if underexposed_ratio > 20:
        result["warnings"].append(
            "Large dark areas detected. Check the lighting."
        )

    if overexposed_ratio > 20:
        result["warnings"].append(
            "Large bright areas detected. Check for overexposure."
        )

    # 7. Contrast assessment
    contrast = float(np.std(gray))

    low_intensity = float(np.percentile(gray, 5))
    high_intensity = float(np.percentile(gray, 95))

    contrast_range = high_intensity - low_intensity

    result["metrics"].update({
        "contrast": round(contrast, 2),
        "contrast_range": round(contrast_range, 2),
    })

    if contrast < 25 or contrast_range < 50:
        result["warnings"].append(
            "Image contrast is low. Skin details may be unclear."
        )


    # 8. Background-border complexity
    background_metrics = assess_background_interference(gray)

    result["metrics"].update(background_metrics)

    border_density = background_metrics[
        "border_edge_density"
    ]

    border_variation = background_metrics[
        "border_intensity_variation"
    ]

    background_complexity = background_metrics[
        "background_complexity"
    ]

    if background_complexity == "High":
        result["warnings"].append(
            "High visual complexity detected near image borders. "
            "Check whether the skin area is clearly visible."
        )
    elif background_complexity == "Moderate":
        result["warnings"].append(
            "Some visual variation detected near image borders. "
            "Review the image before analysis."
        )


    # 9. Build consistent quality report
    result["quality"] = {
        "blur": (
            "Good" if blur_score >= 50
            else "Needs improvement"
        ),
        "focus": (
            "Acceptable sharpness" if blur_score >= 50
            else "Needs improvement"
        ),
        "brightness": (
            "Good" if 45 <= brightness <= 220
            else "Needs improvement"
        ),
        "contrast": (
            "Good"
            if contrast >= 25 and contrast_range >= 50
            else "Needs improvement"
        ),
        "resolution": "Good",
        "completeness": "Good",
        "background": (
    "High complexity"
    if background_complexity == "High"
    else "Moderate complexity"
    if background_complexity == "Moderate"
    else "Low complexity"
),
    }

    # 10. Final status
    result["valid"] = True

    result["suitable_for_analysis"] = (
        len(result["warnings"]) == 0
    )

    if not result["warnings"]:
        result["quality_status"] = (
            "No issues detected by basic checks"
        )
    else:
        result["quality_status"] = (
            "Review recommended"
        )

    return result
