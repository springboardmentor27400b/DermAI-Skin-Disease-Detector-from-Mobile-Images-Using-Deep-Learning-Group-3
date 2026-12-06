
"""
Experimental lesion-region localization for DermAI.

This is a computer-vision heuristic, not a trained segmentation model.
Its output must not be used for diagnosis or clinical decision-making.
"""

from io import BytesIO
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


def localize_possible_lesion(image_bytes: bytes) -> dict:
    """
    Create an exploratory region highlight for a skin image.

    Uses color contrast and local image variation to propose a region.
    It does not identify disease or guarantee that the highlighted
    region contains a lesion.
    """
    with Image.open(BytesIO(image_bytes)) as source:
        image = source.convert("RGB")
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)

    rgb = np.asarray(image, dtype=np.float32)

    # Compare each pixel's color with the image's overall average color.
    color_distance = np.sqrt(
        np.sum((rgb - rgb.mean(axis=(0, 1))) ** 2, axis=2)
    )

    # Smooth small variations to avoid highlighting every individual pixel.
    score_image = Image.fromarray(
        np.uint8(
            np.clip(
                color_distance / max(float(color_distance.max()), 1.0)
                * 255,
                0,
                255,
            )
        )
    )
    score_image = score_image.filter(ImageFilter.GaussianBlur(radius=5))
    scores = np.asarray(score_image, dtype=np.float32)

    # Select relatively high-contrast pixels as a visualization proposal.
    threshold = float(np.percentile(scores, 85))
    mask = scores >= threshold

    height, width = mask.shape

    # Find the bounding rectangle of the proposed pixels.
    ys, xs = np.where(mask)

    if len(xs) == 0 or len(ys) == 0:
        x1, y1, x2, y2 = 0, 0, width - 1, height - 1
    else:
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())

    # Draw the proposal on a copy; never modify the input image.
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    draw.rectangle((x1, y1, x2, y2), outline=(255, 40, 40), width=3)

    output = BytesIO()
    overlay.save(output, format="PNG")

    return {
        "image_bytes": output.getvalue(),
        "image_dimensions": {"width": width, "height": height},
        "proposed_region": {
            "x": x1,
            "y": y1,
            "width": x2 - x1 + 1,
            "height": y2 - y1 + 1,
        },
        "method": "experimental_color-contrast heuristic",
        "status": "experimental_not_medically_validated",
        "warning": (
    "This highlight is an experimental computer-vision result. "
    "It is not a verified lesion boundary, trained segmentation, "
    "or medical diagnosis."
),
}
def create_roi_crop_and_mask(image_bytes: bytes) -> dict:
    """
    Create an experimental ROI crop and binary contrast mask.

    This is a visualization aid, not a verified lesion segmentation.
    """
    with Image.open(BytesIO(image_bytes)) as source:
        image = source.convert("RGB")
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)

    rgb = np.asarray(image, dtype=np.float32)

    color_distance = np.sqrt(
        np.sum((rgb - rgb.mean(axis=(0, 1))) ** 2, axis=2)
    )

    score = Image.fromarray(
        np.uint8(
            np.clip(
                color_distance / max(float(color_distance.max()), 1.0)
                * 255,
                0,
                255,
            )
        )
    ).filter(ImageFilter.GaussianBlur(radius=5))

    scores = np.asarray(score, dtype=np.float32)
    threshold = float(np.percentile(scores, 85))
    mask_array = scores >= threshold

    ys, xs = np.where(mask_array)
    width, height = image.size

    if len(xs) == 0 or len(ys) == 0:
        x1, y1, x2, y2 = 0, 0, width, height
    else:
        x1, y1 = int(xs.min()), int(ys.min())
        x2, y2 = int(xs.max()) + 1, int(ys.max()) + 1

    # Expand the heuristic box before cropping to retain nearby skin/context.
    # This remains an experimental focus preview; the proposed box is not a
    # lesion boundary and must not be treated as an automatic exclusion mask.
    context_x = max(8, int((x2 - x1) * 0.15))
    context_y = max(8, int((y2 - y1) * 0.15))
    x1 = max(0, x1 - context_x)
    y1 = max(0, y1 - context_y)
    x2 = min(width, x2 + context_x)
    y2 = min(height, y2 + context_y)

    # Crop from the resized image; coordinates use exclusive right/bottom.
    roi = image.crop((x1, y1, x2, y2))

    mask_image = Image.fromarray(
        (mask_array.astype(np.uint8) * 255),
        mode="L",
    )
    mask_crop = mask_image.crop((x1, y1, x2, y2))

    crop_buffer = BytesIO()
    roi.save(crop_buffer, format="PNG")

    mask_buffer = BytesIO()
    mask_crop.save(mask_buffer, format="PNG")

    return {
        "roi_crop_bytes": crop_buffer.getvalue(),
        "mask_bytes": mask_buffer.getvalue(),
        "roi_dimensions": {
            "width": roi.width,
            "height": roi.height,
        },
        "mask_dimensions": {
            "width": mask_crop.width,
            "height": mask_crop.height,
        },
        "method": "experimental_color-contrast heuristic",
        "context_padding_ratio": 0.15,
        "background_reduction": "preview_crop_only",
        "status": "experimental_not_medically_validated",
        "warning": (
            "The crop and mask are experimental contrast proposals, "
            "not verified lesion boundaries or medical diagnoses."
        ),
    }


def _png_bytes(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _connected_components(mask: np.ndarray) -> list[np.ndarray]:
    """Return 8-connected component masks without requiring OpenCV/SciPy."""
    height, width = mask.shape
    visited = np.zeros(mask.shape, dtype=bool)
    components: list[np.ndarray] = []
    for start_y, start_x in np.argwhere(mask):
        if visited[start_y, start_x]:
            continue
        visited[start_y, start_x] = True
        queue = deque([(int(start_y), int(start_x))])
        points: list[tuple[int, int]] = []
        while queue:
            y, x = queue.popleft()
            points.append((y, x))
            for next_y in range(max(0, y - 1), min(height, y + 2)):
                for next_x in range(max(0, x - 1), min(width, x + 2)):
                    if mask[next_y, next_x] and not visited[next_y, next_x]:
                        visited[next_y, next_x] = True
                        queue.append((next_y, next_x))
        component = np.zeros(mask.shape, dtype=bool)
        ys, xs = zip(*points)
        component[np.asarray(ys), np.asarray(xs)] = True
        components.append(component)
    return components


def _detect_skin_region(rgb: np.ndarray) -> tuple[np.ndarray, str]:
    """Conservative broad YCbCr skin-color proposal; not a skin classifier."""
    values = rgb.astype(np.float32)
    red, green, blue = values[..., 0], values[..., 1], values[..., 2]
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    cb = 128.0 - 0.168736 * red - 0.331264 * green + 0.5 * blue
    cr = 128.0 + 0.5 * red - 0.418688 * green - 0.081312 * blue
    candidate = (
        (luminance >= 18)
        & (cb >= 65)
        & (cb <= 150)
        & (cr >= 118)
        & (cr <= 195)
        & ((cr - cb) >= 5)
    )

    # Close pinholes while keeping the detected region spatially connected.
    skin_image = Image.fromarray(candidate.astype(np.uint8) * 255)
    skin_image = skin_image.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    skin = np.asarray(skin_image) > 0
    coverage = float(skin.mean()) if skin.size else 0.0
    if coverage >= 0.98:
        # A near-uniform full-frame chroma match is ambiguous; do not paint the
        # whole image as skin or produce lesion candidates from it.
        return np.zeros(skin.shape, dtype=bool), "ambiguous_near_full_frame_color"
    if not skin.any():
        return skin, "no_skin_region_found_by_heuristic"
    return skin, "heuristic_skin_color_proposal"


def _blend_overlay(image: Image.Image, mask: np.ndarray, color: tuple[int, int, int], alpha: int) -> Image.Image:
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    rgba[mask] = (*color, alpha)
    return Image.alpha_composite(image.convert("RGBA"), Image.fromarray(rgba, "RGBA"))


def segment_canonical_image(image_bytes: bytes, model_mask: np.ndarray | None = None) -> dict:
    """Detect heuristic skin regions and zero or more lesion-like masks.

    ``model_mask`` may be supplied by a separately trained binary segmenter.
    Without it, component masks are heuristic contrast proposals. Neither mode
    has clinical validation; the function never modifies its input bytes.
    """
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            source.load()
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError) as error:
        raise ValueError("Invalid or unreadable image for segmentation.") from error

    rgb = np.asarray(image, dtype=np.uint8)
    height, width = rgb.shape[:2]
    skin_mask, skin_status = _detect_skin_region(rgb)
    skin_pixels = int(skin_mask.sum())
    skin_coverage = skin_pixels / max(1, width * height)
    skin_overlay = _blend_overlay(image, skin_mask, (30, 180, 120), 85)
    skin_mask_png = _png_bytes(Image.fromarray(skin_mask.astype(np.uint8) * 255))

    candidate_mask = np.zeros((height, width), dtype=bool)
    score_map = np.zeros((height, width), dtype=np.float32)
    threshold = None
    if model_mask is not None:
        model_mask = np.asarray(model_mask)
        if model_mask.shape != (height, width):
            raise ValueError("Model mask dimensions must match the standardized input image.")
        candidate_mask = model_mask > 0
        method = "external_unet_binary_mask"
        source_kind = "model_predicted_mask_unvalidated"
    elif skin_pixels >= 16:
        # Allow lesion-colored pixels just outside the broad skin range, but
        # keep proposals close to a detected visible-skin region.
        support_image = Image.fromarray(skin_mask.astype(np.uint8) * 255)
        support = np.asarray(support_image.filter(ImageFilter.MaxFilter(15))) > 0
        skin_values = rgb[skin_mask].astype(np.float32)
        reference = np.median(skin_values, axis=0)
        color_distance = np.sqrt(np.sum((rgb.astype(np.float32) - reference) ** 2, axis=2))
        luminance = np.dot(rgb.astype(np.float32), np.asarray([0.299, 0.587, 0.114], dtype=np.float32))
        skin_luminance = np.dot(reference, np.asarray([0.299, 0.587, 0.114], dtype=np.float32))
        score_map = (color_distance + 0.25 * np.abs(luminance - skin_luminance)) * support
        scale = max(float(score_map.max()), 1.0)
        score_image = Image.fromarray(np.uint8(np.clip(score_map / scale * 255, 0, 255)))
        smooth = np.asarray(score_image.filter(ImageFilter.GaussianBlur(radius=1.5)), dtype=np.float32) / 255.0 * scale
        observed = smooth[skin_mask]
        median = float(np.median(observed))
        mad = float(np.median(np.abs(observed - median)))
        threshold = max(18.0, median + 3.0 * mad, float(np.percentile(observed, 90)))
        chroma = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
        plausible_skin_or_lesion = skin_mask | ((chroma >= 15) & (luminance < 245))
        candidate_mask = (smooth >= threshold) & support & plausible_skin_or_lesion
        method = "heuristic_skin_color_and_contrast_components"
        source_kind = "heuristic_candidate_mask_unvalidated"
    else:
        method = "heuristic_skin_color_and_contrast_components"
        source_kind = "heuristic_candidate_mask_unvalidated"

    min_area = max(16, int(width * height * 0.0005))
    components = [component for component in _connected_components(candidate_mask) if int(component.sum()) >= min_area]
    if model_mask is None and threshold is not None:
        components = [
            component for component in components
            if float(score_map[component].mean()) >= threshold
        ]
    components.sort(key=lambda component: int(component.sum()), reverse=True)
    colors = [(244, 74, 82), (249, 177, 52), (112, 91, 255), (33, 170, 220)]
    combined_overlay = skin_overlay.copy()
    candidates: list[dict] = []

    for index, component in enumerate(components):
        ys, xs = np.where(component)
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        box_width, box_height = x2 - x1, y2 - y1
        pad_x = max(8, int(round(box_width * 0.15)))
        pad_y = max(8, int(round(box_height * 0.15)))
        roi_x1, roi_y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        roi_x2, roi_y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
        component_mask = Image.fromarray(component.astype(np.uint8) * 255)
        color = colors[index % len(colors)]
        candidate_overlay = _blend_overlay(image, component, color, 115)
        ImageDraw.Draw(candidate_overlay).rectangle((x1, y1, x2 - 1, y2 - 1), outline=(*color, 255), width=2)
        combined_overlay = Image.alpha_composite(combined_overlay, _blend_overlay(image, component, color, 90))
        area = int(component.sum())
        mean_contrast = float(score_map[component].mean()) if model_mask is None else None
        candidates.append({
            "id": f"candidate-{index + 1:03d}",
            "bounding_box": {"x": x1, "y": y1, "width": box_width, "height": box_height},
            "roi_coordinates": {
                "x": roi_x1, "y": roi_y1,
                "width": roi_x2 - roi_x1, "height": roi_y2 - roi_y1,
            },
            "area_px": area,
            "area_ratio": round(area / (width * height), 6),
            "mask_quality": {
                "source": source_kind,
                "heuristic_contrast_score": round(mean_contrast, 3) if mean_contrast is not None else None,
                "calibrated_confidence": None,
            },
            "mask_png": _png_bytes(component_mask),
            "overlay_png": _png_bytes(candidate_overlay),
            "roi_png": _png_bytes(image.crop((roi_x1, roi_y1, roi_x2, roi_y2))),
        })

    return {
        "status": "candidates_found" if candidates else "no_candidates",
        "method": method,
        "source_kind": source_kind,
        "image_size": {"width": width, "height": height},
        "skin_region": {
            "status": skin_status,
            "coverage_ratio": round(skin_coverage, 6),
            "mask_png": skin_mask_png,
            "overlay_png": _png_bytes(skin_overlay),
        },
        "candidate_threshold": round(threshold, 3) if threshold is not None else None,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "overview_overlay_png": _png_bytes(combined_overlay),
        "warning": (
            "Candidate regions are heuristic proposals, not trained or clinically validated "
            "lesion boundaries. A binary mask is not a diagnosis."
        ),
    }
