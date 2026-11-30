"""Lesion-region proposals for quality guidance and visualization only.

Inference uses an expert-mask-trained U-Net only when a checkpoint is installed;
otherwise it falls back to untrained heuristic or user-guided proposals. None of
these masks gate or crop the classifier input.
"""
import numpy as np
from PIL import Image
from pathlib import Path
import logging

from ..config import settings

logger = logging.getLogger(__name__)
_SEGMENTER_CACHE = {"path": None, "mtime_ns": None, "model": None, "checkpoint": None}


def _otsu(vals: np.ndarray) -> float:
    hist, edges = np.histogram(vals, bins=64)
    p = hist / max(hist.sum(), 1)
    w = np.cumsum(p)
    mu = np.cumsum(p * edges[:-1])
    sb = (mu[-1] * w - mu) ** 2 / np.clip(w * (1 - w), 1e-9, None)
    return float(edges[int(np.argmax(sb))])


def _load_trained_segmenter():
    path = (Path(settings.model_dir) / "segmentation" / "lesion_unet.pt").resolve()
    if not path.is_file():
        return None
    try:
        mtime = path.stat().st_mtime_ns
        if _SEGMENTER_CACHE["path"] == path and _SEGMENTER_CACHE["mtime_ns"] == mtime:
            if _SEGMENTER_CACHE["model"] is None:
                return None
            return _SEGMENTER_CACHE["model"], _SEGMENTER_CACHE["checkpoint"]
        import torch
        from ..ml.lesion_unet import build_unet
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("architecture") != "unet":
            raise ValueError("Segmentation checkpoint architecture must be 'unet'")
        model = build_unet(base_channels=int(checkpoint.get("base_channels", 32)))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        _SEGMENTER_CACHE.update(path=path, mtime_ns=mtime, model=model, checkpoint=checkpoint)
        return model, checkpoint
    except Exception as exc:  # noqa: BLE001
        logger.exception("Could not load the optional U-Net segmentation checkpoint: %s", exc)
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            mtime = None
        _SEGMENTER_CACHE.update(path=path, mtime_ns=mtime, model=None, checkpoint=None)
        return None


def _segment_with_unet(im: Image.Image) -> dict | None:
    loaded = _load_trained_segmenter()
    if not loaded:
        return None
    model, checkpoint = loaded
    import torch
    size = int(checkpoint.get("image_size", 256))
    image = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy())[None]
    with torch.no_grad():
        probability = torch.sigmoid(model(tensor))[0, 0].numpy()
    threshold = float(checkpoint.get("threshold", 0.5))
    mask = probability >= threshold
    mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((128, 128), Image.Resampling.NEAREST)) > 127
    area = float(mask.mean())
    if not 0.005 < area < 0.9:
        return {"mask": np.zeros((128, 128), bool), "bbox": (0.0, 0.0, 1.0, 1.0),
                "area": area, "border": 0.0, "usable": False, "method": "trained-unet"}
    edge = int(mask[0].sum() + mask[-1].sum() + mask[:, 0].sum() + mask[:, -1].sum())
    return {"mask": mask, "bbox": _mask_bbox(mask), "area": area,
            "border": edge / (4 * 128), "usable": True, "method": "trained-unet",
            "threshold": threshold, "validation_metrics": checkpoint.get("validation"),
            "checkpoint": str(_SEGMENTER_CACHE["path"])}


def segment(im: Image.Image) -> dict:
    trained = _segment_with_unet(im)
    if trained is not None and trained["usable"]:
        return trained
    s = 128
    a = np.asarray(im.resize((s, s)), dtype=np.float32)
    b = s // 10
    ring = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    dist = np.linalg.norm(a - np.median(ring, axis=0), axis=2)
    mask = dist > _otsu(dist.ravel())
    frac = float(mask.mean())
    if frac < 0.005 or frac > 0.9:  # degenerate: avoid presenting a fabricated ROI
        return {"mask": np.zeros((s, s), bool), "bbox": (0.0, 0.0, 1.0, 1.0), "area": frac,
                "border": 0.0, "usable": False, "method": "border-color-distance-otsu"}
    ys, xs = np.where(mask)
    x0, x1 = np.percentile(xs, [1, 99]) / s
    y0, y1 = np.percentile(ys, [1, 99]) / s
    edge = int(mask[0].sum() + mask[-1].sum() + mask[:, 0].sum() + mask[:, -1].sum())
    return {"mask": mask, "bbox": (float(x0), float(y0), float(x1), float(y1)), "area": frac,
            "border": edge / (4 * s), "usable": True, "method": "border-color-distance-otsu"}


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB image to CIE Lab without an optional imaging dependency."""
    srgb = np.asarray(rgb, dtype=np.float32) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float32).T
    xyz /= np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    delta = 6 / 29
    f = np.where(xyz > delta ** 3, np.cbrt(xyz), xyz / (3 * delta ** 2) + 4 / 29)
    return np.stack((116 * f[..., 1] - 16,
                     500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])), axis=-1)


def _mask_bbox(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.where(mask)
    h, w = mask.shape
    return (float(xs.min() / w), float(ys.min() / h),
            float((xs.max() + 1) / w), float((ys.max() + 1) / h))


def from_bbox(bbox, size: int = 128, image: Image.Image | None = None) -> dict:
    """Propose a color-contrast mask inside a user-drawn normalized box.

    This is an untrained visual aid. If the pixels do not separate cleanly from
    nearby skin/background, preserve and return the user-marked rectangle.
    """
    x0, y0, x1, y1 = (float(value) for value in bbox)
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("ROI coordinates must be normalized and form a non-empty box")
    left = max(0, min(size - 1, int(np.floor(x0 * size))))
    top = max(0, min(size - 1, int(np.floor(y0 * size))))
    right = max(left + 1, min(size, int(np.ceil(x1 * size))))
    bottom = max(top + 1, min(size, int(np.ceil(y1 * size))))
    box_mask = np.zeros((size, size), dtype=bool)
    box_mask[top:bottom, left:right] = True

    if image is not None:
        rgb = np.asarray(image.convert("RGB").resize((size, size)), dtype=np.uint8)
        lab = _rgb_to_lab(rgb)
        margin = max(3, int(max(right - left, bottom - top) * 0.2))
        expanded = np.zeros((size, size), dtype=bool)
        ex0, ey0 = max(0, left - margin), max(0, top - margin)
        ex1, ey1 = min(size, right + margin), min(size, bottom + margin)
        expanded[ey0:ey1, ex0:ex1] = True
        ring = expanded & ~box_mask
        if int(ring.sum()) < 16:
            ring = ~box_mask
        if int(ring.sum()) >= 16:
            background = np.median(lab[ring], axis=0)
            distances = np.linalg.norm(lab - background, axis=2)
            roi_distances = distances[box_mask]
            ring_noise = np.linalg.norm(lab[ring] - background, axis=1)
            threshold = max(_otsu(roi_distances), float(np.percentile(ring_noise, 90)) + 2.0)
            candidate = box_mask & (distances > threshold)

            # Suppress isolated color speckles while keeping larger connected
            # shapes; all operations stay within the user's selected rectangle.
            padded = np.pad(candidate, 1, constant_values=False)
            neighbors = sum(padded[1 + dy:1 + dy + size, 1 + dx:1 + dx + size]
                            for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                            if (dy, dx) != (0, 0))
            candidate = box_mask & ((candidate & (neighbors >= 2))
                                    | (~candidate & (neighbors >= 7)))
            candidate_pixels = int(candidate.sum())
            minimum_pixels = max(4, int(box_mask.sum() * 0.005))
            if minimum_pixels <= candidate_pixels <= int(box_mask.sum() * 0.90):
                selected_bbox = (x0, y0, x1, y1)
                area = float(candidate.mean())
                edge = int(candidate[0].sum() + candidate[-1].sum()
                           + candidate[:, 0].sum() + candidate[:, -1].sum())
                return {"mask": candidate, "bbox": _mask_bbox(candidate),
                        "selection_bbox": selected_bbox, "area": area,
                        "border": edge / (4 * size), "usable": True,
                        "method": "user-guided-color-contrast-otsu"}

    area = float(box_mask.mean())
    return {"mask": box_mask, "bbox": (x0, y0, x1, y1),
            "selection_bbox": (x0, y0, x1, y1), "area": area,
            "border": 0.0, "usable": True, "method": "user-drawn-rectangle"}


def describe(result: dict) -> dict:
    """Return safe-to-serialize segmentation provenance (never the pixel mask)."""
    manual = result["method"] == "user-drawn-rectangle"
    guided = result["method"] == "user-guided-color-contrast-otsu"
    trained = result["method"] == "trained-unet"
    instances = _candidate_instances(result["mask"])
    return {"method": result["method"], "trained_model": trained,
            "status": "candidate" if result["usable"] else "unusable_fallback",
            "roi_bbox_normalized": list(result["bbox"]),
            "user_selection_bbox_normalized": list(result.get("selection_bbox", result["bbox"])),
            "mask_dimensions": list(result["mask"].shape),
            "area_fraction": round(float(result["area"]), 5),
            "border_fraction": round(float(result["border"]), 5),
            "candidate_instances": instances,
            "candidate_region_count": len(instances),
            "multiple_lesion_detection": len(instances) > 1,
            "multiple_lesion_detection_validated": False,
            "instance_method": "8-connected components over candidate mask",
            "boundary_confidence": ("U-Net proposal; review visually; validation metrics are internal" if trained else
                                    "user-marked box; boundaries not segmented" if manual else
                                    "untrained color-contrast proposal; visual review required" if guided else
                                    "not calibrated"),
            "user_guided": manual or guided,
            "segmentation_threshold": result.get("threshold"),
            "validation_metrics": result.get("validation_metrics"),
            "use_for_classification": False}


def _candidate_instances(mask: np.ndarray, min_pixels: int = 8) -> list[dict]:
    """Return connected candidate components as normalized boxes.

    This separates disconnected mask regions; it does not establish that a
    component is a lesion. The output remains an unvalidated proposal.
    """
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        return []
    height, width = binary.shape
    visited = np.zeros(binary.shape, dtype=bool)
    instances = []
    for y, x in zip(*np.where(binary)):
        if visited[y, x]:
            continue
        stack = [(int(y), int(x))]
        visited[y, x] = True
        xs, ys = [], []
        while stack:
            cy, cx = stack.pop()
            xs.append(cx)
            ys.append(cy)
            for ny in range(max(0, cy - 1), min(height, cy + 2)):
                for nx in range(max(0, cx - 1), min(width, cx + 2)):
                    if binary[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        area = len(xs)
        if area < min_pixels:
            continue
        instances.append({
            "bbox_normalized": [
                round(min(xs) / width, 5), round(min(ys) / height, 5),
                round((max(xs) + 1) / width, 5), round((max(ys) + 1) / height, 5),
            ],
            "area_fraction": round(area / (width * height), 5),
            "pixels": area,
        })
    return sorted(instances, key=lambda item: item["pixels"], reverse=True)


def _boundary(mask: np.ndarray) -> np.ndarray:
    """Return a 4-connected one-pixel inner boundary for a binary mask."""
    binary = np.asarray(mask, dtype=bool)
    padded = np.pad(binary, 1, constant_values=False)
    eroded = (binary & padded[:-2, 1:-1] & padded[2:, 1:-1]
              & padded[1:-1, :-2] & padded[1:-1, 2:])
    return binary & ~eroded


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Square-neighborhood dilation used only for tolerant boundary scoring."""
    binary = np.asarray(mask, dtype=bool)
    padded = np.pad(binary, radius, constant_values=False)
    height, width = binary.shape
    output = np.zeros_like(binary)
    for y in range(2 * radius + 1):
        for x in range(2 * radius + 1):
            output |= padded[y:y + height, x:x + width]
    return output


def mask_metrics(prediction: np.ndarray, truth: np.ndarray, boundary_tolerance: int = 2) -> dict:
    """Compute pixel and boundary metrics against an expert binary mask.

    This is for patient-separated evaluation of annotated masks. It must not be
    interpreted as clinical diagnostic performance.
    """
    predicted = np.asarray(prediction, dtype=bool)
    expected = np.asarray(truth, dtype=bool)
    if predicted.ndim != 2 or expected.ndim != 2 or predicted.shape != expected.shape:
        raise ValueError("prediction and truth must be 2D masks with the same shape")
    if isinstance(boundary_tolerance, bool) or not isinstance(boundary_tolerance, int) or boundary_tolerance < 0:
        raise ValueError("boundary_tolerance must be a non-negative integer")

    tp = int(np.count_nonzero(predicted & expected))
    fp = int(np.count_nonzero(predicted & ~expected))
    fn = int(np.count_nonzero(~predicted & expected))
    tn = int(np.count_nonzero(~predicted & ~expected))
    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    specificity = tn / (tn + fp + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)

    predicted_edge, expected_edge = _boundary(predicted), _boundary(expected)
    pred_count, truth_count = int(predicted_edge.sum()), int(expected_edge.sum())
    boundary_precision = (int((predicted_edge & _dilate(expected_edge, boundary_tolerance)).sum())
                          / (pred_count + eps)) if pred_count else float(truth_count == 0)
    boundary_recall = (int((expected_edge & _dilate(predicted_edge, boundary_tolerance)).sum())
                       / (truth_count + eps)) if truth_count else float(pred_count == 0)
    boundary_f1 = (2 * boundary_precision * boundary_recall
                   / (boundary_precision + boundary_recall + eps))
    return {
        "pixel_accuracy": (tp + tn) / max(1, tp + tn + fp + fn),
        "pixel_precision": precision,
        "pixel_recall": recall,
        "pixel_specificity": specificity,
        "dice": dice,
        "iou": iou,
        "boundary_precision": boundary_precision,
        "boundary_recall": boundary_recall,
        "boundary_f1": boundary_f1,
        "true_positive_pixels": tp,
        "false_positive_pixels": fp,
        "false_negative_pixels": fn,
        "true_negative_pixels": tn,
    }


def overlay_mask(im: Image.Image, mask: np.ndarray) -> Image.Image:
    base = im.copy()
    base.thumbnail((512, 512))
    m = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize(base.size))
    arr = np.asarray(base, dtype=np.float32)
    binary = m > 127
    padded = np.pad(binary, 1, constant_values=False)
    edge = binary & (~padded[:-2, 1:-1] | ~padded[2:, 1:-1]
                     | ~padded[1:-1, :-2] | ~padded[1:-1, 2:])
    tint = arr.copy()
    tint[m > 127] = tint[m > 127] * 0.7 + np.array([0, 120, 255]) * 0.3
    tint[edge] = [255, 255, 0]
    return Image.fromarray(tint.astype(np.uint8))
