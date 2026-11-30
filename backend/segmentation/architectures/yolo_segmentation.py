from pathlib import Path

from ultralytics import YOLO


DEFAULT_MODEL = "yolo11n-seg.pt"


def build_yolo_segmentation(
    model_path=DEFAULT_MODEL,
    device="cpu",
):
    """
    Build a YOLO segmentation model for skin lesion segmentation.

    Args:
        model_path: YOLO segmentation weights or model configuration.
        device: Execution device, normally "cpu" for this project.

    Returns:
        An Ultralytics YOLO model instance.
    """
    if not isinstance(model_path, (str, Path)) or not str(model_path).strip():
        raise ValueError("model_path must be a non-empty path or model name.")

    if device not in ("cpu", "cuda"):
        raise ValueError("device must be either 'cpu' or 'cuda'.")

    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

    return YOLO(str(model_path))


def predict_lesion_segmentation(
    model,
    image,
    confidence=0.25,
    device="cpu",
):
    """
    Predict lesion masks and bounding boxes for an input image.

    Note:
        Useful predictions require trained or suitable pretrained weights.
    """
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1.")

    if model is None:
        raise ValueError("A YOLO model instance is required.")

    results = model.predict(
        source=image,
        conf=confidence,
        device=device,
        verbose=False,
    )

    return results
