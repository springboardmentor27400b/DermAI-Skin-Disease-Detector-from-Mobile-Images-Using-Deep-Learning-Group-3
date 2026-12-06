"""Shared checkpoint loader and deterministic image classifier."""

from __future__ import annotations

import pickle
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image, ImageEnhance

try:
    from backend.ml.models import SUPPORTED_ARCHITECTURES, create_classifier
    from backend.ml.provenance import EXPECTED_CLASSES, validate_checkpoint_provenance
    from backend.ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE, build_tensor_transform, prepare_pil_image
except ModuleNotFoundError:
    from ml.models import SUPPORTED_ARCHITECTURES, create_classifier
    from ml.provenance import EXPECTED_CLASSES, validate_checkpoint_provenance
    from ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE, build_tensor_transform, prepare_pil_image


def load_classifier(checkpoint_path: Path, device: str | None = None):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found at {checkpoint_path}. Train a model first with backend.ml.train."
        )
    # Production and verification inference stay on CPU by default. GPU use must
    # be explicit at the call site so a capable workstation never opts in by
    # accident.
    selected_device = torch.device(device or "cpu")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=selected_device, weights_only=True)
    except (OSError, RuntimeError, ValueError, pickle.UnpicklingError):
        raise ValueError("Checkpoint is corrupt or is not a safe state-dict file.") from None
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a state-dict object.")
    validate_checkpoint_provenance(checkpoint)
    architecture = checkpoint.get("architecture")
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError("Unsupported model architecture in checkpoint")
    if checkpoint.get("input_size") != INPUT_SIZE:
        raise ValueError("Checkpoint preprocessing size is incompatible with this inference pipeline")
    if tuple(checkpoint.get("mean", ())) != IMAGENET_MEAN or tuple(checkpoint.get("std", ())) != IMAGENET_STD:
        raise ValueError("Checkpoint normalization is incompatible with this inference pipeline")
    classes = checkpoint.get("classes")
    if not isinstance(classes, list) or tuple(classes) != EXPECTED_CLASSES:
        raise ValueError("Checkpoint class list does not match the frozen Phase A dataset labels")
    class_to_idx = checkpoint.get("class_to_idx")
    expected_mapping = {label: index for index, label in enumerate(classes)}
    if class_to_idx != expected_mapping:
        raise ValueError("Checkpoint class mapping does not match its ordered class list")
    model = create_classifier(architecture, len(classes), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(selected_device).eval()
    preprocess = build_tensor_transform(training=False)
    return model, classes, selected_device, preprocess, checkpoint


def predict_image_bytes(image_bytes: bytes, loaded_model, top_n: int = 3) -> dict:
    model, classes, device, preprocess, checkpoint = loaded_model
    with Image.open(BytesIO(image_bytes)) as source:
        canvas = prepare_pil_image(source)
    tensor = preprocess(canvas).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, len(classes)):
            raise ValueError("Classifier output shape does not match the configured class mapping.")
        if not torch.isfinite(logits).all():
            raise ValueError("Classifier returned non-finite prediction scores.")
        probabilities = torch.softmax(logits, dim=1)[0]
        if (
            not torch.isfinite(probabilities).all()
            or torch.any(probabilities < 0)
            or not torch.isclose(probabilities.sum(), torch.tensor(1.0, device=probabilities.device), atol=1e-6)
        ):
            raise ValueError("Classifier returned invalid prediction probabilities.")
    count = min(max(1, top_n), len(classes))
    values, indices = torch.topk(probabilities, count)
    top = [
        {"class": classes[int(index)], "probability": float(value), "score_percent": float(value) * 100}
        for value, index in zip(values.cpu(), indices.cpu())
    ]
    return {
        "predicted_class": top[0]["class"],
        "score": top[0]["probability"],
        "top_predictions": top,
        "model_name": str(checkpoint.get("architecture", "unknown")),
        "model_version": str(checkpoint.get("model_version", checkpoint.get("architecture", "unknown"))),
        "warning": "Experimental research output. Softmax scores are uncalibrated and are not a medical diagnosis.",
        "risk_assessment": {
            "status": "unavailable",
            "category": None,
            "reason": "The dataset has no validated severity or clinical risk labels.",
        },
        "recommendation": "For a concerning or changing skin lesion, seek evaluation from a qualified healthcare professional.",
    }


def grad_cam_image_bytes(image_bytes: bytes, loaded_model) -> tuple[bytes, str]:
    """Return a Grad-CAM overlay for the predicted class and its class label.

    The overlay visualizes model activation and is not a lesion boundary,
    segmentation, or evidence that highlighted pixels caused the prediction.
    """
    model, classes, device, preprocess, _checkpoint = loaded_model
    with Image.open(BytesIO(image_bytes)) as source:
        canvas = prepare_pil_image(source)
    tensor = preprocess(canvas).unsqueeze(0).to(device)

    target_layer = next(
        (module for module in reversed(list(model.modules())) if isinstance(module, torch.nn.Conv2d)),
        None,
    )
    if target_layer is None:
        raise RuntimeError("No convolutional layer is available for Grad-CAM")

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    forward_handle = target_layer.register_forward_hook(
        lambda _module, _inputs, output: activations.append(output)
    )
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            logits = model(tensor)
            if not activations:
                raise RuntimeError("Grad-CAM target layer did not run during inference")
            class_index = int(logits.argmax(dim=1).item())
            activations[0].register_hook(lambda gradient: gradients.append(gradient))
            logits[0, class_index].backward()
    finally:
        forward_handle.remove()

    if not activations or not gradients:
        raise RuntimeError("Grad-CAM activations could not be computed")
    activation = activations[0].detach()
    gradient = gradients[0].detach()
    if activation.ndim != 4 or gradient.shape != activation.shape:
        raise RuntimeError("Grad-CAM target layer returned invalid activations or gradients")
    if not torch.isfinite(activation).all() or not torch.isfinite(gradient).all():
        raise RuntimeError("Grad-CAM target layer returned non-finite activations or gradients")
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    heatmap = torch.relu((weights * activation).sum(dim=1, keepdim=True))[0, 0]
    heatmap = heatmap / heatmap.max().clamp_min(1e-8)
    heatmap_image = Image.fromarray((heatmap.cpu().numpy() * 255).astype("uint8"), mode="L")
    heatmap_image = heatmap_image.resize(canvas.size, Image.Resampling.BILINEAR)

    # Use a restrained blue overlay to match the UI. The activation remains
    # a qualitative explanation of model behavior, not lesion localization.
    blue = Image.new("RGB", canvas.size, (37, 99, 235))
    alpha = ImageEnhance.Brightness(heatmap_image).enhance(0.42)
    overlay = Image.composite(blue, canvas, alpha)
    result = Image.blend(canvas, overlay, 0.55)
    output = BytesIO()
    result.save(output, format="PNG")
    return output.getvalue(), classes[class_index]
