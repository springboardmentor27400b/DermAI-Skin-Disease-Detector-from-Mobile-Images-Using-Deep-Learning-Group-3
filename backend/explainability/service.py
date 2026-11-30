import base64
import io
import logging

import cv2
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


def _normalize_map(values):
    values = np.asarray(values, dtype=np.float32)
    values = np.maximum(values, 0)
    maximum = float(values.max())

    if maximum > 0:
        values = values / maximum

    return np.uint8(np.clip(values * 255, 0, 255))


def _to_data_uri(array):
    image = Image.fromarray(array.astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _create_overlay(original_image, heatmap, alpha=0.42):
    original = np.asarray(
        original_image.convert("RGB"),
        dtype=np.uint8,
    )

    resized = cv2.resize(
        heatmap,
        (original.shape[1], original.shape[0]),
        interpolation=cv2.INTER_CUBIC,
    )

    colored = cv2.applyColorMap(
        resized,
        cv2.COLORMAP_JET,
    )
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(
        original,
        1.0 - alpha,
        colored,
        alpha,
        0,
    )

    return overlay


def generate_explanations(
    model,
    input_tensor,
    original_image,
    class_index,
):
    """
    Generate ResNet18 Grad-CAM, Grad-CAM++ and input saliency.

    These visualizations indicate model sensitivity, not clinical
    correctness or proof that a lesion has been diagnosed.
    """

    if not hasattr(model, "layer4"):
        raise ValueError(
            "Grad-CAM currently supports the DermAI ResNet18 classifier."
        )

    target_layer = model.layer4[-1]
    captured = {}

    def capture_activation(_module, _inputs, output):
        captured["activation"] = output

    hook = target_layer.register_forward_hook(capture_activation)

    try:
        model.eval()

        with torch.enable_grad():
            image_tensor = (
                input_tensor.detach()
                .clone()
                .requires_grad_(True)
            )

            logits = model(image_tensor)
            activations = captured.get("activation")

            if activations is None:
                raise RuntimeError(
                    "Could not capture ResNet18 feature activations."
                )

            score = logits[0, int(class_index)]

            gradients, input_gradients = torch.autograd.grad(
                score,
                (activations, image_tensor),
                retain_graph=False,
                create_graph=False,
            )

            # Grad-CAM
            weights = gradients.mean(
                dim=(2, 3),
                keepdim=True,
            )
            grad_cam = torch.relu(
                (weights * activations).sum(dim=1)
            )[0]

            # Grad-CAM++
            gradients_squared = gradients.pow(2)
            gradients_cubed = gradients.pow(3)

            activation_sum = activations.sum(
                dim=(2, 3),
                keepdim=True,
            )

            denominator = (
                2.0 * gradients_squared
                + activation_sum * gradients_cubed
            )

            alpha = gradients_squared / (
                denominator + 1e-8
            )

            alpha = torch.where(
                gradients != 0,
                alpha,
                torch.zeros_like(alpha),
            )

            positive_weights = (
                alpha * torch.relu(gradients)
            ).sum(dim=(2, 3), keepdim=True)

            grad_cam_pp = torch.relu(
                (positive_weights * activations).sum(dim=1)
            )[0]

            # Input-gradient saliency
            saliency = input_gradients.abs().max(dim=1)[0][0]

            grad_cam_array = _normalize_map(
                grad_cam.detach().cpu().numpy()
            )
            grad_cam_pp_array = _normalize_map(
                grad_cam_pp.detach().cpu().numpy()
            )
            saliency_array = _normalize_map(
                saliency.detach().cpu().numpy()
            )

        return {
            "status": "success",
            "method": "resnet18_layer4",
            "grad_cam": _to_data_uri(
                _create_overlay(original_image, grad_cam_array)
            ),
            "grad_cam_pp": _to_data_uri(
                _create_overlay(original_image, grad_cam_pp_array)
            ),
            "saliency_map": _to_data_uri(
                _create_overlay(original_image, saliency_array)
            ),
            "supported_methods": [
                "Grad-CAM",
                "Grad-CAM++",
                "Input-gradient saliency",
            ],
            "disclaimer": (
                "These visualizations show image regions influencing "
                "the model output. They do not establish clinical "
                "correctness or constitute a medical diagnosis."
            ),
        }

    finally:
        hook.remove()
