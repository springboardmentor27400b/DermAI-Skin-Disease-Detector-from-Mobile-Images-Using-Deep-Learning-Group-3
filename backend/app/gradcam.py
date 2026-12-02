
from io import BytesIO
import base64

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_pil_image

from .ai_model import DEVICE, MODEL_VERSION, load_model, transform


def generate_gradcam(image_bytes: bytes):
    with Image.open(BytesIO(image_bytes)) as img:
        image = ImageOps.exif_transpose(img).convert("RGB")

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    model, classes = load_model()
    model.eval()

    activations = []
    gradients = []

    target_layer = model.features[-1]

    def forward_hook(module, inputs, output):
        activations.append(output.detach())

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    forward_handle = target_layer.register_forward_hook(
        forward_hook
    )
    backward_handle = target_layer.register_full_backward_hook(
        backward_hook
    )

    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)

            output = model(input_tensor)
            probabilities = torch.softmax(output, dim=1)

            predicted_index = output.argmax(dim=1).item()
            score = output[0, predicted_index]

            score.backward()

        weights = gradients[0].mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations[0]).sum(dim=1, keepdim=True)

        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        heatmap = np.zeros((224, 224, 3), dtype=np.uint8)
        heatmap[:, :, 0] = (cam * 255).astype(np.uint8)
        heatmap[:, :, 1] = ((1 - cam) * 100).astype(np.uint8)

        original = image.resize((224, 224))
        original_array = np.array(original)

        overlay = (
            0.6 * original_array + 0.4 * heatmap
        ).clip(0, 255).astype(np.uint8)

        result_image = Image.fromarray(overlay)

        buffer = BytesIO()
        result_image.save(buffer, format="PNG")

        encoded_image = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        class_probs = {
            classes[i]: round(float(probabilities[0, i].item()), 6)
            for i in range(len(classes))
        }
        top_predictions = [
            {"class": cls_name, "probability": prob}
            for cls_name, prob in sorted(class_probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
        ]

        return {
            "predicted_class": classes[predicted_index],
            "confidence": round(
                float(probabilities[0, predicted_index].item()), 6
            ),
            "top_predictions": top_predictions,
            "gradcam_image": encoded_image,
            "model": "EfficientNet-B0",
            "model_version": MODEL_VERSION,
            "target_layer": "features[-1]",
        }

    finally:
        forward_handle.remove()
        backward_handle.remove()
        model.zero_grad(set_to_none=True)
