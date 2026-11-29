from pathlib import Path
import base64
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

from predict import load_model, image_transform, DEVICE


EXPLAINABILITY_METHOD = "Gradient-weighted Class Activation Mapping (Grad-CAM)"
GRADCAM_PLUS_PLUS_METHOD = "Grad-CAM++ (with non-negative curvature stabilization)"
SALIENCY_MAP_METHOD = "Vanilla Saliency (Input Gradient)"
ATTENTION_MAP_METHOD = "CBAM In-Network Spatial Attention Heatmap"

EXPLAINABILITY_DISCLAIMER = (
    "Experimental AI attention and visual explanation only. "
    "Attribution heatmaps highlight image regions that contributed most strongly to the neural network's "
    "classification score. It is NOT a verified clinical lesion boundary, histological "
    "segmentation mask, or proof of diagnostic correctness."
)

ATTENTION_MAP_DISCLAIMER = (
    "Experimental deep visual attention only. This spatial attention map highlights image "
    "regions modulated by the in-network CBAM module. It does NOT constitute verified histological margins, "
    "pathological lesion boundaries, or proof of clinical diagnostic correctness."
)


def _load_image_as_rgb_and_tensor(
    image_input: Union[str, Path, Image.Image, np.ndarray]
) -> Tuple[np.ndarray, torch.Tensor, int, int]:
    """
    Standardize image inputs into an RGB NumPy array and a normalized PyTorch tensor.
    Returns: (rgb_array, tensor, width, height)
    """
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            orig_w, orig_h = pil_img.size
            tensor = image_transform(pil_img).unsqueeze(0).to(DEVICE)
            arr = np.array(pil_img)
    elif isinstance(image_input, Image.Image):
        pil_img = ImageOps.exif_transpose(image_input).convert("RGB")
        orig_w, orig_h = pil_img.size
        tensor = image_transform(pil_img).unsqueeze(0).to(DEVICE)
        arr = np.array(pil_img)
    elif isinstance(image_input, np.ndarray):
        if image_input.ndim != 3 or image_input.shape[2] != 3:
            raise ValueError("Input array must be a 3-channel RGB image.")
        arr = image_input.copy()
        orig_h, orig_w = arr.shape[:2]
        pil_img = Image.fromarray(arr)
        tensor = image_transform(pil_img).unsqueeze(0).to(DEVICE)
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    return arr, tensor, orig_w, orig_h


def _calculate_attention_bbox(
    resized_cam: np.ndarray,
    orig_w: int,
    orig_h: int,
    attention_threshold: float = 0.50,
) -> Optional[Dict[str, Any]]:
    """Extract bounding box enclosing regions above the attention threshold."""
    if not (0.0 <= attention_threshold <= 1.0):
        attention_threshold = 0.50

    attention_mask = (resized_cam >= attention_threshold).astype(np.uint8) * 255
    att_contours, _ = cv2.findContours(attention_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not att_contours:
        return None

    all_pts = np.vstack(att_contours)
    ax, ay, aw, ah = cv2.boundingRect(all_pts)
    ax = max(0, min(orig_w - 1, int(ax)))
    ay = max(0, min(orig_h - 1, int(ay)))
    aw = max(1, min(orig_w - ax, int(aw)))
    ah = max(1, min(orig_h - ay, int(ah)))

    return {
        "x": ax,
        "y": ay,
        "width": aw,
        "height": ah,
        "normalized": {
            "x": round(ax / float(orig_w), 4),
            "y": round(ay / float(orig_h), 4),
            "width": round(aw / float(orig_w), 4),
            "height": round(ah / float(orig_h), 4),
        },
    }


def _colorize_and_blend_heatmap(
    norm_cam: np.ndarray,
    rgb_image: np.ndarray,
    orig_w: int,
    orig_h: int,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Upsample normalized heatmap, colorize with colormap, blend with original image,
    and return (overlay_base64, raw_heatmap_base64).
    """
    resized_cam = cv2.resize(norm_cam, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    uint8_heatmap = np.uint8(np.clip(255.0 * resized_cam, 0, 255))

    colored_bgr = cv2.applyColorMap(uint8_heatmap, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    blend_alpha = float(np.clip(alpha, 0.0, 1.0))
    blended_rgb = np.clip(
        (1.0 - blend_alpha) * rgb_image.astype(np.float32) + blend_alpha * colored_rgb.astype(np.float32),
        0,
        255
    ).astype(np.uint8)

    blended_bgr = cv2.cvtColor(blended_rgb, cv2.COLOR_RGB2BGR)
    ok_overlay, buf_overlay = cv2.imencode(".jpg", blended_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    overlay_base64 = f"data:image/jpeg;base64,{base64.b64encode(buf_overlay).decode('utf-8')}" if ok_overlay else None

    ok_raw, buf_raw = cv2.imencode(".jpg", colored_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    raw_heatmap_base64 = f"data:image/jpeg;base64,{base64.b64encode(buf_raw).decode('utf-8')}" if ok_raw else None

    return overlay_base64, raw_heatmap_base64


def _extract_normalized_probabilities(
    probabilities: torch.Tensor,
    idx_to_class: Dict[int, str],
) -> Dict[str, float]:
    """
    Extract a 6-class percentage probability dictionary summing to approximately 100.0%
    within the strict tolerance of validate_probability_distribution().
    """
    raw_percentages = [float(probabilities[i].item()) * 100.0 for i in range(len(idx_to_class))]
    class_probabilities = {
        idx_to_class[i]: round(raw_percentages[i], 2)
        for i in range(len(idx_to_class))
    }
    diff = round(100.0 - sum(class_probabilities.values()), 2)
    if abs(diff) > 0.0:
        top_cls = max(class_probabilities, key=class_probabilities.get)
        class_probabilities[top_cls] = round(class_probabilities[top_cls] + diff, 2)
    return class_probabilities


class GradCAMExplainer:
    """
    Grad-CAM implementation for DermAI convolutional models.
    Supports dynamic target-layer selection via model_factory.
    Computes feature-attribution heatmaps using forward activations and
    autograd gradients corresponding to a specific target class.
    Preserves model parameter gradients using functional autograd.
    """

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        target_layer: Optional[nn.Module] = None,
        arch: Optional[str] = None,
    ):
        if model is None:
            self.model, self.idx_to_class = load_model()
        else:
            self.model = model
            self.model.to(DEVICE)
            self.model.eval()
            self.idx_to_class = {
                0: "ACK", 1: "BCC", 2: "MEL", 3: "NEV", 4: "SCC", 5: "SEK"
            }

        if target_layer is not None:
            self.target_layer = target_layer
        else:
            from model_factory import get_target_gradcam_layer
            determined_arch = arch or getattr(self.model, "arch_name", None)
            self.target_layer = get_target_gradcam_layer(self.model, arch=determined_arch)

        # Determine target layer display name
        found_name = None
        for n, mod in self.model.named_modules():
            if mod is self.target_layer:
                found_name = n
                break
        self.target_layer_name = (
            found_name
            or getattr(self.target_layer, "_name", None)
            or type(self.target_layer).__name__
        )

        self.class_to_idx = {name: idx for idx, name in self.idx_to_class.items()}

    def explain(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        target_class: Optional[str] = None,
        alpha: float = 0.45,
        colormap: int = cv2.COLORMAP_JET,
        attention_threshold: float = 0.50,
    ) -> Dict[str, Any]:
        """
        Generate a standard Grad-CAM explanation heatmap and visual overlay.
        """
        rgb_image, tensor, orig_w, orig_h = _load_image_as_rgb_and_tensor(image_input)

        activations: List[torch.Tensor] = []

        def forward_hook(_module, _inputs, output):
            activations.append(output)

        hook_f = self.target_layer.register_forward_hook(forward_hook)

        # Clone input tensor with gradient tracking to enable intermediate graph flow
        input_tensor = tensor.clone().detach().requires_grad_(True)

        try:
            with torch.enable_grad():
                outputs = self.model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]
                class_probabilities = _extract_normalized_probabilities(probabilities, self.idx_to_class)

                pred_index = int(probabilities.argmax().item())
                pred_class = self.idx_to_class.get(pred_index, "UNKNOWN")
                confidence = float(probabilities[pred_index].item()) * 100.0

                if target_class is not None:
                    norm_target = str(target_class).strip().upper()
                    if norm_target not in self.class_to_idx:
                        raise ValueError(
                            f"Target class '{target_class}' not recognized. Must be one of {list(self.class_to_idx.keys())}."
                        )
                    target_index = self.class_to_idx[norm_target]
                    target_class_name = norm_target
                else:
                    target_index = pred_index
                    target_class_name = pred_class

                target_prob = float(probabilities[target_index].item()) * 100.0
                target_score = outputs[0, target_index]

                if not activations:
                    raise RuntimeError("Target layer forward hook failed to capture feature activations.")

                act = activations[0]

                # Functional autograd to compute gradient w.r.t intermediate activations ONLY
                grads = torch.autograd.grad(
                    outputs=target_score,
                    inputs=act,
                    retain_graph=False,
                    create_graph=False,
                    only_inputs=True,
                )
                grad = grads[0]

        finally:
            hook_f.remove()
            input_tensor.requires_grad_(False)

        # Promote reduced precision tensors to float32
        act_f32 = act.to(dtype=torch.float32)
        grad_f32 = grad.to(dtype=torch.float32)

        # Finite tensor validation
        if not torch.all(torch.isfinite(act_f32)):
            raise FloatingPointError("Target layer forward activations contain non-finite values (NaN or Inf).")
        if not torch.all(torch.isfinite(grad_f32)):
            raise FloatingPointError("Gradients with respect to target activations contain non-finite values (NaN or Inf).")

        # Global average pooling of gradients: shape (1, C, 1, 1)
        weights = grad_f32.mean(dim=(2, 3), keepdim=True)

        # Weighted combination of forward feature activation maps: shape (1, 1, H, W)
        cam_tensor = (weights * act_f32).sum(dim=1, keepdim=True)
        cam_tensor = torch.relu(cam_tensor).squeeze()

        if not torch.all(torch.isfinite(cam_tensor)):
            raise FloatingPointError("Grad-CAM raw activation combination contains non-finite values (NaN or Inf).")

        cam = cam_tensor.detach().cpu().numpy().astype(np.float32)
        cam_max = float(cam.max())
        cam_min = float(cam.min())
        val_range = cam_max - cam_min

        msg = None
        if val_range < 1e-8 or cam_max <= 0.0:
            norm_cam = np.zeros_like(cam)
            attention_bbox = None
            msg = "No focal positive attribution detected."
        else:
            norm_cam = (cam - cam_min) / val_range
            resized_for_bbox = cv2.resize(norm_cam, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            attention_bbox = _calculate_attention_bbox(resized_for_bbox, orig_w, orig_h, attention_threshold)

        if not np.all(np.isfinite(norm_cam)):
            raise FloatingPointError("Grad-CAM normalized heatmap contains non-finite values (NaN or Inf).")

        overlay_base64, raw_heatmap_base64 = _colorize_and_blend_heatmap(
            norm_cam, rgb_image, orig_w, orig_h, alpha=alpha, colormap=colormap
        )

        return {
            "status": "success",
            "method": EXPLAINABILITY_METHOD,
            "layer_name": self.target_layer_name,
            "predicted_class": pred_class,
            "confidence": round(confidence, 2),
            "target_class": target_class_name,
            "target_class_probability": round(target_prob, 2),
            "attribution_type": "class_specific",
            "probabilities": class_probabilities,
            "heatmap_dimensions": {"width": orig_w, "height": orig_h},
            "attention_bounding_box": attention_bbox,
            "overlay_image_base64": overlay_base64,
            "raw_heatmap_base64": raw_heatmap_base64,
            "disclaimer": EXPLAINABILITY_DISCLAIMER,
            "message": msg,
        }


class GradCAMPlusPlusExplainer:
    """
    Grad-CAM++ implementation for DermAI convolutional models with non-negative
    curvature stabilization.

    Reference:
        Chattopadhyay, A., Sarkar, A., Howlader, P., & Balasubramanian, V. N. (2018).
        Grad-CAM++: Generalized Gradient-based Visual Explanations for Deep Convolutional Networks.
        IEEE Winter Conference on Applications of Computer Vision (WACV), pp. 839-847.

    Stabilization Policy:
        Canonical Grad-CAM++ derives spatial weights alpha_ab = g^2 / (2*g^2 + sum(A*g^3)).
        Where the denominator is non-positive (D <= tau) or singular, the local curvature
        assumption is violated; alpha is set to 0.0 using a scale-aware threshold tau_k
        derived from machine epsilon and the channel's dynamic range.
    """

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        target_layer: Optional[nn.Module] = None,
        arch: Optional[str] = None,
    ):
        if model is None:
            self.model, self.idx_to_class = load_model()
        else:
            self.model = model
            self.model.to(DEVICE)
            self.model.eval()
            self.idx_to_class = {
                0: "ACK", 1: "BCC", 2: "MEL", 3: "NEV", 4: "SCC", 5: "SEK"
            }

        if target_layer is not None:
            self.target_layer = target_layer
        else:
            from model_factory import get_target_gradcam_layer
            determined_arch = arch or getattr(self.model, "arch_name", None)
            self.target_layer = get_target_gradcam_layer(self.model, arch=determined_arch)

        # Determine target layer display name
        found_name = None
        for n, mod in self.model.named_modules():
            if mod is self.target_layer:
                found_name = n
                break
        self.target_layer_name = (
            found_name
            or getattr(self.target_layer, "_name", None)
            or type(self.target_layer).__name__
        )

        self.class_to_idx = {name: idx for idx, name in self.idx_to_class.items()}

    def explain(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        target_class: Optional[str] = None,
        alpha: float = 0.45,
        colormap: int = cv2.COLORMAP_JET,
        attention_threshold: float = 0.50,
    ) -> Dict[str, Any]:
        """
        Generate a Grad-CAM++ explanation heatmap and visual overlay.
        """
        rgb_image, tensor, orig_w, orig_h = _load_image_as_rgb_and_tensor(image_input)

        activations: List[torch.Tensor] = []

        def forward_hook(_module, _inputs, output):
            activations.append(output)

        hook_f = self.target_layer.register_forward_hook(forward_hook)
        input_tensor = tensor.clone().detach().requires_grad_(True)

        try:
            with torch.enable_grad():
                outputs = self.model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]
                class_probabilities = _extract_normalized_probabilities(probabilities, self.idx_to_class)

                pred_index = int(probabilities.argmax().item())
                pred_class = self.idx_to_class.get(pred_index, "UNKNOWN")
                confidence = float(probabilities[pred_index].item()) * 100.0

                if target_class is not None:
                    norm_target = str(target_class).strip().upper()
                    if norm_target not in self.class_to_idx:
                        raise ValueError(
                            f"Target class '{target_class}' not recognized. Must be one of {list(self.class_to_idx.keys())}."
                        )
                    target_index = self.class_to_idx[norm_target]
                    target_class_name = norm_target
                else:
                    target_index = pred_index
                    target_class_name = pred_class

                target_prob = float(probabilities[target_index].item()) * 100.0
                target_score = outputs[0, target_index]

                if not activations:
                    raise RuntimeError("Target layer forward hook failed to capture feature activations.")

                act = activations[0]

                grads = torch.autograd.grad(
                    outputs=target_score,
                    inputs=act,
                    retain_graph=False,
                    create_graph=False,
                    only_inputs=True,
                )
                grad = grads[0]

        finally:
            hook_f.remove()
            input_tensor.requires_grad_(False)

        # Promote reduced precision tensors to float32
        act_f32 = act.to(dtype=torch.float32)
        grad_f32 = grad.to(dtype=torch.float32)

        # 1. Finite validation for activations and gradients
        if not torch.all(torch.isfinite(act_f32)):
            raise FloatingPointError("Target layer forward activations contain non-finite values (NaN or Inf).")
        if not torch.all(torch.isfinite(grad_f32)):
            raise FloatingPointError("Gradients with respect to target activations contain non-finite values (NaN or Inf).")

        # 2. Higher-order gradient terms
        grad_2 = grad_f32.pow(2)
        grad_3 = grad_2 * grad_f32

        # Sum over spatial dimensions (H, W): shape (1, C, 1, 1)
        sum_act_grad3 = (act_f32 * grad_3).sum(dim=(2, 3), keepdim=True)

        # Denominator tensor: shape (1, C, H, W)
        denom = 2.0 * grad_2 + sum_act_grad3

        if not torch.all(torch.isfinite(denom)):
            raise FloatingPointError("Grad-CAM++ higher-order denominator contains non-finite values (NaN or Inf).")

        # 3. Scale-aware per-channel threshold policy
        eps_machine = torch.finfo(grad_f32.dtype).eps
        tiny_machine = torch.finfo(grad_f32.dtype).tiny
        sigma_k = (2.0 * grad_2 + sum_act_grad3.abs()).amax(dim=(2, 3), keepdim=True)
        tau = torch.clamp(eps_machine * sigma_k, min=tiny_machine)

        # 4. Non-negative curvature stabilization policy:
        # Spatial weighting alpha is computed strictly where grad > 0 AND denom > tau
        valid_mask = (grad_f32 > 0.0) & (denom > tau)

        alpha_weights = torch.zeros_like(grad_f32)
        alpha_weights[valid_mask] = grad_2[valid_mask] / denom[valid_mask]

        # 5. Channel-wise weights: shape (1, C, 1, 1)
        weights = (alpha_weights * torch.relu(grad_f32)).sum(dim=(2, 3), keepdim=True)

        # 6. Linear combination of forward feature activation maps: shape (1, 1, H, W)
        cam_tensor = (weights * act_f32).sum(dim=1, keepdim=True)
        cam_tensor = torch.relu(cam_tensor).squeeze()

        if not torch.all(torch.isfinite(cam_tensor)):
            raise FloatingPointError("Grad-CAM++ raw activation combination contains non-finite values (NaN or Inf).")

        cam = cam_tensor.detach().cpu().numpy().astype(np.float32)
        cam_max = float(cam.max())
        cam_min = float(cam.min())
        val_range = cam_max - cam_min

        msg = None
        if val_range < 1e-8 or cam_max <= 0.0:
            norm_cam = np.zeros_like(cam)
            attention_bbox = None
            msg = "No focal positive attribution detected."
        else:
            norm_cam = (cam - cam_min) / val_range
            resized_for_bbox = cv2.resize(norm_cam, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            attention_bbox = _calculate_attention_bbox(resized_for_bbox, orig_w, orig_h, attention_threshold)

        if not np.all(np.isfinite(norm_cam)):
            raise FloatingPointError("Grad-CAM++ normalized heatmap contains non-finite values (NaN or Inf).")

        overlay_base64, raw_heatmap_base64 = _colorize_and_blend_heatmap(
            norm_cam, rgb_image, orig_w, orig_h, alpha=alpha, colormap=colormap
        )

        return {
            "status": "success",
            "method": GRADCAM_PLUS_PLUS_METHOD,
            "layer_name": self.target_layer_name,
            "predicted_class": pred_class,
            "confidence": round(confidence, 2),
            "target_class": target_class_name,
            "target_class_probability": round(target_prob, 2),
            "attribution_type": "class_specific",
            "probabilities": class_probabilities,
            "heatmap_dimensions": {"width": orig_w, "height": orig_h},
            "attention_bounding_box": attention_bbox,
            "overlay_image_base64": overlay_base64,
            "raw_heatmap_base64": raw_heatmap_base64,
            "disclaimer": EXPLAINABILITY_DISCLAIMER,
            "message": msg,
        }


class SaliencyMapExplainer:
    """
    Vanilla Saliency Map Explainer (Simonyan et al., 2013).
    Computes direct gradients of the target class score with respect to input pixels.
    Uses input-only autograd tracking (only_inputs=True), ensuring zero parameter
    modification and zero parameter gradient accumulation.
    """

    def __init__(self, model: Optional[nn.Module] = None):
        if model is None:
            self.model, self.idx_to_class = load_model()
        else:
            self.model = model
            self.model.to(DEVICE)
            self.model.eval()
            self.idx_to_class = {
                0: "ACK", 1: "BCC", 2: "MEL", 3: "NEV", 4: "SCC", 5: "SEK"
            }

        self.class_to_idx = {name: idx for idx, name in self.idx_to_class.items()}

    def explain(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        target_class: Optional[str] = None,
        alpha: float = 0.45,
        colormap: int = cv2.COLORMAP_JET,
        attention_threshold: float = 0.50,
    ) -> Dict[str, Any]:
        """
        Generate a Vanilla Saliency explanation map and visual overlay.
        """
        rgb_image, tensor, orig_w, orig_h = _load_image_as_rgb_and_tensor(image_input)

        # Clone input tensor and enable gradient tracking on input ONLY
        input_tensor = tensor.clone().detach().requires_grad_(True)

        try:
            with torch.enable_grad():
                outputs = self.model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]
                class_probabilities = _extract_normalized_probabilities(probabilities, self.idx_to_class)

                pred_index = int(probabilities.argmax().item())
                pred_class = self.idx_to_class.get(pred_index, "UNKNOWN")
                confidence = float(probabilities[pred_index].item()) * 100.0

                if target_class is not None:
                    norm_target = str(target_class).strip().upper()
                    if norm_target not in self.class_to_idx:
                        raise ValueError(
                            f"Target class '{target_class}' not recognized. Must be one of {list(self.class_to_idx.keys())}."
                        )
                    target_index = self.class_to_idx[norm_target]
                    target_class_name = norm_target
                else:
                    target_index = pred_index
                    target_class_name = pred_class

                target_prob = float(probabilities[target_index].item()) * 100.0
                target_score = outputs[0, target_index]

                grads = torch.autograd.grad(
                    outputs=target_score,
                    inputs=input_tensor,
                    retain_graph=False,
                    create_graph=False,
                    only_inputs=True,
                )
                input_grad = grads[0].detach()

        finally:
            input_tensor.requires_grad_(False)

        # Validate finite gradients
        if not torch.all(torch.isfinite(input_grad)):
            raise FloatingPointError("Saliency input-pixel gradients contain non-finite values (NaN or Inf).")

        # Maximum absolute value across RGB color channels (Simonyan et al., 2013)
        saliency_tensor = input_grad.abs().squeeze(0).max(dim=0)[0]

        if not torch.all(torch.isfinite(saliency_tensor)):
            raise FloatingPointError("Saliency channel aggregation contains non-finite values (NaN or Inf).")

        saliency = saliency_tensor.cpu().numpy().astype(np.float32)
        s_max = float(saliency.max())
        s_min = float(saliency.min())
        val_range = s_max - s_min

        msg = None
        if val_range < 1e-8 or s_max <= 0.0:
            norm_saliency = np.zeros_like(saliency)
            attention_bbox = None
            msg = "No focal positive attribution detected."
        else:
            norm_saliency = (saliency - s_min) / val_range
            resized_for_bbox = cv2.resize(norm_saliency, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            attention_bbox = _calculate_attention_bbox(resized_for_bbox, orig_w, orig_h, attention_threshold)

        if not np.all(np.isfinite(norm_saliency)):
            raise FloatingPointError("Saliency normalized map contains non-finite values (NaN or Inf).")

        overlay_base64, raw_heatmap_base64 = _colorize_and_blend_heatmap(
            norm_saliency, rgb_image, orig_w, orig_h, alpha=alpha, colormap=colormap
        )

        return {
            "status": "success",
            "method": SALIENCY_MAP_METHOD,
            "layer_name": "input_image_pixels",
            "predicted_class": pred_class,
            "confidence": round(confidence, 2),
            "target_class": target_class_name,
            "target_class_probability": round(target_prob, 2),
            "attribution_type": "class_specific",
            "probabilities": class_probabilities,
            "heatmap_dimensions": {"width": orig_w, "height": orig_h},
            "attention_bounding_box": attention_bbox,
            "overlay_image_base64": overlay_base64,
            "raw_heatmap_base64": raw_heatmap_base64,
            "disclaimer": EXPLAINABILITY_DISCLAIMER,
            "message": msg,
        }


# Singleton explainer instance for shared in-process reuse
_global_explainer: Optional[GradCAMExplainer] = None


def get_explainer() -> GradCAMExplainer:
    global _global_explainer
    if _global_explainer is None:
        _global_explainer = GradCAMExplainer()
    return _global_explainer


def explain_skin_image(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    target_class: Optional[str] = None,
    alpha: float = 0.45,
) -> Dict[str, Any]:
    """Convenience functional wrapper around the GradCAMExplainer singleton (backward-compatible)."""
    explainer = get_explainer()
    return explainer.explain(image_input, target_class=target_class, alpha=alpha)


# -----------------------------------------------------------------------------
# Module 7 Phase 7.5D: CBAM In-Network Spatial Attention Map Explainer
# -----------------------------------------------------------------------------


class CBAMAttentionExplainer:
    """
    In-Network Spatial Attention Map Visualizer for CBAM-augmented architectures.
    Directly extracts the feed-forward spatial attention tensor M_s in [0, 1],
    upsamples to native image dimensions, and renders color-mapped visual overlays.
    """

    def __init__(self, model: Optional[nn.Module] = None):
        if model is None:
            from model_factory import create_model
            self.model = create_model("resnet18_cbam", num_classes=6, pretrained=False)
        else:
            self.model = model

        self.model.to(DEVICE)
        self.model.eval()
        self.idx_to_class = {
            0: "ACK", 1: "BCC", 2: "MEL", 3: "NEV", 4: "SCC", 5: "SEK"
        }

    def explain(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        blend_alpha: float = 0.45,
        colormap: int = cv2.COLORMAP_JET,
        attention_threshold: float = 0.50,
    ) -> Dict[str, Any]:
        """
        Extract the 2D spatial attention map from CBAM, upsample to original image
        resolution, and generate an RGB visual overlay.
        """
        rgb_image, tensor, orig_w, orig_h = _load_image_as_rgb_and_tensor(image_input)

        with torch.inference_mode():
            if hasattr(self.model, "get_spatial_attention_map"):
                spat_map_tensor = self.model.get_spatial_attention_map(tensor)
            elif hasattr(self.model, "cbam"):
                layer4_out = self.model.layer4(tensor) if hasattr(self.model, "layer4") else tensor
                _, spat_map_tensor = self.model.cbam.get_attention_maps(layer4_out)
            else:
                raise TypeError("Model must have 'get_spatial_attention_map' or 'cbam' attribute.")

            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            class_probabilities = _extract_normalized_probabilities(probs, self.idx_to_class)
            pred_idx = int(probs.argmax().item())
            confidence = float(probs[pred_idx].item()) * 100.0

        if not torch.all(torch.isfinite(spat_map_tensor)):
            raise FloatingPointError("CBAM spatial attention map contains non-finite values (NaN or Inf).")

        spat_map_np = spat_map_tensor[0, 0].cpu().numpy().astype(np.float32)
        map_min, map_max = float(spat_map_np.min()), float(spat_map_np.max())
        val_range = map_max - map_min

        msg = None
        if val_range < 1e-8:
            norm_map = np.zeros_like(spat_map_np)
            attention_bbox = None
            msg = "No focal positive attribution detected."
        else:
            norm_map = (spat_map_np - map_min) / val_range
            resized_for_bbox = cv2.resize(norm_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            attention_bbox = _calculate_attention_bbox(resized_for_bbox, orig_w, orig_h, attention_threshold)

        if not np.all(np.isfinite(norm_map)):
            raise FloatingPointError("CBAM normalized spatial attention map contains non-finite values (NaN or Inf).")

        overlay_base64, raw_heatmap_base64 = _colorize_and_blend_heatmap(
            norm_map, rgb_image, orig_w, orig_h, alpha=blend_alpha, colormap=colormap
        )

        return {
            "status": "success",
            "method": ATTENTION_MAP_METHOD,
            "layer_name": "cbam_spatial_attention",
            "predicted_class": self.idx_to_class[pred_idx],
            "confidence": round(confidence, 2),
            "target_class": None,
            "target_class_probability": None,
            "attribution_type": "class_agnostic",
            "probabilities": class_probabilities,
            "heatmap_dimensions": {"width": orig_w, "height": orig_h},
            "attention_bounding_box": attention_bbox,
            "overlay_image_base64": overlay_base64,
            "raw_heatmap_base64": raw_heatmap_base64,
            "disclaimer": ATTENTION_MAP_DISCLAIMER,
            "message": msg,
        }


def explain_attention_map(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    model: Optional[nn.Module] = None,
    blend_alpha: float = 0.45,
) -> Dict[str, Any]:
    """Convenience functional wrapper around CBAMAttentionExplainer."""
    explainer = CBAMAttentionExplainer(model=model)
    return explainer.explain(image_input, blend_alpha=blend_alpha)


def explain_image_with_method(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    method: str = "gradcam",
    target_class: Optional[str] = None,
    alpha: float = 0.45,
    model: Optional[nn.Module] = None,
    target_layer: Optional[nn.Module] = None,
    arch: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Unified multi-method explainability dispatch function:
    - 'gradcam': Standard Grad-CAM
    - 'gradcam++': Grad-CAM++ with non-negative curvature stabilization
    - 'saliency': Vanilla Saliency (Input Gradient)
    - 'attention': CBAM In-Network Spatial Attention
    """
    norm_method = str(method).strip().lower().replace("_", "").replace("-", "")

    if norm_method in ("gradcam", "cam"):
        explainer = GradCAMExplainer(model=model, target_layer=target_layer, arch=arch)
        return explainer.explain(image_input, target_class=target_class, alpha=alpha)
    elif norm_method in ("gradcam++", "gradcamplusplus", "cam++"):
        explainer = GradCAMPlusPlusExplainer(model=model, target_layer=target_layer, arch=arch)
        return explainer.explain(image_input, target_class=target_class, alpha=alpha)
    elif norm_method in ("saliency", "vanillasaliency", "inputgrad"):
        explainer = SaliencyMapExplainer(model=model)
        return explainer.explain(image_input, target_class=target_class, alpha=alpha)
    elif norm_method in ("attention", "cbam", "attentionmap"):
        explainer = CBAMAttentionExplainer(model=model)
        return explainer.explain(image_input, blend_alpha=alpha)
    else:
        raise ValueError(
            f"Unsupported explainability method: '{method}'. "
            f"Supported methods are: 'gradcam', 'gradcam++', 'saliency', 'attention'."
        )
