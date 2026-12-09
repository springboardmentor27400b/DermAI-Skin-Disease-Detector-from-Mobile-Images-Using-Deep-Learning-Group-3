"""
DermAI - Explainable AI (Grad-CAM) Engine
Implements authentic Gradient-weighted Class Activation Mapping (Grad-CAM)
for convolutional neural networks (ResNet-18, MobileNetV3-Small, EfficientNet-B0).
Visualizes the exact spatial lesion features the neural network focused on to make its diagnosis.
Adheres strictly to zero-fabrication: uses real backward gradients and convolutional activations.
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.app.ml.preprocessing import (
    convert_to_rgb,
    correct_exif_orientation,
    process_single_image,
    validate_image_file,
)

logger = logging.getLogger("dermai.gradcam")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
GRADCAM_DIR = PROJECT_ROOT / "data" / "uploads" / "gradcam"
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

CLASS_ORDER = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]


def get_target_conv_layer(model: nn.Module, arch: Optional[str] = None) -> nn.Module:
    """
    Identifies the final convolutional feature layer for Grad-CAM backpropagation.
    Supports ResNet, MobileNetV3, EfficientNet, and custom sequential backbones.
    """
    model_name = model.__class__.__name__.lower()
    arch_lower = (arch or "").lower()

    if hasattr(model, "resnet") or "fusion" in model_name or "fusion" in arch_lower:
        # Fusion architecture: target final conv block in ResNet-50 branch
        last_conv = None
        if hasattr(model, "resnet"):
            for _, module in model.resnet.named_modules():
                if isinstance(module, nn.Conv2d):
                    last_conv = module
            if last_conv is not None:
                return last_conv

    if "resnet" in model_name or "resnet" in arch_lower:
        if hasattr(model, "layer4"):
            return model.layer4[-1]
    elif "mobilenet" in model_name or "mobilenet" in arch_lower:
        if hasattr(model, "features"):
            return model.features[-1]
    elif "efficientnet" in model_name or "efficientnet" in arch_lower:
        if hasattr(model, "features"):
            return model.features[-1]
    elif "densenet" in model_name or "densenet" in arch_lower:
        if hasattr(model, "features"):
            return model.features.denseblock4

    # Generic search: find the last Conv2d layer in the model
    last_conv = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is not None:
        return last_conv

    raise ValueError(f"Could not identify a suitable convolutional layer for Grad-CAM in model '{model_name}'.")


class GradCAM:
    """
    Authentic Grad-CAM generator using PyTorch forward and backward hooks.
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None, arch: Optional[str] = None):
        self.model = model
        self.model.eval()
        self.target_layer = target_layer or get_target_conv_layer(model, arch)

        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self.hooks: List[Any] = []

        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self.hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float, torch.Tensor]:
        """
        Executes forward pass, backpropagates target class gradient, and computes Grad-CAM heatmap.
        Args:
            input_tensor: (1, 3, 224, 224) float32 tensor
            target_class_idx: class index to explain (None = highest probability class)
        Returns:
            (cam_heatmap_224x224, predicted_class_idx, confidence, probabilities)
        """
        # Enable grad only on input tensor so autograd computes activation gradients
        # for target_layer without computing weight gradients across millions of frozen parameters.
        cam_input = input_tensor.detach().requires_grad_(True)

        logits = self.model(cam_input)
        probs = F.softmax(logits, dim=1).squeeze(0)

        if target_class_idx is None:
            target_class_idx = int(torch.argmax(probs).item())

        score = logits[0, target_class_idx]
        score.backward()

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM hooks failed to capture gradients or activations.")

        # Global average pooling of gradients: weights = (B, C, 1, 1)
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        # Weighted combination of feature maps
        cam = torch.sum(weights * self.activations, dim=1).squeeze(0)
        # ReLU to keep only positive contributions
        cam = F.relu(cam)

        cam_np = cam.cpu().numpy()
        # Min-max normalization
        cam_min, cam_max = np.min(cam_np), np.max(cam_np)
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_np)

        return cam_norm, target_class_idx, float(probs[target_class_idx].item()), probs


def generate_gradcam_visualization(
    image_input: Union[str, Path, bytes, Image.Image, np.ndarray],
    model: nn.Module,
    arch: Optional[str] = None,
    target_class_idx: Optional[int] = None,
    output_dir: Optional[Union[str, Path]] = None,
    filename_prefix: Optional[str] = None,
    precomputed_tensor: Optional[np.ndarray] = None,
    include_base64: bool = True,
) -> Dict[str, Any]:
    """
    End-to-end Grad-CAM generation:
    1. Accepts pre-oriented RGB Image/array or decodes + applies EXIF transposition once.
    2. Reuses precomputed_tensor when supplied to avoid duplicate preprocessing.
    3. Runs forward & backward passes via GradCAM hooks.
    4. Blends JET heatmap onto the full-resolution image in C++ via cv2.addWeighted.
    """
    out_dir = Path(output_dir) if output_dir else GRADCAM_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Image loading & EXIF orientation alignment (matches browser & model input orientation)
    if isinstance(image_input, np.ndarray):
        orig_np = image_input if image_input.ndim == 3 else cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        orig_h, orig_w = orig_np.shape[:2]
        orig_pil = Image.fromarray(orig_np)
    elif isinstance(image_input, Image.Image):
        orig_pil = convert_to_rgb(correct_exif_orientation(image_input))
        orig_w, orig_h = orig_pil.size
        orig_np = np.asarray(orig_pil)
    elif isinstance(image_input, (str, Path)):
        with Image.open(Path(image_input)) as raw_im:
            orig_pil = convert_to_rgb(correct_exif_orientation(raw_im))
        orig_w, orig_h = orig_pil.size
        orig_np = np.asarray(orig_pil)
    elif isinstance(image_input, bytes):
        raw_im, _ = validate_image_file(image_input)
        orig_pil = convert_to_rgb(correct_exif_orientation(raw_im))
        orig_w, orig_h = orig_pil.size
        orig_np = np.asarray(orig_pil)
    else:
        raise ValueError("Unsupported image input type.")

    # 2. Reuse precomputed normalized tensor when available; otherwise run single-pass preprocessing
    if precomputed_tensor is not None:
        tensor = precomputed_tensor
    else:
        prep_result = process_single_image(orig_pil)
        tensor = prep_result["normalized_tensor"]  # (3, 224, 224)

    input_batch = torch.from_numpy(tensor).unsqueeze(0).float()

    # 3. Grad-CAM Computation
    cam_engine = GradCAM(model, arch=arch)
    try:
        heatmap_norm, pred_idx, conf, probs_tensor = cam_engine.generate_heatmap(
            input_batch, target_class_idx=target_class_idx
        )
    finally:
        cam_engine.remove_hooks()

    # 4. Resize heatmap to original image size & blend in uint8 C++
    heatmap_uint8 = np.clip(heatmap_norm * 255.0, 0, 255).astype(np.uint8)
    if heatmap_uint8.shape[:2] != (orig_h, orig_w):
        heatmap_uint8 = cv2.resize(heatmap_uint8, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    heatmap_color_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    orig_bgr = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)
    overlay_bgr = cv2.addWeighted(orig_bgr, 0.6, heatmap_color_bgr, 0.4, 0)

    # 5. Save Files using fast lossless PNG compression
    prefix = filename_prefix or f"cam_{int(time.time())}"
    heatmap_filename = f"{prefix}_heatmap.png"
    overlay_filename = f"{prefix}_overlay.png"

    heatmap_path = out_dir / heatmap_filename
    overlay_path = out_dir / overlay_filename
    png_params = [cv2.IMWRITE_PNG_COMPRESSION, 1]

    cv2.imwrite(str(heatmap_path), heatmap_color_bgr, png_params)
    cv2.imwrite(str(overlay_path), overlay_bgr, png_params)

    # Bounded preview thumbnail for base64 only when requested (avoids multi-megapixel encode overhead)
    overlay_b64 = None
    if include_base64:
        thumb_bgr = overlay_bgr
        if max(orig_w, orig_h) > 512:
            scale = 512.0 / float(max(orig_w, orig_h))
            thumb_bgr = cv2.resize(overlay_bgr, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", thumb_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            overlay_b64 = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("utf-8")

    pred_class = CLASS_ORDER[pred_idx] if pred_idx < len(CLASS_ORDER) else str(pred_idx)

    return {
        "status": "success",
        "predicted_class": pred_class,
        "class_index": pred_idx,
        "confidence": round(conf, 4),
        "confidence_percentage": round(conf * 100.0, 2),
        "target_layer": cam_engine.target_layer.__class__.__name__,
        "original_dimensions": {"width": orig_w, "height": orig_h},
        "heatmap_filename": heatmap_filename,
        "overlay_filename": overlay_filename,
        "heatmap_path": str(heatmap_path),
        "overlay_path": str(overlay_path),
        "overlay_url": f"/api/cases/image/{overlay_filename}",
        "heatmap_url": f"/api/cases/image/{heatmap_filename}",
        "overlay_base64": overlay_b64,
        "explanation": (
            f"Grad-CAM highlights regions of the skin image that most strongly activated "
            f"the network's final convolutional layer in predicting '{pred_class}'. "
            f"Warm colors (red/orange) indicate the highest neural focus; cool colors (blue) indicate background."
        ),
    }
