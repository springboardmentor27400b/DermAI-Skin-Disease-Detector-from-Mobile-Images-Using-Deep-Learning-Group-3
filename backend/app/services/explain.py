"""Grad-CAM/Grad-CAM++ for CNNs, Transformer attention, and saliency fallback."""
import numpy as np
from PIL import Image


def _cm(v):
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], -1) * 255


def _normalize(cam):
    cam = cam.detach().float()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def _cnn_cam(model, target, x, idx: int, method: str, temperature: float = 1.0):
    import torch
    store = {}
    hook = target.register_forward_hook(lambda _module, _inputs, output: store.setdefault("activation", output))
    try:
        output = model(x)
        activation = store["activation"]
        gradient = torch.autograd.grad(output[0, idx] / temperature, activation)[0]
    finally:
        hook.remove()

    if method == "grad_cam++":
        gradient_squared = gradient.pow(2)
        gradient_cubed = gradient.pow(3)
        denominator = 2 * gradient_squared + (activation * gradient_cubed).sum(
            dim=(2, 3), keepdim=True
        )
        alpha = gradient_squared / (denominator + 1e-8)
        weights = (alpha * torch.relu(gradient)).sum(dim=(2, 3), keepdim=True)
    elif method == "grad_cam":
        weights = gradient.mean(dim=(2, 3), keepdim=True)
    else:
        raise ValueError("Explanation method must be 'grad_cam' or 'grad_cam++'")
    cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return _normalize(cam)


def attention_map(pred, arr: np.ndarray, idx: int, method: str = "grad_cam++") -> np.ndarray:
    n = arr.shape[1]
    if pred.model is None:
        raise RuntimeError("Cannot generate an explanation without a loaded model checkpoint")
    import torch
    x = torch.from_numpy(arr)[None].requires_grad_(True)
    if pred.arch == "vit_tiny" and hasattr(pred.model, "backbone"):
        pred.model(x)
        cam = pred.model.backbone.attention_rollout((n, n))
        if cam is None:
            out = pred.model(x)
            cam = torch.autograd.grad(out[0, idx], x)[0].abs().max(1)[0][0]
    elif pred.arch == "soft_voting_ensemble" and pred.explanation_members:
        maps = []
        for model, target, weight, temperature in pred.explanation_members:
            if target is not None:
                member_cam = _cnn_cam(model, target, x, idx, method, temperature)
                maps.append(member_cam * float(weight))
        if maps:
            cam = torch.stack(maps).sum(dim=0)
        else:
            out = pred.model(x)
            cam = torch.autograd.grad(out[0, idx], x)[0].abs().max(1)[0][0]
    elif pred.target is not None:
        cam = _cnn_cam(pred.model, pred.target, x, idx, method, pred.T)
    else:
        out = pred.model(x)
        cam = torch.autograd.grad(out[0, idx], x)[0].abs().max(1)[0][0]
    cam = cam.detach().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def overlay(roi: Image.Image, cam: np.ndarray, alpha=0.45) -> Image.Image:
    base = np.asarray(roi.resize(cam.shape[::-1]), dtype=np.float32)
    out = base * (1 - alpha) + _cm(cam) * alpha
    return Image.fromarray(out.astype(np.uint8))
