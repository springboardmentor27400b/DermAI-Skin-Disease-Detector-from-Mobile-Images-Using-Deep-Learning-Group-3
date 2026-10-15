"""Grad-CAM for CNNs, input-gradient saliency for transformers, centred placeholder for the simulated model."""
import numpy as np
from PIL import Image


def _cm(v):
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], -1) * 255


def attention_map(pred, arr: np.ndarray, idx: int) -> np.ndarray:
    n = arr.shape[1]
    if pred.model is None:
        yy, xx = np.mgrid[:n, :n]
        return np.exp(-(((xx - n / 2) ** 2 + (yy - n / 2) ** 2) / (2 * (n / 4) ** 2)))
    import torch
    x = torch.from_numpy(arr)[None].requires_grad_(True)
    if pred.target is not None:
        store = {}
        h1 = pred.target.register_forward_hook(lambda m, i, o: store.setdefault("a", o))
        out = pred.model(x)
        h1.remove()
        a = store["a"]
        grad = torch.autograd.grad(out[0, idx], a)[0]
        cam = torch.relu((grad.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=(n, n), mode="bilinear", align_corners=False)[0, 0]
    else:
        out = pred.model(x)
        cam = torch.autograd.grad(out[0, idx], x)[0].abs().max(1)[0][0]
    cam = cam.detach().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def overlay(roi: Image.Image, cam: np.ndarray, alpha=0.45) -> Image.Image:
    base = np.asarray(roi.resize(cam.shape[::-1]), dtype=np.float32)
    out = base * (1 - alpha) + _cm(cam) * alpha
    return Image.fromarray(out.astype(np.uint8))
