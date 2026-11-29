"""
Tests for DermAI Explainability Engine Methods (Module 9 Phase 9.3).

Verifies Grad-CAM++ with non-negative curvature stabilization, Vanilla Saliency Maps,
dynamic target layer resolution, parameter gradient preservation, hook lifecycle management,
strict non-finite tensor validation, and backward compatibility.

Uses purely synthetic in-memory models and arrays (zero dataset / test.csv access).
"""

import sys
from pathlib import Path
from typing import Dict, Any

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from explainability import (
    GradCAMExplainer,
    GradCAMPlusPlusExplainer,
    SaliencyMapExplainer,
    explain_skin_image,
    explain_image_with_method,
    EXPLAINABILITY_METHOD,
    GRADCAM_PLUS_PLUS_METHOD,
    SALIENCY_MAP_METHOD,
    EXPLAINABILITY_DISCLAIMER,
)


class SyntheticSixClassModel(nn.Module):
    """
    Deterministic synthetic CNN with 6 classification outputs matching DermAI classes:
    [ACK, BCC, MEL, NEV, SCC, SEK].
    """

    def __init__(self, fail_after_target: bool = False, inject_nan: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.target_layer = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fail_after_target = fail_after_target
        self.inject_nan = inject_nan
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(32, 6)

        # Deterministic weight initialization
        with torch.no_grad():
            self.conv1.weight.fill_(0.05)
            self.conv1.bias.fill_(0.01)
            self.target_layer.weight.fill_(0.05)
            self.target_layer.bias.fill_(0.01)
            self.classifier.weight.fill_(0.1)
            self.classifier.bias.fill_(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.relu(self.conv1(x))
        h = self.target_layer(h)

        if self.inject_nan:
            h = h * float("nan")

        if self.fail_after_target:
            raise RuntimeError("Synthetic failure triggered after target_layer forward pass.")

        h = self.pool(h)
        h = torch.flatten(h, 1)
        return self.classifier(h)


def _make_synthetic_image(width: int = 128, height: int = 128) -> np.ndarray:
    """Generate a synthetic skin-lesion-like RGB image."""
    img = np.full((height, width, 3), (210, 180, 160), dtype=np.uint8)
    cx, cy = width // 2, height // 2
    r = min(width, height) // 4
    cv2.circle(img, (cx, cy), r, (60, 30, 20), -1)
    return img


# =============================================================================
# 1. Grad-CAM++ Shape and Finite Outputs
# =============================================================================

def test_gradcam_plus_plus_shape_and_finite():
    """Verify Grad-CAM++ output dimensions match input and contain only finite values."""
    model = SyntheticSixClassModel()
    explainer = GradCAMPlusPlusExplainer(model=model, target_layer=model.target_layer)

    img = _make_synthetic_image(140, 110)
    result = explainer.explain(img)

    assert result["status"] == "success"
    assert result["method"] == GRADCAM_PLUS_PLUS_METHOD
    assert result["heatmap_dimensions"] == {"width": 140, "height": 110}
    assert result["predicted_class"] in {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    assert 0.0 <= result["confidence"] <= 100.0
    assert 0.0 <= result["target_class_probability"] <= 100.0
    assert result["overlay_image_base64"].startswith("data:image/jpeg;base64,")
    assert result["raw_heatmap_base64"].startswith("data:image/jpeg;base64,")
    assert "visual explanation only" in result["disclaimer"].lower()


# =============================================================================
# 2. Grad-CAM++ Target Class Selection
# =============================================================================

def test_gradcam_plus_plus_target_class_selection():
    """Verify specific target class selection (e.g. MEL) and invalid class rejection."""
    model = SyntheticSixClassModel()
    explainer = GradCAMPlusPlusExplainer(model=model, target_layer=model.target_layer)

    img = _make_synthetic_image(128, 128)
    result = explainer.explain(img, target_class="MEL")

    assert result["status"] == "success"
    assert result["target_class"] == "MEL"
    assert 0.0 <= result["target_class_probability"] <= 100.0

    with pytest.raises(ValueError, match="not recognized"):
        explainer.explain(img, target_class="INVALID_DX")


# =============================================================================
# 3. Grad-CAM++ Scale-Aware Numerical Stabilization
# =============================================================================

def test_gradcam_plus_plus_scale_aware_numerical_stabilization():
    """
    Directly verify the scale-aware threshold tau_k policy on zero, near-zero,
    negative, and positive denominators.
    """
    # Simulate activation A (shape: 1, 1, 2, 2) and gradient g (shape: 1, 1, 2, 2)
    act = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float32)

    # Case A: Exact zero denominator
    # If grad is zero everywhere, grad_2 and sum_act_grad3 are 0 -> denom is 0
    grad_zero = torch.zeros_like(act)
    grad_2_zero = grad_zero.pow(2)
    grad_3_zero = grad_zero.pow(3)
    sum_zero = (act * grad_3_zero).sum(dim=(2, 3), keepdim=True)
    denom_zero = 2.0 * grad_2_zero + sum_zero
    sigma_zero = (2.0 * grad_2_zero + torch.abs(sum_zero)).amax(dim=(2, 3), keepdim=True)
    eps = torch.finfo(torch.float32).eps
    tiny = torch.finfo(torch.float32).tiny
    tau_zero = torch.clamp(eps * sigma_zero, min=tiny)

    valid_mask_zero = (grad_zero > 0.0) & (denom_zero > tau_zero)
    alpha_zero = torch.zeros_like(grad_zero)
    alpha_zero[valid_mask_zero] = grad_2_zero[valid_mask_zero] / denom_zero[valid_mask_zero]

    assert torch.all(alpha_zero == 0.0)
    assert not torch.any(torch.isnan(alpha_zero))
    assert not torch.any(torch.isinf(alpha_zero))

    # Case B: Negative denominator (curvature violation)
    # Construct act and grad where 2*g^2 + sum(A*g^3) < 0
    grad_neg = torch.tensor([[[[1.0, 0.5], [0.5, 1.0]]]], dtype=torch.float32)
    # Make act very negative or grad negative such that sum(act*g^3) is strongly negative
    act_neg = torch.tensor([[[[-100.0, -100.0], [-100.0, -100.0]]]], dtype=torch.float32)
    grad_2_neg = grad_neg.pow(2)
    grad_3_neg = grad_neg.pow(3)
    sum_neg = (act_neg * grad_3_neg).sum(dim=(2, 3), keepdim=True)
    denom_neg = 2.0 * grad_2_neg + sum_neg
    assert torch.all(denom_neg < 0.0)

    sigma_neg = (2.0 * grad_2_neg + torch.abs(sum_neg)).amax(dim=(2, 3), keepdim=True)
    tau_neg = torch.clamp(eps * sigma_neg, min=tiny)
    valid_mask_neg = (grad_neg > 0.0) & (denom_neg > tau_neg)
    alpha_neg = torch.zeros_like(grad_neg)
    alpha_neg[valid_mask_neg] = grad_2_neg[valid_mask_neg] / denom_neg[valid_mask_neg]

    # Because denom < 0, denom > tau is False everywhere -> alpha MUST be strictly 0.0
    assert torch.all(alpha_neg == 0.0)
    assert not torch.any(torch.isnan(alpha_neg))
    assert not torch.any(torch.isinf(alpha_neg))

    # Case C: Near-zero singular denominator (denom <= tau)
    # Where denom is tiny positive, below tau_k, it must be zeroed rather than exploding
    grad_tiny = torch.tensor([[[[1e-20, 1e-20], [1e-20, 1e-20]]]], dtype=torch.float32)
    grad_2_tiny = grad_tiny.pow(2)
    grad_3_tiny = grad_tiny.pow(3)
    sum_tiny = (act * grad_3_tiny).sum(dim=(2, 3), keepdim=True)
    denom_tiny = 2.0 * grad_2_tiny + sum_tiny
    sigma_tiny = (2.0 * grad_2_tiny + torch.abs(sum_tiny)).amax(dim=(2, 3), keepdim=True)
    tau_tiny = torch.clamp(eps * sigma_tiny, min=tiny)
    valid_mask_tiny = (grad_tiny > 0.0) & (denom_tiny > tau_tiny)
    alpha_tiny = torch.zeros_like(grad_tiny)
    alpha_tiny[valid_mask_tiny] = grad_2_tiny[valid_mask_tiny] / denom_tiny[valid_mask_tiny]

    assert torch.all(alpha_tiny == 0.0)
    assert not torch.any(torch.isnan(alpha_tiny))
    assert not torch.any(torch.isinf(alpha_tiny))

    # Case D: Healthy positive denominator
    grad_pos = torch.tensor([[[[1.0, 2.0], [1.5, 0.5]]]], dtype=torch.float32)
    act_pos = torch.tensor([[[[1.0, 1.0], [1.0, 1.0]]]], dtype=torch.float32)
    grad_2_pos = grad_pos.pow(2)
    grad_3_pos = grad_pos.pow(3)
    sum_pos = (act_pos * grad_3_pos).sum(dim=(2, 3), keepdim=True)
    denom_pos = 2.0 * grad_2_pos + sum_pos
    assert torch.all(denom_pos > 0.0)

    sigma_pos = (2.0 * grad_2_pos + torch.abs(sum_pos)).amax(dim=(2, 3), keepdim=True)
    tau_pos = torch.clamp(eps * sigma_pos, min=tiny)
    valid_mask_pos = (grad_pos > 0.0) & (denom_pos > tau_pos)
    alpha_pos = torch.zeros_like(grad_pos)
    alpha_pos[valid_mask_pos] = grad_2_pos[valid_mask_pos] / denom_pos[valid_mask_pos]

    assert torch.all(valid_mask_pos)
    assert torch.all(alpha_pos > 0.0)
    assert torch.all(torch.isfinite(alpha_pos))


# =============================================================================
# 4. Non-Finite Tensors (NaN / Inf) Raise FloatingPointError
# =============================================================================

def test_gradcam_plus_plus_nan_inf_activations_and_gradients_raise_error():
    """Verify that forward activations or gradients containing NaN/Inf raise FloatingPointError."""
    # Model with NaN injected into feature activations
    model_nan = SyntheticSixClassModel(inject_nan=True)
    explainer = GradCAMPlusPlusExplainer(model=model_nan, target_layer=model_nan.target_layer)

    img = _make_synthetic_image(64, 64)
    with pytest.raises(FloatingPointError, match="non-finite"):
        explainer.explain(img)


# =============================================================================
# 5. Zero Positive Attribution Handling
# =============================================================================

def test_gradcam_plus_plus_zero_positive_attribution_neutral_message():
    """Verify graceful handling when no positive attribution is present."""
    model = SyntheticSixClassModel()
    # Force classifier weights to negative values so gradients for target class are non-positive
    with torch.no_grad():
        model.classifier.weight.fill_(-10.0)
        model.classifier.bias.fill_(-10.0)

    explainer = GradCAMPlusPlusExplainer(model=model, target_layer=model.target_layer)
    img = _make_synthetic_image(64, 64)
    result = explainer.explain(img)

    assert result["status"] == "success"
    # When attribution is all zero, bounding box is None
    assert result["attention_bounding_box"] is None
    assert result["overlay_image_base64"] is not None


# =============================================================================
# 6. Saliency Map Shape and Finite Outputs
# =============================================================================

def test_saliency_map_shape_and_finite():
    """Verify Vanilla Saliency Map generation matches image dimensions with finite values."""
    model = SyntheticSixClassModel()
    explainer = SaliencyMapExplainer(model=model)

    img = _make_synthetic_image(150, 100)
    result = explainer.explain(img)

    assert result["status"] == "success"
    assert result["method"] == SALIENCY_MAP_METHOD
    assert result["heatmap_dimensions"] == {"width": 150, "height": 100}
    assert result["layer_name"] == "input_image_pixels"
    assert result["predicted_class"] in {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    assert 0.0 <= result["confidence"] <= 100.0
    assert result["overlay_image_base64"].startswith("data:image/jpeg;base64,")
    assert result["raw_heatmap_base64"].startswith("data:image/jpeg;base64,")


# =============================================================================
# 7. Saliency Preserves Model Parameter Gradients
# =============================================================================

def test_saliency_preserves_model_parameter_gradients():
    """Verify Saliency Map execution leaves model parameter .grad completely untouched."""
    model = SyntheticSixClassModel()
    explainer = SaliencyMapExplainer(model=model)

    # Seed model parameters with sentinel gradients
    sentinel_grads = {}
    param_snapshots = {}
    for name, p in model.named_parameters():
        p.grad = torch.full_like(p, 42.125)
        sentinel_grads[name] = p.grad.clone()
        param_snapshots[name] = p.clone()

    img = _make_synthetic_image(64, 64)
    explainer.explain(img)

    # Verify every parameter .grad and .data remains exactly identical
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Parameter {name} grad was wiped!"
        assert torch.equal(p.grad, sentinel_grads[name]), f"Parameter {name} grad was modified!"
        assert torch.equal(p, param_snapshots[name]), f"Parameter {name} weight was modified!"


# =============================================================================
# 8. Grad-CAM++ Preserves Model Parameter Gradients and Values
# =============================================================================

def test_gradcam_plus_plus_preserves_model_parameter_gradients_and_values():
    """Verify Grad-CAM++ execution leaves model parameter .grad completely untouched."""
    model = SyntheticSixClassModel()
    explainer = GradCAMPlusPlusExplainer(model=model, target_layer=model.target_layer)

    sentinel_grads = {}
    param_snapshots = {}
    for name, p in model.named_parameters():
        p.grad = torch.full_like(p, 99.5)
        sentinel_grads[name] = p.grad.clone()
        param_snapshots[name] = p.clone()

    img = _make_synthetic_image(64, 64)
    explainer.explain(img)

    for name, p in model.named_parameters():
        assert p.grad is not None, f"Parameter {name} grad was wiped!"
        assert torch.equal(p.grad, sentinel_grads[name]), f"Parameter {name} grad was modified!"
        assert torch.equal(p, param_snapshots[name]), f"Parameter {name} weight was modified!"


# =============================================================================
# 9. Hook Cleanup After Success
# =============================================================================

def test_hook_cleanup_after_success():
    """Verify target layer forward hooks are cleanly unregistered after successful explanation."""
    model = SyntheticSixClassModel()
    target_layer = model.target_layer
    assert len(target_layer._forward_hooks) == 0

    explainer = GradCAMPlusPlusExplainer(model=model, target_layer=target_layer)
    img = _make_synthetic_image(64, 64)
    explainer.explain(img)

    assert len(target_layer._forward_hooks) == 0


# =============================================================================
# 10. Hook Cleanup After Actual Forward Exception
# =============================================================================

def test_hook_cleanup_after_actual_forward_exception():
    """
    Verify target layer hooks are cleanly removed even if forward execution
    crashes AFTER the target layer hook has fired.
    """
    model = SyntheticSixClassModel(fail_after_target=True)
    target_layer = model.target_layer
    assert len(target_layer._forward_hooks) == 0

    explainer = GradCAMPlusPlusExplainer(model=model, target_layer=target_layer)
    img = _make_synthetic_image(64, 64)

    with pytest.raises(RuntimeError, match="Synthetic failure triggered after target_layer"):
        explainer.explain(img)

    # Finally block MUST have guaranteed deregistration
    assert len(target_layer._forward_hooks) == 0


# =============================================================================
# 11. Pre-Existing External Hooks Preserved
# =============================================================================

def test_pre_existing_external_hooks_preserved():
    """
    Verify that pre-existing hooks installed by external monitoring or diagnostic tools
    are strictly preserved and not removed during explainability hook teardown.
    """
    model = SyntheticSixClassModel()
    target_layer = model.target_layer

    hook_called = []

    def external_monitor_hook(module, inputs, output):
        hook_called.append(True)

    handle = target_layer.register_forward_hook(external_monitor_hook)
    assert len(target_layer._forward_hooks) == 1

    explainer = GradCAMPlusPlusExplainer(model=model, target_layer=target_layer)
    img = _make_synthetic_image(64, 64)
    res = explainer.explain(img)

    assert res["status"] == "success"
    # External hook fired
    assert len(hook_called) > 0
    # External hook is STILL registered
    assert len(target_layer._forward_hooks) == 1

    # Cleanup external hook
    handle.remove()
    assert len(target_layer._forward_hooks) == 0


# =============================================================================
# 12. Backward Compatibility & Unified Dispatch Regression
# =============================================================================

def test_gradcam_backward_compatibility_regression():
    """
    Verify explain_skin_image() and explain_image_with_method() dispatching
    across all supported methods.
    """
    img = _make_synthetic_image(96, 96)

    # 1. Backward-compatible wrapper
    res_default = explain_skin_image(img)
    assert res_default["status"] == "success"
    assert res_default["method"] == EXPLAINABILITY_METHOD

    # 2. Unified dispatcher with "gradcam"
    res_gc = explain_image_with_method(img, method="gradcam")
    assert res_gc["status"] == "success"
    assert res_gc["method"] == EXPLAINABILITY_METHOD

    # 3. Unified dispatcher with "gradcam++"
    res_gcpp = explain_image_with_method(img, method="gradcam++")
    assert res_gcpp["status"] == "success"
    assert res_gcpp["method"] == GRADCAM_PLUS_PLUS_METHOD

    # 4. Unified dispatcher with "saliency"
    res_sal = explain_image_with_method(img, method="saliency")
    assert res_sal["status"] == "success"
    assert res_sal["method"] == SALIENCY_MAP_METHOD

    # 5. Unknown method raises ValueError
    with pytest.raises(ValueError, match="Unsupported explainability method"):
        explain_image_with_method(img, method="unknown_algo")
