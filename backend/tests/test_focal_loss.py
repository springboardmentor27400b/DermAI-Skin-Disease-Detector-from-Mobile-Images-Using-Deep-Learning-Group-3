"""
backend/tests/test_focal_loss.py

DermAI Module 7 – Phase 7.2a
Unit Test Suite for Configurable Focal Loss Implementation
==========================================================
Tests the PyTorch Multiclass Focal Loss implementation and training pipeline integration:
- Output shapes for all reduction modes ('mean', 'sum', 'none')
- Numerical stability and finite loss values under extreme logits
- Autograd backpropagation and gradient flow
- Mathematical equivalence to CrossEntropyLoss when gamma = 0
- Class-specific alpha weighting and weighting interaction
- Validation of invalid inputs (negative/non-numeric gamma, invalid reduction, mismatched alpha)
- Six-class PAD-UFES-20 compatibility
- Preservation of weighted CrossEntropyLoss as the default training criterion
"""

from pathlib import Path
import inspect
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from losses import (
    FocalLoss,
    get_loss_criterion,
    SUPPORTED_LOSS_TYPES,
    SUPPORTED_REDUCTIONS,
)
from train_model import train_pipeline


# =============================================================================
# 1. Output Shapes & Reduction Modes
# =============================================================================

class TestFocalLossShapesAndReductions:
    """Verifies output dimensions across all supported reduction modes."""

    def test_reduction_mean_returns_scalar(self):
        criterion = FocalLoss(gamma=2.0, reduction="mean")
        inputs = torch.randn(8, 6)
        targets = torch.randint(0, 6, (8,))
        loss = criterion(inputs, targets)

        assert loss.ndim == 0, f"Expected scalar (ndim=0), got ndim={loss.ndim}"
        assert loss.shape == torch.Size([])
        assert torch.isfinite(loss).item()

    def test_reduction_sum_returns_scalar(self):
        criterion = FocalLoss(gamma=2.0, reduction="sum")
        inputs = torch.randn(8, 6)
        targets = torch.randint(0, 6, (8,))
        loss = criterion(inputs, targets)

        assert loss.ndim == 0, f"Expected scalar (ndim=0), got ndim={loss.ndim}"
        assert loss.shape == torch.Size([])
        assert torch.isfinite(loss).item()

    def test_reduction_none_returns_per_sample_loss(self):
        criterion = FocalLoss(gamma=2.0, reduction="none")
        batch_size = 12
        inputs = torch.randn(batch_size, 6)
        targets = torch.randint(0, 6, (batch_size,))
        loss = criterion(inputs, targets)

        assert loss.ndim == 1
        assert loss.shape == torch.Size([batch_size])
        assert torch.all(torch.isfinite(loss)).item()

    def test_reduction_mathematical_consistency(self):
        """Verify that sum reduction equals the sum of none reduction, and mean equals mean."""
        inputs = torch.randn(16, 6)
        targets = torch.randint(0, 6, (16,))

        loss_none = FocalLoss(gamma=2.0, reduction="none")(inputs, targets)
        loss_sum = FocalLoss(gamma=2.0, reduction="sum")(inputs, targets)
        loss_mean = FocalLoss(gamma=2.0, reduction="mean")(inputs, targets)

        assert torch.allclose(loss_sum, loss_none.sum(), atol=1e-5)
        assert torch.allclose(loss_mean, loss_none.mean(), atol=1e-5)


# =============================================================================
# 2. Mathematical Parity & Gamma = 0 Equivalence
# =============================================================================

class TestFocalLossMathematicalParity:
    """Verifies that gamma = 0 reproduces standard CrossEntropyLoss."""

    def test_gamma_zero_unweighted_matches_cross_entropy(self):
        """When gamma=0 and alpha=None, Focal Loss is mathematically identical to CrossEntropyLoss."""
        torch.manual_seed(42)
        inputs = torch.randn(20, 6, requires_grad=True)
        targets = torch.randint(0, 6, (20,))

        ce_loss = nn.CrossEntropyLoss(reduction="mean")(inputs, targets)
        focal_loss = FocalLoss(gamma=0.0, alpha=None, reduction="mean")(inputs, targets)

        assert torch.allclose(ce_loss, focal_loss, atol=1e-6)
        assert abs(ce_loss.item() - focal_loss.item()) < 1e-6

    def test_gamma_zero_weighted_matches_weighted_cross_entropy(self):
        """When gamma=0 with alpha weights, Focal Loss matches weighted CrossEntropyLoss."""
        torch.manual_seed(42)
        inputs = torch.randn(20, 6, requires_grad=True)
        targets = torch.randint(0, 6, (20,))
        weights = torch.tensor([0.5151, 0.4562, 7.2252, 1.6301, 1.9802, 1.6401])

        ce_loss = nn.CrossEntropyLoss(weight=weights, reduction="mean")(inputs, targets)
        focal_loss = FocalLoss(gamma=0.0, alpha=weights, reduction="mean", normalized_alpha=True)(inputs, targets)

        assert torch.allclose(ce_loss, focal_loss, atol=1e-5)

    def test_gamma_modulates_easy_vs_hard_loss(self):
        """Verify that gamma > 0 down-weights well-classified examples more aggressively than gamma = 0."""
        # 1 perfectly classified example (p_t close to 1) and 1 hard misclassified example (p_t close to 0)
        # Logits where class 0 has huge positive logit vs class 1 huge negative
        easy_logits = torch.tensor([[10.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        easy_target = torch.tensor([0])

        loss_gamma_0 = FocalLoss(gamma=0.0, reduction="none")(easy_logits, easy_target)
        loss_gamma_2 = FocalLoss(gamma=2.0, reduction="none")(easy_logits, easy_target)

        # Easy sample loss with gamma=2 should be orders of magnitude smaller than with gamma=0
        assert loss_gamma_2.item() < loss_gamma_0.item()
        assert loss_gamma_2.item() < 1e-4  # effectively suppressed


# =============================================================================
# 3. Autograd & Numerical Stability
# =============================================================================

class TestFocalLossAutogradAndStability:
    """Verifies gradient flow, backward pass, and stability under extreme logits."""

    def test_gradient_flow_to_inputs(self):
        inputs = torch.randn(8, 6, requires_grad=True)
        targets = torch.randint(0, 6, (8,))

        criterion = FocalLoss(gamma=2.0, reduction="mean")
        loss = criterion(inputs, targets)
        loss.backward()

        assert inputs.grad is not None
        assert inputs.grad.shape == inputs.shape
        assert torch.all(torch.isfinite(inputs.grad)).item()
        assert not torch.all(inputs.grad == 0).item()

    def test_numerical_stability_extreme_positive_logits(self):
        """Very large positive logits must not produce NaN or overflow."""
        inputs = torch.tensor([[100.0, 0.0, 0.0, 0.0, 0.0, 0.0]], requires_grad=True)
        targets = torch.tensor([0])

        criterion = FocalLoss(gamma=2.0)
        loss = criterion(inputs, targets)
        loss.backward()

        assert torch.isfinite(loss).item()
        assert torch.all(torch.isfinite(inputs.grad)).item()

    def test_numerical_stability_extreme_negative_logits(self):
        """Very large negative logits for the target class must produce finite loss."""
        inputs = torch.tensor([[-100.0, 10.0, 10.0, 10.0, 10.0, 10.0]], requires_grad=True)
        targets = torch.tensor([0])

        criterion = FocalLoss(gamma=2.0)
        loss = criterion(inputs, targets)
        loss.backward()

        assert torch.isfinite(loss).item()
        assert loss.item() > 0.0
        assert torch.all(torch.isfinite(inputs.grad)).item()


# =============================================================================
# 4. Class Imbalance & Alpha Weighting
# =============================================================================

class TestFocalLossAlphaWeighting:
    """Verifies alpha weighting interactions and class penalization."""

    def test_alpha_scales_minority_class_loss(self):
        """A sample from a high-alpha class (e.g. MEL=7.22) must yield higher loss than a low-alpha class (BCC=0.45)."""
        weights = torch.tensor([1.0, 0.4562, 7.2252, 1.0, 1.0, 1.0])
        criterion = FocalLoss(gamma=2.0, alpha=weights, reduction="none")

        # Two samples with identical logits: one for BCC (idx 1), one for MEL (idx 2)
        identical_logits = torch.tensor([
            [1.0, 2.0, 1.0, 0.5, 0.5, 0.5],
            [1.0, 1.0, 2.0, 0.5, 0.5, 0.5],
        ])
        targets = torch.tensor([1, 2])

        losses = criterion(identical_logits, targets)
        loss_bcc = losses[0].item()
        loss_mel = losses[1].item()

        # MEL loss must be scaled by its alpha ratio relative to BCC
        expected_ratio = 7.2252 / 0.4562
        actual_ratio = loss_mel / loss_bcc
        assert abs(actual_ratio - expected_ratio) < 1e-4

    def test_alpha_as_list_converted_to_tensor(self):
        criterion = FocalLoss(gamma=1.5, alpha=[0.5, 1.0, 2.0, 1.0, 1.5, 1.0])
        assert isinstance(criterion.alpha, torch.Tensor)
        assert criterion.alpha.shape == torch.Size([6])


# =============================================================================
# 5. Input Validation & Error Handling
# =============================================================================

class TestFocalLossInputValidation:
    """Verifies that invalid parameters and inputs raise explicit exceptions."""

    def test_negative_gamma_raises_value_error(self):
        with pytest.raises(ValueError, match="gamma must be non-negative"):
            FocalLoss(gamma=-0.5)

    def test_boolean_or_string_gamma_raises_type_error(self):
        with pytest.raises(TypeError, match="gamma must be a numeric"):
            FocalLoss(gamma=True)
        with pytest.raises(TypeError, match="gamma must be a numeric"):
            FocalLoss(gamma="2.0")

    def test_invalid_reduction_raises_value_error(self):
        with pytest.raises(ValueError, match="Unsupported reduction mode"):
            FocalLoss(reduction="invalid_mode")

    def test_multi_dimensional_alpha_raises_value_error(self):
        with pytest.raises(ValueError, match="1-dimensional"):
            FocalLoss(alpha=torch.ones(6, 6))

    def test_negative_alpha_raises_value_error(self):
        with pytest.raises(ValueError, match="non-negative"):
            FocalLoss(alpha=[1.0, -0.5, 2.0, 1.0, 1.0, 1.0])

    def test_alpha_length_mismatch_raises_value_error(self):
        criterion = FocalLoss(alpha=[1.0, 2.0, 3.0])  # length 3
        inputs = torch.randn(4, 6)  # 6 classes
        targets = torch.randint(0, 6, (4,))

        with pytest.raises(ValueError, match="alpha length .* must match number of classes"):
            criterion(inputs, targets)

    def test_target_out_of_range_raises_index_error(self):
        criterion = FocalLoss()
        inputs = torch.randn(4, 6)  # classes 0 to 5
        invalid_targets = torch.tensor([0, 1, 6, 2])  # index 6 is out of range

        with pytest.raises(IndexError, match="out of range"):
            criterion(inputs, invalid_targets)


# =============================================================================
# 6. Factory Helper & Pipeline Integration Tests
# =============================================================================

class TestLossPipelineIntegration:
    """Verifies that get_loss_criterion and train_pipeline preserve defaults and integrate cleanly."""

    def test_default_loss_is_weighted_cross_entropy(self):
        weights = torch.tensor([1.0, 1.0, 2.0, 1.0, 1.0, 1.0])
        criterion = get_loss_criterion(class_weights=weights)

        assert isinstance(criterion, nn.CrossEntropyLoss)
        assert torch.allclose(criterion.weight, weights)

    def test_focal_loss_selection_via_factory(self):
        weights = torch.tensor([0.5, 0.5, 7.0, 1.5, 2.0, 1.5])
        criterion = get_loss_criterion(
            loss_type="focal_loss",
            class_weights=weights,
            focal_gamma=2.5,
            focal_alpha="class_weights",
        )

        assert isinstance(criterion, FocalLoss)
        assert criterion.gamma == 2.5
        assert torch.allclose(criterion.alpha, weights)

    def test_focal_loss_unweighted_alpha_none(self):
        criterion = get_loss_criterion(
            loss_type="focal_loss",
            focal_gamma=1.0,
            focal_alpha="none",
        )

        assert isinstance(criterion, FocalLoss)
        assert criterion.gamma == 1.0
        assert criterion.alpha is None

    def test_unsupported_loss_type_raises_value_error(self):
        with pytest.raises(ValueError, match="Unsupported loss_type"):
            get_loss_criterion(loss_type="unsupported_loss_xyz")

    def test_train_pipeline_default_signature(self):
        """Inspect train_pipeline signature to guarantee default loss is weighted_cross_entropy."""
        sig = inspect.signature(train_pipeline)
        params = sig.parameters

        assert "loss_type" in params
        assert params["loss_type"].default == "weighted_cross_entropy"
        assert "focal_gamma" in params
        assert params["focal_gamma"].default == 2.0
        assert "focal_alpha" in params
        assert params["focal_alpha"].default == "class_weights"

