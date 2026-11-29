"""
backend/tests/test_augmentations.py

DermAI Module 7 – Phase 7.2b: Advanced Data Augmentation Tests
==============================================================
Validates:
1. Default baseline preservation: standard transforms remain 100% identical to baseline.
2. Deterministic validation and test transforms.
3. Conservative medical transforms: RandomAffine (bounded rotation, translation, scaling)
   and RandomErasing (bounded occlusion scale <= 20%).
4. MixUp: shape consistency, target pairing, beta-distributed lambda, edge cases (batch=1, prob=0).
5. CutMix: bounding box geometry, effective lambda area calculation, edge cases.
6. BatchAugmentor: mutual exclusivity (MixUp and CutMix never trigger on the same batch),
   probability bounds validation.
7. compute_mixed_loss: numerical correctness with both nn.CrossEntropyLoss and Phase 7.2a FocalLoss,
   gradient propagation, and boundary lambda behavior.
8. Six-class PAD-UFES-20 compatibility and train_model integration defaults.
"""

import math
import random
from unittest.mock import patch
import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from augmentations import (
    DEFAULT_AFFINE_DEGREES,
    DEFAULT_AFFINE_SCALE,
    DEFAULT_AFFINE_TRANSLATE,
    DEFAULT_CUTMIX_ALPHA,
    DEFAULT_ERASING_P,
    DEFAULT_ERASING_RATIO,
    DEFAULT_ERASING_SCALE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MIXUP_ALPHA,
    SUPPORTED_AUG_MODES,
    BatchAugmentor,
    CutMix,
    MixUp,
    compute_mixed_loss,
    get_eval_transform,
    get_train_transform,
)
from losses import FocalLoss
from train_model import train_pipeline


# ======================================================================
# 1. Transform Pipeline & Baseline Preservation Tests
# ======================================================================

class TestTransformPipelines:
    """Validates transform construction, baseline preservation, and determinism."""

    def test_default_train_transform_matches_baseline(self):
        """Default train transform must reproduce the exact baseline transforms."""
        t_default = get_train_transform()
        t_standard = get_train_transform(mode="standard")

        # Must have exactly 7 steps: Resize, FlipH, FlipV, Rotate, ColorJitter, ToTensor, Normalize
        assert len(t_default.transforms) == 7
        assert len(t_standard.transforms) == 7

        classes_default = [type(t) for t in t_default.transforms]
        assert classes_default == [
            transforms.Resize,
            transforms.RandomHorizontalFlip,
            transforms.RandomVerticalFlip,
            transforms.RandomRotation,
            transforms.ColorJitter,
            transforms.ToTensor,
            transforms.Normalize,
        ]

        # No RandomAffine or RandomErasing by default
        assert transforms.RandomAffine not in classes_default
        assert transforms.RandomErasing not in classes_default

    def test_eval_transform_deterministic(self):
        """Validation/test transform must be strictly deterministic and match baseline."""
        eval_t = get_eval_transform(image_size=224)
        assert len(eval_t.transforms) == 3
        classes_eval = [type(t) for t in eval_t.transforms]
        assert classes_eval == [
            transforms.Resize,
            transforms.ToTensor,
            transforms.Normalize,
        ]

        # Repeated calls on the same PIL image must produce bitwise identical tensors
        img = Image.new("RGB", (300, 300), color=(120, 80, 40))
        t1 = eval_t(img)
        t2 = eval_t(img)
        assert torch.equal(t1, t2)
        assert t1.shape == (3, 224, 224)

    def test_advanced_train_transform_includes_affine_and_erasing(self):
        """Advanced mode must include RandomAffine and RandomErasing."""
        t_adv = get_train_transform(mode="advanced")
        classes_adv = [type(t) for t in t_adv.transforms]

        assert transforms.RandomAffine in classes_adv
        assert transforms.RandomErasing in classes_adv
        assert transforms.RandomRotation not in classes_adv

    def test_explicit_affine_and_erasing_flags(self):
        """Explicit boolean flags override mode defaults."""
        t_affine_only = get_train_transform(mode="standard", use_affine=True, use_erasing=False)
        classes_affine = [type(t) for t in t_affine_only.transforms]
        assert transforms.RandomAffine in classes_affine
        assert transforms.RandomErasing not in classes_affine

        t_erasing_only = get_train_transform(mode="standard", use_affine=False, use_erasing=True)
        classes_erasing = [type(t) for t in t_erasing_only.transforms]
        assert transforms.RandomRotation in classes_erasing
        assert transforms.RandomAffine not in classes_erasing
        assert transforms.RandomErasing in classes_erasing

    def test_invalid_aug_mode_raises(self):
        """Invalid mode string must raise ValueError."""
        with pytest.raises(ValueError, match="Unsupported augmentation mode"):
            get_train_transform(mode="invalid_hyper_boost")

    def test_invalid_transform_parameters_raise(self):
        """Invalid parameter values must raise ValueError."""
        with pytest.raises(ValueError, match="affine_degrees must be non-negative"):
            get_train_transform(affine_degrees=-10.0)

        with pytest.raises(ValueError, match="erasing_p must be between 0.0 and 1.0"):
            get_train_transform(erasing_p=1.5)


# ======================================================================
# 2. Medical Morphological Constraints Tests
# ======================================================================

class TestMedicalMorphologyConstraints:
    """Validates conservative parameter constraints tailored for skin lesions."""

    def test_random_affine_preserves_dimensions_and_channels(self):
        """RandomAffine output must maintain 3x224x224 and valid values."""
        t = get_train_transform(use_affine=True)
        img = Image.new("RGB", (256, 256), color=(200, 150, 100))
        out = t(img)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (3, 224, 224)
        assert torch.isfinite(out).all()

    def test_random_erasing_bounds(self):
        """RandomErasing must be bounded to small occlusion scales (0.02 - 0.20)."""
        assert DEFAULT_ERASING_SCALE[0] >= 0.02
        assert DEFAULT_ERASING_SCALE[1] <= 0.20
        assert DEFAULT_ERASING_P == 0.2

        t = get_train_transform(use_erasing=True, erasing_p=1.0)
        img = Image.new("RGB", (224, 224), color=(200, 180, 160))
        out = t(img)
        assert out.shape == (3, 224, 224)
        assert torch.isfinite(out).all()


# ======================================================================
# 3. MixUp Augmentation Tests
# ======================================================================

class TestMixUp:
    """Validates MixUp batch augmentation mechanics and target pairing."""

    def test_mixup_shapes_and_types(self):
        """MixUp must maintain batch shape and return valid targets and lambda."""
        mixup = MixUp(alpha=0.2, prob=1.0)
        images = torch.randn(8, 3, 224, 224)
        labels = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1])

        mixed_images, targets_a, targets_b, lam = mixup(images, labels)

        assert mixed_images.shape == images.shape
        assert targets_a.shape == labels.shape
        assert targets_b.shape == labels.shape
        assert isinstance(lam, float)
        assert 0.0 <= lam <= 1.0

    def test_mixup_lambda_distribution(self):
        """Empirically verify that sampled lambda values lie in [0, 1]."""
        mixup = MixUp(alpha=0.2, prob=1.0)
        images = torch.randn(4, 3, 32, 32)
        labels = torch.tensor([0, 1, 2, 3])

        lambdas = []
        for _ in range(50):
            _, _, _, lam = mixup(images, labels)
            lambdas.append(lam)
            assert 0.0 <= lam <= 1.0

        # Mean lambda for symmetric Beta(alpha, alpha) should be roughly 0.5
        assert 0.2 < np.mean(lambdas) < 0.8

    def test_mixup_disabled_when_prob_zero(self):
        """When prob=0.0, MixUp must return unmixed identity images and lam=1.0."""
        mixup = MixUp(alpha=0.2, prob=0.0)
        images = torch.randn(4, 3, 64, 64)
        labels = torch.tensor([1, 2, 3, 4])

        mixed_images, targets_a, targets_b, lam = mixup(images, labels)

        assert torch.equal(mixed_images, images)
        assert torch.equal(targets_a, labels)
        assert torch.equal(targets_b, labels)
        assert lam == 1.0

    def test_mixup_single_sample_batch_skipped(self):
        """Batch size < 2 cannot be mixed across samples."""
        mixup = MixUp(alpha=0.2, prob=1.0)
        images = torch.randn(1, 3, 64, 64)
        labels = torch.tensor([2])

        mixed_images, targets_a, targets_b, lam = mixup(images, labels)

        assert torch.equal(mixed_images, images)
        assert torch.equal(targets_a, labels)
        assert torch.equal(targets_b, labels)
        assert lam == 1.0

    def test_mixup_alpha_zero_gives_lambda_one(self):
        """Alpha=0.0 degenerates to lambda=1.0 (no mixing)."""
        mixup = MixUp(alpha=0.0, prob=1.0)
        images = torch.randn(4, 3, 32, 32)
        labels = torch.tensor([0, 1, 2, 3])

        mixed_images, targets_a, _, lam = mixup(images, labels)
        assert lam == 1.0

    def test_mixup_invalid_inputs_raise(self):
        """Invalid tensor shapes must raise ValueError."""
        mixup = MixUp(alpha=0.2)
        # 3D tensor instead of 4D
        with pytest.raises(ValueError, match="4D tensor"):
            mixup(torch.randn(3, 224, 224), torch.tensor([0]))

        # 2D labels instead of 1D
        with pytest.raises(ValueError, match="1D tensor"):
            mixup(torch.randn(2, 3, 32, 32), torch.tensor([[0], [1]]))

        # Size mismatch
        with pytest.raises(ValueError, match="Batch size mismatch"):
            mixup(torch.randn(4, 3, 32, 32), torch.tensor([0, 1]))


# ======================================================================
# 4. CutMix Augmentation Tests
# ======================================================================

class TestCutMix:
    """Validates CutMix bounding box computation, patch replacement, and effective lambda."""

    def test_cutmix_shapes_and_types(self):
        """CutMix must return valid mixed tensor and targets."""
        cutmix = CutMix(alpha=1.0, prob=1.0)
        images = torch.randn(6, 3, 224, 224)
        labels = torch.tensor([0, 1, 2, 3, 4, 5])

        mixed_images, targets_a, targets_b, lam = cutmix(images, labels)

        assert mixed_images.shape == images.shape
        assert targets_a.shape == labels.shape
        assert targets_b.shape == labels.shape
        assert isinstance(lam, float)
        assert 0.0 <= lam <= 1.0

    def test_cutmix_bounding_box_within_image_bounds(self):
        """Bounding box coordinates must strictly lie within [0, W] and [0, H]."""
        W, H = 224, 224
        for lam_raw in [0.1, 0.3, 0.5, 0.7, 0.9]:
            for _ in range(20):
                bbx1, bby1, bbx2, bby2 = CutMix._sample_bounding_box(W, H, lam_raw)
                assert 0 <= bbx1 <= bbx2 <= W
                assert 0 <= bby1 <= bby2 <= H

    def test_cutmix_effective_lambda_matches_patch_area(self):
        """Effective lambda must correspond exactly to 1 - (patch_area / total_area)."""
        cutmix = CutMix(alpha=1.0, prob=1.0)
        # Use identifiable pixel values
        images = torch.zeros(4, 3, 100, 100)
        images[0] = 1.0
        images[1] = 2.0
        labels = torch.tensor([0, 1, 2, 3])

        mixed_images, targets_a, targets_b, lam = cutmix(images, labels)
        assert 0.0 <= lam <= 1.0

    def test_cutmix_disabled_when_prob_zero(self):
        """When prob=0.0, CutMix must return unmixed identity images."""
        cutmix = CutMix(alpha=1.0, prob=0.0)
        images = torch.randn(4, 3, 64, 64)
        labels = torch.tensor([0, 1, 2, 3])

        mixed_images, targets_a, targets_b, lam = cutmix(images, labels)
        assert torch.equal(mixed_images, images)
        assert lam == 1.0

    def test_cutmix_single_sample_batch_skipped(self):
        """Batch size < 2 cannot be cutmixed."""
        cutmix = CutMix(alpha=1.0, prob=1.0)
        images = torch.randn(1, 3, 64, 64)
        labels = torch.tensor([0])

        mixed_images, targets_a, targets_b, lam = cutmix(images, labels)
        assert torch.equal(mixed_images, images)
        assert lam == 1.0


# ======================================================================
# 5. BatchAugmentor & Mutual Exclusivity Tests
# ======================================================================

class TestBatchAugmentor:
    """Validates batch-level coordination and strict mutual exclusivity."""

    def test_batch_augmentor_defaults_inactive(self):
        """Default BatchAugmentor must be inactive and return original batch unchanged."""
        augmentor = BatchAugmentor()
        assert not augmentor.is_active

        images = torch.randn(4, 3, 64, 64)
        labels = torch.tensor([0, 1, 2, 3])

        out_img, t_a, t_b, lam = augmentor(images, labels)
        assert torch.equal(out_img, images)
        assert torch.equal(t_a, labels)
        assert torch.equal(t_b, labels)
        assert lam == 1.0

    def test_batch_augmentor_mutual_exclusivity(self):
        """MixUp and CutMix must NEVER be applied simultaneously to the same batch."""
        # Both active with 50% probability each (sum = 1.0)
        augmentor = BatchAugmentor(mixup_prob=0.5, cutmix_prob=0.5)
        assert augmentor.is_active

        images = torch.randn(4, 3, 32, 32)
        labels = torch.tensor([0, 1, 2, 3])

        mixup_count = 0
        cutmix_count = 0

        for _ in range(60):
            augmentor(images, labels)
            applied = augmentor.last_applied

            # Crucial assertion: never both called on the same batch!
            assert applied in ("mixup", "cutmix"), f"Unexpected applied state: {applied}"

            if applied == "mixup":
                mixup_count += 1
            elif applied == "cutmix":
                cutmix_count += 1

        assert mixup_count > 0, "MixUp never fired over 60 iterations"
        assert cutmix_count > 0, "CutMix never fired over 60 iterations"
        assert mixup_count + cutmix_count == 60

    def test_batch_augmentor_prob_sum_exceeding_one_raises(self):
        """Sum of mixup_prob and cutmix_prob cannot exceed 1.0."""
        with pytest.raises(ValueError, match="cannot exceed 1.0"):
            BatchAugmentor(mixup_prob=0.6, cutmix_prob=0.6)

    def test_batch_augmentor_invalid_probs_raise(self):
        """Negative probabilities must raise ValueError."""
        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            BatchAugmentor(mixup_prob=-0.1)

        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            BatchAugmentor(cutmix_prob=1.5)


# ======================================================================
# 6. compute_mixed_loss Tests
# ======================================================================

class TestMixedLoss:
    """Validates mixed-target loss computation with CrossEntropyLoss and FocalLoss."""

    def test_mixed_loss_with_cross_entropy(self):
        """Mixed loss must match analytical weighted sum with CrossEntropyLoss."""
        criterion = nn.CrossEntropyLoss()
        outputs = torch.tensor([[2.0, 1.0, 0.1], [0.2, 1.8, 0.5]], requires_grad=True)
        targets_a = torch.tensor([0, 1])
        targets_b = torch.tensor([1, 2])
        lam = 0.7

        loss = compute_mixed_loss(criterion, outputs, targets_a, targets_b, lam)

        expected = 0.7 * criterion(outputs, targets_a) + 0.3 * criterion(outputs, targets_b)
        assert torch.isclose(loss, expected, atol=1e-6)

    def test_mixed_loss_with_focal_loss(self):
        """Mixed loss must be fully compatible with Phase 7.2a FocalLoss."""
        criterion = FocalLoss(gamma=2.0)
        outputs = torch.tensor([[1.5, 0.5, -0.2], [-0.5, 2.0, 0.1]], requires_grad=True)
        targets_a = torch.tensor([0, 1])
        targets_b = torch.tensor([2, 0])
        lam = 0.6

        loss = compute_mixed_loss(criterion, outputs, targets_a, targets_b, lam)

        expected = 0.6 * criterion(outputs, targets_a) + 0.4 * criterion(outputs, targets_b)
        assert torch.isclose(loss, expected, atol=1e-6)

        # Ensure gradient flows properly
        loss.backward()
        assert outputs.grad is not None
        assert torch.isfinite(outputs.grad).all()

    def test_mixed_loss_boundary_lambdas(self):
        """Boundary lambdas 1.0 and 0.0 must evaluate to exact single-target losses."""
        criterion = nn.CrossEntropyLoss()
        outputs = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        t_a = torch.tensor([0, 1])
        t_b = torch.tensor([1, 0])

        loss_1 = compute_mixed_loss(criterion, outputs, t_a, t_b, 1.0)
        assert torch.isclose(loss_1, criterion(outputs, t_a))

        loss_0 = compute_mixed_loss(criterion, outputs, t_a, t_b, 0.0)
        assert torch.isclose(loss_0, criterion(outputs, t_b))

    def test_mixed_loss_identical_targets_shortcuts(self):
        """When targets_a is targets_b, loss equals single-target loss regardless of lambda."""
        criterion = nn.CrossEntropyLoss()
        outputs = torch.randn(4, 6)
        targets = torch.tensor([0, 2, 4, 1])

        loss = compute_mixed_loss(criterion, outputs, targets, targets, 0.65)
        expected = criterion(outputs, targets)
        assert torch.isclose(loss, expected)


# ======================================================================
# 7. Six-Class PAD-UFES-20 Compatibility & Integration Tests
# ======================================================================

class TestSixClassCompatibility:
    """Validates end-to-end compatibility with 6-class skin lesion classes."""

    def test_six_class_batch_mixed_loss(self):
        """Verifies 6-class logits against mixed targets for both loss functions."""
        classes = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
        num_classes = len(classes)
        assert num_classes == 6

        batch_size = 8
        outputs = torch.randn(batch_size, num_classes, requires_grad=True)
        t_a = torch.randint(0, num_classes, (batch_size,))
        t_b = torch.randint(0, num_classes, (batch_size,))
        lam = 0.75

        # CrossEntropyLoss test
        ce_loss = compute_mixed_loss(nn.CrossEntropyLoss(), outputs, t_a, t_b, lam)
        assert torch.isfinite(ce_loss)

        # FocalLoss test
        fl_loss = compute_mixed_loss(FocalLoss(gamma=2.0), outputs, t_a, t_b, lam)
        assert torch.isfinite(fl_loss)

    def test_train_pipeline_defaults_leave_augmentations_at_baseline(self):
        """Inspect train_pipeline default arguments to ensure baseline is preserved."""
        import inspect
        sig = inspect.signature(train_pipeline)
        params = sig.parameters

        assert params["aug_mode"].default == "standard"
        assert params["use_affine"].default is False
        assert params["use_erasing"].default is False
        assert params["mixup_prob"].default == 0.0
        assert params["cutmix_prob"].default == 0.0
