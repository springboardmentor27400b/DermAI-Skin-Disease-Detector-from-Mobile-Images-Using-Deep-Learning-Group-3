"""
backend/augmentations.py

DermAI Module 7 – Advanced Deep Learning Intelligence Engine
Advanced Data Augmentation Pipeline for Dermatological Classification
======================================================================
Provides modular, configurable data augmentation techniques tailored for
dermatological skin lesion classification (PAD-UFES-20 dataset):

1. Spatial & Morphological Transforms (Single Image Level):
   - Baseline: Resize, RandomHorizontalFlip, RandomVerticalFlip, RandomRotation, ColorJitter
   - RandomAffine: Conservative rotation (+/- 20 deg), translation (+/- 5%), scale (0.95 - 1.05)
     to preserve entire lesion geometry and avoid boundary clipping
   - RandomErasing: Conservative small-scale erasing (scale 0.02 - 0.20, prob 0.2)
     simulating minor occlusions (hair, ruler artifacts, markers) without destroying lesion core

2. Batch-Level Mixing Augmentations:
   - MixUp (Zhang et al., ICLR 2018): Linear interpolation between pairs of images and labels
   - CutMix (Yun et al., ICCV 2019): Patch replacement from another image with area-proportional labels
   - Mutual Exclusivity: Never applies MixUp and CutMix concurrently to the same batch
   - Mixed Loss Computation: Supports both nn.CrossEntropyLoss and FocalLoss (Phase 7.2a)

3. Default Preservation:
   - Preserves baseline standard transforms as 100% default behavior
   - Validation and test transforms remain strictly deterministic
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import random
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms


DEFAULT_IMAGE_SIZE: int = 224

# Conservative medical bounds for RandomAffine
DEFAULT_AFFINE_DEGREES: float = 20.0
DEFAULT_AFFINE_TRANSLATE: Tuple[float, float] = (0.05, 0.05)
DEFAULT_AFFINE_SCALE: Tuple[float, float] = (0.95, 1.05)

# Conservative medical bounds for RandomErasing
DEFAULT_ERASING_P: float = 0.2
DEFAULT_ERASING_SCALE: Tuple[float, float] = (0.02, 0.20)
DEFAULT_ERASING_RATIO: Tuple[float, float] = (0.3, 3.3)

# Default mixing hyperparameters
DEFAULT_MIXUP_ALPHA: float = 0.2
DEFAULT_CUTMIX_ALPHA: float = 1.0

# Supported augmentation mode identifiers
SUPPORTED_AUG_MODES: Tuple[str, ...] = (
    "standard",
    "advanced",
    "full",
)


# ----------------------------------------------------------------------
# 1. Transform Builders
# ----------------------------------------------------------------------

def get_train_transform(
    mode: str = "standard",
    use_affine: bool = False,
    use_erasing: bool = False,
    affine_degrees: float = DEFAULT_AFFINE_DEGREES,
    affine_translate: Tuple[float, float] = DEFAULT_AFFINE_TRANSLATE,
    affine_scale: Tuple[float, float] = DEFAULT_AFFINE_SCALE,
    erasing_p: float = DEFAULT_ERASING_P,
    erasing_scale: Tuple[float, float] = DEFAULT_ERASING_SCALE,
    erasing_ratio: Tuple[float, float] = DEFAULT_ERASING_RATIO,
    erasing_value: Union[int, float, str] = 0,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> transforms.Compose:
    """
    Construct training image transformation pipeline.

    Modes:
    - 'standard': Exact baseline pipeline (Flip, Rotate(20), ColorJitter, Normalize).
    - 'advanced': Enables RandomAffine and RandomErasing with conservative medical bounds.
    - 'full': Advanced spatial transforms paired with batch-level mixing (configured separately).

    Explicit boolean flags `use_affine` and `use_erasing` take precedence when supplied.
    """
    if mode not in SUPPORTED_AUG_MODES:
        raise ValueError(
            f"Unsupported augmentation mode: '{mode}'. Supported modes: {list(SUPPORTED_AUG_MODES)}"
        )

    # Resolve flags based on mode if not explicitly enabled
    effective_use_affine = use_affine or (mode in ("advanced", "full"))
    effective_use_erasing = use_erasing or (mode in ("advanced", "full"))

    # Validate parameters
    if affine_degrees < 0:
        raise ValueError(f"affine_degrees must be non-negative, got {affine_degrees}")
    if not (0.0 <= erasing_p <= 1.0):
        raise ValueError(f"erasing_p must be between 0.0 and 1.0, got {erasing_p}")

    transform_list: List[Any] = [
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
    ]

    # Spatial transformation: RandomAffine or baseline RandomRotation
    if effective_use_affine:
        transform_list.append(
            transforms.RandomAffine(
                degrees=affine_degrees,
                translate=affine_translate,
                scale=affine_scale,
            )
        )
    else:
        transform_list.append(
            transforms.RandomRotation(degrees=affine_degrees)
        )

    # Photometric augmentation (ColorJitter identical to baseline)
    transform_list.append(
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10,
            hue=0.05,
        )
    )

    # Conversion to Tensor & ImageNet Normalization
    transform_list.append(transforms.ToTensor())
    transform_list.append(
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
    )

    # Occlusion simulation: RandomErasing (applied on Tensor post-normalization)
    if effective_use_erasing:
        transform_list.append(
            transforms.RandomErasing(
                p=erasing_p,
                scale=erasing_scale,
                ratio=erasing_ratio,
                value=erasing_value,
            )
        )

    return transforms.Compose(transform_list)


def get_eval_transform(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    """
    Construct deterministic validation/test transformation pipeline.
    Identical to baseline evaluation pipeline: Resize -> ToTensor -> Normalize.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


# ----------------------------------------------------------------------
# 2. Batch-Level Augmentations: MixUp & CutMix
# ----------------------------------------------------------------------

class MixUp:
    """
    Minibatch MixUp augmentation (Zhang et al., ICLR 2018).

    Interpolates pairs of input images:
        X_tilde = lam * X_i + (1 - lam) * X_j
    Targets:
        (y_a, y_b) with mixing coefficient lam ~ Beta(alpha, alpha)
    """

    def __init__(self, alpha: float = DEFAULT_MIXUP_ALPHA, prob: float = 1.0):
        if alpha < 0.0:
            raise ValueError(f"alpha must be non-negative, got {alpha}")
        if not (0.0 <= prob <= 1.0):
            raise ValueError(f"prob must be between 0.0 and 1.0, got {prob}")
        self.alpha = float(alpha)
        self.prob = float(prob)

    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Apply MixUp to an input batch.

        Args:
            images: Tensor of shape (B, C, H, W)
            labels: Tensor of shape (B,)

        Returns:
            Tuple of (mixed_images, targets_a, targets_b, lam)
        """
        if images.ndim != 4:
            raise ValueError(f"images must be a 4D tensor (B, C, H, W), got shape {images.shape}")
        if labels.ndim != 1:
            raise ValueError(f"labels must be a 1D tensor (B,), got shape {labels.shape}")
        if images.size(0) != labels.size(0):
            raise ValueError(f"Batch size mismatch: images={images.size(0)}, labels={labels.size(0)}")

        batch_size = images.size(0)
        if batch_size < 2 or self.prob <= 0.0 or random.random() > self.prob:
            return images, labels, labels, 1.0

        if self.alpha > 0.0:
            lam = float(np.random.beta(self.alpha, self.alpha))
        else:
            lam = 1.0

        perm = torch.randperm(batch_size, device=images.device)
        mixed_images = lam * images + (1.0 - lam) * images[perm]

        return mixed_images, labels, labels[perm], lam


class CutMix:
    """
    Minibatch CutMix augmentation (Yun et al., ICCV 2019).

    Cuts a rectangular patch from image j and pastes onto image i:
        X_tilde = M * X_i + (1 - M) * X_j
    Targets:
        (y_a, y_b) with mixing coefficient lam = 1 - (area_patch / area_image)
    """

    def __init__(self, alpha: float = DEFAULT_CUTMIX_ALPHA, prob: float = 1.0):
        if alpha < 0.0:
            raise ValueError(f"alpha must be non-negative, got {alpha}")
        if not (0.0 <= prob <= 1.0):
            raise ValueError(f"prob must be between 0.0 and 1.0, got {prob}")
        self.alpha = float(alpha)
        self.prob = float(prob)

    @staticmethod
    def _sample_bounding_box(
        width: int,
        height: int,
        lam_raw: float,
    ) -> Tuple[int, int, int, int]:
        """
        Generate bounding box coordinates for CutMix given target lambda.
        """
        cut_rat = np.sqrt(1.0 - lam_raw)
        cut_w = int(round(width * cut_rat))
        cut_h = int(round(height * cut_rat))

        # Uniform center location
        cx = int(np.random.randint(0, width))
        cy = int(np.random.randint(0, height))

        # Bounding box coordinates clamped to image borders
        bbx1 = int(np.clip(cx - cut_w // 2, 0, width))
        bby1 = int(np.clip(cy - cut_h // 2, 0, height))
        bbx2 = int(np.clip(cx + cut_w // 2, 0, width))
        bby2 = int(np.clip(cy + cut_h // 2, 0, height))

        return bbx1, bby1, bbx2, bby2

    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Apply CutMix to an input batch.

        Args:
            images: Tensor of shape (B, C, H, W)
            labels: Tensor of shape (B,)

        Returns:
            Tuple of (mixed_images, targets_a, targets_b, lam)
        """
        if images.ndim != 4:
            raise ValueError(f"images must be a 4D tensor (B, C, H, W), got shape {images.shape}")
        if labels.ndim != 1:
            raise ValueError(f"labels must be a 1D tensor (B,), got shape {labels.shape}")
        if images.size(0) != labels.size(0):
            raise ValueError(f"Batch size mismatch: images={images.size(0)}, labels={labels.size(0)}")

        batch_size, _, height, width = images.shape
        if batch_size < 2 or self.prob <= 0.0 or random.random() > self.prob:
            return images, labels, labels, 1.0

        if self.alpha > 0.0:
            lam_raw = float(np.random.beta(self.alpha, self.alpha))
        else:
            lam_raw = 1.0

        bbx1, bby1, bbx2, bby2 = self._sample_bounding_box(width, height, lam_raw)

        # Actual effective lambda matching exact pixel ratio
        cut_area = (bbx2 - bbx1) * (bby2 - bby1)
        total_area = width * height
        lam = 1.0 - (float(cut_area) / float(total_area))

        perm = torch.randperm(batch_size, device=images.device)
        mixed_images = images.clone()
        mixed_images[:, :, bby1:bby2, bbx1:bbx2] = images[perm, :, bby1:bby2, bbx1:bbx2]

        return mixed_images, labels, labels[perm], lam


class BatchAugmentor:
    """
    Coordinates batch-level MixUp and CutMix augmentations with strict mutual exclusivity.
    At most one mixing augmentation can fire per training batch.
    """

    def __init__(
        self,
        mixup_alpha: float = DEFAULT_MIXUP_ALPHA,
        mixup_prob: float = 0.0,
        cutmix_alpha: float = DEFAULT_CUTMIX_ALPHA,
        cutmix_prob: float = 0.0,
    ):
        if not (0.0 <= mixup_prob <= 1.0):
            raise ValueError(f"mixup_prob must be between 0.0 and 1.0, got {mixup_prob}")
        if not (0.0 <= cutmix_prob <= 1.0):
            raise ValueError(f"cutmix_prob must be between 0.0 and 1.0, got {cutmix_prob}")
        if (mixup_prob + cutmix_prob) > 1.0:
            raise ValueError(
                f"Combined mixup_prob ({mixup_prob}) + cutmix_prob ({cutmix_prob}) "
                f"cannot exceed 1.0 (got {mixup_prob + cutmix_prob:.3f})"
            )

        self.mixup_prob = float(mixup_prob)
        self.cutmix_prob = float(cutmix_prob)
        self.mixup = MixUp(alpha=mixup_alpha, prob=1.0)
        self.cutmix = CutMix(alpha=cutmix_alpha, prob=1.0)
        self.last_applied: str = "none"

    @property
    def is_active(self) -> bool:
        """Returns True if any batch mixing augmentation is enabled with probability > 0."""
        return (self.mixup_prob > 0.0) or (self.cutmix_prob > 0.0)

    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Probabilistically apply MixUp, CutMix, or neither (identity) to batch.
        Guarantees that MixUp and CutMix are never applied simultaneously to the same batch.
        """
        if not self.is_active or images.size(0) < 2:
            self.last_applied = "none"
            return images, labels, labels, 1.0

        r = random.random()
        if r < self.mixup_prob:
            self.last_applied = "mixup"
            return self.mixup(images, labels)
        elif r < (self.mixup_prob + self.cutmix_prob):
            self.last_applied = "cutmix"
            return self.cutmix(images, labels)
        else:
            self.last_applied = "none"
            return images, labels, labels, 1.0


# ----------------------------------------------------------------------
# 3. Mixed Loss Computation
# ----------------------------------------------------------------------

def compute_mixed_loss(
    criterion: nn.Module,
    outputs: torch.Tensor,
    targets_a: torch.Tensor,
    targets_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """
    Computes weighted linear combination of loss for mixed-target augmentations:
        L = lam * criterion(outputs, targets_a) + (1.0 - lam) * criterion(outputs, targets_b)

    Compatible with both standard nn.CrossEntropyLoss and Phase 7.2a FocalLoss.

    Args:
        criterion: Callable loss function (outputs, targets) -> scalar loss
        outputs: Model prediction logits (B, C)
        targets_a: Primary ground truth class indices (B,)
        targets_b: Secondary ground truth class indices (B,)
        lam: Mixing weight in [0.0, 1.0]

    Returns:
        Scalar PyTorch loss Tensor with gradient history preserved.
    """
    if lam >= 1.0 or targets_a is targets_b:
        return criterion(outputs, targets_a)

    if lam <= 0.0:
        return criterion(outputs, targets_b)

    loss_a = criterion(outputs, targets_a)
    loss_b = criterion(outputs, targets_b)
    return lam * loss_a + (1.0 - lam) * loss_b
