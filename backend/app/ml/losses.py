"""
DermAI - Advanced Loss Functions for Class-Imbalanced Dermatological Classification
Supports:
1. Multi-class Focal Loss (Lin et al.)
2. Class-Balanced Loss via Effective Number of Samples (Cui et al., CVPR 2019)
3. Label Smoothing Cross Entropy
4. Weighted Cross Entropy Loss
"""

from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss:
        FL(p_t) = - alpha_t * (1 - p_t)^gamma * log(p_t)
    Down-weights easy examples to focus gradients on hard, minority-class cases.
    """

    def __init__(
        self,
        alpha: Optional[Union[torch.Tensor, list, np.ndarray]] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing

        if alpha is not None:
            if not isinstance(alpha, torch.Tensor):
                alpha = torch.tensor(alpha, dtype=torch.float32)
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Raw logits (B, C)
            targets: Class indices (B,)
        """
        num_classes = inputs.size(1)
        log_p = F.log_softmax(inputs, dim=1)
        p = torch.exp(log_p)

        # Gather target probabilities
        targets_expanded = targets.view(-1, 1)
        log_pt = log_p.gather(1, targets_expanded).squeeze(1)
        pt = p.gather(1, targets_expanded).squeeze(1)

        # Modulating factor (1 - p_t)^gamma
        focal_weight = torch.pow(1.0 - pt, self.gamma)

        # Alpha weighting
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = -alpha_t * focal_weight * log_pt
        else:
            focal_loss = -focal_weight * log_pt

        # Optional label smoothing regularization
        if self.label_smoothing > 0.0:
            smooth_loss = -log_p.mean(dim=1)
            focal_loss = (1.0 - self.label_smoothing) * focal_loss + self.label_smoothing * smooth_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class ClassBalancedLoss(nn.Module):
    """
    Class-Balanced Loss (Cui et al., CVPR 2019).
    Reweights loss by the effective number of samples:
        E_n = (1 - beta^n) / (1 - beta)
        weight_c = (1 - beta) / (1 - beta^{N_c})
    Normalized so sum of weights equals number of classes.
    """

    def __init__(
        self,
        samples_per_class: Union[list, np.ndarray, torch.Tensor],
        beta: float = 0.999,
        loss_type: str = "focal",
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.beta = beta
        self.loss_type = loss_type
        self.gamma = gamma
        self.reduction = reduction

        # Compute effective sample weights
        effective_num = [1.0 - math.pow(beta, max(n, 1)) for n in samples_per_class]
        weights = [(1.0 - beta) / max(en, 1e-8) for en in effective_num]
        total_weight = sum(weights)
        num_classes = len(samples_per_class)
        norm_weights = [w / total_weight * num_classes for w in weights]

        self.register_buffer("cb_weights", torch.tensor(norm_weights, dtype=torch.float32))

        if loss_type == "focal":
            self.focal = FocalLoss(alpha=self.cb_weights, gamma=gamma, reduction=reduction)
        else:
            self.focal = None

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "focal" and self.focal is not None:
            return self.focal(inputs, targets)
        else:
            return F.cross_entropy(inputs, targets, weight=self.cb_weights, reduction=self.reduction)


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross entropy with label smoothing to prevent overconfidence on noisy/boundary lesions.
    """

    def __init__(self, smoothing: float = 0.1, reduction: str = "mean") -> None:
        super().__init__()
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        confidence = 1.0 - self.smoothing
        logprobs = F.log_softmax(inputs, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = confidence * nll_loss + self.smoothing * smooth_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss
