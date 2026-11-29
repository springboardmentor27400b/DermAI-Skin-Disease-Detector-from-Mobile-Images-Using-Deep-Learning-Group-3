"""
backend/losses.py

DermAI Module 7 – Advanced Deep Learning Intelligence Engine
Custom Loss Functions for Dermatological Disease Classification
================================================================
Provides a reusable, numerically stable PyTorch implementation of Multiclass Focal Loss
(Lin et al., ICCV 2017) with configurable focusing parameter gamma, optional class-specific
alpha weights, and support for standard reduction modes ('mean', 'sum', 'none').

MATHEMATICAL FORMULATION:
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

Where:
    - p_t is the model's estimated probability for the ground-truth class.
    - gamma >= 0 is the focusing parameter (gamma=0 is mathematically equivalent to CrossEntropyLoss).
    - alpha_t is an optional class-balancing weight.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


SUPPORTED_LOSS_TYPES: Tuple[str, ...] = (
    "weighted_cross_entropy",
    "focal_loss",
)

SUPPORTED_REDUCTIONS: Tuple[str, ...] = (
    "mean",
    "sum",
    "none",
)


class FocalLoss(nn.Module):
    """
    Numerically stable Multiclass Focal Loss.

    Parameters:
    -----------
    gamma: float
        Focusing parameter gamma >= 0. Higher values down-weight easy examples,
        focusing the gradient signal on hard-to-classify samples.
        gamma = 0.0 recovers standard Cross-Entropy Loss.
    alpha: Optional[Union[torch.Tensor, List[float]]]
        Optional class weighting factor. Can be a 1D Tensor/list of shape (C,)
        matching the number of classes.
    reduction: str
        Reduction mode: 'mean', 'sum', or 'none'.
    normalized_alpha: bool
        If True and alpha is provided with reduction='mean', divides the loss by
        the sum of alpha weights in the batch (matching PyTorch nn.CrossEntropyLoss
        weighted mean behavior). If False, divides by batch size N.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[Union[torch.Tensor, List[float]]] = None,
        reduction: str = "mean",
        normalized_alpha: bool = True,
    ):
        super().__init__()

        # Validate gamma
        if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
            raise TypeError(
                f"gamma must be a numeric float or int, got {type(gamma).__name__} ({gamma!r})"
            )
        if gamma < 0.0:
            raise ValueError(
                f"gamma must be non-negative (>= 0.0), got {gamma}"
            )
        self.gamma = float(gamma)

        # Validate reduction
        if reduction not in SUPPORTED_REDUCTIONS:
            raise ValueError(
                f"Unsupported reduction mode: '{reduction}'. "
                f"Supported reductions are: {list(SUPPORTED_REDUCTIONS)}"
            )
        self.reduction = reduction
        self.normalized_alpha = bool(normalized_alpha)

        # Validate and register alpha weights
        if alpha is not None:
            if isinstance(alpha, (list, tuple)):
                alpha_tensor = torch.tensor(alpha, dtype=torch.float32)
            elif isinstance(alpha, torch.Tensor):
                alpha_tensor = alpha.clone().detach().float()
            else:
                raise TypeError(
                    f"alpha must be a torch.Tensor, list of floats, or None, got {type(alpha).__name__}"
                )

            if alpha_tensor.ndim != 1:
                raise ValueError(
                    f"alpha must be a 1-dimensional tensor of shape (num_classes,), got shape {alpha_tensor.shape}"
                )
            if (alpha_tensor < 0.0).any():
                raise ValueError(
                    f"alpha weights must be non-negative, got minimum value {alpha_tensor.min().item()}"
                )

            # Register as buffer so it moves with model.to(device)
            self.register_buffer("alpha", alpha_tensor)
        else:
            self.register_buffer("alpha", None)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute Multiclass Focal Loss.

        Parameters:
        -----------
        inputs: torch.Tensor
            Raw logits tensor of shape (N, C) or (N, C, d1, ...).
        targets: torch.Tensor
            Ground truth class indices of shape (N,) or (N, d1, ...) with dtype torch.long.

        Returns:
        --------
        torch.Tensor with reduced loss (scalar if reduction in ('mean', 'sum')),
        or unreduced loss tensor matching targets shape if reduction == 'none'.
        """
        # Validate inputs
        if not isinstance(inputs, torch.Tensor):
            raise TypeError(f"inputs must be a torch.Tensor, got {type(inputs).__name__}")
        if not isinstance(targets, torch.Tensor):
            raise TypeError(f"targets must be a torch.Tensor, got {type(targets).__name__}")

        if inputs.ndim < 2:
            raise ValueError(
                f"inputs must have at least 2 dimensions (N, C, ...), got shape {inputs.shape}"
            )

        num_classes = inputs.shape[1]

        # Check target dimensionality matches inputs
        expected_target_dim = inputs.ndim - 1
        if targets.ndim != expected_target_dim:
            raise ValueError(
                f"targets ndim ({targets.ndim}) does not match inputs ndim ({inputs.ndim}) - 1"
            )

        # Check targets are integer type
        if targets.dtype not in (torch.int64, torch.int32, torch.long):
            targets = targets.long()

        # Check target index bounds
        if targets.numel() > 0:
            min_tgt = targets.min().item()
            max_tgt = targets.max().item()
            if min_tgt < 0 or max_tgt >= num_classes:
                raise IndexError(
                    f"Target class index out of range [0, {num_classes - 1}]: "
                    f"min={min_tgt}, max={max_tgt}"
                )

        # Check alpha compatibility with number of classes
        if self.alpha is not None:
            if self.alpha.numel() != num_classes:
                raise ValueError(
                    f"alpha length ({self.alpha.numel()}) must match number of classes ({num_classes})"
                )

        # Handle empty batch edge case
        if inputs.shape[0] == 0:
            if self.reduction in ("mean", "sum"):
                return torch.tensor(0.0, dtype=inputs.dtype, device=inputs.device, requires_grad=inputs.requires_grad)
            return torch.empty_like(targets, dtype=inputs.dtype)

        # Reshape inputs to (N_all, C) and targets to (N_all,) if spatial dimensions exist
        if inputs.ndim > 2:
            # (N, C, d1, d2) -> (N, d1, d2, C) -> (-1, C)
            dims = [0] + list(range(2, inputs.ndim)) + [1]
            flat_inputs = inputs.permute(*dims).contiguous().view(-1, num_classes)
            flat_targets = targets.contiguous().view(-1)
        else:
            flat_inputs = inputs
            flat_targets = targets

        # Numerically stable log-softmax: log(softmax(x))
        log_p = F.log_softmax(flat_inputs, dim=-1)

        # Gather ground-truth log probabilities log(p_t)
        # index shape must be (N, 1) for gather
        log_pt = log_p.gather(dim=-1, index=flat_targets.unsqueeze(-1)).squeeze(-1)

        # Compute p_t from log(p_t) safely: p_t in [0, 1]
        pt = log_pt.exp()

        # Modulating factor: (1 - p_t)^gamma clamped to [0, 1] for numerical stability
        focal_weight = (1.0 - pt).clamp(min=0.0, max=1.0) ** self.gamma

        # Unweighted loss: -(1 - p_t)^gamma * log(p_t)
        loss = -focal_weight * log_pt

        # Apply class-specific alpha weighting if provided
        alpha_t = None
        if self.alpha is not None:
            alpha_tensor = self.alpha.to(device=inputs.device, dtype=inputs.dtype)
            alpha_t = alpha_tensor.gather(dim=0, index=flat_targets)
            loss = alpha_t * loss

        # Apply reduction
        if self.reduction == "mean":
            if alpha_t is not None and self.normalized_alpha:
                # Weighted mean matching nn.CrossEntropyLoss behavior: sum(w_i * loss_i) / sum(w_i)
                alpha_sum = alpha_t.sum().clamp(min=1e-8)
                return loss.sum() / alpha_sum
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        elif self.reduction == "none":
            # Reshape back to original target shape if inputs were multi-dimensional
            if inputs.ndim > 2:
                return loss.view(targets.shape)
            return loss
        else:
            raise ValueError(f"Unknown reduction: {self.reduction}")


def get_loss_criterion(
    loss_type: str = "weighted_cross_entropy",
    class_weights: Optional[torch.Tensor] = None,
    focal_gamma: float = 2.0,
    focal_alpha: Optional[Union[str, torch.Tensor, List[float]]] = "class_weights",
    reduction: str = "mean",
    device: Optional[torch.device] = None,
) -> nn.Module:
    """
    Factory helper to instantiate and configure training loss functions.

    Parameters:
    -----------
    loss_type: str
        Target loss identifier: 'weighted_cross_entropy' (default) or 'focal_loss'.
    class_weights: Optional[torch.Tensor]
        Class weights tensor of shape (num_classes,) computed from training split.
    focal_gamma: float
        Focal loss focusing parameter gamma (default: 2.0).
    focal_alpha: Optional[Union[str, torch.Tensor, List[float]]]
        Alpha configuration for focal loss:
        - 'class_weights': Uses provided class_weights as alpha.
        - 'none' or None: Unweighted Focal Loss (alpha = 1.0).
        - Explicit Tensor or list of floats: Custom alpha weights.
    reduction: str
        Reduction mode: 'mean' (default), 'sum', or 'none'.
    device: Optional[torch.device]
        Target compute device.

    Returns:
    --------
    nn.Module configured loss criterion.
    """
    cleaned_type = str(loss_type).strip().lower()

    if cleaned_type == "weighted_cross_entropy":
        w = class_weights.to(device) if (class_weights is not None and device is not None) else class_weights
        return nn.CrossEntropyLoss(weight=w, reduction=reduction)

    elif cleaned_type == "focal_loss":
        alpha_tensor = None
        if focal_alpha == "class_weights" or focal_alpha is True:
            alpha_tensor = class_weights
        elif focal_alpha in ("none", None, False):
            alpha_tensor = None
        elif isinstance(focal_alpha, (list, tuple, torch.Tensor)):
            alpha_tensor = torch.as_tensor(focal_alpha, dtype=torch.float32)
        else:
            raise ValueError(
                f"Unsupported focal_alpha setting: {focal_alpha!r}. "
                f"Supported: 'class_weights', 'none', None, or a numeric sequence."
            )

        if alpha_tensor is not None and device is not None:
            alpha_tensor = alpha_tensor.to(device)

        return FocalLoss(
            gamma=focal_gamma,
            alpha=alpha_tensor,
            reduction=reduction,
            normalized_alpha=True,
        )

    else:
        raise ValueError(
            f"Unsupported loss_type: '{loss_type}'. "
            f"Supported loss types are: {list(SUPPORTED_LOSS_TYPES)}"
        )

