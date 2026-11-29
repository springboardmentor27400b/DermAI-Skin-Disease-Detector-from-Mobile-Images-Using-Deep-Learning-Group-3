"""
backend/ensemble.py

DermAI Module 7 – Phase 7.6A: Core Ensemble Engine Implementation
==================================================================
Provides decoupled, scientifically rigorous, and resource-safe ensemble learning
primitives for dermatological lesion classification on the six-class PAD-UFES-20 scheme.

Features:
- Soft voting using weighted probability averaging with simplex validation.
- Logit averaging with numerically stable softmax and temperature scaling.
- Hard voting (majority/plurality) with deterministic confidence-guided and
  conservative melanoma-prioritizing tie-breaking rules.
- Memory-safe sequential inference engine to minimize peak RAM on CPU environments.
- Comprehensive validation of tensor dimensions, finite bounds (rejecting NaN/Inf),
  class counts, and probability conservation.
- Strict preservation of the canonical six PAD-UFES-20 classes:
  ACK (0), BCC (1), MEL (2), NEV (3), SCC (4), SEK (5).
- Full compliance with DermAI clinical safety standards and mandatory disclaimer.
"""

from pathlib import Path
import gc
import json
import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from preprocessing import (
    SkinImagePreprocessor,
    DEFAULT_TARGET_SIZE,
    get_default_preprocessor,
)
from model_factory import (
    SUPPORTED_ARCHITECTURES,
    create_model,
    normalize_arch_name,
)
from predict import (
    DISEASE_METADATA,
    get_disease_metadata,
    get_top_n_predictions,
    calculate_risk_stratification,
    validate_probability_distribution,
    PREDICTION_DISCLAIMER,
)


# Canonical PAD-UFES-20 Six-Class Diagnostic Scheme
PAD_CLASSES: List[str] = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(PAD_CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(PAD_CLASSES)}
NUM_CLASSES: int = len(PAD_CLASSES)

DEFAULT_DEVICE: torch.device = torch.device("cpu")


# -----------------------------------------------------------------------------
# 1. Validation Utilities
# -----------------------------------------------------------------------------

def validate_weights(
    weights: Optional[Sequence[float]],
    num_models: int,
    normalize: bool = False,
    tolerance: float = 1e-4,
) -> np.ndarray:
    """
    Validate and return model ensemble weights as a 1D NumPy array.

    Parameters:
    -----------
    weights: Optional sequence of numeric weights. If None, uniform weights (1/M) are used.
    num_models: Expected number of models (M >= 1).
    normalize: If True, scales weights to sum to 1.0. If False, validates sum == 1.0 within tolerance.
    tolerance: Allowed deviation of sum(weights) from 1.0 when normalize=False.

    Returns:
    --------
    np.ndarray of shape (num_models,) with float64 weights.
    """
    if num_models < 1:
        raise ValueError(f"num_models must be at least 1, got {num_models}.")

    if weights is None:
        return np.full(num_models, 1.0 / num_models, dtype=np.float64)

    try:
        w_arr = np.asarray(weights, dtype=np.float64)
    except Exception as e:
        raise ValueError(f"Failed to parse weights into numeric array: {e}")

    if w_arr.ndim != 1 or len(w_arr) != num_models:
        raise ValueError(
            f"Weights length mismatch: expected {num_models} weights, got shape {w_arr.shape}."
        )

    if not np.all(np.isfinite(w_arr)):
        raise ValueError("Ensemble weights must be finite (no NaN or Inf values).")

    if np.any(w_arr < 0.0):
        raise ValueError(f"Ensemble weights must be non-negative, got {w_arr.tolist()}.")

    weight_sum = float(np.sum(w_arr))
    if weight_sum <= 0.0:
        raise ValueError("Sum of ensemble weights must be strictly positive.")

    if normalize:
        w_arr = w_arr / weight_sum
    else:
        if abs(weight_sum - 1.0) > tolerance:
            raise ValueError(
                f"Ensemble weights must sum to 1.0 within +/-{tolerance} tolerance. "
                f"Got sum {weight_sum:.6f}."
            )

    return w_arr


def validate_probability_matrix(
    probs: Union[np.ndarray, torch.Tensor],
    num_classes: int = NUM_CLASSES,
    prob_tolerance: float = 1e-3,
) -> np.ndarray:
    """
    Validate and sanitize a predicted probability matrix.

    Accepts:
    - 2D array of shape (B, num_classes)
    - 1D array of shape (num_classes,), automatically expanded to (1, num_classes)

    Returns:
    --------
    np.ndarray of shape (B, num_classes) with float64 probabilities summing to ~1.0 per row.
    """
    if probs is None:
        raise ValueError("Probability matrix cannot be None.")

    if isinstance(probs, torch.Tensor):
        p_arr = probs.detach().cpu().numpy().astype(np.float64)
    else:
        p_arr = np.asarray(probs, dtype=np.float64)

    if p_arr.ndim == 1:
        if len(p_arr) != num_classes:
            raise ValueError(
                f"Expected 1D probability array of length {num_classes}, got length {len(p_arr)}."
            )
        p_arr = p_arr.reshape(1, num_classes)
    elif p_arr.ndim == 2:
        if p_arr.shape[1] != num_classes:
            raise ValueError(
                f"Expected 2D probability matrix of shape (B, {num_classes}), got shape {p_arr.shape}."
            )
    else:
        raise ValueError(
            f"Probability array must be 1D or 2D, got shape {p_arr.shape}."
        )

    if p_arr.shape[0] == 0:
        raise ValueError("Probability array must not be empty.")

    if not np.all(np.isfinite(p_arr)):
        raise ValueError("Probabilities must be finite numeric values (no NaN or Inf).")

    if np.any(p_arr < -prob_tolerance) or np.any(p_arr > (1.0 + prob_tolerance)):
        raise ValueError(
            f"Probabilities must be in range [0.0, 1.0], found min {np.min(p_arr):.4f}, max {np.max(p_arr):.4f}."
        )

    # Clip slight numerical noise
    p_arr = np.clip(p_arr, 0.0, 1.0)

    # Validate row sum approximately 1.0
    row_sums = np.sum(p_arr, axis=1)
    if not np.all(np.abs(row_sums - 1.0) <= prob_tolerance):
        raise ValueError(
            f"Each probability row must sum to 1.0 within +/-{prob_tolerance}. "
            f"Found row sums ranging from {np.min(row_sums):.6f} to {np.max(row_sums):.6f}."
        )

    return p_arr


def validate_logits_matrix(
    logits: Union[np.ndarray, torch.Tensor],
    num_classes: int = NUM_CLASSES,
) -> np.ndarray:
    """
    Validate and sanitize unnormalized logit matrix.

    Returns:
    --------
    np.ndarray of shape (B, num_classes) with float64 logits.
    """
    if logits is None:
        raise ValueError("Logits matrix cannot be None.")

    if isinstance(logits, torch.Tensor):
        l_arr = logits.detach().cpu().numpy().astype(np.float64)
    else:
        l_arr = np.asarray(logits, dtype=np.float64)

    if l_arr.ndim == 1:
        if len(l_arr) != num_classes:
            raise ValueError(
                f"Expected 1D logit array of length {num_classes}, got length {len(l_arr)}."
            )
        l_arr = l_arr.reshape(1, num_classes)
    elif l_arr.ndim == 2:
        if l_arr.shape[1] != num_classes:
            raise ValueError(
                f"Expected 2D logit matrix of shape (B, {num_classes}), got shape {l_arr.shape}."
            )
    else:
        raise ValueError(
            f"Logit array must be 1D or 2D, got shape {l_arr.shape}."
        )

    if l_arr.shape[0] == 0:
        raise ValueError("Logits array must not be empty.")

    if not np.all(np.isfinite(l_arr)):
        raise ValueError("Logits must be finite numeric values (no NaN or Inf).")

    return l_arr


# -----------------------------------------------------------------------------
# 2. Core Functional Aggregation Primitives
# -----------------------------------------------------------------------------

def soft_voting(
    probabilities_list: Sequence[Union[np.ndarray, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
    return_tensor: bool = False,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Compute soft voting consensus via weighted probability averaging.

    Formula:
        P_ens(y = c | x) = sum_{m=1}^M w_m * P_m(y = c | x)

    Parameters:
    -----------
    probabilities_list: Sequence of M probability arrays of shape (B, 6) or (6,).
    weights: Optional sequence of M non-negative weights summing to 1.0.
    return_tensor: If True, returns a torch.Tensor; otherwise returns np.ndarray.

    Returns:
    --------
    Consensus probability distribution of shape (B, 6).
    """
    if not probabilities_list:
        raise ValueError("probabilities_list must contain at least one model's probabilities.")

    num_models = len(probabilities_list)
    validated_weights = validate_weights(weights, num_models)

    # Validate all matrices and verify identical batch sizes
    validated_probs = [
        validate_probability_matrix(p, num_classes=NUM_CLASSES)
        for p in probabilities_list
    ]

    batch_size = validated_probs[0].shape[0]
    for i, p in enumerate(validated_probs[1:], start=1):
        if p.shape[0] != batch_size:
            raise ValueError(
                f"Batch size mismatch between models: model 0 has {batch_size}, "
                f"model {i} has {p.shape[0]}."
            )

    # Weighted linear combination
    consensus = np.zeros((batch_size, NUM_CLASSES), dtype=np.float64)
    for w, p in zip(validated_weights, validated_probs):
        consensus += w * p

    # Ensure exact simplex normalization (row sum == 1.0)
    row_sums = np.sum(consensus, axis=1, keepdims=True)
    consensus = consensus / np.clip(row_sums, 1e-12, None)

    if return_tensor:
        return torch.from_numpy(consensus).float()
    return consensus


def logit_averaging(
    logits_list: Sequence[Union[np.ndarray, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
    temperature: float = 1.0,
    return_tensor: bool = False,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Compute consensus probabilities via weighted logit averaging followed by softmax.

    Formula:
        z_ens = sum_{m=1}^M w_m * z_m
        P_ens = softmax(z_ens / temperature)

    Parameters:
    -----------
    logits_list: Sequence of M unnormalized logit arrays of shape (B, 6) or (6,).
    weights: Optional sequence of M non-negative weights summing to 1.0.
    temperature: Positive temperature scaling parameter (default: 1.0).
    return_tensor: If True, returns a torch.Tensor; otherwise returns np.ndarray.

    Returns:
    --------
    Consensus probability distribution of shape (B, 6).
    """
    if not logits_list:
        raise ValueError("logits_list must contain at least one model's logits.")

    if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Temperature must be a strictly positive finite number, got {temperature}.")

    num_models = len(logits_list)
    validated_weights = validate_weights(weights, num_models)

    validated_logits = [
        validate_logits_matrix(l, num_classes=NUM_CLASSES)
        for l in logits_list
    ]

    batch_size = validated_logits[0].shape[0]
    for i, l in enumerate(validated_logits[1:], start=1):
        if l.shape[0] != batch_size:
            raise ValueError(
                f"Batch size mismatch between models: model 0 has {batch_size}, "
                f"model {i} has {l.shape[0]}."
            )

    # Weighted logit combination
    fused_logits = np.zeros((batch_size, NUM_CLASSES), dtype=np.float64)
    for w, l in zip(validated_weights, validated_logits):
        fused_logits += w * l

    # Temperature scaling and numerically stable softmax
    scaled_logits = fused_logits / float(temperature)
    max_logits = np.max(scaled_logits, axis=1, keepdims=True)
    exp_logits = np.exp(scaled_logits - max_logits)
    consensus_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    if return_tensor:
        return torch.from_numpy(consensus_probs).float()
    return consensus_probs


def hard_voting(
    predictions_list: Sequence[Union[np.ndarray, torch.Tensor, Sequence[int]]],
    weights: Optional[Sequence[float]] = None,
    num_classes: int = NUM_CLASSES,
    probabilities_list: Optional[Sequence[Union[np.ndarray, torch.Tensor]]] = None,
    tie_breaker: str = "confidence",
) -> np.ndarray:
    """
    Compute hard voting consensus across multiple discrete class predictions.

    Supports:
    - Weighted plurality voting: score(c) = sum_{m: pred_m == c} w_m
    - Deterministic tie-breaking rules:
        * 'confidence': selects the tied class with highest cumulative probability across models.
        * 'lowest_index': selects min(tied_classes) deterministically.
        * 'melanoma_priority': if MEL (class 2) is tied for first place, selects MEL for clinical safety;
          otherwise falls back to 'confidence'.

    Parameters:
    -----------
    predictions_list: Sequence of M arrays of shape (B,) containing discrete class indices.
    weights: Optional sequence of M weights.
    num_classes: Number of distinct classes (default: 6).
    probabilities_list: Optional sequence of M probability arrays of shape (B, 6), required
      for 'confidence' tie-breaking.
    tie_breaker: 'confidence', 'lowest_index', or 'melanoma_priority'.

    Returns:
    --------
    np.ndarray of shape (B,) containing consensus integer class predictions.
    """
    if not predictions_list:
        raise ValueError("predictions_list must contain at least one model's predictions.")

    valid_tie_breakers = ("confidence", "lowest_index", "melanoma_priority")
    if tie_breaker not in valid_tie_breakers:
        raise ValueError(
            f"Unknown tie_breaker '{tie_breaker}'. Valid options: {valid_tie_breakers}"
        )

    num_models = len(predictions_list)
    validated_weights = validate_weights(weights, num_models)

    # Sanitize discrete prediction arrays
    pred_arrays: List[np.ndarray] = []
    for m_idx, preds in enumerate(predictions_list):
        if isinstance(preds, torch.Tensor):
            p_arr = preds.detach().cpu().numpy().astype(np.int64)
        else:
            p_arr = np.asarray(preds, dtype=np.int64)

        if p_arr.ndim != 1:
            raise ValueError(f"Predictions for model {m_idx} must be 1D, got shape {p_arr.shape}.")
        if np.any(p_arr < 0) or np.any(p_arr >= num_classes):
            raise ValueError(
                f"Predicted class index out of bounds [0, {num_classes - 1}] in model {m_idx}."
            )
        pred_arrays.append(p_arr)

    batch_size = len(pred_arrays[0])
    for m_idx, p_arr in enumerate(pred_arrays[1:], start=1):
        if len(p_arr) != batch_size:
            raise ValueError(
                f"Batch size mismatch: model 0 has {batch_size}, model {m_idx} has {len(p_arr)}."
            )

    # Sanitize probabilities if provided
    prob_arrays: Optional[List[np.ndarray]] = None
    if probabilities_list is not None:
        if len(probabilities_list) != num_models:
            raise ValueError(
                f"probabilities_list length ({len(probabilities_list)}) must match "
                f"predictions_list length ({num_models})."
            )
        prob_arrays = [
            validate_probability_matrix(p, num_classes=num_classes)
            for p in probabilities_list
        ]

    consensus_preds = np.zeros(batch_size, dtype=np.int64)

    for b in range(batch_size):
        # Accumulate weighted votes for each class
        vote_scores = np.zeros(num_classes, dtype=np.float64)
        for m in range(num_models):
            vote_class = pred_arrays[m][b]
            vote_scores[vote_class] += validated_weights[m]

        max_score = np.max(vote_scores)
        tied_classes = np.where(np.abs(vote_scores - max_score) < 1e-9)[0]

        if len(tied_classes) == 1:
            consensus_preds[b] = tied_classes[0]
            continue

        # Handle tie-breaking
        if tie_breaker == "melanoma_priority" and CLASS_TO_IDX["MEL"] in tied_classes:
            consensus_preds[b] = CLASS_TO_IDX["MEL"]
            continue

        if (tie_breaker in ("confidence", "melanoma_priority")) and prob_arrays is not None:
            # Tie break using cumulative probability across all models
            cum_probs = np.zeros(len(tied_classes), dtype=np.float64)
            for idx_t, c in enumerate(tied_classes):
                cum_probs[idx_t] = sum(
                    validated_weights[m] * prob_arrays[m][b, c]
                    for m in range(num_models)
                )
            best_tie_idx = int(np.argmax(cum_probs))
            consensus_preds[b] = tied_classes[best_tie_idx]
        else:
            # Deterministic fallback: lowest class index
            consensus_preds[b] = int(np.min(tied_classes))

    return consensus_preds


# -----------------------------------------------------------------------------
# 3. Object-Oriented Ensemble Wrappers
# -----------------------------------------------------------------------------

class SoftVotingEnsemble:
    """Soft voting ensemble aggregator using weighted probability averaging."""

    def __init__(self, weights: Optional[Sequence[float]] = None):
        self.weights = weights

    def aggregate(
        self,
        probabilities_list: Sequence[Union[np.ndarray, torch.Tensor]],
    ) -> np.ndarray:
        return soft_voting(probabilities_list, weights=self.weights, return_tensor=False)

    def predict_classes(
        self,
        probabilities_list: Sequence[Union[np.ndarray, torch.Tensor]],
    ) -> np.ndarray:
        consensus = self.aggregate(probabilities_list)
        return np.argmax(consensus, axis=1)


class LogitAveragingEnsemble:
    """Logit averaging ensemble aggregator with temperature scaling."""

    def __init__(
        self,
        weights: Optional[Sequence[float]] = None,
        temperature: float = 1.0,
    ):
        self.weights = weights
        self.temperature = temperature

    def aggregate(
        self,
        logits_list: Sequence[Union[np.ndarray, torch.Tensor]],
    ) -> np.ndarray:
        return logit_averaging(
            logits_list,
            weights=self.weights,
            temperature=self.temperature,
            return_tensor=False,
        )

    def predict_classes(
        self,
        logits_list: Sequence[Union[np.ndarray, torch.Tensor]],
    ) -> np.ndarray:
        consensus = self.aggregate(logits_list)
        return np.argmax(consensus, axis=1)


class HardVotingEnsemble:
    """Hard voting ensemble aggregator with configurable tie breaking."""

    def __init__(
        self,
        weights: Optional[Sequence[float]] = None,
        tie_breaker: str = "confidence",
    ):
        self.weights = weights
        self.tie_breaker = tie_breaker

    def aggregate(
        self,
        predictions_list: Sequence[Union[np.ndarray, torch.Tensor, Sequence[int]]],
        probabilities_list: Optional[Sequence[Union[np.ndarray, torch.Tensor]]] = None,
    ) -> np.ndarray:
        return hard_voting(
            predictions_list,
            weights=self.weights,
            probabilities_list=probabilities_list,
            tie_breaker=self.tie_breaker,
        )


# -----------------------------------------------------------------------------
# 4. Multi-Model Ensemble Predictor
# -----------------------------------------------------------------------------

class EnsemblePredictor:
    """
    Unified multi-model ensemble inference engine for DermAI.

    Features:
    - Accepts pre-instantiated nn.Module instances OR checkpoint file configurations.
    - Supports 'soft_voting', 'logit_averaging', and 'hard_voting' consensus strategies.
    - Optional sequential inference mode: forwards models one-by-one, accumulating
      consensus probabilities without retaining concurrent intermediate activation graphs,
      reducing peak RAM on memory-constrained systems.
    - End-to-end integration: accepts image file paths, PIL Images, or preprocessed tensors.
    - Generates full standardized clinical diagnostic outputs conforming with DermAI schema.
    """

    def __init__(
        self,
        models: Optional[Sequence[nn.Module]] = None,
        model_configs: Optional[Sequence[Union[Dict[str, Any], Tuple[Any, ...]]]] = None,
        weights: Optional[Sequence[float]] = None,
        method: str = "soft_voting",
        sequential: bool = True,
        device: Optional[torch.device] = None,
        preprocessor: Optional[SkinImagePreprocessor] = None,
    ):
        """
        Initialize the EnsemblePredictor.

        Either `models` or `model_configs` must be provided:
        - `models`: Sequence of nn.Module instances (already initialized).
        - `model_configs`: Sequence of specifications. Each item can be:
            * Dict with keys: {'checkpoint_path': ..., 'arch': 'resnet18', (optional) 'weight': ...}
            * Tuple: (checkpoint_path, arch, (optional) weight)
        """
        self.method = str(method).lower().strip()
        if self.method not in ("soft_voting", "logit_averaging", "hard_voting"):
            raise ValueError(
                f"Unsupported ensemble method: '{method}'. "
                f"Must be 'soft_voting', 'logit_averaging', or 'hard_voting'."
            )

        self.sequential = bool(sequential)
        self.device = device or DEFAULT_DEVICE
        self.preprocessor = preprocessor or get_default_preprocessor()

        self._models: List[nn.Module] = []
        self._model_metadata: List[Dict[str, Any]] = []

        if models is not None and model_configs is not None:
            raise ValueError("Provide either 'models' or 'model_configs', not both.")

        if models is not None:
            if not models:
                raise ValueError("'models' sequence must contain at least one model.")
            for idx, m in enumerate(models):
                if not isinstance(m, nn.Module):
                    raise TypeError(f"Item {idx} in models is not an nn.Module: {type(m).__name__}")
                m.to(self.device)
                m.eval()
                self._models.append(m)
                arch_name = getattr(m, "arch_name", f"model_{idx}")
                self._model_metadata.append({"arch": arch_name, "source": "instance"})

        elif model_configs is not None:
            if not model_configs:
                raise ValueError("'model_configs' sequence must contain at least one config.")
            extracted_weights = []
            for idx, cfg in enumerate(model_configs):
                if isinstance(cfg, dict):
                    ckpt_path = cfg.get("checkpoint_path")
                    arch = cfg.get("arch", "resnet18")
                    cfg_weight = cfg.get("weight")
                elif isinstance(cfg, (list, tuple)):
                    ckpt_path = cfg[0]
                    arch = cfg[1] if len(cfg) > 1 else "resnet18"
                    cfg_weight = cfg[2] if len(cfg) > 2 else None
                else:
                    raise TypeError(f"Config item {idx} must be a dict or tuple, got {type(cfg).__name__}")

                if not ckpt_path:
                    raise ValueError(f"Config item {idx} missing checkpoint_path.")
                ckpt_p = Path(ckpt_path)
                if not ckpt_p.is_file():
                    raise FileNotFoundError(f"Checkpoint file not found: {ckpt_p}")

                norm_arch = normalize_arch_name(arch)
                model_inst = create_model(arch=norm_arch, num_classes=NUM_CLASSES, pretrained=False)
                state_dict = torch.load(ckpt_p, map_location=self.device, weights_only=True)
                model_inst.load_state_dict(state_dict)
                model_inst.to(self.device)
                model_inst.eval()

                self._models.append(model_inst)
                self._model_metadata.append({
                    "arch": norm_arch,
                    "checkpoint_path": str(ckpt_p),
                    "source": "checkpoint",
                })
                extracted_weights.append(cfg_weight)

            if weights is None and any(w is not None for w in extracted_weights):
                if any(w is None for w in extracted_weights):
                    raise ValueError("Inconsistent weights: all configs must provide weight if any does.")
                weights = [float(w) for w in extracted_weights]
        else:
            raise ValueError("Either 'models' or 'model_configs' must be provided.")

        self.num_models = len(self._models)
        self.weights = validate_weights(weights, self.num_models, normalize=True)

    @property
    def model_count(self) -> int:
        return self.num_models

    def predict_tensor(
        self,
        image_tensor: torch.Tensor,
        top_n: int = 3,
        quality_tier: Optional[str] = None,
        quality_gate_passed: Optional[bool] = None,
        override_used: bool = False,
        quality_assessed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Execute ensemble prediction on an already preprocessed and normalized PyTorch tensor.

        Parameters:
        -----------
        image_tensor: Tensor of shape (B, 3, 224, 224) or (3, 224, 224).
        top_n: Number of ranked predictions to return (1 to 6).

        Returns:
        --------
        Dictionary conforming with DermAI clinical output schema.
        """
        if not isinstance(image_tensor, torch.Tensor):
            raise TypeError(f"image_tensor must be a torch.Tensor, got {type(image_tensor).__name__}")

        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)
        elif image_tensor.ndim != 4:
            raise ValueError(
                f"image_tensor must be 3D (C, H, W) or 4D (B, C, H, W), got shape {image_tensor.shape}."
            )

        if image_tensor.shape[1] != 3:
            raise ValueError(
                f"Expected 3 channels, got {image_tensor.shape[1]} in shape {image_tensor.shape}."
            )

        image_tensor = image_tensor.to(self.device)
        batch_size = image_tensor.shape[0]

        individual_probs: List[np.ndarray] = []
        individual_logits: List[np.ndarray] = []
        individual_preds: List[np.ndarray] = []

        with torch.inference_mode():
            if self.sequential:
                # Memory-safe sequential inference
                for m in self._models:
                    out = m(image_tensor)
                    logits_np = out.detach().cpu().numpy().astype(np.float64)
                    probs_t = torch.softmax(out, dim=1)
                    probs_np = probs_t.detach().cpu().numpy().astype(np.float64)
                    preds_np = np.argmax(probs_np, axis=1)

                    individual_logits.append(logits_np)
                    individual_probs.append(probs_np)
                    individual_preds.append(preds_np)

                    # Explicit cleanup for memory safety
                    del out, probs_t
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                for m in self._models:
                    out = m(image_tensor)
                    probs = torch.softmax(out, dim=1).detach().cpu().numpy().astype(np.float64)
                    individual_logits.append(out.detach().cpu().numpy().astype(np.float64))
                    individual_probs.append(probs)
                    individual_preds.append(np.argmax(probs, axis=1))

        # Perform consensus aggregation
        if self.method == "soft_voting":
            consensus_probs = soft_voting(individual_probs, weights=self.weights)
            consensus_preds = np.argmax(consensus_probs, axis=1)
        elif self.method == "logit_averaging":
            consensus_probs = logit_averaging(individual_logits, weights=self.weights)
            consensus_preds = np.argmax(consensus_probs, axis=1)
        elif self.method == "hard_voting":
            consensus_preds = hard_voting(
                individual_preds,
                weights=self.weights,
                probabilities_list=individual_probs,
                tie_breaker="confidence",
            )
            # Use soft voting probabilities as consensus probabilities for display
            consensus_probs = soft_voting(individual_probs, weights=self.weights)
        else:
            raise RuntimeError(f"Unknown ensemble method {self.method}")

        # If batch_size == 1, format as single-image clinical response
        if batch_size == 1:
            pred_idx = int(consensus_preds[0])
            pred_class = IDX_TO_CLASS[pred_idx]
            confidence_pct = round(float(consensus_probs[0, pred_idx]) * 100.0, 2)

            class_probabilities = {
                IDX_TO_CLASS[idx]: round(float(prob) * 100.0, 2)
                for idx, prob in enumerate(consensus_probs[0])
            }

            # Enforce strict 100% sum invariant for percentages
            diff = round(100.0 - sum(class_probabilities.values()), 2)
            if abs(diff) > 0.0:
                class_probabilities[pred_class] = round(class_probabilities[pred_class] + diff, 2)

            disease_meta = get_disease_metadata(pred_class)
            top_predictions = get_top_n_predictions(class_probabilities, top_n=top_n)
            risk_strat = calculate_risk_stratification(
                class_probabilities,
                quality_tier=quality_tier,
                quality_gate_passed=quality_gate_passed,
                override_used=override_used,
                quality_assessed=quality_assessed,
            )

            per_model_summary = []
            for i, (m_meta, w, m_probs) in enumerate(zip(self._model_metadata, self.weights, individual_probs)):
                m_pred_idx = int(np.argmax(m_probs[0]))
                per_model_summary.append({
                    "model_index": i,
                    "architecture": m_meta.get("arch", "unknown"),
                    "weight": round(float(w), 4),
                    "predicted_class": IDX_TO_CLASS[m_pred_idx],
                    "confidence": round(float(m_probs[0, m_pred_idx]) * 100.0, 2),
                })

            return {
                "predicted_class": pred_class,
                "disease_name": disease_meta["name"],
                "disease_category": disease_meta["category"],
                "risk_level": disease_meta["risk_level"],
                "confidence": confidence_pct,
                "probabilities": class_probabilities,
                "top_predictions": top_predictions,
                "risk_stratification": risk_strat,
                "ensemble_details": {
                    "method": self.method,
                    "model_count": self.num_models,
                    "weights": [round(float(w), 4) for w in self.weights],
                    "sequential": self.sequential,
                    "models": per_model_summary,
                },
                "message": PREDICTION_DISCLAIMER,
            }

        # Multi-sample batch response
        batch_results = []
        for b in range(batch_size):
            p_idx = int(consensus_preds[b])
            p_class = IDX_TO_CLASS[p_idx]
            c_probs = {
                IDX_TO_CLASS[idx]: round(float(prob) * 100.0, 2)
                for idx, prob in enumerate(consensus_probs[b])
            }
            batch_results.append({
                "predicted_class": p_class,
                "confidence": round(float(consensus_probs[b, p_idx]) * 100.0, 2),
                "probabilities": c_probs,
            })

        return {
            "batch_size": batch_size,
            "predictions": batch_results,
            "consensus_probabilities": consensus_probs,
            "consensus_indices": consensus_preds,
            "ensemble_details": {
                "method": self.method,
                "model_count": self.num_models,
                "weights": [round(float(w), 4) for w in self.weights],
                "sequential": self.sequential,
            },
            "message": PREDICTION_DISCLAIMER,
        }

    def predict_image(
        self,
        image_input: Union[str, Path, Image.Image],
        top_n: int = 3,
        quality_tier: Optional[str] = None,
        quality_gate_passed: Optional[bool] = None,
        override_used: bool = False,
        quality_assessed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Run end-to-end ensemble prediction on a photographic skin lesion image.

        Parameters:
        -----------
        image_input: File path (str or Path) or PIL Image instance.
        top_n: Number of ranked predictions (default: 3).

        Returns:
        --------
        DermAI diagnostic dictionary.
        """
        image_tensor, _ = self.preprocessor.preprocess_tensor(
            image_input,
            normalize=True,
            add_batch_dim=True,
        )
        return self.predict_tensor(
            image_tensor,
            top_n=top_n,
            quality_tier=quality_tier,
            quality_gate_passed=quality_gate_passed,
            override_used=override_used,
            quality_assessed=quality_assessed,
        )

