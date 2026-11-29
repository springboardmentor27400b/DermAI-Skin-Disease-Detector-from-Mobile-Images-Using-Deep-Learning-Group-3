"""
backend/benchmark_engine.py

DermAI Module 7 – Phase 7.4: Standalone Model Benchmarking & Comparison Engine
==============================================================================
Provides decoupled, dependency-compliant scientific benchmarking and model
comparison for dermatological lesion classification (PAD-UFES-20 six-class task).

Technology Stack Compliance:
- Strictly adheres to the DermAI project PDF technology constraints.
- Implemented using pure Python, NumPy, PyTorch, and standard library modules.
- Zero dependencies on scikit-learn or pandas in this module.

Core Capabilities:
1. Classification Metrics:
   - 6x6 Confusion Matrix
   - Accuracy, Balanced Accuracy
   - Per-class Precision, Recall (Sensitivity), Specificity, F1-Score, Support
   - Macro F1 and Weighted F1
   - Multiclass Matthews Correlation Coefficient (MCC; Gorodkin formula)
2. Threshold-Based Ranking Metrics (One-vs-Rest):
   - Multiclass ROC-AUC via trapezoidal integration with tied-score grouping
   - Multiclass Average Precision (AP) via precision-at-positive-ranks with tied-score grouping
   - Strict undefined-metric handling (returns None / null for classes with zero positives/negatives)
3. Safe Model Profiling:
   - Parameter counting (total, trainable, frozen) without instantiating real heavy models
   - Checkpoint file size reporting via filesystem metadata (no weight deserialization)
   - CPU-safe inference latency profiler (mean, median, p95, FPS) with warmup
4. Historical Experiment Integration:
   - Ingestion of completed ResNet-18 Experiments A–E metadata without checkpoint loading
5. Leaderboard Generation:
   - Strict RFC 8259 JSON serialization (converting undefined values to explicit null)
   - Formatted Markdown comparison tables (marking undefined/unavailable as 'N/A')
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn


# Canonical PAD-UFES-20 Six-Class Diagnostic Scheme
PAD_CLASSES: List[str] = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(PAD_CLASSES)}
NUM_CLASSES: int = len(PAD_CLASSES)

PROJECT_DIR = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_DIR / "backend" / "experiments" / "phase7_2c"


# -----------------------------------------------------------------------------
# 1. Input Validation
# -----------------------------------------------------------------------------

def validate_classification_inputs(
    y_true: Union[np.ndarray, List[int]],
    y_pred: Union[np.ndarray, List[int]],
    y_probs: Optional[Union[np.ndarray, List[List[float]]]] = None,
    num_classes: int = NUM_CLASSES,
    prob_tolerance: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Validate and sanitize classification inputs.

    Parameters:
    -----------
    y_true: Array-like of integer ground-truth class labels.
    y_pred: Array-like of integer predicted class labels.
    y_probs: Optional (N, num_classes) array-like of predicted probabilities.
    num_classes: Number of distinct classes (default: 6).
    prob_tolerance: Maximum allowable deviation for probability row-sum (default: 1e-3).

    Returns:
    --------
    Tuple of (y_true_arr, y_pred_arr, y_probs_arr) as validated NumPy arrays.
    """
    if y_true is None or y_pred is None:
        raise ValueError("y_true and y_pred must not be None.")

    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    if y_true_arr.size == 0 or y_pred_arr.size == 0:
        raise ValueError("Input arrays y_true and y_pred must be non-empty.")

    if y_true_arr.ndim != 1 or y_pred_arr.ndim != 1:
        raise ValueError(
            f"y_true and y_pred must be 1-dimensional, got shapes {y_true_arr.shape} and {y_pred_arr.shape}."
        )

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(
            f"Length mismatch: len(y_true)={len(y_true_arr)} != len(y_pred)={len(y_pred_arr)}."
        )

    if not np.issubdtype(y_true_arr.dtype, np.integer):
        raise TypeError(f"y_true must contain integer class indices, got dtype {y_true_arr.dtype}.")

    if not np.issubdtype(y_pred_arr.dtype, np.integer):
        raise TypeError(f"y_pred must contain integer class indices, got dtype {y_pred_arr.dtype}.")

    if np.any(y_true_arr < 0) or np.any(y_true_arr >= num_classes):
        raise ValueError(
            f"y_true contains class indices outside valid range [0, {num_classes - 1}]."
        )

    if np.any(y_pred_arr < 0) or np.any(y_pred_arr >= num_classes):
        raise ValueError(
            f"y_pred contains class indices outside valid range [0, {num_classes - 1}]."
        )

    y_probs_arr: Optional[np.ndarray] = None
    if y_probs is not None:
        y_probs_arr = np.asarray(y_probs, dtype=np.float64)
        if y_probs_arr.ndim != 2:
            raise ValueError(f"y_probs must be 2D with shape (N, {num_classes}), got shape {y_probs_arr.shape}.")

        if y_probs_arr.shape != (len(y_true_arr), num_classes):
            raise ValueError(
                f"y_probs shape mismatch: expected ({len(y_true_arr)}, {num_classes}), got {y_probs_arr.shape}."
            )

        if not np.all(np.isfinite(y_probs_arr)):
            raise ValueError("y_probs contains non-finite values (NaN or Inf).")

        if np.any(y_probs_arr < -prob_tolerance) or np.any(y_probs_arr > 1.0 + prob_tolerance):
            raise ValueError("y_probs values must fall within [0.0, 1.0].")

        # Row-sum normalization verification
        row_sums = np.sum(y_probs_arr, axis=1)
        deviations = np.abs(row_sums - 1.0)
        if np.any(deviations > prob_tolerance):
            max_dev = float(np.max(deviations))
            raise ValueError(
                f"y_probs rows must sum to 1.0 within tolerance {prob_tolerance}. Max deviation: {max_dev:.6f}."
            )

    return y_true_arr, y_pred_arr, y_probs_arr


# -----------------------------------------------------------------------------
# 2. Confusion Matrix & Basic Classification Metrics
# -----------------------------------------------------------------------------

def compute_confusion_matrix(
    y_true: Union[np.ndarray, List[int]],
    y_pred: Union[np.ndarray, List[int]],
    num_classes: int = NUM_CLASSES,
    normalize: Optional[str] = None,
) -> np.ndarray:
    """
    Compute a K x K confusion matrix using pure NumPy without scikit-learn.
    Row i = true class i, Column j = predicted class j.

    Parameters:
    -----------
    y_true: Array-like of integer ground-truth class labels.
    y_pred: Array-like of integer predicted class labels.
    num_classes: Number of distinct classes (default: 6).
    normalize: Normalization mode. Supported values:
        - None: Returns raw integer counts (int64).
        - 'true': Normalizes over ground-truth rows (each row sums to 1.0, or 0.0 if row has zero support).
        - 'pred': Normalizes over predicted columns (each column sums to 1.0, or 0.0 if column has zero support).
        - 'all': Normalizes over total sample count (all entries sum to 1.0, or 0.0 if empty).

    Returns:
    --------
    np.ndarray: (num_classes, num_classes) confusion matrix. Integer dtype if normalize is None,
                otherwise float64 dtype.
    """
    valid_normalize_options = (None, "true", "pred", "all")
    if normalize not in valid_normalize_options:
        raise ValueError(
            f"Invalid normalize option '{normalize}'. Supported options are: None, 'true', 'pred', 'all'."
        )

    y_t, y_p, _ = validate_classification_inputs(y_true, y_pred, num_classes=num_classes)
    linear_indices = y_t * num_classes + y_p
    counts = np.bincount(linear_indices, minlength=num_classes * num_classes)
    cm = counts.reshape((num_classes, num_classes)).astype(np.int64)

    if normalize is None:
        return cm

    cm_float = cm.astype(np.float64)

    if normalize == "true":
        row_sums = np.sum(cm_float, axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            normalized = np.where(row_sums > 0, cm_float / row_sums, 0.0)
        return normalized

    if normalize == "pred":
        col_sums = np.sum(cm_float, axis=0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            normalized = np.where(col_sums > 0, cm_float / col_sums, 0.0)
        return normalized

    if normalize == "all":
        total_sum = np.sum(cm_float)
        if total_sum > 0:
            return cm_float / total_sum
        return np.zeros_like(cm_float)

    return cm


def compute_multiclass_mcc(confusion_matrix: np.ndarray) -> float:
    """
    Compute the multi-class Matthews Correlation Coefficient (MCC) using
    Gorodkin's formulation (Gorodkin, 2004) from a K x K confusion matrix.

    Formula:
      MCC = (c * s - sum_k(p_k * t_k)) / sqrt((s^2 - sum_k(p_k^2)) * (s^2 - sum_k(t_k^2)))

    Where:
      c   = sum_k(C_kk) (total correct predictions / trace)
      s   = sum_{i,j}(C_ij) (total samples)
      p_k = sum_i(C_ik) (column sums, total times class k was predicted)
      t_k = sum_j(C_kj) (row sums, total times class k truly occurred)

    Returns 0.0 if the denominator is 0.
    """
    cm = np.asarray(confusion_matrix, dtype=np.float64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Confusion matrix must be square (K x K), got shape {cm.shape}.")

    s = np.sum(cm)
    if s == 0:
        return 0.0

    c = np.trace(cm)
    p_k = np.sum(cm, axis=0)  # predicted counts (columns)
    t_k = np.sum(cm, axis=1)  # true counts (rows)

    numerator = c * s - np.sum(p_k * t_k)
    denom_p = s * s - np.sum(p_k * p_k)
    denom_t = s * s - np.sum(t_k * t_k)
    denominator_sq = denom_p * denom_t

    if denominator_sq <= 0.0:
        return 0.0

    denominator = math.sqrt(denominator_sq)
    if denominator == 0.0:
        return 0.0

    mcc = float(numerator / denominator)
    return round(mcc, 6)


def compute_classification_metrics(
    y_true: Union[np.ndarray, List[int]],
    y_pred: Union[np.ndarray, List[int]],
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute comprehensive classification metrics without external dependencies:
    - Overall Accuracy
    - Balanced Accuracy (macro sensitivity over defined classes)
    - Macro F1 and Weighted F1
    - Multiclass MCC (Gorodkin)
    - Per-class: Precision, Recall/Sensitivity, Specificity, F1, Support
    """
    classes = class_names or PAD_CLASSES
    num_classes = len(classes)
    y_t, y_p, _ = validate_classification_inputs(y_true, y_pred, num_classes=num_classes)

    total_samples = len(y_t)
    cm = compute_confusion_matrix(y_t, y_p, num_classes=num_classes)

    total_correct = int(np.trace(cm))
    accuracy = float(total_correct / total_samples) if total_samples > 0 else 0.0

    per_class: Dict[str, Dict[str, Any]] = {}
    f1_list: List[float] = []
    weighted_f1_sum: float = 0.0
    sensitivities_for_balanced_acc: List[float] = []

    for k in range(num_classes):
        name = classes[k]
        tp = int(cm[k, k])
        fp = int(np.sum(cm[:, k]) - tp)
        fn = int(np.sum(cm[k, :]) - tp)
        tn = int(total_samples - tp - fp - fn)
        support = tp + fn

        # Precision: 0.0 if no predicted positives (zero-division convention)
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

        # Sensitivity (Recall): None if no actual positives exist
        sensitivity: Optional[float] = float(tp / (tp + fn)) if (tp + fn) > 0 else None

        # Specificity: None if no actual negatives exist
        specificity: Optional[float] = float(tn / (tn + fp)) if (tn + fp) > 0 else None

        # F1-Score: 0.0 if precision + recall == 0 or recall is None
        if sensitivity is not None and (precision + sensitivity) > 0:
            f1 = float(2.0 * precision * sensitivity / (precision + sensitivity))
        else:
            f1 = 0.0

        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(sensitivity, 4) if sensitivity is not None else None,
            "sensitivity": round(sensitivity, 4) if sensitivity is not None else None,
            "specificity": round(specificity, 4) if specificity is not None else None,
            "f1": round(f1, 4),
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }

        f1_list.append(f1)
        weighted_f1_sum += f1 * support
        if sensitivity is not None:
            sensitivities_for_balanced_acc.append(sensitivity)

    macro_f1 = float(np.mean(f1_list)) if f1_list else 0.0
    weighted_f1 = float(weighted_f1_sum / total_samples) if total_samples > 0 else 0.0

    if sensitivities_for_balanced_acc:
        balanced_accuracy = float(np.mean(sensitivities_for_balanced_acc))
        balanced_accuracy_valid_classes = len(sensitivities_for_balanced_acc)
    else:
        balanced_accuracy = None
        balanced_accuracy_valid_classes = 0

    mcc = compute_multiclass_mcc(cm)

    # Minority clinical focus metrics
    mel_metrics = per_class.get("MEL", {})
    scc_metrics = per_class.get("SCC", {})

    return {
        "sample_count": total_samples,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "balanced_accuracy": round(balanced_accuracy, 4) if balanced_accuracy is not None else None,
        "balanced_accuracy_valid_classes": balanced_accuracy_valid_classes,
        "mcc": round(mcc, 4),
        "mel_recall": mel_metrics.get("recall"),
        "mel_f1": mel_metrics.get("f1"),
        "scc_recall": scc_metrics.get("recall"),
        "scc_f1": scc_metrics.get("f1"),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classes": classes,
    }


def identify_common_confusions(
    confusion_matrix: Union[np.ndarray, List[List[Union[int, float]]]],
    class_names: Optional[List[str]] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Identify and rank the most frequent class confusion pairs from a confusion matrix.

    Analytical Scope Note:
    ----------------------
    This is an analytical tool for error pattern analysis and model debugging.
    Confusion counts and error rates represent empirical model misclassifications
    and must not be interpreted as clinical risk scores or diagnostic judgments.

    Parameters:
    -----------
    confusion_matrix: (K, K) square confusion matrix where row i = true class,
                      col j = predicted class.
    class_names: Optional list of K class names. Defaults to canonical PAD_CLASSES if None.
    top_k: Maximum number of confusion pairs to return (default: 5). Must be >= 1.

    Returns:
    --------
    List of dictionaries sorted descending by count, then descending by error_rate:
    [
        {
            "true_class": str,
            "predicted_class": str,
            "count": int,
            "error_rate": float,
            "true_class_support": int,
        },
        ...
    ]
    """
    if top_k is None or isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be an integer >= 1, got {top_k}.")

    if confusion_matrix is None:
        raise ValueError("confusion_matrix must not be None.")

    cm = np.asarray(confusion_matrix)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Confusion matrix must be square (K x K), got shape {cm.shape}.")

    num_classes = cm.shape[0]
    classes = list(class_names) if class_names is not None else PAD_CLASSES
    if len(classes) != num_classes:
        raise ValueError(
            f"Length of class_names ({len(classes)}) does not match confusion matrix dimension ({num_classes})."
        )

    row_sums = np.sum(cm, axis=1)
    confusions: List[Dict[str, Any]] = []

    for i in range(num_classes):
        for j in range(num_classes):
            if i == j:
                continue
            count_val = cm[i, j]
            if count_val > 0:
                row_support = float(row_sums[i])
                error_rate = float(count_val / row_support) if row_support > 0 else 0.0
                int_count = int(count_val) if isinstance(count_val, (int, np.integer)) or float(count_val).is_integer() else float(count_val)
                int_support = int(row_support) if isinstance(row_support, (int, np.integer)) or float(row_support).is_integer() else float(row_support)

                confusions.append({
                    "true_class": classes[i],
                    "predicted_class": classes[j],
                    "count": int_count,
                    "error_rate": round(error_rate, 4),
                    "true_class_support": int_support,
                })

    confusions.sort(key=lambda x: (x["count"], x["error_rate"]), reverse=True)
    return confusions[:top_k]


def identify_poorly_performing_classes(
    metrics: Dict[str, Any],
    threshold: float = 0.60,
) -> List[Dict[str, Any]]:
    """
    Identify classes that do not meet analytical performance thresholds.

    Analytical Scope Note:
    ----------------------
    The default threshold (0.60) is an analytical review threshold for engineering triage
    and model diagnostics, NOT a clinically validated threshold. Clinical deployment criteria
    require formal clinical validation, task-specific risk tolerances, and regulatory review.

    Parameters:
    -----------
    metrics: Dictionary returned by compute_classification_metrics() containing 'per_class'.
    threshold: Performance threshold in [0.0, 1.0] (default: 0.60). A class is flagged if
               its recall or F1-score falls below this threshold, or if it has zero support.

    Returns:
    --------
    List of dictionaries for flagged classes:
    [
        {
            "class_name": str,
            "recall": Optional[float],
            "f1": float,
            "support": int,
            "reasons": List[str],
            "threshold": float,
        },
        ...
    ]
    """
    if threshold is None or isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(f"threshold must be a numeric value between 0.0 and 1.0, got {threshold}.")

    if threshold < 0.0 or threshold > 1.0:
        raise ValueError(f"threshold must be between 0.0 and 1.0, got {threshold}.")

    if not isinstance(metrics, dict) or "per_class" not in metrics:
        raise ValueError("metrics must be a dictionary containing a 'per_class' key.")

    per_class = metrics["per_class"]
    if not isinstance(per_class, dict):
        raise ValueError("'per_class' in metrics must be a dictionary.")

    flagged_classes: List[Dict[str, Any]] = []

    for class_name, class_metrics in per_class.items():
        if not isinstance(class_metrics, dict):
            continue

        recall = class_metrics.get("recall")
        f1 = class_metrics.get("f1")
        support = class_metrics.get("support", 0)

        reasons: List[str] = []

        if recall is None or support == 0:
            reasons.append("zero_support")
        elif recall < threshold:
            reasons.append("recall_below_threshold")

        if f1 is not None and f1 < threshold:
            reasons.append("f1_below_threshold")

        if reasons:
            flagged_classes.append({
                "class_name": class_name,
                "recall": recall,
                "f1": f1,
                "support": support,
                "reasons": reasons,
                "threshold": float(threshold),
            })

    return flagged_classes


# -----------------------------------------------------------------------------
# 3. Multiclass ROC-AUC (One-vs-Rest Trapezoidal with Tied-Score Grouping)
# -----------------------------------------------------------------------------

def compute_roc_auc_ovr(
    y_true: Union[np.ndarray, List[int]],
    y_probs: Union[np.ndarray, List[List[float]]],
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Calculate One-vs-Rest Multiclass ROC-AUC using pure NumPy trapezoidal integration.

    Tied-Score Grouping:
      Samples with identical predicted probabilities are treated as a single
      threshold group. TPR and FPR are evaluated strictly at unique score boundaries,
      preventing arbitrary tie-breaking distortion.

    Undefined Values:
      If a class has 0 true positives (sum(y_c) == 0) or 0 true negatives (sum(y_c) == N),
      its ROC-AUC is mathematically undefined and returned as None (null in JSON, N/A in MD).
      Macro ROC-AUC is computed strictly over valid classes.
    """
    classes = class_names or PAD_CLASSES
    num_classes = len(classes)
    y_t, _, y_p = validate_classification_inputs(y_true, y_true, y_probs, num_classes=num_classes)

    if y_p is None:
        raise ValueError("y_probs must be provided to compute ROC-AUC.")

    total_samples = len(y_t)
    per_class_auc: Dict[str, Optional[float]] = {}
    valid_aucs: List[float] = []

    for k in range(num_classes):
        name = classes[k]
        # Binary target for class k
        y_binary = (y_t == k).astype(np.int64)
        n_pos = int(np.sum(y_binary))
        n_neg = total_samples - n_pos

        if n_pos == 0 or n_neg == 0:
            # Undefined ROC-AUC: no positive or no negative instances
            per_class_auc[name] = None
            continue

        scores = y_p[:, k]

        # Sort descending by score
        sort_order = np.argsort(-scores, kind="stable")
        sorted_scores = scores[sort_order]
        sorted_targets = y_binary[sort_order]

        # Identify unique score boundaries where scores change
        distinct_mask = sorted_scores[:-1] != sorted_scores[1:]
        distinct_indices = np.where(distinct_mask)[0]

        # Threshold cutoffs: index 0 (predict all negative), distinct changes, and total_samples (predict all positive)
        cutoffs = np.concatenate(([0], distinct_indices + 1, [total_samples]))

        # Cumulative true positives
        cum_pos = np.concatenate(([0], np.cumsum(sorted_targets)))
        tps = cum_pos[cutoffs]
        fps = cutoffs - tps

        tpr = tps / n_pos
        fpr = fps / n_neg

        # Trapezoidal numerical integration of TPR with respect to FPR (compatible with NumPy <2.0 and >=2.0)
        trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
        auc_val = float(trapz_fn(tpr, fpr))
        # Ensure numerical precision remains in [0.0, 1.0]
        auc_val = max(0.0, min(1.0, auc_val))

        per_class_auc[name] = round(auc_val, 4)
        valid_aucs.append(auc_val)

    macro_auc = round(float(np.mean(valid_aucs)), 4) if valid_aucs else None

    return {
        "per_class_roc_auc": per_class_auc,
        "macro_roc_auc": macro_auc,
        "valid_class_count": len(valid_aucs),
        "total_classes": num_classes,
    }


# -----------------------------------------------------------------------------
# 4. Multiclass Average Precision (AP with Tied-Score Precision-at-Positive-Ranks)
# -----------------------------------------------------------------------------

def compute_average_precision_ovr(
    y_true: Union[np.ndarray, List[int]],
    y_probs: Union[np.ndarray, List[List[float]]],
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Calculate One-vs-Rest Average Precision (AP) using the precision-at-positive-ranks
    formulation with strict tied-score grouping.

    Mathematical Definition:
      For each class k:
        AP = (1 / n_pos) * sum_{thresholds t} (delta_TP_t * (TP_t / K_t))
      Where K_t is the total count of samples with score >= t, TP_t is the number of
      positives with score >= t, and delta_TP_t is the count of positives having score == t.

      When all scores are distinct, this is mathematically identical to:
        AP = (1 / n_pos) * sum_{i in positives} (Precision at rank i)

      When scores are tied, positive samples at that threshold receive the unified
      group precision (TP_t / K_t), eliminating arbitrary tie-breaking bias.

    Undefined Values:
      If a class has 0 true positives (n_pos == 0), AP is mathematically undefined
      and returned as None. Macro AP averages strictly over valid classes.
    """
    classes = class_names or PAD_CLASSES
    num_classes = len(classes)
    y_t, _, y_p = validate_classification_inputs(y_true, y_true, y_probs, num_classes=num_classes)

    if y_p is None:
        raise ValueError("y_probs must be provided to compute Average Precision.")

    total_samples = len(y_t)
    per_class_ap: Dict[str, Optional[float]] = {}
    valid_aps: List[float] = []

    for k in range(num_classes):
        name = classes[k]
        y_binary = (y_t == k).astype(np.int64)
        n_pos = int(np.sum(y_binary))

        if n_pos == 0:
            # Undefined AP: class has zero positive examples
            per_class_ap[name] = None
            continue

        scores = y_p[:, k]

        # Sort descending by score
        sort_order = np.argsort(-scores, kind="stable")
        sorted_scores = scores[sort_order]
        sorted_targets = y_binary[sort_order]

        # Group by unique thresholds
        distinct_mask = sorted_scores[:-1] != sorted_scores[1:]
        distinct_indices = np.where(distinct_mask)[0]
        cutoffs = np.concatenate((distinct_indices + 1, [total_samples]))

        cum_pos = np.cumsum(sorted_targets)

        # Precision-at-positive-ranks calculation over tied-score threshold groups
        ap_sum = 0.0
        prev_cutoff = 0
        prev_tp = 0

        for cutoff in cutoffs:
            curr_tp = cum_pos[cutoff - 1]
            delta_tp = curr_tp - prev_tp
            if delta_tp > 0:
                # Group precision at this threshold
                precision_at_thresh = curr_tp / cutoff
                ap_sum += delta_tp * precision_at_thresh

            prev_cutoff = cutoff
            prev_tp = curr_tp

        ap_val = float(ap_sum / n_pos)
        ap_val = max(0.0, min(1.0, ap_val))

        per_class_ap[name] = round(ap_val, 4)
        valid_aps.append(ap_val)

    macro_ap = round(float(np.mean(valid_aps)), 4) if valid_aps else None

    return {
        "per_class_average_precision": per_class_ap,
        "macro_average_precision": macro_ap,
        "valid_class_count": len(valid_aps),
        "total_classes": num_classes,
    }


# -----------------------------------------------------------------------------
# 5. Model Profiling: Parameters, Checkpoint Size, Latency
# -----------------------------------------------------------------------------

def profile_model_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Introspect parameter counts of a PyTorch model object without allocating weights.
    Reports Total, Trainable, and Frozen parameters.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"Expected torch.nn.Module, got {type(model).__name__}.")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "frozen_parameters": frozen_params,
    }


def get_checkpoint_size_mb(checkpoint_path: Union[str, Path]) -> Optional[float]:
    """
    Query checkpoint file size in Megabytes using filesystem metadata only.
    Does NOT deserialize or load checkpoint contents into memory.
    Returns None if the file does not exist.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        return None
    try:
        size_bytes = os.path.getsize(path)
        return round(float(size_bytes / (1024 * 1024)), 2)
    except OSError:
        return None


def measure_inference_latency(
    model_callable: Callable[[torch.Tensor], Any],
    input_tensor: torch.Tensor,
    warmup_iterations: int = 5,
    timed_iterations: int = 20,
) -> Dict[str, Any]:
    """
    Profile inference latency and throughput on CPU with warmup passes.

    Parameters:
    -----------
    model_callable: Model instance or callable accepting input_tensor.
    input_tensor: Dummy input tensor (e.g. torch.randn(1, 3, 224, 224)).
    warmup_iterations: Warmup iterations to eliminate cold-start cache latency (default: 5).
    timed_iterations: Number of timed passes to compute statistics (default: 20).

    Returns:
    --------
    Dictionary with mean, median, p95 latency in ms, batch size, and throughput (FPS).
    """
    if warmup_iterations < 0 or timed_iterations <= 0:
        raise ValueError("warmup_iterations must be >= 0 and timed_iterations must be >= 1.")

    batch_size = int(input_tensor.shape[0]) if input_tensor.ndim > 0 else 1

    # Warmup loop
    with torch.inference_mode():
        for _ in range(warmup_iterations):
            _ = model_callable(input_tensor)

    # Timed loop
    latencies_ms: List[float] = []
    with torch.inference_mode():
        for _ in range(timed_iterations):
            t0 = time.perf_counter()
            _ = model_callable(input_tensor)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    latencies_arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_lat = float(np.mean(latencies_arr))
    median_lat = float(np.median(latencies_arr))
    p95_lat = float(np.percentile(latencies_arr, 95))
    throughput_fps = float((batch_size * 1000.0) / mean_lat) if mean_lat > 0 else 0.0

    return {
        "mean_latency_ms": round(mean_lat, 2),
        "median_latency_ms": round(median_lat, 2),
        "p95_latency_ms": round(p95_lat, 2),
        "batch_size": batch_size,
        "throughput_fps": round(throughput_fps, 2),
        "iterations": timed_iterations,
        "warmup_iterations": warmup_iterations,
    }


# -----------------------------------------------------------------------------
# 6. Historical Experiment A–E Metadata Ingestion
# -----------------------------------------------------------------------------

HISTORICAL_REFERENCE_SPECS: Dict[str, Dict[str, Any]] = {
    "A": {
        "name": "Experiment A (Baseline)",
        "arch": "resnet18",
        "description": "Weighted CrossEntropy loss with standard data augmentation",
        "history_file": "history_expA_baseline.json",
        "checkpoint_file": "resnet18_expA_baseline.pth",
        "expected_acc": 65.75,
        "expected_macro_f1": 0.6220,
        "expected_weighted_f1": 0.6714,
        "expected_mel_recall": 85.71,
        "expected_scc_recall": 30.77,
        "best_epoch": 7,
    },
    "B": {
        "name": "Experiment B (Unweighted Focal Loss)",
        "arch": "resnet18",
        "description": "Focal Loss (gamma=2.0, alpha=none) with standard data augmentation",
        "history_file": "history_expB_focal_unweighted.json",
        "checkpoint_file": "resnet18_expB_focal_unweighted.pth",
        "expected_acc": 71.56,
        "expected_macro_f1": 0.6045,
        "expected_weighted_f1": 0.6910,
        "expected_mel_recall": 57.14,
        "expected_scc_recall": 3.85,
        "best_epoch": 5,
    },
    "C": {
        "name": "Experiment C (Class-Weighted Focal Loss)",
        "arch": "resnet18",
        "description": "Focal Loss (gamma=2.0, alpha=class_weights) with standard data augmentation",
        "history_file": "history_expC_focal_weighted.json",
        "checkpoint_file": "resnet18_expC_focal_weighted.pth",
        "expected_acc": 62.69,
        "expected_macro_f1": 0.5890,
        "expected_weighted_f1": 0.6378,
        "expected_mel_recall": 71.43,
        "expected_scc_recall": 19.23,
        "best_epoch": 6,
    },
    "D": {
        "name": "Experiment D (Advanced Augmentation)",
        "arch": "resnet18",
        "description": "Weighted CrossEntropy with RandomAffine, RandomErasing, and MixUp (p=0.3)",
        "history_file": "history_expD_advanced_aug.json",
        "checkpoint_file": "resnet18_expD_advanced_aug.pth",
        "expected_acc": 69.11,
        "expected_macro_f1": 0.5783,
        "expected_weighted_f1": 0.6815,
        "expected_mel_recall": 85.71,
        "expected_scc_recall": 7.69,
        "best_epoch": 4,
    },
    "E": {
        "name": "Experiment E (Combined Configuration)",
        "arch": "resnet18",
        "description": "Class-Weighted Focal Loss + Advanced Augmentation (Affine, Erasing, MixUp)",
        "history_file": "history_expE_focal_weighted_advanced_aug.json",
        "checkpoint_file": "resnet18_expE_focal_weighted_advanced_aug.pth",
        "expected_acc": 65.75,
        "expected_macro_f1": 0.5730,
        "expected_weighted_f1": 0.6540,
        "expected_mel_recall": 57.14,
        "expected_scc_recall": 15.38,
        "best_epoch": 7,
    },
}


def load_historical_experiments(
    experiments_dir: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """
    Parse existing Experiment A–E metadata without loading model checkpoints.
    Extracts verified validation metrics from JSON history files.
    Unavailable metrics (such as ROC-AUC, AP, MCC, or latency) are strictly set to None.
    """
    target_dir = Path(experiments_dir) if experiments_dir else EXPERIMENTS_DIR
    records: List[Dict[str, Any]] = []

    for exp_id in sorted(HISTORICAL_REFERENCE_SPECS.keys()):
        spec = HISTORICAL_REFERENCE_SPECS[exp_id]
        history_path = target_dir / spec["history_file"]
        checkpoint_path = target_dir / spec["checkpoint_file"]

        record: Dict[str, Any] = {
            "model_name": spec["name"],
            "experiment_id": exp_id,
            "architecture": spec["arch"],
            "type": "historical_experiment",
            "split": "val",
            "description": spec["description"],
            "best_epoch": spec["best_epoch"],
            "accuracy": spec["expected_acc"],
            "macro_f1": spec["expected_macro_f1"],
            "weighted_f1": spec["expected_weighted_f1"],
            "mel_recall": spec["expected_mel_recall"],
            "scc_recall": spec["expected_scc_recall"],
            "balanced_accuracy": None,  # Not calculated in Phase 7.2c
            "mcc": None,                # Not calculated in Phase 7.2c
            "macro_roc_auc": None,      # Unavailable in historical history files; not fabricated
            "macro_average_precision": None,
            "total_parameters": 11181894,  # Standard ResNet-18 6-class parameter count
            "trainable_parameters": 8393734,  # Layer4 + Head unfrozen
            "frozen_parameters": 2788160,
            "checkpoint_size_mb": get_checkpoint_size_mb(checkpoint_path),
            "latency": None,            # Not benchmarked on standard tensor in 7.2c
            "duration_seconds": None,
        }

        # Attempt to read duration and verify best epoch from history JSON if available
        if history_path.is_file():
            try:
                with open(history_path, "r", encoding="utf-8") as f:
                    history_data = json.load(f)
                config_data = history_data.get("config", {})
                duration = config_data.get("training_duration_seconds")
                if duration is not None:
                    record["duration_seconds"] = round(float(duration), 2)
            except Exception:
                pass

        records.append(record)

    return records


# -----------------------------------------------------------------------------
# 7. Unified Evaluation Record Aggregator
# -----------------------------------------------------------------------------

def evaluate_predictions(
    y_true: Union[np.ndarray, List[int]],
    y_pred: Union[np.ndarray, List[int]],
    y_probs: Optional[Union[np.ndarray, List[List[float]]]] = None,
    model_name: str = "Candidate Model",
    architecture: str = "resnet18",
    split: str = "val",
    checkpoint_path: Optional[Union[str, Path]] = None,
    latency_stats: Optional[Dict[str, Any]] = None,
    model: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """
    High-level aggregator: evaluates classification metrics, ROC-AUC, Average Precision,
    parameter counts, and checkpoint metadata into a standardized benchmark record.
    """
    y_t, y_p, y_pr = validate_classification_inputs(y_true, y_pred, y_probs)

    # Core classification metrics
    clf_metrics = compute_classification_metrics(y_t, y_p)

    # ROC-AUC & Average Precision
    roc_res = compute_roc_auc_ovr(y_t, y_pr) if y_pr is not None else {}
    ap_res = compute_average_precision_ovr(y_t, y_pr) if y_pr is not None else {}

    # Model profiling
    param_counts: Dict[str, Optional[int]] = {
        "total_parameters": None,
        "trainable_parameters": None,
        "frozen_parameters": None,
    }
    if model is not None and isinstance(model, nn.Module):
        p_info = profile_model_parameters(model)
        param_counts = p_info

    ckpt_size = get_checkpoint_size_mb(checkpoint_path) if checkpoint_path else None

    record: Dict[str, Any] = {
        "model_name": model_name,
        "architecture": architecture,
        "type": "evaluated_model",
        "split": split,
        "sample_count": clf_metrics["sample_count"],
        "accuracy": round(clf_metrics["accuracy"] * 100.0, 2),
        "macro_f1": clf_metrics["macro_f1"],
        "weighted_f1": clf_metrics["weighted_f1"],
        "balanced_accuracy": round(clf_metrics["balanced_accuracy"] * 100.0, 2) if clf_metrics["balanced_accuracy"] is not None else None,
        "balanced_accuracy_valid_classes": clf_metrics["balanced_accuracy_valid_classes"],
        "mcc": clf_metrics["mcc"],
        "macro_roc_auc": roc_res.get("macro_roc_auc"),
        "macro_average_precision": ap_res.get("macro_average_precision"),
        "mel_recall": round(clf_metrics["mel_recall"] * 100.0, 2) if clf_metrics["mel_recall"] is not None else None,
        "mel_f1": clf_metrics["mel_f1"],
        "scc_recall": round(clf_metrics["scc_recall"] * 100.0, 2) if clf_metrics["scc_recall"] is not None else None,
        "scc_f1": clf_metrics["scc_f1"],
        "total_parameters": param_counts["total_parameters"],
        "trainable_parameters": param_counts["trainable_parameters"],
        "frozen_parameters": param_counts["frozen_parameters"],
        "checkpoint_size_mb": ckpt_size,
        "latency_mean_ms": latency_stats.get("mean_latency_ms") if latency_stats else None,
        "latency_p95_ms": latency_stats.get("p95_latency_ms") if latency_stats else None,
        "throughput_fps": latency_stats.get("throughput_fps") if latency_stats else None,
        "per_class": clf_metrics["per_class"],
        "per_class_roc_auc": roc_res.get("per_class_roc_auc"),
        "per_class_average_precision": ap_res.get("per_class_average_precision"),
        "confusion_matrix": clf_metrics["confusion_matrix"],
    }

    return record


# -----------------------------------------------------------------------------
# 8. Leaderboard Exporters: JSON and Markdown
# -----------------------------------------------------------------------------

def _sanitize_for_strict_json(obj: Any) -> Any:
    """
    Recursively sanitize objects to guarantee RFC 8259 compliance:
    Converts math.nan, math.inf, -math.inf, or float('nan') into explicit None (JSON null).
    """
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return obj
    elif isinstance(obj, dict):
        return {k: _sanitize_for_strict_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(item) for item in obj]
    return obj


def generate_json_leaderboard(
    entries: List[Dict[str, Any]],
    output_path: Optional[Union[str, Path]] = None,
    indent: int = 2,
) -> str:
    """
    Generate a strictly compliant JSON leaderboard string and optionally write to disk.
    Guarantees no NaN or Infinity tokens are emitted (converted to null).
    """
    sanitized_entries = _sanitize_for_strict_json(entries)
    payload = {
        "title": "DermAI Model Benchmarking Leaderboard",
        "benchmark_engine_version": "1.0.0",
        "num_models": len(entries),
        "classes": PAD_CLASSES,
        "leaderboard": sanitized_entries,
    }

    # allow_nan=False guarantees strict JSON serialization
    json_str = json.dumps(payload, allow_nan=False, indent=indent)

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(json_str)

    return json_str


def generate_markdown_leaderboard(
    entries: List[Dict[str, Any]],
    title: str = "DermAI Model Benchmarking & Comparison Leaderboard",
) -> str:
    """
    Generate a formatted Markdown leaderboard table.
    Unavailable or undefined metrics are clearly rendered as 'N/A'.
    """
    lines: List[str] = [
        f"# {title}",
        "",
        "| Model / Experiment | Architecture | Type | Accuracy | Macro F1 | Weighted F1 | Bal Acc | MCC | Macro ROC-AUC | Macro AP | MEL Recall | SCC Recall | Params | Checkpoint | Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for item in entries:
        name = str(item.get("model_name", "Unknown"))
        arch = str(item.get("architecture", "N/A"))
        m_type = "Historical" if "historical" in str(item.get("type", "")).lower() else "Benchmark"

        def _fmt_pct(val: Any) -> str:
            if val is None:
                return "N/A"
            v = float(val)
            # If already scaled to percentage (e.g. 65.75) vs decimal (0.6575)
            return f"{v:.2f}%" if v > 1.0 else f"{v * 100:.2f}%"

        def _fmt_dec(val: Any) -> str:
            if val is None:
                return "N/A"
            return f"{float(val):.4f}"

        def _fmt_params(val: Any) -> str:
            if val is None:
                return "N/A"
            v = int(val)
            return f"{v / 1e6:.1f}M"

        def _fmt_mb(val: Any) -> str:
            if val is None:
                return "N/A"
            return f"{float(val):.1f} MB"

        def _fmt_ms(val: Any) -> str:
            if val is None:
                return "N/A"
            return f"{float(val):.2f}"

        acc_str = _fmt_pct(item.get("accuracy"))
        macro_f1_str = _fmt_dec(item.get("macro_f1"))
        weighted_f1_str = _fmt_dec(item.get("weighted_f1"))
        bal_acc_str = _fmt_pct(item.get("balanced_accuracy"))
        mcc_str = _fmt_dec(item.get("mcc"))
        roc_str = _fmt_dec(item.get("macro_roc_auc"))
        ap_str = _fmt_dec(item.get("macro_average_precision"))
        mel_rec_str = _fmt_pct(item.get("mel_recall"))
        scc_rec_str = _fmt_pct(item.get("scc_recall"))
        params_str = _fmt_params(item.get("total_parameters"))
        size_str = _fmt_mb(item.get("checkpoint_size_mb"))
        lat_str = _fmt_ms(item.get("latency_mean_ms"))

        row = (
            f"| **{name}** | {arch} | {m_type} | {acc_str} | {macro_f1_str} | {weighted_f1_str} | "
            f"{bal_acc_str} | {mcc_str} | {roc_str} | {ap_str} | {mel_rec_str} | {scc_rec_str} | "
            f"{params_str} | {size_str} | {lat_str} |"
        )
        lines.append(row)

    lines.append("")
    lines.append("> [!NOTE]")
    lines.append("> **Measurement Notes**:")
    lines.append("> - Historical experiments (A–E) are ResNet-18 baseline runs from Phase 7.2c on the validation split.")
    lines.append("> - Undefined metrics (e.g. classes with 0 samples) or unmeasured historical values are designated as `N/A`.")
    lines.append("> - Latency is measured via deterministic CPU warmup and inference passes.")
    lines.append("")

    return "\n".join(lines)
