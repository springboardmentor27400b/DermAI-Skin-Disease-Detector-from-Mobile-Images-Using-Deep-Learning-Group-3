"""
DermAI - Model Calibration & Ensemble Optimization Module
Provides:
1. Post-hoc Temperature Scaling (Guo et al.) for probability calibration
2. Validation-based Ensemble Weight Optimization
3. Comprehensive Clinical Metrics (Sensitivity, Specificity, Balanced Accuracy, MCC, Macro F1)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
import torch.optim as optim

logger = logging.getLogger("dermai.calibration")


class TemperatureScaler(nn.Module):
    """
    Applies temperature scaling to model logits:
        p_i = softmax(z_i / T)
    T is optimized strictly on the validation set to minimize Negative Log Likelihood.
    """

    def __init__(self, init_temperature: float = 1.0) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor([init_temperature], dtype=torch.float32))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.clamp(self.temperature, min=0.01, max=10.0)
        return logits / temp

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor, max_iter: int = 100, lr: float = 0.01) -> float:
        """
        Tunes temperature parameter on validation logits.
        """
        self.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        def eval_step():
            optimizer.zero_grad()
            scaled_logits = self.forward(val_logits)
            loss = criterion(scaled_logits, val_labels)
            loss.backward()
            return loss

        optimizer.step(eval_step)
        with torch.no_grad():
            self.temperature.clamp_(min=0.05, max=10.0)
            learned_t = float(self.temperature.item())
        logger.info(f"Fitted Temperature: {learned_t:.4f}")
        return learned_t


def optimize_ensemble_weights(
    val_probs_model1: np.ndarray,
    val_probs_model2: np.ndarray,
    val_labels: np.ndarray,
    search_steps: int = 101,
) -> Tuple[float, float, Dict[str, float]]:
    """
    Finds the optimal weight w in [0.0, 1.0] that maximizes Validation Balanced Accuracy.
    Ensemble probability: P = w * P1 + (1 - w) * P2.
    Strictly uses validation data.
    """
    best_weight = 0.5
    best_score = -1.0
    best_metrics = {}

    weights = np.linspace(0.0, 1.0, search_steps)

    for w in weights:
        ens_probs = w * val_probs_model1 + (1.0 - w) * val_probs_model2
        preds = np.argmax(ens_probs, axis=1)

        bal_acc = float(balanced_accuracy_score(val_labels, preds))
        macro_f1 = float(f1_score(val_labels, preds, average="macro", zero_division=0))
        # Combined objective prioritizing balanced accuracy with macro F1 tie-break
        composite = 0.7 * bal_acc + 0.3 * macro_f1

        if composite > best_score:
            best_score = composite
            best_weight = float(w)
            best_metrics = {
                "val_balanced_accuracy": bal_acc,
                "val_macro_f1": macro_f1,
                "val_accuracy": float(accuracy_score(val_labels, preds)),
            }

    logger.info(f"Optimal Ensemble Weight (Model1): {best_weight:.2f} (Model2: {1.0 - best_weight:.2f})")
    return best_weight, 1.0 - best_weight, best_metrics


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_order: List[str],
) -> Dict[str, Any]:
    """
    Calculates full statistical and clinical metrics:
    - Overall: Accuracy, Balanced Accuracy, Precision, Recall, Macro F1, Weighted F1, MCC
    - Per-class: Precision, Recall (Sensitivity), Specificity, F1, Support
    - Confusion Matrix
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_order))))
    total_samples = len(y_true)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))

    per_class = {}
    for idx, c in enumerate(class_order):
        tp = float(cm[idx, idx])
        fn = float(cm[idx, :].sum() - tp)
        fp = float(cm[:, idx].sum() - tp)
        tn = float(total_samples - (tp + fn + fp))

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0.0

        per_class[c] = {
            "support": int(cm[idx, :].sum()),
            "precision": round(precision, 4),
            "recall": round(sensitivity, 4),
            "sensitivity": round(sensitivity, 4),
            "specificity": round(specificity, 4),
            "f1": round(f1, 4),
        }

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "mcc": round(mcc, 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }
