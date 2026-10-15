"""Classification metrics required by the project plan: accuracy, precision, recall/sensitivity, specificity, F1, AUC-ROC (one-vs-rest),
balanced accuracy, MCC, per-class TP/TN/FP/FN and the confusion matrix."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)


def compute(y, probs, classes) -> dict:
    y, probs = np.asarray(y), np.asarray(probs)
    pred = probs.argmax(1)
    labels = list(range(len(classes)))
    cm = confusion_matrix(y, pred, labels=labels)
    per = {}
    for i, c in enumerate(classes):
        tp = int(cm[i, i]); fn = int(cm[i].sum() - tp); fp = int(cm[:, i].sum() - tp); tn = int(cm.sum() - tp - fn - fp)
        try:
            auc = float(roc_auc_score((y == i).astype(int), probs[:, i]))
        except ValueError:  # class absent from this split
            auc = None
        per[c] = {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "support": tp + fn,
                  "precision": tp / (tp + fp) if tp + fp else 0.0, "recall_sensitivity": tp / (tp + fn) if tp + fn else 0.0,
                  "specificity": tn / (tn + fp) if tn + fp else 0.0, "auc_ovr": auc,
                  "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}
    return {"accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
            "macro_precision": float(precision_score(y, pred, average="macro", labels=labels, zero_division=0)),
            "macro_recall": float(recall_score(y, pred, average="macro", labels=labels, zero_division=0)),
            "mcc": float(matthews_corrcoef(y, pred)), "per_class": per, "confusion_matrix": cm.tolist()}


def plot_confusion(cm, classes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(classes)), classes); ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i][j], ha="center", va="center")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
