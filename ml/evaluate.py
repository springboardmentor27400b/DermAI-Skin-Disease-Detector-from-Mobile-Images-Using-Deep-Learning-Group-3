"""Classification metrics required by the project plan: accuracy, precision, recall/sensitivity, specificity, F1, AUC-ROC (one-vs-rest),
balanced accuracy, MCC, per-class TP/TN/FP/FN and the confusion matrix."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score, average_precision_score)


def compute(y, probs, classes) -> dict:
    y, probs = np.asarray(y), np.asarray(probs)
    pred = probs.argmax(1)
    labels = list(range(len(classes)))
    cm = confusion_matrix(y, pred, labels=labels)
    per = {}
    for i, c in enumerate(classes):
        tp = int(cm[i, i]); fn = int(cm[i].sum() - tp); fp = int(cm[:, i].sum() - tp); tn = int(cm.sum() - tp - fn - fp)
        binary = (y == i).astype(int)
        auc = float(roc_auc_score(binary, probs[:, i])) if binary.min() != binary.max() else None
        per[c] = {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "support": tp + fn,
                  # One-vs-rest matrix: rows are actual negative/positive and
                  # columns are predicted negative/positive for this class.
                  "confusion_matrix_ovr": [[tn, fp], [fn, tp]],
                  "precision": tp / (tp + fp) if tp + fp else 0.0, "recall_sensitivity": tp / (tp + fn) if tp + fn else 0.0,
                  "specificity": tn / (tn + fp) if tn + fp else 0.0, "auc_ovr": auc,
                  "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}
    per_auc = [metric["auc_ovr"] for metric in per.values() if metric["auc_ovr"] is not None]
    auc_macro = float(np.mean(per_auc)) if per_auc else None
    support = np.asarray([per[name]["support"] for name in classes], dtype=float)
    auc_weighted = float(np.average([per[name]["auc_ovr"] if per[name]["auc_ovr"] is not None else 0.0
                                    for name in classes], weights=support)) if support.sum() else None
    valid = [i for i in labels if np.any(y == i) and np.any(y != i)]
    if valid:
        pr_auc_macro = float(average_precision_score(np.stack([(y == i).astype(int) for i in valid], axis=1),
                                                     probs[:, valid], average="macro"))
    else:
        pr_auc_macro = None
    return {"accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
            "weighted_f1": float(f1_score(y, pred, average="weighted", labels=labels, zero_division=0)),
            "macro_precision": float(precision_score(y, pred, average="macro", labels=labels, zero_division=0)),
            "weighted_precision": float(precision_score(y, pred, average="weighted", labels=labels, zero_division=0)),
            "macro_recall": float(recall_score(y, pred, average="macro", labels=labels, zero_division=0)),
            "weighted_recall": float(recall_score(y, pred, average="weighted", labels=labels, zero_division=0)),
            "macro_auc_ovr": auc_macro, "weighted_auc_ovr": auc_weighted, "macro_average_precision": pr_auc_macro,
            "mcc": float(matthews_corrcoef(y, pred)), "per_class": per, "confusion_matrix": cm.tolist()}


def plot_confusion(cm, classes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    side = max(5, min(18, 0.36 * len(classes)))
    fig, ax = plt.subplots(figsize=(side, side))
    ax.imshow(cm, cmap="Greens")
    fs = max(5, min(9, 120 / max(1, len(classes))))
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=fs)
    ax.set_yticks(range(len(classes)), classes, fontsize=fs)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth")
    if len(classes) <= 20:
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
