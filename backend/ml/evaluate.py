"""Evaluate a saved classifier on the held-out patient-level test split."""

from __future__ import annotations

import argparse
import hashlib
import json
from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from backend.ml.inference import load_classifier
from backend.ml.dataset import build_records, load_split_manifests
from backend.ml.provenance import (
    PHASE_A_EXPERIMENT_NAME,
    PHASE_A_INDEX_SHA256,
    validate_checkpoint_provenance,
)
from backend.ml.train import (
    PHASE_A_METADATA,
    PHASE_A_METADATA_SHA256,
    PHASE_B_EXPERIMENT_NAME,
    PHASE_B_MANIFEST_SHA256,
    PHASE_B_SPLIT_DIR,
    PHASE_B_SPLIT_SHA256,
    file_sha256,
    validate_corrected_phase_a_records,
)
from backend.ml.train import LesionDataset


def summarize_classification_metrics(
    targets: list[int], predictions: list[int], classes: list[str]
) -> dict:
    """Calculate metrics while preserving unavailable class values as ``None``."""
    if not classes or len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("At least two unique class labels are required")
    if not targets or not predictions:
        raise ValueError("Targets and predictions must be non-empty")
    if len(targets) != len(predictions):
        raise ValueError("Targets and predictions must have the same number of rows")
    if any(
        not isinstance(value, Integral)
        or isinstance(value, bool)
        or value < 0
        or value >= len(classes)
        for value in [*targets, *predictions]
    ):
        raise ValueError("Targets and predictions must contain valid class indices")

    all_labels = list(range(len(classes)))
    matrix = confusion_matrix(targets, predictions, labels=all_labels)
    per_class = {}
    for index, label in enumerate(classes):
        tp = int(matrix[index, index])
        fn = int(matrix[index, :].sum() - tp)
        fp = int(matrix[:, index].sum() - tp)
        tn = int(matrix.sum() - tp - fn - fp)
        precision_denominator = tp + fp
        recall_denominator = tp + fn
        f1_denominator = 2 * tp + fp + fn
        specificity_denominator = tn + fp
        precision = tp / precision_denominator if precision_denominator else None
        recall = tp / recall_denominator if recall_denominator else None
        f1 = 2 * tp / f1_denominator if f1_denominator else None
        specificity = tn / specificity_denominator if specificity_denominator else None
        per_class[label] = {
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "sensitivity": recall,
            "specificity": specificity,
            "support": recall_denominator,
        }

    total = int(matrix.sum())
    accuracy = float(np.trace(matrix) / total)
    supports = {label: per_class[label]["support"] for label in classes}

    def macro(metric: str) -> float | None:
        values = [per_class[label][metric] for label in classes]
        if any(value is None for value in values):
            return None
        return float(sum(values) / len(values))

    def weighted(metric: str) -> float | None:
        observed = [label for label in classes if supports[label] > 0]
        if not observed or any(per_class[label][metric] is None for label in observed):
            return None
        return float(
            sum(per_class[label][metric] * supports[label] for label in observed) / total
        )

    macro_precision = macro("precision")
    macro_recall = macro("recall")
    macro_f1 = macro("f1-score")
    weighted_precision = weighted("precision")
    weighted_recall = weighted("recall")
    weighted_f1 = weighted("f1-score")
    classification = {
        label: {
            "precision": per_class[label]["precision"],
            "recall": per_class[label]["recall"],
            "f1-score": per_class[label]["f1-score"],
            "support": per_class[label]["support"],
        }
        for label in classes
    }
    classification.update({
        "accuracy": accuracy,
        "macro avg": {
            "precision": macro_precision,
            "recall": macro_recall,
            "f1-score": macro_f1,
            "support": total,
        },
        "weighted avg": {
            "precision": weighted_precision,
            "recall": weighted_recall,
            "f1-score": weighted_f1,
            "support": total,
        },
    })
    return {
        "accuracy": accuracy,
        "balanced_accuracy": macro_recall,
        "matthews_correlation_coefficient": float(matthews_corrcoef(targets, predictions)),
        "macro_precision": macro_precision,
        "weighted_precision": weighted_precision,
        "macro_recall": macro_recall,
        "weighted_recall": weighted_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "class_coverage": {
            "observed": sum(support > 0 for support in supports.values()),
            "expected": len(classes),
            "missing": [label for label in classes if supports[label] == 0],
        },
        "per_class": per_class,
        "classification_report": classification,
        "confusion_matrix": matrix.tolist(),
    }


def run(
    checkpoint_path: Path,
    split_dir: Path,
    output: Path,
    metadata_path: Path = PHASE_A_METADATA,
    images_path: Path = Path("dataset/images"),
) -> dict:
    if output.exists() and (
        not output.is_dir() or next(output.iterdir(), None) is not None
    ):
        raise FileExistsError(
            f"Evaluation output directory is not empty: {output}. Choose a new or empty directory."
        )
    records = build_records(metadata_path, images_path)
    validate_corrected_phase_a_records(records, file_sha256(metadata_path))
    splits = load_split_manifests(
        records,
        split_dir,
        expected_experiment_name=PHASE_B_EXPERIMENT_NAME,
        expected_phase_a_experiment_name=PHASE_A_EXPERIMENT_NAME,
        expected_phase_a_index_sha256=PHASE_A_INDEX_SHA256,
        expected_manifest_sha256=PHASE_B_MANIFEST_SHA256,
        expected_split_sha256=PHASE_B_SPLIT_SHA256,
    )
    split_path = split_dir / "test.csv"
    loaded = load_classifier(checkpoint_path)
    model, classes, device, _, checkpoint = loaded
    split = splits["test"]
    provenance = validate_checkpoint_provenance(checkpoint)
    dataset = LesionDataset(split, {label: index for index, label in enumerate(classes)}, training=False)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    targets: list[int] = []
    predictions: list[int] = []
    probabilities: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            probabilities.extend(torch.softmax(logits, dim=1).cpu().numpy())
            targets.extend(labels.numpy().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().numpy().tolist())

    metrics = summarize_classification_metrics(targets, predictions, classes)
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    all_labels = list(range(len(classes)))
    y_prob = np.asarray(probabilities)
    try:
        auc = float(roc_auc_score(targets, y_prob, labels=all_labels, multi_class="ovr", average="macro"))
    except ValueError as error:
        auc = None
        auc_note = str(error)
    else:
        auc_note = None
    result = {
        "architecture": checkpoint["architecture"],
        "model_version": checkpoint.get("model_version", checkpoint["architecture"]),
        "best_validation_macro_f1": checkpoint.get("best_validation_macro_f1"),
        "best_validation_loss": checkpoint.get("best_validation_loss"),
        "test_rows": len(targets),
        "test_manifest_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "phase_a_experiment": PHASE_A_EXPERIMENT_NAME,
        "phase_a_canonical_index_sha256": PHASE_A_INDEX_SHA256,
        "phase_b_experiment": PHASE_B_EXPERIMENT_NAME,
        "phase_b_manifest_sha256": hashlib.sha256((split_dir / "split_manifest.json").read_bytes()).hexdigest(),
        "experiment_provenance": provenance,
        "classes": classes,
        **metrics,
        "macro_ovr_roc_auc": auc,
        "roc_auc_note": auc_note,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savetxt(output / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(max(6, len(classes)), max(5, len(classes) - 1)))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, label="Image count")
    axis.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted class",
        ylabel="True class",
        title="Test split confusion matrix (patient-grouped holdout)",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    figure.tight_layout()
    figure.savefig(output / "confusion_matrix.png", dpi=150)
    plt.close(figure)
    history_path = checkpoint_path.parent / "training_history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if history:
            epochs = [row["epoch"] for row in history]
            plt.plot(epochs, [row["train_loss"] for row in history], label="Train loss")
            plt.plot(epochs, [row["validation_loss"] for row in history], label="Validation loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.legend()
            plt.tight_layout()
            plt.savefig(output / "training_curves.png", dpi=150)
            plt.close()
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=PHASE_A_METADATA)
    parser.add_argument("--images", type=Path, default=Path("dataset/images"))
    parser.add_argument("--split-dir", type=Path, default=PHASE_B_SPLIT_DIR)
    parser.add_argument("--output", type=Path, default=Path("backend/models/experiment/evaluation"))
    args = parser.parse_args()
    run(args.checkpoint, args.split_dir, args.output, args.metadata, args.images)


if __name__ == "__main__":
    main()
