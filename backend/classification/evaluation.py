
import json
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from .dataset_loader import (
    CLASS_NAMES,
    SkinDiseaseDataset,
    get_transforms,
    load_metadata,
    split_by_patient,
)
from .model_factory import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "backend" / "models" / "classification"
RUN_DIR = PROJECT_ROOT / "backend" / "runs" / "classification"

DEVICE = torch.device("cpu")


def load_checkpoint_model(model_name, checkpoint_path=None):
    """Load a trained classification model from its checkpoint."""

    if checkpoint_path is None:
        raise ValueError(
            "An explicit checkpoint_path is required."
        )

    checkpoint_path = Path(checkpoint_path).resolve()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if not checkpoint_path.is_relative_to(CHECKPOINT_DIR.resolve()):
        raise ValueError(
            "Checkpoint must be inside the classification checkpoint folder."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )

    if checkpoint.get("model_name") != model_name:
        raise ValueError("Checkpoint model name does not match.")

    classes = checkpoint.get("classes")

    if classes != CLASS_NAMES:
        raise ValueError("Checkpoint disease classes do not match.")

    model = build_model(
        model_name,
        num_classes=len(CLASS_NAMES),
        pretrained=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model


def evaluate_model(model, data_loader):
    """Calculate overall and per-class classification evaluation metrics."""

    model.eval()

    actual_labels = []
    predicted_labels = []
    all_probabilities = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(DEVICE)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = probabilities.argmax(dim=1)

            actual_labels.extend(labels.detach().cpu().tolist())
            predicted_labels.extend(predictions.detach().cpu().tolist())
            all_probabilities.extend(probabilities.detach().cpu().tolist())

    if not actual_labels:
        raise ValueError("Cannot evaluate a model using an empty data loader.")

    label_indices = list(range(len(CLASS_NAMES)))

    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=label_indices,
    )

    report = classification_report(
        actual_labels,
        predicted_labels,
        labels=label_indices,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    per_class_metrics = {}
    class_auc_scores = []
    class_specificities = []
    class_sensitivities = []

    total_samples = len(actual_labels)

    for index, class_name in enumerate(CLASS_NAMES):
        tp = int(matrix[index, index])
        fn = int(matrix[index, :].sum() - tp)
        fp = int(matrix[:, index].sum() - tp)
        tn = int(total_samples - tp - fn - fp)

        sensitivity = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else 0.0
        )

        specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else 0.0
        )

        binary_actual = [
            1 if label == index else 0
            for label in actual_labels
        ]

        class_probabilities = [
            row[index]
            for row in all_probabilities
        ]

        if len(set(binary_actual)) == 2:
            auc_score = float(
                roc_auc_score(
                    binary_actual,
                    class_probabilities,
                )
            )
            class_auc_scores.append(auc_score)
        else:
            auc_score = None

        class_specificities.append(specificity)
        class_sensitivities.append(sensitivity)

        per_class_metrics[class_name] = {
            "precision": float(report[class_name]["precision"]),
            "recall": float(report[class_name]["recall"]),
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
            "f1_score": float(report[class_name]["f1-score"]),
            "auc_roc": auc_score,
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "support": int(report[class_name]["support"]),
        }

    precision_macro = float(
        precision_score(
            actual_labels,
            predicted_labels,
            average="macro",
            zero_division=0,
        )
    )

    recall_macro = float(
        recall_score(
            actual_labels,
            predicted_labels,
            average="macro",
            zero_division=0,
        )
    )

    f1_macro = float(
        f1_score(
            actual_labels,
            predicted_labels,
            average="macro",
            zero_division=0,
        )
    )

    balanced_accuracy = float(
        balanced_accuracy_score(
            actual_labels,
            predicted_labels,
        )
    )

    mcc = float(
        matthews_corrcoef(
            actual_labels,
            predicted_labels,
        )
    )

    specificity_macro = sum(class_specificities) / len(class_specificities)
    auc_macro = (
        sum(class_auc_scores) / len(class_auc_scores)
        if class_auc_scores
        else None
    )

    overall_metrics = {
        "accuracy": float(
            accuracy_score(actual_labels, predicted_labels)
        ),
        "precision": precision_macro,
        "precision_macro": precision_macro,
        "recall": recall_macro,
        "recall_macro": recall_macro,
        "sensitivity": recall_macro,
        "specificity": float(specificity_macro),
        "f1_score": f1_macro,
        "f1_macro": f1_macro,
        "auc_roc": auc_macro,
        "auc_roc_macro_ovr": auc_macro,
        "auc_roc_classes_evaluated": len(class_auc_scores),
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
        "matthews_correlation_coefficient": mcc,
    }

    return {
        "overall": overall_metrics,
        "per_class": per_class_metrics,
        "confusion_matrix": matrix.tolist(),
        "class_names": CLASS_NAMES,
        "total_samples": total_samples,
    }
def evaluate_checkpoint(
    model_name,
    split="validation",
    checkpoint_path=None,
):
    """
    Evaluate a saved model checkpoint.

    split must be 'validation' or 'test'.
    """

    if split not in {"validation", "test"}:
        raise ValueError(
            "split must be either 'validation' or 'test'."
        )

    _, validation_transform = get_transforms()

    _, validation_df, test_df = split_by_patient(
        load_metadata()
    )

    selected_df = (
        validation_df if split == "validation" else test_df
    )

    dataset = SkinDiseaseDataset(
        selected_df,
        transform=validation_transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
    )

    model = load_checkpoint_model(
        model_name,
        checkpoint_path,
    )

    results = evaluate_model(model, loader)

    results["model_name"] = model_name
    results["split"] = split

    output_dir = RUN_DIR / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / f"{model_name}_{split}_metrics.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"Evaluation results saved: {output_path}")

    return results


def compare_models(results):
    """Create a comparison table compatible with old and new reports."""

    comparison = []

    metric_keys = [
        "accuracy",
        "precision",
        "precision_macro",
        "recall",
        "recall_macro",
        "sensitivity",
        "specificity",
        "f1_score",
        "f1_macro",
        "auc_roc",
        "balanced_accuracy",
        "mcc",
    ]

    for result in results:
        if result.get("status") == "failed":
            continue

        metrics = result.get("overall", {})

        item = {
            "model_name": result.get("model_name", "Unknown"),
        }

        for key in metric_keys:
            item[key] = metrics.get(key)

        comparison.append(item)

    comparison.sort(
        key=lambda item: (
            item["f1_macro"]
            if item["f1_macro"] is not None
            else -1
        ),
        reverse=True,
    )

    return comparison
