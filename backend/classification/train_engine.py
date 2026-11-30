
import json
import random
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset_loader import (
    CLASS_NAMES,
    SkinDiseaseDataset,
    get_transforms,
    load_metadata,
    split_by_patient,
)

from .model_factory import (
    build_model,
    configure_finetuning,
    list_available_models,
)

from . import experiment_manager as experiments


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "backend" / "models" / "classification"
RUN_DIR = PROJECT_ROOT / "backend" / "runs" / "classification"

DEVICE = torch.device("cpu")
IMAGE_SIZE = 224
BATCH_SIZE = 8
DEFAULT_EPOCHS = 5
RANDOM_SEED = 42


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------
# LOSS FUNCTIONS
# ---------------------------------------------------------

class FocalLoss(nn.Module):
    """
    Focal Loss for multi-class classification.

    gamma controls how strongly difficult examples are emphasized.
    alpha optionally applies class weights.
    """

    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()

        if gamma < 0:
            raise ValueError("Focal loss gamma cannot be negative.")

        self.gamma = float(gamma)

        if alpha is not None:
            self.register_buffer(
                "alpha",
                torch.as_tensor(alpha, dtype=torch.float32),
            )
        else:
            self.register_buffer("alpha", None)

    def forward(self, inputs, targets):
        log_probabilities = F.log_softmax(inputs, dim=1)

        target_log_probabilities = log_probabilities.gather(
            1,
            targets.unsqueeze(1),
        ).squeeze(1)

        probabilities = target_log_probabilities.exp()

        focal_factor = (1.0 - probabilities).pow(self.gamma)

        loss = -focal_factor * target_log_probabilities

        if self.alpha is not None:
            alpha = self.alpha.to(inputs.device)
            loss = loss * alpha[targets]

        return loss.mean()


# ---------------------------------------------------------
# CLASS IMBALANCE
# ---------------------------------------------------------

def calculate_class_weights(train_df):
    """Calculate class weights using training data only."""

    counts = (
        train_df["label"]
        .value_counts()
        .reindex(range(len(CLASS_NAMES)), fill_value=0)
        .to_numpy(dtype=np.float32)
    )

    if np.any(counts == 0):
        raise ValueError(
            "A class is missing from the training split."
        )

    weights = len(train_df) / (
        len(CLASS_NAMES) * counts
    )

    weights = weights / weights.mean()

    return torch.tensor(weights, dtype=torch.float32)


def calculate_sample_weights(train_df):
    """Calculate inverse-frequency weights for individual samples."""

    labels = train_df["label"].to_numpy(dtype=np.int64)

    counts = np.bincount(
        labels,
        minlength=len(CLASS_NAMES),
    )

    if np.any(counts == 0):
        raise ValueError(
            "A class is missing from the training split."
        )

    class_sample_weights = 1.0 / counts

    sample_weights = class_sample_weights[labels]

    return torch.as_tensor(
        sample_weights,
        dtype=torch.double,
    )


# ---------------------------------------------------------
# DATA LOADERS
# ---------------------------------------------------------

def create_dataloaders(
    batch_size=BATCH_SIZE,
    use_balanced_sampling=False,
):
    """Create patient-separated training, validation and test loaders."""

    train_df, validation_df, test_df = split_by_patient(
        load_metadata(),
        random_state=RANDOM_SEED,
    )

    train_transform, evaluation_transform = get_transforms()

    train_dataset = SkinDiseaseDataset(
        train_df,
        transform=train_transform,
    )

    validation_dataset = SkinDiseaseDataset(
        validation_df,
        transform=evaluation_transform,
    )

    test_dataset = SkinDiseaseDataset(
        test_df,
        transform=evaluation_transform,
    )

    sampler = None

    if use_balanced_sampling:
        sampler = WeightedRandomSampler(
            weights=calculate_sample_weights(train_df),
            num_samples=len(train_dataset),
            replacement=True,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=0,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return (
        train_df,
        train_loader,
        validation_loader,
        test_df,
        test_loader,
    )


# ---------------------------------------------------------
# TRAINING AND EVALUATION
# ---------------------------------------------------------

def run_epoch(model, loader, criterion, optimizer=None):
    """Run one training or evaluation epoch."""

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    all_labels = []
    all_predictions = []

    context = (
        torch.enable_grad()
        if training
        else torch.no_grad()
    )

    with context:
        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    metrics = {
        "loss": float(total_loss / len(loader.dataset)),
        "accuracy": float(
            accuracy_score(all_labels, all_predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(all_labels, all_predictions)
        ),
        "precision_macro": float(
            precision_score(
                all_labels,
                all_predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                all_labels,
                all_predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                all_labels,
                all_predictions,
                average="macro",
                zero_division=0,
            )
        ),
    }

    return metrics


# ---------------------------------------------------------
# FILE MANAGEMENT
# ---------------------------------------------------------

def save_json(path, data):
    """Save JSON safely using a temporary file."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    temporary_path.replace(path)


# ---------------------------------------------------------
# LOSS FACTORY
# ---------------------------------------------------------

def build_loss_function(
    loss_type="cross_entropy",
    class_weights=None,
    use_class_weights=True,
    focal_gamma=2.0,
):
    """Build the configured classification loss."""

    loss_type = loss_type.lower().strip()

    if loss_type == "cross_entropy":
        weights = (
            class_weights
            if use_class_weights
            else None
        )

        return nn.CrossEntropyLoss(weight=weights)

    if loss_type == "focal":
        alpha = (
            class_weights
            if use_class_weights
            else None
        )

        return FocalLoss(
            alpha=alpha,
            gamma=focal_gamma,
        )

    raise ValueError(
        "Unsupported loss_type. "
        "Choose 'cross_entropy' or 'focal'."
    )


# ---------------------------------------------------------
# SINGLE MODEL TRAINING
# ---------------------------------------------------------

def train_model(
    model_name,
    epochs=DEFAULT_EPOCHS,
    batch_size=BATCH_SIZE,
    pretrained=True,
    fine_tune=False,
    finetuning_strategy=None,
    unfreeze_last_n=1,
    loss_type="cross_entropy",
    use_class_weights=True,
    use_balanced_sampling=False,
    focal_gamma=2.0,
):
    """Train one model and track its experiment."""

    if model_name not in list_available_models():
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    if epochs < 1 or batch_size < 1:
        raise ValueError(
            "epochs and batch_size must be positive."
        )

    # Maintain compatibility with the old fine_tune parameter.
    if finetuning_strategy is None:
        finetuning_strategy = (
            "full_finetune"
            if fine_tune
            else "feature_extraction"
        )

    if finetuning_strategy not in {
        "feature_extraction",
        "partial_finetune",
        "full_finetune",
    }:
        raise ValueError(
            "Invalid finetuning_strategy."
        )

    if use_balanced_sampling and use_class_weights:
        warnings.warn(
            "Balanced sampling and weighted loss are both enabled. "
            "This can overcorrect class imbalance. "
            "Consider disabling one of them.",
            UserWarning,
        )

    set_seed()

    run_id = (
        f"{model_name}_"
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}"
    )

    model_checkpoint_dir = CHECKPOINT_DIR / model_name
    model_checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_run_dir = RUN_DIR / run_id
    model_run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    best_checkpoint = (
        model_checkpoint_dir / f"{run_id}_best.pth"
    )

    configuration = {
        "run_id": run_id,
        "model_name": model_name,
        "epochs": epochs,
        "batch_size": batch_size,
        "image_size": IMAGE_SIZE,
        "pretrained": pretrained,
        "fine_tune": finetuning_strategy != "feature_extraction",
        "finetuning_strategy": finetuning_strategy,
        "unfreeze_last_n": unfreeze_last_n,
        "loss_type": loss_type,
        "use_class_weights": use_class_weights,
        "use_balanced_sampling": use_balanced_sampling,
        "focal_gamma": focal_gamma,
        "device": str(DEVICE),
        "classes": CLASS_NAMES,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    experiments.create_experiment(
        run_id=run_id,
        model_name=model_name,
        configuration=configuration,
    )

    try:
        experiments.start_experiment(run_id)

        save_json(
            model_run_dir / "configuration.json",
            configuration,
        )

        (
            train_df,
            train_loader,
            validation_loader,
            _,
            _,
        ) = create_dataloaders(
            batch_size=batch_size,
            use_balanced_sampling=use_balanced_sampling,
        )

        class_weights = calculate_class_weights(
            train_df
        ).to(DEVICE)

        model = build_model(
            model_name,
            num_classes=len(CLASS_NAMES),
            pretrained=pretrained,
        ).to(DEVICE)

        configure_finetuning(
            model,
            model_name,
            strategy=finetuning_strategy,
            unfreeze_last_n=unfreeze_last_n,
        )

        trainable_parameters = [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ]

        if not trainable_parameters:
            raise ValueError(
                "No trainable model parameters found."
            )

        learning_rate = (
            1e-3
            if finetuning_strategy == "feature_extraction"
            else 1e-4
        )

        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=learning_rate,
            weight_decay=1e-4,
        )

        criterion = build_loss_function(
            loss_type=loss_type,
            class_weights=class_weights,
            use_class_weights=use_class_weights,
            focal_gamma=focal_gamma,
        )

        history = []
        best_f1 = -1.0

        for epoch in range(1, epochs + 1):

            train_metrics = run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
            )

            validation_metrics = run_epoch(
                model,
                validation_loader,
                criterion,
            )

            epoch_result = {
                "epoch": epoch,
                "train": train_metrics,
                "validation": validation_metrics,
            }

            history.append(epoch_result)

            print(
                f"[{model_name}] Epoch {epoch}/{epochs} "
                f"| Train loss: {train_metrics['loss']:.4f} "
                f"| Validation loss: {validation_metrics['loss']:.4f} "
                f"| Validation macro-F1: "
                f"{validation_metrics['f1_macro']:.4f}",
                flush=True,
            )

            if validation_metrics["f1_macro"] > best_f1:

                best_f1 = validation_metrics["f1_macro"]

                torch.save(
                    {
                        "model_name": model_name,
                        "model_state_dict": model.state_dict(),
                        "classes": CLASS_NAMES,
                        "image_size": IMAGE_SIZE,
                        "best_validation_macro_f1": best_f1,
                        "epoch": epoch,
                        "configuration": configuration,
                        "run_id": run_id,
                    },
                    best_checkpoint,
                )

            save_json(
                model_run_dir / "history.json",
                history,
            )

        summary = {
            **configuration,
            "best_validation_macro_f1": best_f1,
            "checkpoint": str(best_checkpoint),
            "status": "completed",
        }

        save_json(
            model_run_dir / "summary.json",
            summary,
        )

        experiments.complete_experiment(
            run_id=run_id,
            checkpoint=best_checkpoint,
            best_validation_macro_f1=best_f1,
        )

        return summary

    except Exception as error:

        experiments.fail_experiment(
            run_id,
            str(error),
        )

        save_json(
            model_run_dir / "failure.json",
            {
                "run_id": run_id,
                "model_name": model_name,
                "status": "failed",
                "error": str(error),
                "failed_at": datetime.now(timezone.utc).isoformat(),
            },
        )

        raise


# ---------------------------------------------------------
# SEQUENTIAL MODEL TRAINING
# ---------------------------------------------------------

def train_all_models(
    epochs=DEFAULT_EPOCHS,
    batch_size=BATCH_SIZE,
    pretrained=True,
    fine_tune=False,
    finetuning_strategy=None,
    unfreeze_last_n=1,
    loss_type="cross_entropy",
    use_class_weights=True,
    use_balanced_sampling=False,
    focal_gamma=2.0,
):
    """Train models sequentially, skipping existing completed models."""

    results = []

    for model_name in list_available_models():

        existing = [
            item
            for item in experiments.get_experiments()
            if item.get("model_name") == model_name
            and item.get("status") == "completed"
            and item.get("checkpoint")
            and Path(item["checkpoint"]).is_file()
        ]

        if existing:

            existing.sort(
                key=lambda item: item["created_at"],
                reverse=True,
            )

            previous = existing[0]

            print(
                f"Skipping {model_name}: "
                "completed checkpoint already exists.",
                flush=True,
            )

            results.append({
                "model_name": model_name,
                "status": "skipped",
                "reason": (
                    "Completed experiment with valid checkpoint already exists."
                ),
                "existing_run_id": previous["run_id"],
                "checkpoint": previous["checkpoint"],
                "best_validation_macro_f1": previous.get(
                    "best_validation_macro_f1"
                ),
            })

            continue

        print(
            f"\nStarting {model_name}",
            flush=True,
        )

        try:

            result = train_model(
                model_name=model_name,
                epochs=epochs,
                batch_size=batch_size,
                pretrained=pretrained,
                fine_tune=fine_tune,
                finetuning_strategy=finetuning_strategy,
                unfreeze_last_n=unfreeze_last_n,
                loss_type=loss_type,
                use_class_weights=use_class_weights,
                use_balanced_sampling=use_balanced_sampling,
                focal_gamma=focal_gamma,
            )

            results.append(result)

        except Exception as error:

            print(
                f"Training failed for {model_name}: {error}",
                flush=True,
            )

            results.append({
                "model_name": model_name,
                "status": "failed",
                "error": str(error),
            })

    save_json(
        RUN_DIR / "all_models_summary.json",
        results,
    )

    return results
