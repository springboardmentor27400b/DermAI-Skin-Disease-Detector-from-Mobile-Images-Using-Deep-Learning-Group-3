"""Train one configured DermAI image classifier using actual diagnostic labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from backend.ml.dataset import (
    build_class_mapping,
    build_records,
    load_split_manifests,
)
from backend.ml.models import SUPPORTED_ARCHITECTURES, create_classifier
from backend.ml.prepare_experiment import build_canonical_index_bytes
from backend.ml.provenance import (
    PHASE_A_EXPERIMENT_NAME,
    PHASE_A_INDEX_SHA256,
    PHASE_A_METADATA_SHA256,
    PHASE_B_EXPERIMENT_NAME,
    PHASE_B_MANIFEST_SHA256,
    PHASE_B_SPLIT_SHA256,
)
from backend.ml.preprocessing import (
    CANVAS_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    build_tensor_transform,
    prepare_pil_image,
)

PHASE_A_METADATA = Path("backend/models/experiments") / PHASE_A_EXPERIMENT_NAME / "experiment_metadata.csv"
PHASE_B_SPLIT_DIR = Path("backend/models/experiments") / PHASE_B_EXPERIMENT_NAME


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_corrected_phase_a_records(records: pd.DataFrame, metadata_sha256: str) -> None:
    if metadata_sha256 != PHASE_A_METADATA_SHA256:
        raise ValueError("Training metadata is not the frozen corrected Phase A metadata file")
    if "lesion_id" not in records.columns:
        raise ValueError("Corrected Phase A metadata must include lesion_id")
    image_hashes = dict(zip(records["img_id"].astype(str).str.casefold(), records["image_content_hash"].astype(str)))
    canonical = build_canonical_index_bytes(records, image_hashes)
    if hashlib.sha256(canonical).hexdigest() != PHASE_A_INDEX_SHA256:
        raise ValueError("Source metadata or image bytes do not match the frozen corrected Phase A index")


class LesionDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, class_to_idx: dict[str, int], training: bool):
        self.frame = frame.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform = build_tensor_transform(training=training)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        try:
            with Image.open(row.image_path) as source:
                canvas = prepare_pil_image(source)
        except (OSError, ValueError) as error:
            raise RuntimeError(
                f"Image {row.img_id!s} became unreadable after dataset audit; rerun audit before training"
            ) from error
        return self.transform(canvas), self.class_to_idx[str(row.diagnostic)]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_validation_scheduler(
    optimizer,
    *,
    factor: float = 0.5,
    patience: int = 2,
    min_learning_rate: float = 1e-6,
):
    """Reduce the learning rate when validation loss plateaus."""
    if not 0 < factor < 1:
        raise ValueError("scheduler factor must be between 0 and 1")
    if patience < 0:
        raise ValueError("scheduler patience cannot be negative")
    if min_learning_rate < 0:
        raise ValueError("minimum learning rate cannot be negative")
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=factor,
        patience=patience,
        min_lr=min_learning_rate,
    )


class FocalLoss(nn.Module):
    """Multiclass focal loss with optional training-split class weights."""

    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        if gamma < 0:
            raise ValueError("focal gamma must be non-negative")
        self.register_buffer("weight", weight)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probabilities = F.log_softmax(logits, dim=1)
        probabilities = log_probabilities.exp()
        target_log_probability = log_probabilities.gather(1, targets.unsqueeze(1)).squeeze(1)
        target_probability = probabilities.gather(1, targets.unsqueeze(1)).squeeze(1)
        losses = -((1 - target_probability).pow(self.gamma) * target_log_probability)
        if self.weight is not None:
            target_weights = self.weight.gather(0, targets)
            losses = losses * target_weights
            return losses.sum() / target_weights.sum().clamp_min(torch.finfo(losses.dtype).eps)
        return losses.mean()


def run(args: argparse.Namespace) -> Path:
    seed_everything(args.seed)
    shared_split_dir = getattr(args, "split_dir", None)
    if shared_split_dir is None:
        raise ValueError("Training requires the frozen Phase B split directory; random split generation is disabled.")
    if args.output.exists() and (
        not args.output.is_dir() or next(args.output.iterdir(), None) is not None
    ):
        raise FileExistsError(
            f"Output directory is not empty: {args.output}. Choose a new directory so existing checkpoints are preserved."
        )
    records = build_records(
        args.metadata,
        args.images,
    )
    metadata_sha256 = file_sha256(args.metadata)
    validate_corrected_phase_a_records(records, metadata_sha256)
    missing_after_validation = records.attrs["original_classes"] - set(records["diagnostic"].astype(str))
    if missing_after_validation:
        raise ValueError(
            "Invalid images removed the only samples for class(es): "
            f"{sorted(missing_after_validation)}; no class will be silently dropped."
        )
    splits = load_split_manifests(
        records,
        shared_split_dir,
        expected_experiment_name=PHASE_B_EXPERIMENT_NAME,
        expected_phase_a_experiment_name=PHASE_A_EXPERIMENT_NAME,
        expected_phase_a_index_sha256=PHASE_A_INDEX_SHA256,
        expected_manifest_sha256=PHASE_B_MANIFEST_SHA256,
        expected_split_sha256=PHASE_B_SPLIT_SHA256,
    )
    run_id = uuid4().hex
    provenance = {
        "phase_a_experiment": PHASE_A_EXPERIMENT_NAME,
        "phase_a_canonical_index_sha256": PHASE_A_INDEX_SHA256,
        "metadata_sha256": metadata_sha256,
        "phase_b_experiment": PHASE_B_EXPERIMENT_NAME,
        "phase_b_manifest_sha256": file_sha256(shared_split_dir / "split_manifest.json"),
        "split_sha256": {
            name: file_sha256(shared_split_dir / f"{name}.csv")
            for name in ("train", "validation", "test")
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=("img_id", "diagnostic", "error_type")).to_csv(
        args.output / "invalid_samples.csv", index=False
    )
    class_to_idx = build_class_mapping(records["diagnostic"])
    classes = list(class_to_idx)
    (args.output / "class_mapping.json").write_text(
        json.dumps(class_to_idx, indent=2), encoding="utf-8"
    )
    (args.output / "preprocessing_config.json").write_text(
        json.dumps(
            {
                "exif_orientation": "transpose",
                "color_space": "RGB",
                "source_pixel_format": "uint8",
                "fit_size": [CANVAS_SIZE, CANVAS_SIZE],
                "resize_method": "Pillow LANCZOS",
                "aspect_ratio": "preserved_with_white_letterbox",
                "model_input_size": [INPUT_SIZE, INPUT_SIZE],
                "training_augmentation": ["horizontal_flip", "vertical_flip", "rotation_15_degrees", "translation_2_percent", "scale_0.95_to_1.05"],
                "tensor_normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_set = LesionDataset(splits["train"], class_to_idx, training=True)
    val_set = LesionDataset(splits["validation"], class_to_idx, training=False)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    weights = compute_class_weight(
        class_weight="balanced", classes=np.asarray(classes), y=splits["train"]["diagnostic"]
    )
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    model = create_classifier(args.architecture, len(classes), pretrained=args.pretrained)
    model.to(device)
    criterion = (
        FocalLoss(weight=class_weights, gamma=args.focal_gamma)
        if args.loss == "focal"
        else nn.CrossEntropyLoss(weight=class_weights)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = create_validation_scheduler(
        optimizer,
        factor=args.lr_scheduler_factor,
        patience=args.lr_scheduler_patience,
        min_learning_rate=args.min_learning_rate,
    )
    best_score = float("-inf")
    best_loss = float("inf")
    stale_epochs = 0
    history: list[dict] = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * targets.size(0)
            train_count += targets.size(0)

        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        val_correct = 0
        val_predictions: list[int] = []
        val_targets: list[int] = []
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                logits = model(images)
                val_loss_sum += criterion(logits, targets).item() * targets.size(0)
                val_correct += int((logits.argmax(dim=1) == targets).sum().item())
                val_predictions.extend(logits.argmax(dim=1).cpu().tolist())
                val_targets.extend(targets.cpu().tolist())
                val_count += targets.size(0)
        record = {
            "epoch": epoch,
            "train_loss": train_loss_sum / max(train_count, 1),
            "validation_loss": val_loss_sum / max(val_count, 1),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "validation_accuracy": val_correct / max(val_count, 1),
            "validation_macro_f1": float(
                f1_score(val_targets, val_predictions, labels=list(range(len(classes))), average="macro", zero_division=0)
            ) if val_count else 0.0,
        }
        history.append(record)
        print(json.dumps(record))
        scheduler.step(record["validation_loss"])
        score = record["validation_macro_f1"]
        if score > best_score or (score == best_score and record["validation_loss"] < best_loss):
            best_score = score
            best_loss = record["validation_loss"]
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture": args.architecture,
                    "model_version": f"{args.output.name}:{args.architecture}:seed-{args.seed}:{run_id}",
                    "run_id": run_id,
                    "pretrained": args.pretrained if args.architecture != "baseline_cnn" else False,
                    "loss_function": args.loss,
                    "focal_gamma": args.focal_gamma if args.loss == "focal" else None,
                    "learning_rate": record["learning_rate"],
                    "classes": classes,
                    "class_to_idx": class_to_idx,
                    "input_size": INPUT_SIZE,
                    "mean": IMAGENET_MEAN,
                    "std": IMAGENET_STD,
                    "preprocessing": "EXIF transpose; RGB; LANCZOS fit within 512x512; white letterbox; resize 224x224; channel normalization",
                    "best_validation_loss": record["validation_loss"],
                    "best_validation_macro_f1": record["validation_macro_f1"],
                    "seed": args.seed,
                    "experiment_provenance": provenance,
                },
                args.output / "best_model.pt",
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    (args.output / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    config = {
        "experiment_name": args.output.name,
        "run_id": run_id,
        "architecture": args.architecture,
        "pretrained": args.pretrained if args.architecture != "baseline_cnn" else False,
        "device": str(device),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "lr_scheduler": "ReduceLROnPlateau on validation loss",
        "lr_scheduler_factor": args.lr_scheduler_factor,
        "lr_scheduler_patience": args.lr_scheduler_patience,
        "min_learning_rate": args.min_learning_rate,
        "epochs_requested": args.epochs,
        "epochs_completed": len(history),
        "patience": args.patience,
        "checkpoint_selection": "highest validation macro-F1; ties broken by lower validation loss",
        "class_weighting": "balanced inverse-frequency weights computed from training split only",
        "loss_function": args.loss,
        "focal_gamma": args.focal_gamma if args.loss == "focal" else None,
        "elapsed_seconds": round(time.time() - started, 2),
        "experiment_provenance": provenance,
    }
    (args.output / "training_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return args.output / "best_model.pt"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=PHASE_A_METADATA)
    parser.add_argument("--images", type=Path, default=Path("dataset/images"))
    parser.add_argument("--output", type=Path, default=Path("backend/models/resnet18_baseline"))
    parser.add_argument("--architecture", choices=SUPPORTED_ARCHITECTURES, default="resnet18")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--loss", choices=("weighted_cross_entropy", "focal"), default="weighted_cross_entropy")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--lr-scheduler-factor", type=float, default=0.5)
    parser.add_argument("--lr-scheduler-patience", type=int, default=2)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=PHASE_B_SPLIT_DIR,
        help="Required frozen Phase B shared split directory; its manifest and CSV hashes are validated before training.",
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.set_defaults(pretrained=True)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error("epochs, patience, and batch size must be positive")
    if not 0 < args.lr_scheduler_factor < 1 or args.lr_scheduler_patience < 0 or args.min_learning_rate < 0:
        parser.error("scheduler factor must be between 0 and 1, scheduler patience non-negative, and minimum learning rate non-negative")
    if args.focal_gamma < 0:
        parser.error("focal gamma must be non-negative")
    if args.architecture == "baseline_cnn":
        args.pretrained = False
    run(args)


if __name__ == "__main__":
    main()
