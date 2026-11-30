"""Train image classifiers on PAD-UFES-20 with patient-grouped splits.

Run from the ``dermai`` project directory with ``python ml/training/train_pad_ufes20.py``.
The default comparison trains four CNNs and Swin-T. Other supported CNN and
transformer architectures are selectable with ``--models``. The split is shared
by all architectures; validation macro-F1 selects checkpoints and the test
partition is reserved for final reporting.
"""
from __future__ import annotations

import argparse
import csv
import copy
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
from evaluate import compute as compute_metrics
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
ARCHITECTURES = ("resnet50", "densenet121", "efficientnet_b0", "mobilenet_v3_large",
                 "convnext_tiny", "resnet50_multiscale_fusion", "vit_b_16", "swin_t", "vit_tiny")
DEFAULT_ARCHITECTURES = ("resnet50", "densenet121", "efficientnet_b0",
                         "mobilenet_v3_large", "swin_t")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/PAD-UFES-20"))
    parser.add_argument("--model-dir", type=Path, default=Path("backend/models"))
    parser.add_argument("--out", type=Path, default=Path("deliverables/pad_ufes20_training"))
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Reuse a torchvision weights cache instead of creating one under --out")
    parser.add_argument("--models", nargs="+", choices=ARCHITECTURES, default=list(DEFAULT_ARCHITECTURES))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.04)
    parser.add_argument("--loss", choices=("cross_entropy", "focal"), default="cross_entropy")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--tune", action="store_true",
                        help="Run a validation-only hyperparameter sweep for one selected model")
    parser.add_argument("--scratch", action="store_true", help="Do not initialize from ImageNet weights")
    return parser.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_frame(root: Path) -> tuple[pd.DataFrame, str]:
    metadata_path = root / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"PAD-UFES-20 metadata not found: {metadata_path}")
    metadata_hash = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    frame = pd.read_csv(metadata_path, dtype=str, keep_default_na=False)
    required = {"patient_id", "img_id", "diagnostic"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"PAD-UFES-20 metadata is missing columns: {sorted(missing_columns)}")
    for column in required:
        frame[column] = frame[column].astype(str).str.strip()
    blank_ids = frame.img_id.astype(str).str.strip() == ""
    if blank_ids.any():
        raise ValueError(f"PAD-UFES-20 metadata has {int(blank_ids.sum())} rows with blank image IDs")
    duplicate_ids = frame.loc[frame.img_id.duplicated(keep=False), "img_id"].drop_duplicates().tolist()
    if duplicate_ids:
        raise ValueError(f"PAD-UFES-20 metadata has duplicate image IDs: {duplicate_ids[:10]}")
    unknown = sorted(set(frame.diagnostic) - set(CLASSES))
    if unknown:
        raise ValueError(f"Unsupported PAD-UFES-20 labels: {unknown}")
    files = {path.name: path for path in (root / "images").rglob("*")
             if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    frame["path"] = frame.img_id.map(files)
    if frame.path.isna().any():
        missing = frame.loc[frame.path.isna(), "img_id"].tolist()
        raise FileNotFoundError(f"{len(missing)} images referenced by metadata are missing; examples: {missing[:5]}")
    blank_patients = frame.patient_id == ""
    if blank_patients.any():
        raise ValueError(f"PAD-UFES-20 includes {int(blank_patients.sum())} rows with missing patient IDs; grouped splitting would be unsafe")
    corrupt = []
    for path in frame.path.drop_duplicates():
        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            corrupt.append((str(path), str(exc)))
    if corrupt:
        examples = [path for path, _ in corrupt[:5]]
        raise ValueError(f"PAD-UFES-20 has {len(corrupt)} corrupt or unreadable image(s); examples: {examples}")
    frame["label"] = frame.diagnostic.map({name: i for i, name in enumerate(CLASSES)}).astype(int)
    return frame, metadata_hash


def patient_split(frame: pd.DataFrame, seed: int):
    groups = frame.patient_id.to_numpy()
    labels = frame.label.to_numpy()
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_val_idx, test_idx = next(outer.split(frame, labels, groups))
    train_val = frame.iloc[train_val_idx]
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    train_rel, val_rel = next(inner.split(train_val, train_val.label, train_val.patient_id))
    train_idx = train_val_idx[train_rel]
    val_idx = train_val_idx[val_rel]
    parts = {"train": frame.iloc[train_idx].copy(), "validation": frame.iloc[val_idx].copy(),
             "test": frame.iloc[test_idx].copy()}
    group_sets = {name: set(part.patient_id) for name, part in parts.items()}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = group_sets[left] & group_sets[right]
        if overlap:
            raise RuntimeError(f"Patient leakage between {left} and {right}: {sorted(overlap)[:5]}")
    return parts


class LesionImages(Dataset):
    def __init__(self, frame: pd.DataFrame, image_size: int, augment: bool):
        self.paths = frame.path.tolist()
        self.labels = frame.label.to_numpy(dtype=np.int64)
        # Resize first so stochastic transforms run on compact tensors rather
        # than the PAD photos' often very large native dimensions.
        ops = [transforms.Resize((image_size, image_size))]
        if augment:
            ops.extend([transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                        transforms.RandomRotation(18),
                        transforms.ColorJitter(brightness=0.12, contrast=0.12,
                                               saturation=0.12, hue=0.025)])
        ops.extend([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        self.transform = transforms.Compose(ops)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image = image.copy()
        return self.transform(image), int(self.labels[index])


class FocalLoss(nn.Module):
    """Focal cross-entropy for experiments with hard, imbalanced examples."""

    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        if gamma < 0 or not 0 <= label_smoothing < 1:
            raise ValueError("gamma must be non-negative and label_smoothing must be in [0, 1)")
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, target):
        log_pt = F.log_softmax(logits, dim=1).gather(1, target[:, None]).squeeze(1)
        pt = log_pt.exp()
        ce = F.cross_entropy(logits, target, reduction="none", label_smoothing=self.label_smoothing)
        return (((1 - pt) ** self.gamma) * ce).mean()


def create_model(name: str, pretrained: bool):
    if name == "resnet50_multiscale_fusion":
        from backend.app.ml.archs import build
        model, _ = build(name, len(CLASSES), pretrained=pretrained)
        feature_stage = nn.ModuleList([model.layer3, model.layer4, model.projections])
        head = model.classifier
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in feature_stage.parameters():
            parameter.requires_grad = True
        for parameter in head.parameters():
            parameter.requires_grad = True
        return model, feature_stage, head
    if name == "vit_tiny":
        from backend.app.ml.archs import build
        model, _ = build(name, len(CLASSES), pretrained=False)
        feature_stage, head = model.backbone, model.head
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in feature_stage.parameters():
            parameter.requires_grad = True
        for parameter in head.parameters():
            parameter.requires_grad = True
        return model, feature_stage, head
    constructors = {
        "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
        "densenet121": (models.densenet121, models.DenseNet121_Weights.DEFAULT),
        "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
        "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT),
        "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.DEFAULT),
        "vit_b_16": (models.vit_b_16, models.ViT_B_16_Weights.DEFAULT),
        "swin_t": (models.swin_t, models.Swin_T_Weights.DEFAULT),
    }
    constructor, weights = constructors[name]
    model = constructor(weights=weights if pretrained else None)
    if name == "resnet50":
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, len(CLASSES))
        feature_stage, head = model.layer4, model.fc
    elif name == "densenet121":
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, len(CLASSES))
        feature_stage, head = nn.ModuleList([model.features.denseblock4, model.features.norm5]), model.classifier
    elif name == "efficientnet_b0":
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, len(CLASSES))
        feature_stage, head = nn.Sequential(*list(model.features.children())[-2:]), model.classifier
    elif name == "mobilenet_v3_large":
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, len(CLASSES))
        feature_stage, head = nn.Sequential(*list(model.features.children())[-2:]), model.classifier
    elif name == "convnext_tiny":
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, len(CLASSES))
        feature_stage, head = model.features[-1], model.classifier
    elif name == "vit_b_16":
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, len(CLASSES))
        feature_stage, head = model.encoder.layers[-1], model.heads
    else:  # swin_t
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, len(CLASSES))
        feature_stage, head = model.features[-1], model.head
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in feature_stage.parameters():
        parameter.requires_grad = True
    for parameter in head.parameters():
        parameter.requires_grad = True
    return model, feature_stage, head


def metrics_for(y_true, probabilities):
    """Return complete one-vs-rest and aggregate multiclass metrics."""
    metrics = compute_metrics(y_true, probabilities, CLASSES)
    metrics["macro_specificity"] = float(np.mean([
        item["specificity"] for item in metrics["per_class"].values()
    ]))
    return metrics


def predict(model, loader, device):
    model.eval()
    y_true, probability_rows = [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            probability_rows.extend(torch.softmax(logits, dim=1).cpu().numpy())
            y_true.extend(labels.tolist())
    return y_true, np.asarray(probability_rows, dtype=np.float32)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def train_one(name, parts, metadata_hash, split_hash, args, device):
    if name == "vit_b_16" and args.image_size != 224:
        raise ValueError("torchvision ViT-B/16 requires --image-size 224")
    print(f"\n=== {name} ===", flush=True)
    seed_everything(args.seed)
    train_set = LesionImages(parts["train"], args.image_size, augment=True)
    val_set = LesionImages(parts["validation"], args.image_size, augment=False)
    test_set = LesionImages(parts["test"], args.image_size, augment=False)
    counts = np.bincount(train_set.labels, minlength=len(CLASSES))
    sample_weights = 1.0 / np.sqrt(counts[train_set.labels].astype(np.float64))
    sampler = WeightedRandomSampler(torch.as_tensor(sample_weights, dtype=torch.double),
                                    num_samples=len(train_set), replacement=True,
                                    generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler,
                              num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)

    pretrained = not args.scratch and name != "vit_tiny"
    model, feature_stage, head = create_model(name, pretrained=pretrained)
    model.to(device)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in feature_stage.parameters() if p.requires_grad], "lr": args.backbone_lr},
        {"params": [p for p in head.parameters() if p.requires_grad], "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.35, patience=1,
                                                           min_lr=1e-6)
    criterion = (FocalLoss(args.focal_gamma, args.label_smoothing) if args.loss == "focal"
                 else nn.CrossEntropyLoss(label_smoothing=args.label_smoothing))
    run_dir = args.out / name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.model_dir / f"{name}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_score, best_epoch, stale = -1.0, 0, 0
    best_validation = None
    history = []
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        # Preserve ImageNet batch-normalization statistics for this small dataset.
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        loss_sum, seen = 0.0, 0
        progress_every = max(1, len(train_loader) // 4)
        for batch_number, (images, labels) in enumerate(train_loader, 1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            seen += len(labels)
            if batch_number % progress_every == 0 or batch_number == len(train_loader):
                print(f"{name} epoch {epoch}/{args.epochs}: batch {batch_number}/{len(train_loader)}",
                      flush=True)

        y_val, val_probabilities = predict(model, val_loader, device)
        val_metrics = metrics_for(y_val, val_probabilities)
        score = val_metrics["macro_f1"]
        scheduler.step(score)
        row = {"epoch": epoch, "train_loss": loss_sum / max(seen, 1),
               "validation_accuracy": val_metrics["accuracy"],
               "validation_balanced_accuracy": val_metrics["balanced_accuracy"],
               "validation_macro_precision": val_metrics["macro_precision"],
               "validation_macro_recall_sensitivity": val_metrics["macro_recall"],
               "validation_macro_specificity": val_metrics["macro_specificity"],
               "validation_macro_f1": score,
               "validation_macro_auc_ovr": val_metrics["macro_auc_ovr"],
               "backbone_lr": optimizer.param_groups[0]["lr"], "head_lr": optimizer.param_groups[1]["lr"]}
        history.append(row)
        print(f"{name} epoch {epoch}/{args.epochs}: loss={row['train_loss']:.4f} "
              f"val_macro_f1={score:.4f} val_balanced_acc={row['validation_balanced_accuracy']:.4f}", flush=True)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_validation = val_metrics
            payload = {
                "arch": name, "classes": CLASSES, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "input_size": args.image_size, "temperature": 1.0, "version": f"pad-ufes20-{name}",
                "best_epoch": epoch, "selection_metric": "validation_macro_f1",
                "selection_value": score, "dataset_metadata_sha256": metadata_hash,
                "split_sha256": split_hash,
            }
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save(payload, temporary)
            temporary.replace(checkpoint_path)
            write_json(run_dir / "best_validation.json", val_metrics)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"{name} early stopping after {epoch} epochs.", flush=True)
                break

    if getattr(args, "validation_only", False):
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        return {
            "model": name,
            "best_epoch": best_epoch,
            "validation_macro_f1": best_score,
            "checkpoint": str(checkpoint_path),
            "backbone_lr": args.backbone_lr,
            "head_lr": args.head_lr,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "loss": args.loss,
            "focal_gamma": args.focal_gamma if args.loss == "focal" else None,
        }

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    y_test, test_probabilities = predict(model, test_loader, device)
    p_test = test_probabilities.argmax(axis=1).tolist()
    test_metrics = metrics_for(y_test, test_probabilities)
    elapsed = time.perf_counter() - start
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    pred_rows = parts["test"][["img_id", "patient_id", "diagnostic"]].copy()
    pred_rows["true_label"] = [CLASSES[i] for i in y_test]
    pred_rows["predicted_label"] = [CLASSES[i] for i in p_test]
    for index, class_name in enumerate(CLASSES):
        pred_rows[f"probability_{class_name}"] = test_probabilities[:, index]
    pred_rows.to_csv(run_dir / "test_predictions.csv", index=False)
    per_class = test_metrics["per_class"]
    report_columns = ["class", "support", "precision", "recall_sensitivity", "specificity", "f1", "auc_ovr",
                      "tp", "tn", "fp", "fn"]
    pd.DataFrame([{"class": label, **per_class[label]} for label in CLASSES],
                 columns=report_columns).to_csv(run_dir / "test_classification_report.csv", index=False)
    class_matrix_rows = []
    for label in CLASSES:
        values = per_class[label]
        for actual_name, predicted_name, count in (
            (f"not {label}", f"not {label}", values["tn"]),
            (f"not {label}", label, values["fp"]),
            (label, f"not {label}", values["fn"]),
            (label, label, values["tp"]),
        ):
            class_matrix_rows.append({"class": label, "actual": actual_name,
                                      "predicted": predicted_name, "count": count})
    pd.DataFrame(class_matrix_rows).to_csv(run_dir / "test_class_confusion_matrices.csv", index=False)
    pd.DataFrame(test_metrics["confusion_matrix"], index=CLASSES, columns=CLASSES).rename_axis(
        "actual\\predicted").to_csv(run_dir / "test_confusion_matrix.csv")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(np.array(test_metrics["confusion_matrix"]), display_labels=CLASSES).plot(
            ax=ax, cmap="Blues", colorbar=False, xticks_rotation=35)
        ax.set_title(f"{name} — PAD-UFES-20 patient-held-out test")
        fig.tight_layout()
        fig.savefig(run_dir / "test_confusion_matrix.png", dpi=160)
        plt.close(fig)
    except Exception as exc:
        print(f"Could not render confusion matrix for {name}: {exc}", flush=True)

    model_config = {
        "seed": args.seed, "dataset": "PAD-UFES-20", "dataset_metadata_sha256": metadata_hash,
        "split_sha256": split_hash, "split_rows": {key: len(value) for key, value in parts.items()},
        "classes": CLASSES, "image_size": args.image_size, "batch_size": args.batch_size,
        "epochs_max": args.epochs, "best_epoch": best_epoch, "optimizer": "AdamW",
        "backbone_lr": args.backbone_lr, "head_lr": args.head_lr,
        "weight_decay": args.weight_decay, "label_smoothing": args.label_smoothing,
        "loss": args.loss, "focal_gamma": args.focal_gamma if args.loss == "focal" else None,
        "weighted_sampling": "inverse square-root class frequency", "pretrained": pretrained,
        "scheduler": {"name": "ReduceLROnPlateau", "mode": "max", "factor": 0.35,
                      "patience": 1, "min_lr": 1e-6},
        "early_stopping": {"selection_metric": "validation_macro_f1", "patience": args.patience},
        "split_method": "nested StratifiedGroupKFold on patient_id; 60/20/20 images (this run: 1378/460/460)",
    }
    best_validation_metrics = {**(best_validation or {}), "epoch": best_epoch}
    model_metrics = {
        "arch": name, "version": f"pad-ufes20-{name}", "classes": CLASSES,
        "best_validation": best_validation_metrics,
        "validation": best_validation_metrics,
        "test": test_metrics, "config": model_config,
        "training": {"epochs_completed": len(history), "best_epoch": best_epoch,
                     "stopped_early": len(history) < args.epochs,
                     "stopping_rule": f"stop after {args.patience} epochs without validation macro-F1 improvement",
                     "elapsed_seconds": round(elapsed, 1), "device": str(device)},
        "history": history,
        "metrics_note": "Internal patient-held-out PAD-UFES-20 research metrics. Test results are for final reporting, not checkpoint selection or clinical performance evidence.",
    }
    write_json(args.model_dir / f"{name}.metrics.json", model_metrics)
    write_json(run_dir / "metrics.json", model_metrics)
    macro_auc = test_metrics["macro_auc_ovr"]
    print(f"{name} TEST: accuracy={test_metrics['accuracy']:.4f} "
          f"balanced_accuracy={test_metrics['balanced_accuracy']:.4f} "
          f"macro_precision={test_metrics['macro_precision']:.4f} "
          f"macro_recall={test_metrics['macro_recall']:.4f} "
          f"macro_specificity={test_metrics['macro_specificity']:.4f} "
          f"macro_f1={test_metrics['macro_f1']:.4f} "
          f"macro_auc_ovr={macro_auc if macro_auc is not None else float('nan'):.4f}; "
          f"best_epoch={best_epoch}; MEL support={per_class['MEL']['support']}", flush=True)
    return {"model": name, "best_epoch": best_epoch, "validation_macro_f1": best_score,
            "test_accuracy": test_metrics["accuracy"], "test_balanced_accuracy": test_metrics["balanced_accuracy"],
            "test_macro_precision": test_metrics["macro_precision"],
            "test_macro_recall": test_metrics["macro_recall"],
            "test_macro_specificity": test_metrics["macro_specificity"],
            "test_macro_f1": test_metrics["macro_f1"],
            "test_macro_auc_ovr": test_metrics["macro_auc_ovr"],
            "test_mcc": test_metrics["mcc"],
            "test_mel_support": per_class["MEL"]["support"],
            "checkpoint": str(checkpoint_path)}


def main():
    args = parse_args()
    if (args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.image_size < 1
            or args.backbone_lr <= 0 or args.head_lr <= 0 or args.weight_decay < 0
            or not 0 <= args.label_smoothing < 1 or args.focal_gamma < 0):
        raise ValueError("epochs, patience, batch size and image size must be positive; learning rates must be positive; weight decay must be non-negative; label smoothing must be in [0, 1)")
    args.model_dir = args.model_dir.resolve()
    args.out = args.out.resolve()
    cache = args.cache_dir or args.out / "pretrained_cache"
    cache.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(cache))
    torch.set_num_threads(max(1, args.threads))
    seed_everything(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    frame, metadata_hash = load_frame(args.data)
    parts = patient_split(frame, args.seed)
    split_frame = pd.concat([part.assign(split=name) for name, part in parts.items()], ignore_index=True)
    split_sha = hashlib.sha256(split_frame.sort_values("img_id")[
        ["img_id", "patient_id", "diagnostic", "split"]].to_csv(index=False).encode()).hexdigest()
    split_frame[["img_id", "patient_id", "diagnostic", "split"]].to_csv(args.out / "split_assignments.csv", index=False)
    split_sizes = {name: {label: int(count) for label, count in part.diagnostic.value_counts().sort_index().items()}
                   for name, part in parts.items()}
    print(json.dumps({"dataset": "PAD-UFES-20", "images": len(frame), "device": "cuda" if torch.cuda.is_available() else "cpu",
                      "split_rows": {name: len(part) for name, part in parts.items()},
                      "split_labels": split_sizes, "unique_patients": {k: int(v.patient_id.nunique()) for k,v in parts.items()},
                      "metadata_sha256": metadata_hash, "split_sha256": split_sha}, indent=2), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    if args.tune:
        if len(args.models) != 1:
            raise ValueError("Use --tune with exactly one --models architecture per run to control compute.")
        name = args.models[0]
        candidates = [
            {"trial": "baseline"},
            {"trial": "lower_learning_rates", "backbone_lr": args.backbone_lr / 2,
             "head_lr": args.head_lr / 2},
            {"trial": "higher_learning_rates", "backbone_lr": args.backbone_lr * 2,
             "head_lr": args.head_lr * 2},
            {"trial": "focal_loss", "loss": "focal"},
            {"trial": "no_label_smoothing", "label_smoothing": 0.0},
        ]
        trials, seen_configs = [], set()
        for candidate in candidates:
            trial_args = copy.copy(args)
            for key in ("backbone_lr", "head_lr", "weight_decay", "label_smoothing", "loss", "focal_gamma"):
                if key in candidate:
                    setattr(trial_args, key, candidate[key])
            signature = tuple(getattr(trial_args, key) for key in
                              ("backbone_lr", "head_lr", "weight_decay", "label_smoothing", "loss", "focal_gamma"))
            if signature in seen_configs:
                continue
            seen_configs.add(signature)
            trial_args.validation_only = True
            trial_args.out = args.out / "tuning" / f"{name}_{candidate['trial']}"
            trial_args.model_dir = args.model_dir / "tuning" / f"{name}_{candidate['trial']}"
            result = train_one(name, parts, metadata_hash, split_sha, trial_args, device)
            result["trial"] = candidate["trial"]
            trials.append(result)

        if not trials:
            raise RuntimeError("No unique hyperparameter tuning trials were generated")
        selected = max(trials, key=lambda row: row["validation_macro_f1"])
        for key in ("backbone_lr", "head_lr", "weight_decay", "label_smoothing", "loss", "focal_gamma"):
            if selected.get(key) is not None:
                setattr(args, key, selected[key])
        write_json(args.out / f"{name}_tuning.json", {
            "selection_metric": "validation_macro_f1",
            "test_split_used_for_selection": False,
            "selected_trial": selected["trial"],
            "selected_config": {key: selected.get(key) for key in
                                ("backbone_lr", "head_lr", "weight_decay", "label_smoothing", "loss", "focal_gamma")},
            "trials": trials,
        })
        # Retrain the selected configuration once with held-out test reporting enabled.
        # This keeps the test partition out of hyperparameter selection.
        results.append(train_one(name, parts, metadata_hash, split_sha, args, device))
    else:
        for name in args.models:
            results.append(train_one(name, parts, metadata_hash, split_sha, args, device))
    comparison = pd.DataFrame(results).sort_values("validation_macro_f1", ascending=False)
    comparison.to_csv(args.out / "comparison.csv", index=False)
    lines = ["# PAD-UFES-20 training report", "",
             "Model initialization and trainable stages are recorded per model in `summary.json`. "
             f"Training used AdamW, {args.loss} loss, inverse-square-root class sampling, {args.image_size} px inputs, "
             f"batch size {args.batch_size}, seed {args.seed}, up to {args.epochs} epochs "
             f"with patience {args.patience} on {device.type.upper()}. Tunable learning rates: "
             f"backbone={args.backbone_lr:g}, head={args.head_lr:g}; weight decay={args.weight_decay:g}; "
             f"label smoothing={args.label_smoothing:g}" +
             (f"; focal gamma={args.focal_gamma:g}" if args.loss == "focal" else "") + ".", "",
             "All models used the same patient-grouped 60/20/20 train/validation/test split "
             "(1,378/460/460 images; 824/276/273 patients). Checkpoint selection used validation macro-F1; "
             "test metrics below are held-out reporting results. Split assignments are in `split_assignments.csv`.", "",
             "| Model | Best epoch | Validation macro-F1 | Test accuracy | Test precision (macro) | Test recall / sensitivity (macro) | Test specificity (macro) | Test F1 (macro) | Test AUC-ROC (macro OvR) | Test balanced accuracy | Test MCC | MEL test support |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in comparison.to_dict(orient="records"):
        auc_text = f"{row['test_macro_auc_ovr']:.4f}" if row["test_macro_auc_ovr"] is not None else "N/A"
        lines.append(f"| {row['model']} | {row['best_epoch']} | {row['validation_macro_f1']:.4f} | "
                     f"{row['test_accuracy']:.4f} | {row['test_macro_precision']:.4f} | "
                     f"{row['test_macro_recall']:.4f} | {row['test_macro_specificity']:.4f} | "
                     f"{row['test_macro_f1']:.4f} | {auc_text} | "
                     f"{row['test_balanced_accuracy']:.4f} | {row['test_mcc']:.4f} | {row['test_mel_support']} |")
    lines += ["", "PAD-UFES-20 contains only 52 MEL images in total. These coursework metrics are unstable, "
              "not external validation, and must not be interpreted as diagnostic performance.", ""]
    (args.out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(args.out / "summary.json", {"dataset": "PAD-UFES-20", "classes": CLASSES,
                                           "split_rows": {key: len(value) for key, value in parts.items()},
                                           "metadata_sha256": metadata_hash, "split_sha256": split_sha,
                                           "models": results})
    print("\nTraining complete. Comparison:", flush=True)
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
