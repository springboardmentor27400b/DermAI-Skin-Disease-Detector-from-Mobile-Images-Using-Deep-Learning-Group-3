from pathlib import Path
import argparse
import copy
import ctypes
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from model_factory import (
    SUPPORTED_ARCHITECTURES,
    create_model,
    get_model_metadata,
    get_trainable_param_groups,
    normalize_arch_name,
)
from losses import (
    FocalLoss,
    get_loss_criterion,
    SUPPORTED_LOSS_TYPES,
)
from augmentations import (
    BatchAugmentor,
    CutMix,
    MixUp,
    SUPPORTED_AUG_MODES,
    compute_mixed_loss,
    get_eval_transform,
    get_train_transform,
)


class LowMemoryError(RuntimeError):
    """Raised when available system physical RAM drops below the minimum safety threshold."""
    pass


class MissingPretrainedWeightsError(RuntimeError):
    """Raised when an architecture requires pretrained weights that are not available locally in offline mode."""
    pass


# Canonical expected Torchvision pretrained checkpoint filenames in local PyTorch hub cache
EXPECTED_PRETRAINED_WEIGHTS: dict = {
    "resnet18": ("resnet18-f37072fd.pth",),
    "resnet50": ("resnet50-11ad3fa6.pth", "resnet50-0676ba61.pth"),
    "mobilenet_v2": ("mobilenet_v2-7ebf99e0.pth", "mobilenet_v2-b0353104.pth"),
    "efficientnet_b0": ("efficientnet_b0_rwightman-7f5810bc.pth",),
    "densenet121": ("densenet121-a639ec97.pth",),
    "convnext_tiny": ("convnext_tiny-983f1562.pth",),
    "swin_t": ("swin_t-704ceda3.pth",),
    "vit_b_16": ("vit_b_16-c867db91.pth",),
    "resnet18_cbam": ("resnet18-f37072fd.pth",),
    "resnet18_multiscale": ("resnet18-f37072fd.pth",),
    "fusion_resnet_mobilenet": ("resnet18-f37072fd.pth", "mobilenet_v2-7ebf99e0.pth"),
}


def get_torch_checkpoints_dir() -> Path:
    """Return the local directory where Torch caches pretrained weights without invoking downloads."""
    return Path(torch.hub.get_dir()) / "checkpoints"


def check_pretrained_weights_available(arch: str) -> tuple[bool, list[str]]:
    """
    Check if the local PyTorch hub checkpoints directory contains the required weight file(s)
    for the specified architecture without making any network requests or downloads.

    Returns:
        (is_available: bool, missing_files: list[str])
    """
    norm_arch = normalize_arch_name(arch)
    checkpoints_dir = get_torch_checkpoints_dir()

    if norm_arch == "fusion_resnet_mobilenet":
        missing = []
        rn18_found = any((checkpoints_dir / f).is_file() for f in ("resnet18-f37072fd.pth",))
        if not rn18_found:
            missing.append("resnet18-f37072fd.pth")
        mb_found = any((checkpoints_dir / f).is_file() for f in ("mobilenet_v2-7ebf99e0.pth", "mobilenet_v2-b0353104.pth"))
        if not mb_found:
            missing.append("mobilenet_v2-7ebf99e0.pth")
        return (len(missing) == 0, missing)

    candidates = EXPECTED_PRETRAINED_WEIGHTS.get(norm_arch)
    if not candidates:
        return (True, [])

    if not checkpoints_dir.exists():
        return (False, [candidates[0]])

    has_weight = any((checkpoints_dir / fname).is_file() for fname in candidates)
    if has_weight:
        return (True, [])
    else:
        return (False, [candidates[0]])


def validate_pretrained_weights_available(arch: str) -> None:
    """
    Validate that required pretrained weights are available in the local cache.
    Raises MissingPretrainedWeightsError if any required weights file is absent.
    Zero network requests or downloads are attempted.
    """
    norm_arch = normalize_arch_name(arch)
    is_available, missing_files = check_pretrained_weights_available(norm_arch)
    if not is_available:
        missing_str = ", ".join(missing_files)
        checkpoints_dir = get_torch_checkpoints_dir()
        raise MissingPretrainedWeightsError(
            f"Pretrained weights preflight check failed for architecture '{norm_arch}'.\n"
            f"Missing required local checkpoint file(s): {missing_str}\n"
            f"Expected cache directory: '{checkpoints_dir}'\n"
            f"Safety Policy: Automatic weight downloads are strictly disabled in offline training mode.\n"
            f"No download was attempted. The user must obtain, verify, and approve the weights separately."
        )


def get_available_ram_gb() -> float:
    """Return available physical system memory in Gigabytes via Windows NT kernel query."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return float(stat.ullAvailPhys / (1024 ** 3))


def save_checkpoint_atomic(state_dict: dict, checkpoint_path: Path) -> None:
    """
    Atomically save PyTorch model state_dict using a temporary file and atomic replace.
    Guarantees that an interrupted save will never corrupt the destination checkpoint.
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    try:
        torch.save(state_dict, temp_path)
        os.replace(temp_path, checkpoint_path)
    except Exception as e:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise e


def save_history_atomic(history_path: Path, history_payload: dict) -> None:
    """
    Atomically save training history JSON using a temporary file, flush, fsync, and atomic replace.
    Ensures that interrupted writes never corrupt previously recorded history.
    """
    history_path = Path(history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = history_path.with_suffix(history_path.suffix + ".tmp")
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(history_payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, history_path)
    except Exception as e:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise e


# --------------------------------------------------
# 1. Configuration & Project Paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "dataset"
PROCESSED_DIR = DATASET_DIR / "processed"
IMAGE_DIR = PROCESSED_DIR / "images"
OUTPUT_DIR = PROJECT_DIR / "backend" / "models"

IMAGE_SIZE = 224
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# --------------------------------------------------
# 2. Image Preprocessing & Augmentations
# --------------------------------------------------

# Baseline default transforms exported for backwards compatibility
train_transform = get_train_transform(mode="standard", image_size=IMAGE_SIZE)
eval_transform = get_eval_transform(image_size=IMAGE_SIZE)


# --------------------------------------------------
# 3. Dataset Class
# --------------------------------------------------

class SkinLesionDataset(Dataset):
    def __init__(self, csv_path, split, class_to_idx, transform=None):
        self.data = pd.read_csv(csv_path)
        self.split = split
        self.transform = transform
        self.class_to_idx = class_to_idx

        required = {"img_id", "diagnostic"}
        if not required.issubset(self.data.columns):
            raise ValueError(
                f"{csv_path.name} must contain {required}"
            )

        self.data["img_id"] = self.data["img_id"].astype(str).str.strip()
        self.data["diagnostic"] = (
            self.data["diagnostic"].astype(str).str.strip()
        )

        unknown = set(self.data["diagnostic"]) - set(class_to_idx)
        if unknown:
            raise ValueError(f"Unknown diagnosis labels: {unknown}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_name = Path(row["img_id"]).name

        image_path = IMAGE_DIR / self.split / f"{Path(image_name).stem}.jpg"

        if not image_path.is_file():
            raise FileNotFoundError(f"Processed image missing: {image_path}")

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            if self.transform:
                image = self.transform(image)

        label = self.class_to_idx[row["diagnostic"]]
        return image, label


# --------------------------------------------------
# 4. Class Weight Calculation
# --------------------------------------------------

def compute_class_weights(train_csv_path, class_to_idx):
    """
    Compute balanced class weights using ONLY the training split:
    w_c = total_samples / (num_classes * count_c)
    """
    df = pd.read_csv(train_csv_path)
    total_samples = len(df)
    n_classes = len(class_to_idx)
    counts = df["diagnostic"].astype(str).str.strip().value_counts()

    weights = torch.zeros(n_classes, dtype=torch.float32)
    print("\n--- Training Class Distribution & Computed Weights ---")
    print(f"Total training samples: {total_samples}")

    for class_name, idx in class_to_idx.items():
        count = counts.get(class_name, 0)
        if count > 0:
            weight = total_samples / (n_classes * count)
        else:
            weight = 1.0
        weights[idx] = weight
        print(f"  Class {idx} ({class_name}): count = {count:4d} | weight = {weight:.4f}")

    print("------------------------------------------------------\n")
    return weights


# --------------------------------------------------
# 5. Training and Evaluation Functions
# --------------------------------------------------

def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None,
    device=torch.device("cpu"),
    batch_augmentor=None,
    min_safe_ram_gb=2.0,
    check_ram_per_batch=True,
):
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.set_grad_enabled(training):
        for batch_idx, (images, labels) in enumerate(loader):
            if training and check_ram_per_batch:
                avail_ram = get_available_ram_gb()
                if avail_ram < min_safe_ram_gb:
                    raise LowMemoryError(
                        f"[Safety Stop] Available physical RAM ({avail_ram:.2f} GB) dropped below "
                        f"safety threshold ({min_safe_ram_gb:.2f} GB) before batch {batch_idx + 1}."
                    )

            images = images.to(device)
            labels = labels.to(device)

            if training and batch_augmentor is not None and batch_augmentor.is_active:
                images, targets_a, targets_b, lam = batch_augmentor(images, labels)
            else:
                targets_a, targets_b, lam = labels, labels, 1.0

            if training:
                optimizer.zero_grad()

            outputs = model(images)
            if lam < 1.0 and targets_a is not targets_b:
                loss = compute_mixed_loss(criterion, outputs, targets_a, targets_b, lam)
            else:
                loss = criterion(outputs, targets_a)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size

            preds = outputs.argmax(dim=1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(targets_a.detach().cpu().numpy())

    total_samples = len(all_labels)
    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    accuracy = accuracy_score(all_labels, all_preds) if total_samples > 0 else 0.0
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return avg_loss, accuracy, macro_f1


# --------------------------------------------------
# 6. Main Training Pipeline
# --------------------------------------------------

def train_pipeline(
    arch="resnet18",
    epochs=8,
    batch_size=16,
    lr=0.0005,
    output_model_name=None,
    output_history_name=None,
    unfreeze_layer4=True,
    device=None,
    loss_type="weighted_cross_entropy",
    focal_gamma=2.0,
    focal_alpha="class_weights",
    aug_mode="standard",
    use_affine=False,
    use_erasing=False,
    mixup_alpha=0.2,
    mixup_prob=0.0,
    cutmix_alpha=1.0,
    cutmix_prob=0.0,
    output_dir=None,
    evaluate_test=True,
    early_stopping_patience=None,
    lr_scheduler_type=None,
    allow_overwrite=False,
    min_safe_ram_gb=2.0,
    check_ram_per_batch=True,
):
    target_output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    target_output_dir.mkdir(parents=True, exist_ok=True)

    norm_arch = normalize_arch_name(arch)

    # Set default output filenames based on architecture if not explicitly provided
    if output_model_name is None:
        if norm_arch == "resnet18":
            output_model_name = "resnet18_weighted.pth"
        else:
            output_model_name = f"{norm_arch}_weighted.pth"

    if output_history_name is None:
        if norm_arch == "resnet18":
            output_history_name = "training_history_weighted.json"
        else:
            output_history_name = f"training_history_{norm_arch}.json"

    out_model_path = target_output_dir / output_model_name
    out_history_path = target_output_dir / output_history_name

    # Checkpoint Protection: Prohibit overwriting production checkpoint
    production_checkpoint_path = (OUTPUT_DIR / "best_model.pth").resolve()
    if out_model_path.resolve() == production_checkpoint_path or out_model_path.name == "best_model.pth":
        raise PermissionError(
            f"[Safety Stop] Overwriting production checkpoint '{production_checkpoint_path}' is strictly prohibited."
        )

    # Checkpoint Collision Protection: Guard against accidental overwriting of experimental models
    if not allow_overwrite:
        if out_model_path.exists():
            raise FileExistsError(
                f"[Safety Stop] Checkpoint file already exists: '{out_model_path}'. "
                f"Pass allow_overwrite=True to permit overwriting."
            )
        if out_history_path.exists():
            raise FileExistsError(
                f"[Safety Stop] Training history file already exists: '{out_history_path}'. "
                f"Pass allow_overwrite=True to permit overwriting."
            )

    # Pre-training RAM Safety Check
    preflight_ram = get_available_ram_gb()
    if preflight_ram < min_safe_ram_gb:
        raise LowMemoryError(
            f"[Safety Stop] Available physical RAM ({preflight_ram:.2f} GB) is below "
            f"safety threshold ({min_safe_ram_gb:.2f} GB) before training start."
        )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_csv = PROCESSED_DIR / "train.csv"
    val_csv = PROCESSED_DIR / "val.csv"
    test_csv = PROCESSED_DIR / "test.csv"

    for path in (train_csv, val_csv):
        if not path.is_file():
            raise FileNotFoundError(f"Dataset split not found: {path}")

    if evaluate_test and not test_csv.is_file():
        raise FileNotFoundError(f"Test dataset split not found: {test_csv}")

    # Use fixed sorted classes for consistent mapping from training split only
    classes = sorted(
        pd.read_csv(train_csv)["diagnostic"].astype(str).str.strip().unique()
    )
    class_to_idx = {name: index for index, name in enumerate(classes)}

    mapping_path = target_output_dir / "class_mapping.json"
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, indent=2)

    # Compute class weights using ONLY training data
    class_weights = compute_class_weights(train_csv, class_to_idx)

    # Setup augmentation transforms and batch mixing coordinator
    active_train_transform = get_train_transform(
        mode=aug_mode,
        use_affine=use_affine,
        use_erasing=use_erasing,
        image_size=IMAGE_SIZE,
    )
    batch_augmentor = BatchAugmentor(
        mixup_alpha=mixup_alpha,
        mixup_prob=mixup_prob,
        cutmix_alpha=cutmix_alpha,
        cutmix_prob=cutmix_prob,
    )

    train_data = SkinLesionDataset(
        train_csv, "train", class_to_idx, active_train_transform
    )
    val_data = SkinLesionDataset(
        val_csv, "val", class_to_idx, eval_transform
    )

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_data, batch_size=batch_size, shuffle=False, num_workers=0
    )

    print("Architecture:", norm_arch)
    print("Device:", device)
    print("Classes:", class_to_idx)
    print(
        f"Images: train={len(train_data)}, "
        f"validation={len(val_data)}"
    )
    print(
        f"Config: epochs={epochs}, batch_size={batch_size}, "
        f"lr={lr}, unfreeze_top={unfreeze_layer4}, loss={loss_type}, "
        f"aug_mode={aug_mode}"
    )
    if loss_type == "focal_loss":
        print(f"  Focal Loss Config: gamma={focal_gamma}, alpha={focal_alpha}")
    if aug_mode != "standard" or use_affine or use_erasing or batch_augmentor.is_active:
        print(
            f"  Augmentation Config: mode={aug_mode}, affine={use_affine}, erasing={use_erasing}, "
            f"mixup_prob={mixup_prob} (alpha={mixup_alpha}), cutmix_prob={cutmix_prob} (alpha={cutmix_alpha})"
        )

    # Preflight check: Local pretrained weight availability (Phase 7.3B.1 safety guard)
    validate_pretrained_weights_available(norm_arch)

    # Construct model via modular model factory
    model = create_model(
        arch=norm_arch,
        num_classes=len(classes),
        pretrained=True,
        unfreeze_top=unfreeze_layer4,
    )
    model = model.to(device)

    # Loss criterion configuration
    criterion = get_loss_criterion(
        loss_type=loss_type,
        class_weights=class_weights,
        focal_gamma=focal_gamma,
        focal_alpha=focal_alpha,
        reduction="mean",
        device=device,
    )

    # Optimizer with differential learning rate for unfrozen top features vs head
    param_groups = get_trainable_param_groups(
        model=model,
        arch=norm_arch,
        base_lr=lr,
        top_lr_ratio=0.2 if unfreeze_layer4 else 1.0,
    )
    optimizer = torch.optim.Adam(param_groups)

    # Learning rate scheduler setup
    scheduler = None
    if lr_scheduler_type:
        sched_name = str(lr_scheduler_type).lower().strip()
        if sched_name in ("plateau", "reduce_on_plateau"):
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6
            )
        elif sched_name in ("cosine", "cosine_annealing"):
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs, eta_min=1e-6
            )
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type '{lr_scheduler_type}'. "
                f"Supported options: 'plateau', 'cosine'."
            )

    best_val_macro_f1 = -1.0
    best_state = None
    best_epoch = -1
    epochs_no_improve = 0
    history = []

    def _save_history(status: str) -> None:
        duration = round(time.time() - training_start_time, 2)
        payload = {
            "config": {
                "arch": norm_arch,
                "epochs": epochs,
                "completed_epochs": len(history),
                "batch_size": batch_size,
                "lr": lr,
                "unfreeze_layer4": unfreeze_layer4,
                "loss_type": loss_type,
                "focal_gamma": focal_gamma if loss_type == "focal_loss" else None,
                "focal_alpha": str(focal_alpha) if loss_type == "focal_loss" else None,
                "aug_mode": aug_mode,
                "use_affine": bool(use_affine or aug_mode in ("advanced", "full")),
                "use_erasing": bool(use_erasing or aug_mode in ("advanced", "full")),
                "mixup_alpha": mixup_alpha if mixup_prob > 0 else None,
                "mixup_prob": mixup_prob,
                "cutmix_alpha": cutmix_alpha if cutmix_prob > 0 else None,
                "cutmix_prob": cutmix_prob,
                "early_stopping_patience": early_stopping_patience,
                "lr_scheduler_type": lr_scheduler_type,
                "best_epoch": best_epoch if best_epoch >= 0 else None,
                "best_val_macro_f1": round(best_val_macro_f1, 4) if best_val_macro_f1 >= 0 else None,
                "training_duration_seconds": duration,
                "termination_status": status,
            },
            "class_weights": {cls_name: round(float(class_weights[idx]), 4) for cls_name, idx in class_to_idx.items()},
            "history": history,
            "termination_status": status,
        }
        save_history_atomic(out_history_path, payload)

    training_start_time = time.time()
    termination_status = "completed"
    print("\nStarting training loop...")

    try:
        for epoch in range(1, epochs + 1):
            # Pre-epoch RAM check
            current_ram = get_available_ram_gb()
            if current_ram < min_safe_ram_gb:
                raise LowMemoryError(
                    f"[Safety Stop] Available physical RAM ({current_ram:.2f} GB) is below "
                    f"safety threshold ({min_safe_ram_gb:.2f} GB) before epoch {epoch} start."
                )

            train_loss, train_acc, train_f1 = run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                batch_augmentor=batch_augmentor,
                min_safe_ram_gb=min_safe_ram_gb,
                check_ram_per_batch=check_ram_per_batch,
            )

            # Pre-validation RAM check
            current_ram = get_available_ram_gb()
            if current_ram < min_safe_ram_gb:
                raise LowMemoryError(
                    f"[Safety Stop] Available physical RAM ({current_ram:.2f} GB) is below "
                    f"safety threshold ({min_safe_ram_gb:.2f} GB) before validation at epoch {epoch}."
                )

            val_loss, val_acc, val_f1 = run_epoch(
                model,
                val_loader,
                criterion,
                None,
                device,
                min_safe_ram_gb=min_safe_ram_gb,
                check_ram_per_batch=False,
            )

            current_lrs = [group["lr"] for group in optimizer.param_groups]

            record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc * 100, 2),
                "train_macro_f1": round(train_f1, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc * 100, 2),
                "val_macro_f1": round(val_f1, 4),
                "learning_rate": current_lrs[0] if current_lrs else lr,
            }
            history.append(record)

            print(
                f"Epoch {epoch:2d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2%} | Train Macro F1: {train_f1:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%} | Val Macro F1: {val_f1:.4f} | "
                f"LR: {current_lrs[0]:.6f}"
            )

            # Learning rate scheduler step
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_f1)
                else:
                    scheduler.step()

            # Validation monitoring & best-checkpoint saving (monitored by Macro F1 to reward minority class detection)
            if val_f1 > best_val_macro_f1:
                # Pre-save RAM check
                current_ram = get_available_ram_gb()
                if current_ram < min_safe_ram_gb:
                    raise LowMemoryError(
                        f"[Safety Stop] Available physical RAM ({current_ram:.2f} GB) is below "
                        f"safety threshold ({min_safe_ram_gb:.2f} GB) before checkpoint serialization at epoch {epoch}."
                    )

                best_val_macro_f1 = val_f1
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                save_checkpoint_atomic(best_state, out_model_path)
                epochs_no_improve = 0
                print(f"  >>> Atomic checkpoint saved to {out_model_path.name} (Best Val Macro F1: {val_f1:.4f} at epoch {epoch})")
            else:
                epochs_no_improve += 1
                if early_stopping_patience is not None and epochs_no_improve >= early_stopping_patience:
                    print(
                        f"\n  [!] Early stopping triggered at epoch {epoch}: "
                        f"no validation improvement for {epochs_no_improve} epochs."
                    )
                    termination_status = "early_stopping"
                    break

            # Incremental history saving after EVERY completed epoch
            _save_history("in_progress")

    except LowMemoryError as lme:
        print(f"\n[Safety Stop Triggered]: {lme}")
        termination_status = "stopped_low_ram"
        _save_history(termination_status)
        raise lme
    except KeyboardInterrupt:
        print("\n[Training Interrupted by User]")
        termination_status = "interrupted"
        _save_history(termination_status)
        raise

    _save_history(termination_status)

    if best_state is None:
        raise RuntimeError("Training did not produce a model checkpoint.")

    training_duration_seconds = round(time.time() - training_start_time, 2)
    print(f"\nTraining finished with status '{termination_status}' in {training_duration_seconds:.2f}s. Best model saved at epoch {best_epoch} with Val Macro F1: {best_val_macro_f1:.4f}")
    print(f"History saved to {out_history_path}")

    # Evaluate best model on held-out test split only if requested
    if evaluate_test:
        test_data = SkinLesionDataset(
            test_csv, "test", class_to_idx, eval_transform
        )
        test_loader = DataLoader(
            test_data, batch_size=batch_size, shuffle=False, num_workers=0
        )
        print(f"Held-out test images: {len(test_data)}")
        model.load_state_dict(best_state)
        test_loss, test_acc, test_macro_f1 = run_epoch(
            model, test_loader, criterion, None, device
        )

        print("\nHeld-out Test Split Quick Evaluation:")
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_acc:.2%}")
        print(f"Test Macro F1: {test_macro_f1:.4f}")
    else:
        print("\nHeld-out Test Split evaluation skipped for test-set protection (Phase 7.2c).")

    return out_model_path


def main():
    parser = argparse.ArgumentParser(
        description="Train deep learning CNNs for DermAI skin lesion classification with class weights and augmentations."
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="resnet18",
        choices=list(SUPPORTED_ARCHITECTURES),
        help=f"Target CNN architecture for transfer learning (default: resnet18; choices: {list(SUPPORTED_ARCHITECTURES)})",
    )
    parser.add_argument(
        "--epochs", type=int, default=8, help="Number of training epochs (default: 8)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=16, help="Batch size (default: 16)"
    )
    parser.add_argument(
        "--lr", type=float, default=0.0005, help="Learning rate (default: 0.0005)"
    )
    parser.add_argument(
        "--output-model",
        type=str,
        default=None,
        help="Filename for best saved model checkpoint (default: <arch>_weighted.pth)",
    )
    parser.add_argument(
        "--output-history",
        type=str,
        default=None,
        help="Filename for training history JSON (default: training_history_<arch>.json)",
    )
    parser.add_argument(
        "--freeze-all-backbone",
        action="store_true",
        help="If set, freeze all backbone layers and train only the classification head.",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="weighted_cross_entropy",
        choices=list(SUPPORTED_LOSS_TYPES),
        help=f"Loss function selection (default: weighted_cross_entropy; choices: {list(SUPPORTED_LOSS_TYPES)})",
    )
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=2.0,
        help="Focusing parameter gamma for Focal Loss (default: 2.0; range: >= 0.0)",
    )
    parser.add_argument(
        "--focal-alpha",
        type=str,
        default="class_weights",
        choices=["class_weights", "none"],
        help="Alpha weighting scheme for Focal Loss (default: class_weights; choices: class_weights, none)",
    )
    parser.add_argument(
        "--aug-mode",
        type=str,
        default="standard",
        choices=list(SUPPORTED_AUG_MODES),
        help=f"Data augmentation mode (default: standard; choices: {list(SUPPORTED_AUG_MODES)})",
    )
    parser.add_argument(
        "--use-affine",
        action="store_true",
        help="Enable RandomAffine spatial augmentation with conservative medical bounds.",
    )
    parser.add_argument(
        "--use-erasing",
        action="store_true",
        help="Enable RandomErasing occlusion simulation with conservative medical bounds.",
    )
    parser.add_argument(
        "--mixup-alpha",
        type=float,
        default=0.2,
        help="Beta distribution alpha parameter for MixUp (default: 0.2)",
    )
    parser.add_argument(
        "--mixup-prob",
        type=float,
        default=0.0,
        help="Batch-level application probability for MixUp (default: 0.0, disabled)",
    )
    parser.add_argument(
        "--cutmix-alpha",
        type=float,
        default=1.0,
        help="Beta distribution alpha parameter for CutMix (default: 1.0)",
    )
    parser.add_argument(
        "--cutmix-prob",
        type=float,
        default=0.0,
        help="Batch-level application probability for CutMix (default: 0.0, disabled)",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save model checkpoints and history (default: backend/models)",
    )
    parser.add_argument(
        "--no-test-eval",
        action="store_true",
        help="Skip automatic evaluation on held-out test set (for test-set protection during experiments).",
    )
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Allow overwriting existing experimental checkpoint and history files.",
    )
    parser.add_argument(
        "--min-safe-ram-gb",
        type=float,
        default=2.0,
        help="Minimum available RAM in GB required for training safety (default: 2.0).",
    )

    args = parser.parse_args()

    try:
        train_pipeline(
            arch=args.arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            output_model_name=args.output_model,
            output_history_name=args.output_history,
            unfreeze_layer4=not args.freeze_all_backbone,
            loss_type=args.loss,
            focal_gamma=args.focal_gamma,
            focal_alpha=args.focal_alpha,
            aug_mode=args.aug_mode,
            use_affine=args.use_affine,
            use_erasing=args.use_erasing,
            mixup_alpha=args.mixup_alpha,
            mixup_prob=args.mixup_prob,
            cutmix_alpha=args.cutmix_alpha,
            cutmix_prob=args.cutmix_prob,
            output_dir=args.output_dir,
            evaluate_test=not args.no_test_eval,
            allow_overwrite=args.allow_overwrite,
            min_safe_ram_gb=args.min_safe_ram_gb,
        )
    except LowMemoryError as lme:
        print(f"\n[Fatal Safety Stop]: {lme}")
        import sys
        sys.exit(2)
    except MissingPretrainedWeightsError as mpwe:
        print(f"\n[Fatal Safety Stop - Missing Pretrained Weights]:\n{mpwe}")
        import sys
        sys.exit(3)


if __name__ == "__main__":
    main()
