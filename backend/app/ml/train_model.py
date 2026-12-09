"""
DermAI - Deep Learning Model Training & Evaluation Pipeline (Milestones 2: Modules 6, 7, 10, 12)
Trains MobileNetV3-Small and ResNet18 transfer learning models on authentic HAM10000 benchmark samples.
Features:
- Checkpoint Protection: Automatic baseline backups in models/baseline_backup/
- Experiment Isolation: Experimental checkpoints saved in models/experiments/ with unique run IDs
- Two-Phase Transfer Learning:
    * Phase 1: Frozen backbone, train only classification head with AdamW
    * Phase 2: Unfrozen backbone, differential learning rates (backbone < head)
- Overfitting Protection:
    * EarlyStopping with validation loss monitoring and best state-dict restoration
    * ReduceLROnPlateau learning rate scheduling
- Class-weighted CrossEntropyLoss to handle clinical class imbalance
- Multi-class evaluation: Accuracy, Balanced Accuracy, Macro Precision/Recall/F1,
  Sensitivity, Specificity, MCC, and Confusion Matrix
- Strict Zero-Leakage: Reads directly from static manifests (44 Train, 20 Val, 18 Test)
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import random
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from backend.app.ml.dataset import load_metadata
from backend.app.mongo_db import get_mongo_db, log_audit_event

logger = logging.getLogger("dermai.train_model")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
IMAGES_DIR = RAW_DIR / "images"
METADATA_PATH = RAW_DIR / "HAM10000_metadata.csv"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

# Checkpoint Directories
MODELS_DIR = PROJECT_ROOT / "models"
BACKUP_DIR = MODELS_DIR / "baseline_backup"
EXPERIMENTS_DIR = MODELS_DIR / "experiments"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
BACKUP_DIR.mkdir(parents=True, exist_ok=True)
EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

# Baseline production checkpoint filenames
BASELINE_CHECKPOINTS = ["best_model.pth", "mobilenet_v3_small_derm.pth", "resnet18_derm.pth"]

CLASS_ORDER = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}
IDX_TO_CLASS = {idx: cls for idx, cls in enumerate(CLASS_ORDER)}

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


# ==============================================================================
# Checkpoint Protection & Verification Utilities
# ==============================================================================

def compute_file_sha256(path: Path) -> str:
    """Computes SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()


def backup_baseline_checkpoints() -> Dict[str, Any]:
    """
    Safely backs up existing baseline production checkpoints into models/baseline_backup/
    without modifying the original files. Verifies file sizes and SHA256 hashes.
    """
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {}

    for name in BASELINE_CHECKPOINTS:
        src = MODELS_DIR / name
        dst = BACKUP_DIR / name
        if not src.exists():
            report[name] = {"status": "missing_source", "backed_up": False}
            continue

        src_hash = compute_file_sha256(src)
        src_size = src.stat().st_size

        if not dst.exists():
            shutil.copy2(src, dst)
            logger.info(f"Created immutable baseline backup: {dst}")

        dst_hash = compute_file_sha256(dst)
        dst_size = dst.stat().st_size

        is_intact = (src_hash == dst_hash) and (src_size == dst_size)
        report[name] = {
            "status": "intact" if is_intact else "mismatch",
            "backed_up": True,
            "source_path": str(src),
            "backup_path": str(dst),
            "size_bytes": src_size,
            "sha256": src_hash,
            "integrity_verified": is_intact,
        }

    return report


def verify_baseline_checkpoints_integrity() -> Dict[str, Any]:
    """
    Verifies that the original baseline checkpoints in models/ match their backups in models/baseline_backup/.
    """
    report: Dict[str, Any] = {}
    all_valid = True

    for name in BASELINE_CHECKPOINTS:
        src = MODELS_DIR / name
        dst = BACKUP_DIR / name

        if not src.exists() or not dst.exists():
            report[name] = {"valid": False, "reason": "File missing in models/ or baseline_backup/"}
            all_valid = False
            continue

        src_hash = compute_file_sha256(src)
        dst_hash = compute_file_sha256(dst)
        matches = (src_hash == dst_hash) and (src.stat().st_size == dst.stat().st_size)

        if not matches:
            all_valid = False

        report[name] = {
            "valid": matches,
            "size_bytes": src.stat().st_size,
            "sha256": src_hash,
        }

    return {"all_valid": all_valid, "checkpoints": report}


# ==============================================================================
# PyTorch Dataset
# ==============================================================================

class SkinLesionDataset(Dataset):
    """PyTorch Dataset for authentic dermatological images with transforms."""

    def __init__(self, samples: List[Dict[str, Any]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        item = self.samples[idx]
        img_path = item["filepath"]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            tensor = self.transform(image)
        else:
            default_tf = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            tensor = default_tf(image)

        label_idx = CLASS_TO_IDX[item["dx"]]
        return tensor, label_idx


# ==============================================================================
# Static Dataset Manifest Ingestion
# ==============================================================================

def load_split_samples_from_manifests(
    splits_dir: Optional[Path] = None,
    images_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Loads authentic samples directly from existing static manifests (train_manifest.csv,
    val_manifest.csv, test_manifest.csv) and matches them with available local images.

    Guarantees:
    1. Reads strictly from static manifests (no dynamic re-splitting).
    2. Validates image presence, file accessibility, and official 7-class taxonomy labels.
    3. Rigorously asserts zero lesion leakage and zero image leakage across all partitions.
    """
    s_dir = splits_dir or SPLITS_DIR
    img_dir = images_dir or IMAGES_DIR

    train_p = s_dir / "train_manifest.csv"
    val_p = s_dir / "val_manifest.csv"
    test_p = s_dir / "test_manifest.csv"

    for p in [train_p, val_p, test_p]:
        if not p.exists():
            raise FileNotFoundError(f"Required static dataset manifest missing at: {p}")

    # Build index of authentic image files available locally
    available_files = {f.stem: f for f in img_dir.glob("*.jpg")}
    if not available_files:
        raise FileNotFoundError(f"No authentic JPEG image files found in {img_dir}")

    manifest_map = {
        "train": train_p,
        "val": val_p,
        "test": test_p,
    }

    loaded_splits: Dict[str, List[Dict[str, Any]]] = {}

    for split_name, manifest_path in manifest_map.items():
        df = pd.read_csv(manifest_path)

        # 1. Validate required columns
        required_cols = {"image_id", "lesion_id", "dx"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"Manifest {manifest_path.name} missing required columns: {missing_cols}")

        # 2. Validate diagnostic labels against official taxonomy
        invalid_labels = set(df["dx"].dropna().unique()) - set(CLASS_ORDER)
        if invalid_labels:
            raise ValueError(f"Manifest {manifest_path.name} contains invalid class labels: {invalid_labels}")

        split_samples: List[Dict[str, Any]] = []
        for _, row in df.iterrows():
            img_id = str(row["image_id"]).strip()
            if img_id in available_files:
                split_samples.append({
                    "image_id": img_id,
                    "lesion_id": str(row["lesion_id"]).strip(),
                    "dx": str(row["dx"]).strip(),
                    "filepath": available_files[img_id],
                    "age": row.get("age"),
                    "sex": row.get("sex"),
                    "anatomical_site": row.get("localization"),
                    "split": split_name,
                })

        loaded_splits[split_name] = split_samples

    train_samples = loaded_splits["train"]
    val_samples = loaded_splits["val"]
    test_samples = loaded_splits["test"]

    # 3. Strict zero-leakage assertions across partitions
    train_lesions = set(s["lesion_id"] for s in train_samples)
    val_lesions = set(s["lesion_id"] for s in val_samples)
    test_lesions = set(s["lesion_id"] for s in test_samples)

    train_images = set(s["image_id"] for s in train_samples)
    val_images = set(s["image_id"] for s in val_samples)
    test_images = set(s["image_id"] for s in test_samples)

    # Assert no lesion overlap
    assert len(train_lesions & test_lesions) == 0, f"Critical Leakage: Train & Test lesions overlap: {train_lesions & test_lesions}"
    assert len(train_lesions & val_lesions) == 0, f"Critical Leakage: Train & Val lesions overlap: {train_lesions & val_lesions}"
    assert len(val_lesions & test_lesions) == 0, f"Critical Leakage: Val & Test lesions overlap: {val_lesions & test_lesions}"

    # Assert no image overlap
    assert len(train_images & test_images) == 0, f"Critical Leakage: Train & Test images overlap: {train_images & test_images}"
    assert len(train_images & val_images) == 0, f"Critical Leakage: Train & Val images overlap: {train_images & val_images}"
    assert len(val_images & test_images) == 0, f"Critical Leakage: Val & Test images overlap: {val_images & test_images}"

    logger.info(
        f"Static Manifest Ingestion Complete: "
        f"Train={len(train_samples)} images ({len(train_lesions)} lesions), "
        f"Val={len(val_samples)} images ({len(val_lesions)} lesions), "
        f"Test={len(test_samples)} images ({len(test_lesions)} lesions). "
        f"Zero leakage verified across all partitions."
    )

    return train_samples, val_samples, test_samples


def get_available_samples() -> List[Dict[str, Any]]:
    """Loads all authentic images present in data/raw/images and pairs them with metadata."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata file missing at {METADATA_PATH}")

    meta_df = load_metadata(METADATA_PATH)
    meta_dict = meta_df.set_index("image_id").to_dict(orient="index")

    samples: List[Dict[str, Any]] = []
    for img_file in IMAGES_DIR.glob("*.jpg"):
        img_id = img_file.stem
        if img_id in meta_dict:
            row = meta_dict[img_id]
            samples.append({
                "image_id": img_id,
                "lesion_id": str(row.get("lesion_id", img_id)),
                "dx": str(row["dx"]),
                "filepath": img_file,
                "age": row.get("age"),
                "sex": row.get("sex"),
                "anatomical_site": row.get("localization"),
            })

    if not samples:
        raise ValueError(f"No matching images found in {IMAGES_DIR}")

    return samples


def split_samples_zero_leakage(
    samples: List[Dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    [Deprecated] Legacy in-memory dynamic splitter.
    New workflows should use load_split_samples_from_manifests().
    """
    lesion_groups: Dict[str, List[Dict[str, Any]]] = {}
    for s in samples:
        lid = s["lesion_id"]
        lesion_groups.setdefault(lid, []).append(s)

    unique_lesions = list(lesion_groups.keys())
    random.Random(SEED).shuffle(unique_lesions)

    n_total = len(unique_lesions)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_lesions = set(unique_lesions[:n_train])
    val_lesions = set(unique_lesions[n_train:n_train + n_val])
    test_lesions = set(unique_lesions[n_train + n_val:])

    train_samples = [s for s in samples if s["lesion_id"] in train_lesions]
    val_samples = [s for s in samples if s["lesion_id"] in val_lesions]
    test_samples = [s for s in samples if s["lesion_id"] in test_lesions]

    if not test_samples and val_samples:
        test_samples = val_samples[-3:]
        val_samples = val_samples[:-3]

    return train_samples, val_samples, test_samples


# ==============================================================================
# Model Architecture Builder & Parameter Management
# ==============================================================================

def build_model(arch: str = "mobilenet_v3_small", num_classes: int = 7) -> nn.Module:
    """Builds a transfer-learning network with custom classification head."""
    if arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes),
        )
        return model
    elif arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes),
        )
        return model
    else:
        raise ValueError(f"Unsupported architecture: {arch}")


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool = False) -> None:
    """
    Controls backbone parameter freezing for transfer learning.
    When trainable=False (Phase 1):
        Backbone layers are frozen (requires_grad = False).
        Classifier head remains trainable (requires_grad = True).
    When trainable=True (Phase 2):
        Backbone layers are unfrozen for fine-tuning.
    """
    if arch == "mobilenet_v3_small":
        # Backbone is model.features
        for p in model.features.parameters():
            p.requires_grad = trainable
        # Classifier head is model.classifier
        for p in model.classifier.parameters():
            p.requires_grad = True
    elif arch == "resnet18":
        # Backbone is all modules except fc
        for name, p in model.named_parameters():
            if name.startswith("fc"):
                p.requires_grad = True
            else:
                p.requires_grad = trainable
    else:
        raise ValueError(f"Unsupported architecture: {arch}")


def freeze_backbone_batchnorm(model: nn.Module, arch: str) -> None:
    """
    Forces all BatchNorm layers in the backbone into evaluation mode (eval()).
    This freezes running_mean and running_var buffers, preventing them from being
    corrupted by noisy mini-batch statistics on small medical datasets (N=44, batch_size=8).
    Preserves requires_grad on affine parameters (weight & bias) so they can still
    receive fine-tuning gradients in Phase 2 as configured.
    """
    if arch == "mobilenet_v3_small":
        for m in model.features.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.eval()
    elif arch == "resnet18":
        for name, m in model.named_modules():
            if not name.startswith("fc") and isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.eval()
    else:
        raise ValueError(f"Unsupported architecture: {arch}")


def get_optimizer_param_groups(
    model: nn.Module,
    arch: str,
    lr_head: float = 1e-4,
    lr_backbone: float = 1e-5,
    weight_decay: float = 1e-2,
) -> List[Dict[str, Any]]:
    """
    Constructs separate optimizer parameter groups for differential learning rates.
    Backbone uses a lower learning rate (lr_backbone) to preserve pretrained ImageNet representations.
    Classifier head uses a higher learning rate (lr_head) for task-specific convergence.
    """
    if arch == "mobilenet_v3_small":
        backbone_params = [p for p in model.features.parameters() if p.requires_grad]
        head_params = [p for p in model.classifier.parameters() if p.requires_grad]
    elif arch == "resnet18":
        backbone_params = [p for name, p in model.named_parameters() if not name.startswith("fc") and p.requires_grad]
        head_params = [p for name, p in model.named_parameters() if name.startswith("fc") and p.requires_grad]
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    param_groups = []
    if backbone_params:
        param_groups.append({
            "params": backbone_params,
            "lr": lr_backbone,
            "weight_decay": weight_decay,
            "name": "backbone",
        })
    if head_params:
        param_groups.append({
            "params": head_params,
            "lr": lr_head,
            "weight_decay": weight_decay,
            "name": "head",
        })
    return param_groups


# ==============================================================================
# Overfitting Protection: Early Stopping
# ==============================================================================

class EarlyStopping:
    """
    Monitors validation loss to prevent overfitting.
    Maintains patience counter, records best epoch, and stores/restores best state dict.
    """
    def __init__(self, patience: int = 3, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.best_epoch = 0
        self.early_stop = False
        self.best_state_dict: Optional[Dict[str, Any]] = None

    def step(self, val_loss: float, epoch: int, model: nn.Module) -> bool:
        """
        Evaluates validation loss. Returns True if improvement occurred, False otherwise.
        Updates early_stop flag when patience is exceeded.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            self.best_state_dict = copy.deepcopy(model.state_dict())
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False

    def restore_best_weights(self, model: nn.Module) -> None:
        """Restores model weights to the best recorded validation epoch."""
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)
            logger.info(f"Restored best weights from epoch {self.best_epoch} (val_loss: {self.best_loss:.4f})")


# ==============================================================================
# Two-Phase Training & Evaluation Orchestration
# ==============================================================================

def train_single_architecture(
    arch: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights_tensor: torch.Tensor,
    phase1_epochs: int = 2,
    phase2_epochs: int = 3,
    patience: int = 3,
    run_id: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Dict[str, Any], Path]:
    """
    Executes Two-Phase Transfer Learning for a single architecture:
    - Phase 1: Train classification head only with frozen backbone (AdamW lr=1e-3).
    - Phase 2: Fine-tune backbone and head with differential learning rates (AdamW backbone=1e-5, head=1e-4),
               learning rate reduction on plateau, and early stopping.
    - Saves experimental checkpoint in models/experiments/{run_id}_{arch}_best_val.pth.
    - Does NOT write to production checkpoint paths.
    """
    dev = device or torch.device("cpu")
    run_tag = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    logger.info(f"\n=======================================================")
    logger.info(f"Initiating Two-Phase Training: {arch} [Run: {run_tag}]")
    logger.info(f"=======================================================")

    model = build_model(arch, num_classes=len(CLASS_ORDER)).to(dev)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor.to(dev))

    history: Dict[str, List[float]] = {
        "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "phase": []
    }

    # --------------------------------------------------------------------------
    # PHASE 1: Head-Only Training (Backbone Frozen)
    # --------------------------------------------------------------------------
    logger.info(f"[{arch}] Phase 1: Freezing backbone, training classifier head ({phase1_epochs} epochs)...")
    set_backbone_trainable(model, arch, trainable=False)

    trainable_p1 = [p for p in model.parameters() if p.requires_grad]
    optimizer_p1 = torch.optim.AdamW(trainable_p1, lr=1e-3, weight_decay=1e-2)

    total_epoch = 0
    for ep in range(1, phase1_epochs + 1):
        total_epoch += 1
        model.train()
        freeze_backbone_batchnorm(model, arch)
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(dev), labels.to(dev)
            optimizer_p1.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer_p1.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        tr_loss = running_loss / max(1, total)
        tr_acc = correct / max(1, total)

        # Validation
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(dev), labels.to(dev)
                outputs = model(images)
                loss = criterion(outputs, labels)
                v_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                v_correct += (preds == labels).sum().item()
                v_total += labels.size(0)

        vl_loss = v_loss / max(1, v_total) if v_total > 0 else 0.0
        vl_acc = v_correct / max(1, v_total) if v_total > 0 else 0.0

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(vl_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(vl_acc, 4))
        history["phase"].append(1)

        logger.info(f"Phase 1 - Epoch {ep}/{phase1_epochs} | Train Loss: {tr_loss:.4f} Acc: {tr_acc:.3f} | Val Loss: {vl_loss:.4f} Acc: {vl_acc:.3f}")

    # --------------------------------------------------------------------------
    # PHASE 2: Differential Fine-Tuning (Backbone Unfrozen)
    # --------------------------------------------------------------------------
    logger.info(f"[{arch}] Phase 2: Unfreezing backbone for differential fine-tuning ({phase2_epochs} epochs)...")
    set_backbone_trainable(model, arch, trainable=True)

    param_groups = get_optimizer_param_groups(model, arch, lr_head=1e-4, lr_backbone=1e-5, weight_decay=1e-2)
    optimizer_p2 = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_p2, mode="min", factor=0.5, patience=2)
    early_stopping = EarlyStopping(patience=patience, min_delta=1e-4)

    # Initialize early stopping with the best state from Phase 1
    early_stopping.best_loss = min(history["val_loss"])
    early_stopping.best_state_dict = copy.deepcopy(model.state_dict())
    early_stopping.best_epoch = total_epoch

    for ep in range(1, phase2_epochs + 1):
        total_epoch += 1
        model.train()
        freeze_backbone_batchnorm(model, arch)
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(dev), labels.to(dev)
            optimizer_p2.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer_p2.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        tr_loss = running_loss / max(1, total)
        tr_acc = correct / max(1, total)

        # Validation
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(dev), labels.to(dev)
                outputs = model(images)
                loss = criterion(outputs, labels)
                v_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                v_correct += (preds == labels).sum().item()
                v_total += labels.size(0)

        vl_loss = v_loss / max(1, v_total) if v_total > 0 else 0.0
        vl_acc = v_correct / max(1, v_total) if v_total > 0 else 0.0

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(vl_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(vl_acc, 4))
        history["phase"].append(2)

        scheduler.step(vl_loss)
        improved = early_stopping.step(vl_loss, total_epoch, model)

        logger.info(
            f"Phase 2 - Epoch {ep}/{phase2_epochs} (Total {total_epoch}) | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.3f} | "
            f"Val Loss: {vl_loss:.4f} Acc: {vl_acc:.3f} {'[Best Val Loss]' if improved else ''}"
        )

        if early_stopping.early_stop:
            logger.info(f"[{arch}] Early stopping triggered at epoch {total_epoch} (patience={patience} exceeded).")
            break

    # Restore the model weights corresponding to the lowest validation loss
    early_stopping.restore_best_weights(model)

    # Save experimental checkpoint with unique run ID
    exp_checkpoint_path = EXPERIMENTS_DIR / f"{run_tag}_{arch}_best_val.pth"
    torch.save(model.state_dict(), str(exp_checkpoint_path))
    logger.info(f"Saved experimental checkpoint to {exp_checkpoint_path}")

    training_summary = {
        "architecture": arch,
        "run_id": run_tag,
        "total_epochs_trained": total_epoch,
        "best_val_loss": round(early_stopping.best_loss, 4),
        "best_val_epoch": early_stopping.best_epoch,
        "history": history,
        "experiment_checkpoint": str(exp_checkpoint_path),
    }

    return model, training_summary, exp_checkpoint_path


def train_and_evaluate_pipeline(
    epochs: int = 5,
    phase1_epochs: Optional[int] = None,
    phase2_epochs: Optional[int] = None,
    batch_size: int = 8,
    patience: int = 3,
    promote_to_production: bool = False,
    run_id: Optional[str] = None,
    write_mongo: bool = False,
) -> Dict[str, Any]:
    """
    Executes full Milestone 2 deep learning training, comparison, and evaluation
    with Two-Phase Transfer Learning, Checkpoint Protection, and Experiment Isolation.

    - By default, saves checkpoints ONLY to models/experiments/ (never overwrites production).
    - Promote to models/best_model.pth ONLY when promote_to_production=True.
    - Writes to MongoDB model_metrics only when write_mongo=True.
    """
    # 1. First enforce baseline checkpoint protection
    backup_baseline_checkpoints()

    # 2. Derive phase epochs
    if phase1_epochs is None and phase2_epochs is None:
        p1 = 2 if epochs >= 5 else 1
        p2 = max(1, epochs - p1)
    else:
        p1 = phase1_epochs or 2
        p2 = phase2_epochs or 3

    run_tag = run_id or f"exp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    logger.info("Initializing DermAI Deep Learning Training Pipeline...")
    train_samples, val_samples, test_samples = load_split_samples_from_manifests()
    logger.info(
        f"Loaded static manifest partition: "
        f"Train={len(train_samples)}, Val={len(val_samples)}, Test={len(test_samples)} (0% lesion leakage verified)"
    )

    # Data Augmentation Transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = SkinLesionDataset(train_samples, transform=train_transform)
    val_ds = SkinLesionDataset(val_samples, transform=eval_transform)
    test_ds = SkinLesionDataset(test_samples, transform=eval_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Inverse class frequency weights
    class_counts = {c: 0 for c in CLASS_ORDER}
    for s in train_samples:
        class_counts[s["dx"]] += 1
    total_tr = max(1, len(train_samples))
    weights = [total_tr / (len(CLASS_ORDER) * max(1, class_counts[c])) for c in CLASS_ORDER]
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32)

    device = torch.device("cpu")

    architectures = ["mobilenet_v3_small", "resnet18"]
    model_results: Dict[str, Any] = {}
    best_overall_acc = -1.0
    best_arch = None
    best_trained_model = None

    for arch in architectures:
        arch_start_time = time.time()
        model, train_summary, exp_ckpt = train_single_architecture(
            arch=arch,
            train_loader=train_loader,
            val_loader=val_loader,
            class_weights_tensor=class_weights_tensor,
            phase1_epochs=p1,
            phase2_epochs=p2,
            patience=patience,
            run_id=run_tag,
            device=device,
        )
        duration_sec = round(time.time() - arch_start_time, 2)

        # 1. Validation Evaluation on Validation Set (20 images) with Restored Best Weights
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                val_preds.extend(preds.cpu().numpy().tolist())
                val_targets.extend(labels.cpu().numpy().tolist())

        val_true = [IDX_TO_CLASS[idx] for idx in val_targets]
        val_pred = [IDX_TO_CLASS[idx] for idx in val_preds]
        val_acc = float(accuracy_score(val_true, val_pred)) if val_true else 0.0
        val_bal_acc = float(balanced_accuracy_score(val_true, val_pred)) if val_true else 0.0
        val_rep = classification_report(val_true, val_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0)
        val_cm = confusion_matrix(val_true, val_pred, labels=CLASS_ORDER).tolist()

        # 2. Test Evaluation on Held-Out Test Set (18 images)
        all_preds, all_targets = [], []
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy().tolist())
                all_targets.extend(labels.cpu().numpy().tolist())

        y_true = [IDX_TO_CLASS[idx] for idx in all_targets]
        y_pred = [IDX_TO_CLASS[idx] for idx in all_preds]

        acc = float(accuracy_score(y_true, y_pred)) if y_true else 0.0
        bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if y_true else 0.0
        mcc = float(matthews_corrcoef(y_true, y_pred)) if y_true else 0.0
        report = classification_report(y_true, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER).tolist()

        if acc > best_overall_acc:
            best_overall_acc = acc
            best_arch = arch
            best_trained_model = model

        model_results[arch] = {
            "model_name": f"DermAI-{arch.upper()}",
            "architecture": arch,
            "version": f"2.0-experimental-{run_tag}",
            "run_id": run_tag,
            "duration_seconds": duration_sec,
            "experiment_checkpoint": str(exp_ckpt),
            "training_summary": train_summary,
            "validation_metrics": {
                "val_accuracy": round(val_acc, 4),
                "val_balanced_accuracy": round(val_bal_acc, 4),
                "val_macro_f1": round(float(val_rep["macro avg"]["f1-score"]), 4),
                "val_confusion_matrix": val_cm,
            },
            "test_accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "macro_precision": round(float(report["macro avg"]["precision"]), 4),
            "macro_recall": round(float(report["macro avg"]["recall"]), 4),
            "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
            "mcc": round(mcc, 4),
            "confusion_matrix": cm,
            "class_labels": CLASS_ORDER,
            "per_class_report": {
                c: {
                    "precision": round(float(report[c]["precision"]), 4),
                    "recall": round(float(report[c]["recall"]), 4),
                    "f1": round(float(report[c]["f1-score"]), 4),
                    "support": int(report[c]["support"]),
                }
                for c in CLASS_ORDER if c in report
            },
            "evaluated_at": datetime.now(timezone.utc),
        }

    # Conditional Promotion: Only promote if explicitly requested
    if promote_to_production and best_trained_model is not None:
        best_weights_path = MODELS_DIR / "best_model.pth"
        torch.save(best_trained_model.state_dict(), str(best_weights_path))
        torch.save(best_trained_model.state_dict(), str(MODELS_DIR / f"{best_arch}_derm.pth"))
        logger.info(f"Promoted best model ({best_arch}) to production checkpoint: {best_weights_path}")

    # Optional MongoDB update
    if write_mongo:
        db = get_mongo_db()
        for arch_name, res in model_results.items():
            db.model_metrics.update_one(
                {"architecture": arch_name},
                {"$set": res},
                upsert=True,
            )
        log_audit_event(
            action="MODEL_TRAINING_PIPELINE",
            role="system",
            details=f"Completed two-phase comparison for run {run_tag}. Results recorded.",
            status="SUCCESS",
        )

    return {
        "status": "success",
        "run_id": run_tag,
        "architectures_compared": list(model_results.keys()),
        "promoted_to_production": promote_to_production,
        "results": model_results,
    }


if __name__ == "__main__":
    # Diagnostic dry run
    print("=== DermAI Training Pipeline Configuration ===")
    integrity = verify_baseline_checkpoints_integrity()
    print("Baseline Checkpoints Integrity:", json.dumps(integrity, indent=2))
