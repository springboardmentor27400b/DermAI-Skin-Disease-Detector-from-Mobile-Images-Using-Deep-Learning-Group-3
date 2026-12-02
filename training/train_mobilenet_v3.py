"""
DermAI - MobileNet-V3-Large Clean 5-Epoch Training Script
Architecture: MobileNet-V3-Large (torchvision pretrained on ImageNet)
Classifier head: MobileNetV3 classifier[-1] replaced with Linear(last_channel, 6)
Dataset: PAD-UFES-20 (identical patient-level splits as EfficientNet-B0)

Outputs (clean isolated folder; never overwrites original EfficientNet-B0
or prior interrupted MobileNet-V3 checkpoints):
  training/outputs/mobilenet_v3_5epoch/
    mobilenet_v3_5epoch_best.pth        (best model by val_macro_f1)
    mobilenet_v3_5epoch_last.pth        (resumable per-epoch state)
    mobilenet_v3_5epoch_history.csv     (epoch-wise metrics)
    mobilenet_v3_5epoch_curves.png      (loss, accuracy, macro-F1 curves)
    mobilenet_v3_5epoch_train.log       (persistent line-buffered log)

Supports --resume to continue from mobilenet_v3_5epoch_last.pth if interrupted.
Uses TRAIN and VALIDATION splits only. Never touches test.csv.
"""

import argparse
import copy
import logging
from pathlib import Path
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

# ============================================================
# 1. ARGUMENTS, PATHS, AND CONFIGURATION
# ============================================================

parser = argparse.ArgumentParser(description="DermAI MobileNet-V3-Large 5-Epoch Training")
parser.add_argument("--resume", action="store_true", help="Resume from last resumable checkpoint if available.")
args = parser.parse_args()

PROJECT_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = Path(
    r"C:\Users\Mr.Arasu Kumar.S\OneDrive\Documents\Downloads"
    r"\PAD-UFES-20\images\extracted"
)

SPLIT_DIR = (
    Path.home()
    / "Downloads"
    / "DermAI_Milestone1"
    / "DermAI_Milestone1"
    / "outputs"
    / "splits"
)

OUTPUT_DIR = PROJECT_DIR / "training" / "outputs" / "mobilenet_v3_5epoch"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BEST_CKPT_PATH = OUTPUT_DIR / "mobilenet_v3_5epoch_best.pth"
LAST_CKPT_PATH = OUTPUT_DIR / "mobilenet_v3_5epoch_last.pth"
HISTORY_CSV_PATH = OUTPUT_DIR / "mobilenet_v3_5epoch_history.csv"
CURVES_PNG_PATH = OUTPUT_DIR / "mobilenet_v3_5epoch_curves.png"
LOG_FILE_PATH = OUTPUT_DIR / "mobilenet_v3_5epoch_train.log"
MIRROR_LOG_PATH = PROJECT_DIR / "training" / "mobilenet_v3_train.log"

BATCH_SIZE = 16
MAX_EPOCHS = 5
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001
EARLY_STOPPING_PATIENCE = 3
NUM_WORKERS = 0
SEED = 42

CLASSES_EXPECTED = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]

# Persistent logger (line-buffered file + stdout + training/mobilenet_v3_train.log)
logger = logging.getLogger("mobilenet_v3_5epoch")
logger.setLevel(logging.INFO)
logger.handlers.clear()
fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

for log_p in (LOG_FILE_PATH, MIRROR_LOG_PATH):
    fh = logging.FileHandler(log_p, mode="a" if args.resume else "w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(sh)


def log(msg: str) -> None:
    logger.info(msg)
    for handler in logger.handlers:
        handler.flush()


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log("=" * 64)
log("DermAI - MobileNet-V3-Large Clean 5-Epoch Experiment")
log(f"Device: {DEVICE} | torch_threads={torch.get_num_threads()} | Resume={args.resume}")
log(f"Config: MAX_EPOCHS={MAX_EPOCHS}, PATIENCE={EARLY_STOPPING_PATIENCE}, BATCH_SIZE={BATCH_SIZE}, LR={LEARNING_RATE}")
log(f"Output: {OUTPUT_DIR}")
log("=" * 64)

# ============================================================
# 2. VALIDATE INPUTS & PATIENT-LEVEL SPLITS
# ============================================================

for filename in ["train.csv", "val.csv"]:
    split_path = SPLIT_DIR / filename
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")

if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")

train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "val.csv")

required_columns = {"img_id", "diagnostic", "patient_id"}

for split_name, frame in [("train", train_df), ("validation", val_df)]:
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(f"{split_name}.csv is missing columns: {missing_columns}")
    if frame["img_id"].isna().any() or frame["diagnostic"].isna().any() or frame["patient_id"].isna().any():
        raise ValueError(f"{split_name}.csv contains missing IDs or labels.")
    if frame["img_id"].duplicated().any():
        raise ValueError(f"{split_name}.csv contains duplicate image IDs.")

classes = sorted(train_df["diagnostic"].astype(str).unique())
if classes != CLASSES_EXPECTED:
    raise ValueError(f"Unexpected class list: {classes}. Expected: {CLASSES_EXPECTED}")

unknown_val_classes = set(val_df["diagnostic"].astype(str)) - set(classes)
if unknown_val_classes:
    raise ValueError(f"Unknown validation classes: {unknown_val_classes}")

train_patients = set(train_df["patient_id"].astype(str))
val_patients = set(val_df["patient_id"].astype(str))
patient_overlap = train_patients & val_patients
if patient_overlap:
    raise ValueError(f"Patient leakage detected: {len(patient_overlap)} shared patients.")

class_to_idx = {label: index for index, label in enumerate(classes)}

log(f"Classes:           {classes}")
log(f"Training images:   {len(train_df)} ({len(train_patients)} patients)")
log(f"Validation images: {len(val_df)} ({len(val_patients)} patients)")
log(f"Shared patients:   {len(patient_overlap)}")

# ============================================================
# 3. INDEX IMAGE FILES
# ============================================================

log("Indexing images...")
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
image_map = {}

for image_path in IMAGE_DIR.rglob("*"):
    if image_path.is_file() and image_path.suffix.lower() in image_extensions:
        if image_path.name in image_map:
            raise ValueError(f"Duplicate image filename found: {image_path.name}")
        image_map[image_path.name] = image_path

needed_image_ids = set(train_df["img_id"].astype(str)) | set(val_df["img_id"].astype(str))
missing_images = [name for name in needed_image_ids if name not in image_map]
if missing_images:
    raise FileNotFoundError(f"{len(missing_images)} train/val images missing. Examples: {missing_images[:5]}")

log(f"Indexed images: {len(image_map)}")

# ============================================================
# 4. DATASET & AUGMENTATION
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class SkinImageDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image_path = image_map[str(row["img_id"])]
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = self.transform(image)
        return image, class_to_idx[str(row["diagnostic"])]


train_dataset = SkinImageDataset(train_df, train_transform)
val_dataset = SkinImageDataset(val_df, eval_transform)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"),
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"),
)

# ============================================================
# 5. CLASS WEIGHTS & MODEL
# ============================================================

class_counts = train_df["diagnostic"].astype(str).value_counts()
class_weights = torch.tensor(
    [len(train_df) / (len(classes) * class_counts[label]) for label in classes],
    dtype=torch.float32,
    device=DEVICE,
)
log(f"Class counts:  {class_counts.to_dict()}")
log(f"Class weights: {dict(zip(classes, [round(w, 4) for w in class_weights.cpu().tolist()]))}")

log("Loading pretrained MobileNet-V3-Large weights (ImageNet)...")
mv3_weights = models.MobileNet_V3_Large_Weights.DEFAULT
model = models.mobilenet_v3_large(weights=mv3_weights)
in_features = model.classifier[-1].in_features
model.classifier[-1] = nn.Linear(in_features, len(classes))
model = model.to(DEVICE)

num_params = sum(p.numel() for p in model.parameters())
log(f"Architecture: MobileNet-V3-Large | Parameters: {num_params:,} | Head: Linear({in_features}, {len(classes)})")

criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-7
)

# ============================================================
# 6. RESUME STATE (IF --resume AND LAST CHECKPOINT EXISTS)
# ============================================================

start_epoch = 0
best_val_f1 = -1.0
best_val_acc = 0.0
best_epoch = 0
best_model_state = None
epochs_without_improvement = 0
history = []
prior_elapsed_seconds = 0.0

if args.resume and LAST_CKPT_PATH.exists():
    log(f"Resuming from checkpoint: {LAST_CKPT_PATH}")
    resume_data = torch.load(LAST_CKPT_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(resume_data["model_state_dict"])
    optimizer.load_state_dict(resume_data["optimizer_state_dict"])
    scheduler.load_state_dict(resume_data["scheduler_state_dict"])
    start_epoch = int(resume_data["epoch"])
    best_val_f1 = float(resume_data["best_val_f1"])
    best_val_acc = float(resume_data.get("best_val_acc", 0.0))
    best_epoch = int(resume_data["best_epoch"])
    epochs_without_improvement = int(resume_data["epochs_without_improvement"])
    history = list(resume_data.get("history", []))
    prior_elapsed_seconds = float(resume_data.get("total_elapsed_seconds", 0.0))
    if BEST_CKPT_PATH.exists():
        best_ckpt = torch.load(BEST_CKPT_PATH, map_location=DEVICE, weights_only=False)
        best_model_state = best_ckpt["model_state_dict"]
    log(f"Resumed at completed epoch={start_epoch}, best_epoch={best_epoch}, best_val_f1={best_val_f1:.4f}")


def save_curves(history_rows):
    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(HISTORY_CSV_PATH, index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train", marker="o", color="steelblue")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val", marker="o", color="darkorange")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history_df["epoch"], history_df["train_accuracy"], label="Train", marker="o", color="steelblue")
    axes[1].plot(history_df["epoch"], history_df["val_accuracy"], label="Val", marker="o", color="darkorange")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(history_df["epoch"], history_df["train_macro_f1"], label="Train MacroF1", marker="o", color="steelblue")
    axes[2].plot(history_df["epoch"], history_df["val_macro_f1"], label="Val MacroF1", marker="o", color="darkorange")
    axes[2].set_title("Macro F1-Score")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro F1")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("DermAI — MobileNet-V3-Large 5-Epoch Training Curves (PAD-UFES-20)")
    fig.tight_layout()
    fig.savefig(CURVES_PNG_PATH, dpi=200)
    plt.close(fig)


# ============================================================
# 7. TRAINING LOOP
# ============================================================

log("-" * 64)
log("Starting training loop...")
session_start = time.time()

for epoch in range(start_epoch, MAX_EPOCHS):
    epoch_start = time.time()

    model.train()
    train_loss_sum = 0.0
    train_true, train_pred = [], []

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss_sum += loss.item() * images.size(0)
        train_true.extend(labels.cpu().tolist())
        train_pred.extend(outputs.argmax(dim=1).cpu().tolist())

    train_loss = train_loss_sum / len(train_dataset)
    train_acc = accuracy_score(train_true, train_pred)
    train_f1 = f1_score(train_true, train_pred, average="macro", zero_division=0)

    model.eval()
    val_loss_sum = 0.0
    val_true, val_pred = [], []

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss_sum += loss.item() * images.size(0)
            val_true.extend(labels.cpu().tolist())
            val_pred.extend(outputs.argmax(dim=1).cpu().tolist())

    val_loss = val_loss_sum / len(val_dataset)
    val_acc = accuracy_score(val_true, val_pred)
    val_f1 = f1_score(val_true, val_pred, average="macro", zero_division=0)
    val_weighted_f1 = f1_score(val_true, val_pred, average="weighted", zero_division=0)

    current_lr = optimizer.param_groups[0]["lr"]
    epoch_time = time.time() - epoch_start
    total_elapsed = prior_elapsed_seconds + (time.time() - session_start)

    log(
        f"Epoch {epoch + 1:02d}/{MAX_EPOCHS} | "
        f"TrainLoss={train_loss:.4f} | TrainAcc={train_acc:.4f} | TrainF1={train_f1:.4f} | "
        f"ValLoss={val_loss:.4f} | ValAcc={val_acc:.4f} | ValMacroF1={val_f1:.4f} | "
        f"LR={current_lr:.2e} | {epoch_time:.1f}s"
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": round(train_loss, 6),
        "train_accuracy": round(train_acc, 6),
        "train_macro_f1": round(train_f1, 6),
        "val_loss": round(val_loss, 6),
        "val_accuracy": round(val_acc, 6),
        "val_macro_f1": round(val_f1, 6),
        "val_weighted_f1": round(val_weighted_f1, 6),
        "learning_rate": current_lr,
        "epoch_duration_seconds": round(epoch_time, 2),
    })

    scheduler.step(val_f1)

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_val_acc = val_acc
        best_epoch = epoch + 1
        best_model_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0

        best_payload = {
            "model_state_dict": best_model_state,
            "architecture": "mobilenet_v3_large",
            "experiment": "clean_5epoch",
            "classes": classes,
            "class_to_idx": class_to_idx,
            "epoch": best_epoch,
            "val_accuracy": best_val_acc,
            "val_macro_f1": best_val_f1,
            "num_params": num_params,
            "training_duration_seconds": round(total_elapsed, 2),
        }
        torch.save(best_payload, BEST_CKPT_PATH)
        log(f"  -> Saved new best checkpoint: {BEST_CKPT_PATH.name} (val_macro_f1={best_val_f1:.4f})")
    else:
        epochs_without_improvement += 1

    # Always save resumable per-epoch state and incremental CSV/curves
    last_payload = {
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_f1": best_val_f1,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "epochs_without_improvement": epochs_without_improvement,
        "history": history,
        "total_elapsed_seconds": round(total_elapsed, 2),
        "classes": classes,
        "class_to_idx": class_to_idx,
        "num_params": num_params,
        "architecture": "mobilenet_v3_large",
    }
    torch.save(last_payload, LAST_CKPT_PATH)
    save_curves(history)

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
        log(f"Early stopping triggered after {epoch + 1} epochs (patience={EARLY_STOPPING_PATIENCE}).")
        break

total_time = prior_elapsed_seconds + (time.time() - session_start)

# Update best checkpoint metadata with total training duration across the full run
if BEST_CKPT_PATH.exists():
    best_payload = torch.load(BEST_CKPT_PATH, map_location="cpu", weights_only=False)
    best_payload["training_duration_seconds"] = round(total_time, 2)
    best_payload["epochs_completed"] = len(history)
    torch.save(best_payload, BEST_CKPT_PATH)

log("=" * 64)
log(f"Training completed in {total_time:.1f}s ({total_time/60:.2f} min)")
log(f"Best Epoch: {best_epoch} | Best Val Acc: {best_val_acc:.4f} | Best Val Macro-F1: {best_val_f1:.4f}")
log(f"Best Checkpoint:      {BEST_CKPT_PATH}")
log(f"Resumable Checkpoint: {LAST_CKPT_PATH}")
log(f"Training History:     {HISTORY_CSV_PATH}")
log(f"Training Curves:      {CURVES_PNG_PATH}")
log("=" * 64)
