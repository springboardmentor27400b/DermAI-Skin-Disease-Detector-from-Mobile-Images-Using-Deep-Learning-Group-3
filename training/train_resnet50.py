"""
DermAI - ResNet-50 Training Script
Architecture: ResNet-50 (torchvision pretrained on ImageNet)
Classifier head: model.fc replaced with Linear(2048, 6)
Dataset: PAD-UFES-20 (identical patient-level splits as EfficientNet-B0)
Checkpoint: training/outputs/resnet50_best.pth

This is a NEW architecture distinct from EfficientNet-B0 and MobileNetV3,
satisfying Milestone 2 Requirement 6 (Multiple CNN Architectures).

NOTE: Uses TRAIN and VALIDATION splits only.
      The independent TEST split is evaluated by compare_models.py only.
"""

from pathlib import Path
import copy
import random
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
# 1. PATHS AND CONFIGURATION
# ============================================================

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

OUTPUT_DIR = PROJECT_DIR / "training" / "outputs" / "resnet50"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
MAX_EPOCHS = 10
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001
EARLY_STOPPING_PATIENCE = 4
NUM_WORKERS = 0
SEED = 42

CLASSES_EXPECTED = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 60)
print("DermAI - ResNet-50 Training")
print(f"Device:  {DEVICE}")
print(f"Output:  {OUTPUT_DIR}")
print("=" * 60)

# ============================================================
# 2. VALIDATE INPUTS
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
    if frame["img_id"].isna().any() or frame["diagnostic"].isna().any():
        raise ValueError(f"{split_name}.csv contains missing image IDs or labels.")
    if frame["img_id"].duplicated().any():
        raise ValueError(f"{split_name}.csv contains duplicate image IDs.")

classes = sorted(train_df["diagnostic"].astype(str).unique())
if classes != CLASSES_EXPECTED:
    raise ValueError(f"Unexpected class list: {classes}. Expected: {CLASSES_EXPECTED}")

unknown_val_classes = set(val_df["diagnostic"].astype(str)) - set(classes)
if unknown_val_classes:
    raise ValueError(f"Unknown validation classes: {unknown_val_classes}")

# Patient-level leakage check
train_patients = set(train_df["patient_id"].astype(str))
val_patients = set(val_df["patient_id"].astype(str))
patient_overlap = train_patients & val_patients
if patient_overlap:
    raise ValueError(
        f"Patient leakage detected between train and validation: "
        f"{len(patient_overlap)} shared patients."
    )

class_to_idx = {label: index for index, label in enumerate(classes)}

print(f"Classes:            {classes}")
print(f"Training images:    {len(train_df)}")
print(f"Validation images:  {len(val_df)}")
print(f"Shared patients:    {len(patient_overlap)}")

# ============================================================
# 3. INDEX IMAGE FILES
# ============================================================

print("\nIndexing images. Please wait...")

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
    raise FileNotFoundError(
        f"{len(missing_images)} train/validation images are missing. "
        f"Examples: {missing_images[:5]}"
    )

print(f"Indexed images: {len(image_map)}")

# ============================================================
# 4. IMAGE TRANSFORMATIONS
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
        label = class_to_idx[str(row["diagnostic"])]
        return image, label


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
# 5. CLASS WEIGHTS
# ============================================================

class_counts = train_df["diagnostic"].astype(str).value_counts()
class_weights = torch.tensor(
    [len(train_df) / (len(classes) * class_counts[label]) for label in classes],
    dtype=torch.float32,
    device=DEVICE,
)
print(f"\nClass counts:  {class_counts.to_dict()}")
print(f"Class weights: {dict(zip(classes, class_weights.cpu().tolist()))}")

# ============================================================
# 6. MODEL: ResNet-50
# ============================================================

print("\nLoading pretrained ResNet-50 weights (ImageNet)...")
rn50_weights = models.ResNet50_Weights.DEFAULT
model = models.resnet50(weights=rn50_weights)

# Replace the final fully-connected layer
# ResNet50: model.fc is Linear(2048, 1000); replace with Linear(2048, num_classes)
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, len(classes))
model = model.to(DEVICE)

num_params = sum(p.numel() for p in model.parameters())
print(f"Architecture:  ResNet-50")
print(f"Parameters:    {num_params:,}")
print(f"FC in_features: {in_features}  ->  out: {len(classes)} classes")

criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-7
)

# ============================================================
# 7. TRAINING LOOP WITH EARLY STOPPING
# ============================================================

best_val_f1 = -1.0
best_epoch = 0
best_model_state = None
epochs_without_improvement = 0
history = []

checkpoint_path = OUTPUT_DIR / "resnet50_best.pth"

print("\n" + "=" * 60)
print("Training ResNet-50")
print("=" * 60)

training_start = time.time()

for epoch in range(MAX_EPOCHS):
    epoch_start = time.time()

    # --- Train ---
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

    # --- Validate ---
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

    print(
        f"Epoch {epoch + 1:02d}/{MAX_EPOCHS} | "
        f"TrainLoss={train_loss:.4f} | TrainAcc={train_acc:.4f} | TrainF1={train_f1:.4f} | "
        f"ValLoss={val_loss:.4f} | ValAcc={val_acc:.4f} | ValMacroF1={val_f1:.4f} | "
        f"LR={current_lr:.2e} | {epoch_time:.1f}s"
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "train_macro_f1": train_f1,
        "val_loss": val_loss,
        "val_accuracy": val_acc,
        "val_macro_f1": val_f1,
        "val_weighted_f1": val_weighted_f1,
        "learning_rate": current_lr,
    })

    # Save history and curves at the end of each epoch
    history_df = pd.DataFrame(history)
    history_df.to_csv(OUTPUT_DIR / "resnet50_training_history.csv", index=False)
    
    try:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train", color="steelblue")
        axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val", color="darkorange")
        axes[0].set_title("Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(history_df["epoch"], history_df["train_accuracy"], label="Train", color="steelblue")
        axes[1].plot(history_df["epoch"], history_df["val_accuracy"], label="Val", color="darkorange")
        axes[1].set_title("Accuracy")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(history_df["epoch"], history_df["train_macro_f1"], label="Train MacroF1", color="steelblue")
        axes[2].plot(history_df["epoch"], history_df["val_macro_f1"], label="Val MacroF1", color="darkorange")
        axes[2].set_title("Macro F1-Score")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        fig.suptitle("DermAI — ResNet-50 Training Curves (PAD-UFES-20)")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "resnet50_training_curves.png", dpi=200)
        plt.close(fig)
    except Exception as e:
        pass

    scheduler.step(val_f1)

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_epoch = epoch + 1
        best_model_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0

        payload = {
            "model_state_dict": best_model_state,
            "architecture": "resnet50",
            "classes": classes,
            "class_to_idx": class_to_idx,
            "epoch": best_epoch,
            "val_macro_f1": best_val_f1,
            "num_params": num_params,
        }
        torch.save(payload, checkpoint_path)
        torch.save(payload, PROJECT_DIR / "training" / "outputs" / "resnet50_best.pth")
        print(f"  ✓ New best checkpoint saved (val macro-F1={best_val_f1:.4f})", flush=True)
    else:
        epochs_without_improvement += 1
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping triggered after {epoch + 1} epochs.")
            break

total_time = time.time() - training_start
print(f"\nTraining complete. Total time: {total_time:.1f}s")
print(f"Best epoch: {best_epoch} | Best val macro-F1: {best_val_f1:.4f}")

if best_model_state is None:
    raise RuntimeError("Training did not produce a valid checkpoint.")

# ============================================================
# 8. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(history)
history_df.to_csv(OUTPUT_DIR / "resnet50_training_history.csv", index=False)
print(f"History saved: {OUTPUT_DIR / 'resnet50_training_history.csv'}")

# ============================================================
# 9. PLOT TRAINING CURVES
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train", color="steelblue")
axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val", color="darkorange")
axes[0].set_title("Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history_df["epoch"], history_df["train_accuracy"], label="Train", color="steelblue")
axes[1].plot(history_df["epoch"], history_df["val_accuracy"], label="Val", color="darkorange")
axes[1].set_title("Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].plot(history_df["epoch"], history_df["train_macro_f1"], label="Train MacroF1", color="steelblue")
axes[2].plot(history_df["epoch"], history_df["val_macro_f1"], label="Val MacroF1", color="darkorange")
axes[2].set_title("Macro F1-Score")
axes[2].set_xlabel("Epoch")
axes[2].set_ylabel("Macro F1")
axes[2].legend()
axes[2].grid(True, alpha=0.3)

fig.suptitle("DermAI — ResNet-50 Training Curves (PAD-UFES-20)")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "resnet50_training_curves.png", dpi=200)
plt.close(fig)
print(f"Training curves saved: {OUTPUT_DIR / 'resnet50_training_curves.png'}")

print("\nResNet-50 training complete.")
print(f"Checkpoint: {checkpoint_path}")
