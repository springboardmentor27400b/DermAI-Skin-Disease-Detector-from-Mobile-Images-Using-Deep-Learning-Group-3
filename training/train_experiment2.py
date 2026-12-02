from pathlib import Path
import copy
import random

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
# DermAI Experiment 2: staged fine-tuning of EfficientNet-B0
# Train/validation only. Independent TEST split is not loaded.
# Uses baseline-style augmentation and weighted CE, changing
# the optimization schedule to staged fine-tuning.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = Path(
    r"C:\Users\Mr.Arasu Kumar.S\OneDrive\Documents\Downloads"
    r"\PAD-UFES-20\images\extracted"
)
SPLIT_DIR = (
    Path.home() / "Downloads" / "DermAI_Milestone1"
    / "DermAI_Milestone1" / "outputs" / "splits"
)
OUTPUT_DIR = PROJECT_DIR / "training" / "outputs" / "experiment2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
FROZEN_EPOCHS = 3
MAX_EPOCHS = 15
CLASSIFIER_LR = 1e-4
FEATURES_LR = 1e-5
WEIGHT_DECAY = 1e-4
PATIENCE = 5
NUM_WORKERS = 0
SEED = 42
EXPECTED_CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)
print("Experiment output:", OUTPUT_DIR)

# 1. Validate training and validation files.
for name in ("train.csv", "val.csv"):
    if not (SPLIT_DIR / name).exists():
        raise FileNotFoundError(f"Missing split file: {SPLIT_DIR / name}")
if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")

train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "val.csv")
required = {"img_id", "diagnostic", "patient_id"}

for split_name, frame in (("train", train_df), ("validation", val_df)):
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{split_name}.csv missing columns: {missing}")
    if frame["img_id"].isna().any() or frame["diagnostic"].isna().any():
        raise ValueError(f"{split_name}.csv contains missing IDs or labels.")
    if frame["img_id"].duplicated().any():
        raise ValueError(f"{split_name}.csv contains duplicate image IDs.")

classes = sorted(train_df["diagnostic"].astype(str).unique())
if classes != EXPECTED_CLASSES:
    raise ValueError(f"Unexpected classes: {classes}")
if set(val_df["diagnostic"].astype(str)) - set(classes):
    raise ValueError("Validation split contains an unknown class.")

train_patients = set(train_df["patient_id"].astype(str))
val_patients = set(val_df["patient_id"].astype(str))
overlap = train_patients & val_patients
if overlap:
    raise ValueError(f"Patient overlap detected: {len(overlap)}")

class_to_idx = {name: i for i, name in enumerate(classes)}
print("Classes:", classes)
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Shared train/validation patients:", len(overlap))

# 2. Index only train and validation images.
print("Indexing images...")
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
needed = set(train_df["img_id"].astype(str)) | set(val_df["img_id"].astype(str))
image_map = {}
for path in IMAGE_DIR.rglob("*"):
    if path.is_file() and path.suffix.lower() in extensions and path.name in needed:
        if path.name in image_map:
            raise ValueError(f"Duplicate image filename: {path.name}")
        image_map[path.name] = path

missing_images = sorted(needed - set(image_map))
if missing_images:
    raise FileNotFoundError(
        f"{len(missing_images)} train/validation images missing; "
        f"examples: {missing_images[:5]}"
    )
print("Indexed required images:", len(image_map))

# 3. Keep baseline-style transforms to isolate the training schedule.
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

class SkinDataset(Dataset):
    def __init__(self, frame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(image_map[str(row["img_id"])]) as image:
            tensor = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        label = class_to_idx[str(row["diagnostic"])]
        return tensor, label

train_dataset = SkinDataset(train_df, train_transform)
val_dataset = SkinDataset(val_df, eval_transform)
train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
)

# 4. Weighted loss from training split only.
counts = train_df["diagnostic"].astype(str).value_counts()
class_weights = torch.tensor(
    [len(train_df) / (len(classes) * counts[label]) for label in classes],
    dtype=torch.float32,
    device=DEVICE,
)
print("Training class counts:", counts.to_dict())
print("Class weights:", dict(zip(classes, class_weights.cpu().tolist())))

# 5. Pretrained model. Freeze backbone for initial classifier warm-up.
print("Loading pretrained EfficientNet-B0...")
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
features_count = model.classifier[1].in_features
model.classifier[1] = nn.Linear(features_count, len(classes))
model = model.to(DEVICE)

for parameter in model.features.parameters():
    parameter.requires_grad = False

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    model.classifier.parameters(),
    lr=CLASSIFIER_LR,
    weight_decay=WEIGHT_DECAY,
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-7
)

best_val_f1 = -1.0
best_epoch = 0
best_state = None
epochs_without_improvement = 0
history = []
checkpoint_path = OUTPUT_DIR / "efficientnet_b0_experiment2_best.pth"

# 6. Staged training and validation.
for epoch in range(MAX_EPOCHS):
    # At the start of epoch 4, unfreeze only the final two feature stages.
    if epoch == FROZEN_EPOCHS:
        print("\nUnfreezing EfficientNet-B0 final feature stages (features[6:]).")
        for parameter in model.features[6:].parameters():
            parameter.requires_grad = True

        optimizer = torch.optim.AdamW(
            [
                {"params": model.features[6:].parameters(), "lr": FEATURES_LR},
                {"params": model.classifier.parameters(), "lr": CLASSIFIER_LR},
            ],
            weight_decay=WEIGHT_DECAY,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-7
        )

    model.train()
    # Keep frozen feature extractor in eval mode during warm-up.
    if epoch < FROZEN_EPOCHS:
        model.features.eval()

    train_loss_sum = 0.0
    train_true, train_pred = [], []

    for images, labels in train_loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        train_loss_sum += loss.item() * images.size(0)
        train_true.extend(labels.cpu().tolist())
        train_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())

    train_loss = train_loss_sum / len(train_dataset)
    train_acc = accuracy_score(train_true, train_pred)
    train_f1 = f1_score(train_true, train_pred, average="macro", zero_division=0)

    model.eval()
    val_loss_sum = 0.0
    val_true, val_pred = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)
            val_loss_sum += loss.item() * images.size(0)
            val_true.extend(labels.cpu().tolist())
            val_pred.extend(logits.argmax(dim=1).cpu().tolist())

    val_loss = val_loss_sum / len(val_dataset)
    val_acc = accuracy_score(val_true, val_pred)
    val_f1 = f1_score(val_true, val_pred, average="macro", zero_division=0)
    scheduler.step(val_f1)

    lr_values = [group["lr"] for group in optimizer.param_groups]
    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "train_macro_f1": train_f1,
        "val_loss": val_loss,
        "val_accuracy": val_acc,
        "val_macro_f1": val_f1,
        "feature_learning_rate": lr_values[0] if len(lr_values) > 1 else 0.0,
        "classifier_learning_rate": lr_values[-1],
    })

    print(
        f"Epoch {epoch + 1}/{MAX_EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
        f"Train Macro-F1: {train_f1:.4f} | Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}"
    )

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_epoch = epoch + 1
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
        torch.save({
            "model_state_dict": best_state,
            "classes": classes,
            "class_to_idx": class_to_idx,
            "epoch": best_epoch,
            "val_macro_f1": best_val_f1,
            "experiment": "experiment2_staged_finetuning",
        }, checkpoint_path)
        print("Saved best Experiment 2 checkpoint:", checkpoint_path)
    else:
        epochs_without_improvement += 1
        print(
            f"No validation Macro-F1 improvement: "
            f"{epochs_without_improvement}/{PATIENCE}"
        )

    if epochs_without_improvement >= PATIENCE:
        print("Early stopping: validation Macro-F1 did not improve.")
        break

# 7. Save curves and history.
history_df = pd.DataFrame(history)
history_df.to_csv(OUTPUT_DIR / "experiment2_training_history.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train loss")
axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Validation loss")
axes[0].set_title("Experiment 2 - Loss")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[0].grid(alpha=0.25)

axes[1].plot(history_df["epoch"], history_df["train_macro_f1"], label="Train Macro-F1")
axes[1].plot(history_df["epoch"], history_df["val_macro_f1"], label="Validation Macro-F1")
axes[1].set_title("Experiment 2 - Macro-F1")
axes[1].set_xlabel("Epoch")
axes[1].legend()
axes[1].grid(alpha=0.25)

fig.tight_layout()
curve_path = OUTPUT_DIR / "experiment2_training_curves.png"
fig.savefig(curve_path, dpi=250)
plt.close(fig)

print("\n========== EXPERIMENT 2 COMPLETE ==========")
print("Best epoch:", best_epoch)
print("Best validation Macro-F1:", round(best_val_f1, 4))
print("Checkpoint:", checkpoint_path)
print("History:", OUTPUT_DIR / "experiment2_training_history.csv")
print("Curves:", curve_path)
print("Independent TEST split was not loaded or evaluated.")
print("===========================================")
