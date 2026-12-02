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
# pyrefly: ignore[missing-import]
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


# ============================================================
# DermAI - Experiment 1: Improved EfficientNet-B0
# Uses TRAIN and VALIDATION data only.
# The independent TEST split is deliberately not evaluated here.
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

OUTPUT_DIR = PROJECT_DIR / "training" / "outputs" / "experiment1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
MAX_EPOCHS = 20
LEARNING_RATE = 0.00005
WEIGHT_DECAY = 0.0001
EARLY_STOPPING_PATIENCE = 5
NUM_WORKERS = 0
SEED = 42

CLASSES_EXPECTED = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)
print("Experiment output:", OUTPUT_DIR)


# -------------------- 1. Validate inputs --------------------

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
        raise ValueError(
            f"{split_name}.csv is missing columns: {missing_columns}"
        )
    if frame["img_id"].isna().any() or frame["diagnostic"].isna().any():
        raise ValueError(
            f"{split_name}.csv contains missing image IDs or labels."
        )
    if frame["img_id"].duplicated().any():
        raise ValueError(f"{split_name}.csv contains duplicate image IDs.")

classes = sorted(train_df["diagnostic"].astype(str).unique())
if classes != CLASSES_EXPECTED:
    raise ValueError(
        f"Unexpected class list: {classes}. Expected: {CLASSES_EXPECTED}"
    )

unknown_val_classes = set(val_df["diagnostic"].astype(str)) - set(classes)
if unknown_val_classes:
    raise ValueError(f"Unknown validation classes: {unknown_val_classes}")

# Confirm that no patient appears in both training and validation.
train_patients = set(train_df["patient_id"].astype(str))
val_patients = set(val_df["patient_id"].astype(str))
patient_overlap = train_patients & val_patients
if patient_overlap:
    raise ValueError(
        f"Patient leakage detected between train and validation: "
        f"{len(patient_overlap)} shared patients."
    )

class_to_idx = {label: index for index, label in enumerate(classes)}

print("Classes:", classes)
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Shared train/validation patients:", len(patient_overlap))


# -------------------- 2. Index image files --------------------

print("Indexing images. Please wait...")

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
image_map = {}

for image_path in IMAGE_DIR.rglob("*"):
    if image_path.is_file() and image_path.suffix.lower() in image_extensions:
        if image_path.name in image_map:
            raise ValueError(
                f"Duplicate image filename found: {image_path.name}"
            )
        image_map[image_path.name] = image_path

needed_image_ids = set(train_df["img_id"].astype(str)) | set(
    val_df["img_id"].astype(str)
)
missing_images = [name for name in needed_image_ids if name not in image_map]
if missing_images:
    raise FileNotFoundError(
        f"{len(missing_images)} train/validation images are missing. "
        f"Examples: {missing_images[:5]}"
    )

print("Indexed images:", len(image_map))


# -------------------- 3. Image transformations --------------------
# Moderate augmentation only. Avoid strong color changes because lesion
# color can carry useful visual information.

train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(
        224,
        scale=(0.85, 1.0),
        ratio=(0.95, 1.05),
    ),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(degrees=15),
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
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)


# -------------------- 4. Class weights --------------------

class_counts = train_df["diagnostic"].astype(str).value_counts()
class_weights = torch.tensor(
    [
        len(train_df) / (len(classes) * class_counts[label])
        for label in classes
    ],
    dtype=torch.float32,
    device=DEVICE,
)

print("Training class counts:", class_counts.to_dict())
print("Class weights:", dict(zip(classes, class_weights.cpu().tolist())))


# -------------------- 5. Model and optimization --------------------

print("Loading pretrained EfficientNet-B0 weights...")
weights = models.EfficientNet_B0_Weights.DEFAULT
model = models.efficientnet_b0(weights=weights)

input_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(input_features, len(classes))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=class_weights,
    label_smoothing=0.05,
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2,
    min_lr=1e-7,
)


# -------------------- 6. Training and validation --------------------

best_val_f1 = -1.0
best_epoch = 0
best_model_state = None
epochs_without_improvement = 0
history = []

checkpoint_path = OUTPUT_DIR / "efficientnet_b0_experiment1_best.pth"

for epoch in range(MAX_EPOCHS):
    model.train()
    train_loss_sum = 0.0
    train_true = []
    train_pred = []

    for images, labels in train_loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        train_loss_sum += loss.item() * images.size(0)
        train_true.extend(labels.detach().cpu().tolist())
        train_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())

    train_loss = train_loss_sum / len(train_dataset)
    train_accuracy = accuracy_score(train_true, train_pred)
    train_macro_f1 = f1_score(
        train_true, train_pred, average="macro", zero_division=0
    )

    model.eval()
    val_loss_sum = 0.0
    val_true = []
    val_pred = []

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
    val_accuracy = accuracy_score(val_true, val_pred)
    val_macro_f1 = f1_score(
        val_true, val_pred, average="macro", zero_division=0
    )

    scheduler.step(val_macro_f1)
    current_lr = optimizer.param_groups[0]["lr"]

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "train_macro_f1": train_macro_f1,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_macro_f1": val_macro_f1,
        "learning_rate": current_lr,
    })

    print(
        f"Epoch {epoch + 1}/{MAX_EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy:.4f} | "
        f"Train Macro-F1: {train_macro_f1:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_accuracy:.4f} | "
        f"Val Macro-F1: {val_macro_f1:.4f} | "
        f"LR: {current_lr:.7f}"
    )

    if val_macro_f1 > best_val_f1:
        best_val_f1 = val_macro_f1
        best_epoch = epoch + 1
        best_model_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": best_model_state,
                "classes": classes,
                "class_to_idx": class_to_idx,
                "epoch": best_epoch,
                "val_macro_f1": best_val_f1,
                "experiment": "experiment1",
            },
            checkpoint_path,
        )
        print("Saved best Experiment 1 checkpoint:", checkpoint_path)
    else:
        epochs_without_improvement += 1
        print(
            "No validation Macro-F1 improvement:",
            epochs_without_improvement,
            "/",
            EARLY_STOPPING_PATIENCE,
        )

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
        print("Early stopping: validation Macro-F1 did not improve.")
        break


# -------------------- 7. Save training history and curves --------------------

history_df = pd.DataFrame(history)
history_path = OUTPUT_DIR / "experiment1_training_history.csv"
history_df.to_csv(history_path, index=False)

if not history_df.empty:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(
        history_df["epoch"], history_df["train_loss"], label="Train loss"
    )
    axes[0].plot(
        history_df["epoch"], history_df["val_loss"], label="Validation loss"
    )
    axes[0].set_title("Experiment 1 - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        history_df["epoch"],
        history_df["train_macro_f1"],
        label="Train Macro-F1",
    )
    axes[1].plot(
        history_df["epoch"],
        history_df["val_macro_f1"],
        label="Validation Macro-F1",
    )
    axes[1].set_title("Experiment 1 - Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    curve_path = OUTPUT_DIR / "experiment1_training_curves.png"
    fig.savefig(curve_path, dpi=250)
    plt.close(fig)
else:
    curve_path = None

print("\n========== EXPERIMENT 1 COMPLETE ==========")
print("Best epoch:", best_epoch)
print("Best validation Macro-F1:", round(best_val_f1, 4))
print("Checkpoint:", checkpoint_path)
print("Training history:", history_path)
if curve_path:
    print("Training curves:", curve_path)
print(
    "Independent TEST set was not evaluated in this script. "
    "Run the final test comparison only after selecting the experiment."
)
print("===========================================")
