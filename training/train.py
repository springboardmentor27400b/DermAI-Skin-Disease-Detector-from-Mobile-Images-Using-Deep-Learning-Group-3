
from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, accuracy_score, f1_score
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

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

OUTPUT_DIR = PROJECT_DIR / "training" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.0001
NUM_WORKERS = 0

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# --------------------------------------------------
# 2. CHECK FILES
# --------------------------------------------------

for filename in ["train.csv", "val.csv", "test.csv"]:
    path = SPLIT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")

if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")

# --------------------------------------------------
# 3. LOAD CSV FILES
# --------------------------------------------------

train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "val.csv")
test_df = pd.read_csv(SPLIT_DIR / "test.csv")

required_columns = {"img_id", "diagnostic", "patient_id"}

for name, df in [
    ("train", train_df),
    ("validation", val_df),
    ("test", test_df),
]:
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"{name}.csv is missing columns: {missing}")

    if df["img_id"].isna().any() or df["diagnostic"].isna().any():
        raise ValueError(f"{name}.csv contains missing image IDs or labels.")

    if df["img_id"].duplicated().any():
        raise ValueError(f"{name}.csv contains duplicate image IDs.")

classes = sorted(train_df["diagnostic"].astype(str).unique())
class_to_idx = {label: index for index, label in enumerate(classes)}

for name, df in [("validation", val_df), ("test", test_df)]:
    unknown = set(df["diagnostic"].astype(str)) - set(classes)
    if unknown:
        raise ValueError(f"Unknown {name} classes: {unknown}")

print("Classes:", classes)
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Test images:", len(test_df))

# --------------------------------------------------
# 4. FIND IMAGES
# --------------------------------------------------

print("Indexing images. Please wait...")

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
image_map = {}

for path in IMAGE_DIR.rglob("*"):
    if path.is_file() and path.suffix.lower() in image_extensions:
        if path.name in image_map:
            raise ValueError(f"Duplicate image filename found: {path.name}")
        image_map[path.name] = path

print("Indexed images:", len(image_map))

all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
missing_images = [
    name for name in all_df["img_id"].astype(str)
    if name not in image_map
]

if missing_images:
    raise FileNotFoundError(
        f"{len(missing_images)} images are missing. "
        f"Examples: {missing_images[:5]}"
    )

# --------------------------------------------------
# 5. IMAGE PREPROCESSING
# --------------------------------------------------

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

class SkinImageDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image_path = image_map[str(row["img_id"])]

        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = self.transform(image)

        label = class_to_idx[str(row["diagnostic"])]
        return image, label

train_dataset = SkinImageDataset(train_df, train_transform)
val_dataset = SkinImageDataset(val_df, eval_transform)
test_dataset = SkinImageDataset(test_df, eval_transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
)

# --------------------------------------------------
# 6. CLASS WEIGHTS
# --------------------------------------------------

counts = train_df["diagnostic"].astype(str).value_counts()
weights = torch.tensor(
    [len(train_df) / (len(classes) * counts[label]) for label in classes],
    dtype=torch.float32,
).to(DEVICE)

print("Class weights:", dict(zip(classes, weights.cpu().tolist())))

# --------------------------------------------------
# 7. EFFICIENTNET-B0 MODEL
# --------------------------------------------------

print("Loading pretrained EfficientNet-B0 weights...")
model_weights = models.EfficientNet_B0_Weights.DEFAULT
model = models.efficientnet_b0(weights=model_weights)

input_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(input_features, len(classes))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

# --------------------------------------------------
# 8. TRAINING AND VALIDATION
# --------------------------------------------------

best_val_f1 = -1.0
best_model_state = None
best_epoch = 0

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    train_true = []
    train_pred = []

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)
        train_true.extend(labels.cpu().tolist())
        train_pred.extend(outputs.argmax(dim=1).cpu().tolist())

    train_loss /= len(train_dataset)
    train_acc = accuracy_score(train_true, train_pred)

    model.eval()
    val_loss = 0.0
    val_true = []
    val_pred = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)
            val_true.extend(labels.cpu().tolist())
            val_pred.extend(outputs.argmax(dim=1).cpu().tolist())

    val_loss /= len(val_dataset)
    val_acc = accuracy_score(val_true, val_pred)
    val_f1 = f1_score(
        val_true,
        val_pred,
        average="macro",
        zero_division=0,
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f} | "
        f"Val Macro-F1: {val_f1:.4f}"
    )

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_epoch = epoch + 1
        best_model_state = copy.deepcopy(model.state_dict())

        checkpoint_path = OUTPUT_DIR / "efficientnet_b0_best.pth"
        torch.save(
            {
                "model_state_dict": best_model_state,
                "classes": classes,
                "class_to_idx": class_to_idx,
                "epoch": best_epoch,
                "val_macro_f1": best_val_f1,
            },
            checkpoint_path,
        )
        print("Saved best model:", checkpoint_path)

# --------------------------------------------------
# 9. FINAL TEST EVALUATION
# --------------------------------------------------

if best_model_state is None:
    raise RuntimeError("Training did not produce a model checkpoint.")

model.load_state_dict(best_model_state)
model.eval()

test_true = []
test_pred = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        outputs = model(images)

        test_true.extend(labels.tolist())
        test_pred.extend(outputs.argmax(dim=1).cpu().tolist())

print("\nBest epoch:", best_epoch)
print("Best validation Macro-F1:", round(best_val_f1, 4))
print("Test accuracy:", round(accuracy_score(test_true, test_pred), 4))
print("\nTest classification report:")
print(
    classification_report(
        test_true,
        test_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0,
    )
)

print("Training completed.")
