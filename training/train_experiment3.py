"""
DermAI Experiment 3: conservative EfficientNet-B0 fine-tuning.
Uses TRAIN and VALIDATION only. The independent TEST split is not loaded.

Run from the training folder:
    python train_experiment3.py
"""

from pathlib import Path
import copy
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE = Path(__file__).resolve().parent
SPLIT_DIR = Path.home() / "Downloads" / "DermAI_Milestone1" / "DermAI_Milestone1" / "outputs" / "splits"
IMAGE_DIR = Path.home() / "OneDrive" / "Documents" / "Downloads" / "PAD-UFES-20" / "images" / "extracted"
OUT = BASE / "outputs" / "experiment3"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = SPLIT_DIR / "train.csv"
VAL_CSV = SPLIT_DIR / "val.csv"
SIZE = 224
BATCH = 16
EPOCHS = 20
PATIENCE = 6


def column(df, names, purpose):
    for name in names:
        if name in df.columns:
            return name
    raise ValueError(f"Cannot find {purpose} column. CSV columns: {list(df.columns)}")


# Build a recursive filename index once because PAD-UFES-20 images may be
# stored inside subfolders such as imgs_part_1, imgs_part_2, and imgs_part_3.
IMAGE_INDEX = None


def image_path(value):
    global IMAGE_INDEX
    p = Path(str(value))
    candidates = [p, IMAGE_DIR / p, IMAGE_DIR / p.name]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    if IMAGE_INDEX is None:
        print(f"Indexing image files recursively under: {IMAGE_DIR}")
        IMAGE_INDEX = {}
        for found in IMAGE_DIR.rglob("*"):
            if found.is_file():
                IMAGE_INDEX.setdefault(found.name.lower(), found)

    match = IMAGE_INDEX.get(p.name.lower())
    if match is not None:
        return match

    raise FileNotFoundError(
        f"Image not found: {value}. Searched recursively under {IMAGE_DIR}"
    )


class LesionDataset(Dataset):
    def __init__(self, csv_file, class_map, transform):
        frame = pd.read_csv(csv_file)
        img_col = column(frame, ["img_id", "image", "image_id", "image_path", "path", "file_name"], "image")
        label_col = column(frame, ["diagnostic", "label", "class", "diagnosis", "target"], "label")
        self.items = []
        for _, row in frame.iterrows():
            label = str(row[label_col]).strip()
            if label not in class_map:
                raise ValueError(f"Unknown class label: {label}")
            self.items.append((image_path(row[img_col]), class_map[label]))
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        with Image.open(path) as im:
            im = im.convert("RGB")
            return self.transform(im), label


def main():
    for p in [TRAIN_CSV, VAL_CSV, IMAGE_DIR]:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing path: {p}\nCheck SPLIT_DIR and IMAGE_DIR at the top of train_experiment3.py."
            )

    train_frame = pd.read_csv(TRAIN_CSV)
    label_col = column(train_frame, ["diagnostic", "label", "class", "diagnosis", "target"], "label")
    classes = sorted(train_frame[label_col].astype(str).str.strip().unique())
    class_map = {name: i for i, name in enumerate(classes)}

    # Verify patient separation when the patient identifier is present.
    val_frame = pd.read_csv(VAL_CSV)
    patient_col = next((c for c in ["patient_id", "patient", "patient_id_num"] if c in train_frame.columns and c in val_frame.columns), None)
    if patient_col:
        overlap = set(train_frame[patient_col].astype(str)) & set(val_frame[patient_col].astype(str))
        print(f"Train/validation shared patients: {len(overlap)}")
        if overlap:
            raise ValueError("Patient overlap detected; stopping to prevent data leakage.")

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(SIZE, scale=(0.85, 1.0), ratio=(0.90, 1.10)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.08, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = LesionDataset(TRAIN_CSV, class_map, train_tf)
    val_ds = LesionDataset(VAL_CSV, class_map, val_tf)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Classes: {classes}")
    print(f"Training images: {len(train_ds)}")
    print(f"Validation images: {len(val_ds)}")
    print("Independent TEST split: NOT loaded")

    counts = np.bincount([y for _, y in train_ds.items], minlength=len(classes))
    weights = len(train_ds) / (len(classes) * np.maximum(counts, 1))
    weights = torch.tensor(weights, dtype=torch.float32, device=device)
    print("Training class counts:", dict(zip(classes, counts.tolist())))

    # Use ImageNet-pretrained EfficientNet-B0; do not silently fall back to random weights.
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(p=0.40), nn.Linear(in_features, len(classes)))

    # Freeze early feature blocks; fine-tune only the final feature block and classifier.
    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.features[-1].parameters():
        p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.features[-1].parameters() if p.requires_grad], "lr": 1e-5},
        {"params": list(model.classifier.parameters()), "lr": 5e-5},
    ], weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    stale = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        started = time.time()
        model.train()
        train_loss_sum, train_y, train_hat = 0.0, [], []

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * x.size(0)
            train_y.extend(y.detach().cpu().tolist())
            train_hat.extend(logits.argmax(1).detach().cpu().tolist())

        train_loss = train_loss_sum / len(train_ds)
        train_f1 = f1_score(train_y, train_hat, average="macro", zero_division=0)

        model.eval()
        val_loss_sum, val_y, val_hat = 0.0, [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                val_loss_sum += loss.item() * x.size(0)
                val_y.extend(y.cpu().tolist())
                val_hat.extend(logits.argmax(1).cpu().tolist())

        val_loss = val_loss_sum / len(val_ds)
        val_f1 = f1_score(val_y, val_hat, average="macro", zero_division=0)
        scheduler.step(val_f1)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_macro_f1": val_f1,
            "backbone_lr": optimizer.param_groups[0]["lr"],
            "classifier_lr": optimizer.param_groups[1]["lr"],
        })
        pd.DataFrame(history).to_csv(OUT / "experiment3_training_history.csv", index=False)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | train_macro_f1={train_f1:.4f} | "
            f"val_loss={val_loss:.4f} | val_macro_f1={val_f1:.4f} | "
            f"time={time.time() - started:.1f}s"
        )

        if val_f1 > best_f1:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({
                "model_name": "EfficientNet-B0-Experiment3",
                "model_state_dict": best_state,
                "classes": classes,
                "class_to_idx": class_map,
                "image_size": SIZE,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_f1,
                "experiment": "Experiment 3 - conservative fine-tuning",
            }, OUT / "efficientnet_b0_experiment3_best.pth")
        else:
            stale += 1

        if stale >= PATIENCE:
            print(f"Early stopping after {PATIENCE} epochs without validation Macro-F1 improvement.")
            break

    print("\n========== EXPERIMENT 3 COMPLETE ==========")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation Macro-F1: {best_f1:.4f}")
    print(f"Checkpoint: {OUT / 'efficientnet_b0_experiment3_best.pth'}")
    print(f"History: {OUT / 'experiment3_training_history.csv'}")
    print("Independent TEST split was not loaded or evaluated.")


if __name__ == "__main__":
    main()
