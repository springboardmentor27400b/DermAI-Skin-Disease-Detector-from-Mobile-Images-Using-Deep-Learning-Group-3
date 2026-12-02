"""
DermAI — Milestone 3 Vision Transformer Transfer Learning Experiment
Architecture: Swin-T (torchvision.models.swin_t, ImageNet pretrained)
Strategy: Frozen-backbone Vision Transformer feature extraction + trainable
          6-class Linear(768, 6) classification head with inverse-frequency
          class weights and early stopping.

Output directory (isolated): training/outputs/swin_t/
  - swin_t_best.pth        (full swin_t state_dict, strict-loadable)
  - swin_t_last.pth        (resumable head + feature cache checkpoint)
  - swin_t_history.csv     (epoch-wise loss, accuracy, macro-F1)
  - swin_t_curves.png      (training curves)
  - swin_t_train.log       (persistent log)

Note: Uses TRAIN and VALIDATION splits only. Never touches test.csv.
      Active production model (EfficientNet-B0) is never replaced.
"""

import copy
import logging
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import models, transforms

PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = Path(r"C:\Users\Mr.Arasu Kumar.S\OneDrive\Documents\Downloads\PAD-UFES-20\images\extracted")
SPLIT_DIR = Path.home() / "Downloads" / "DermAI_Milestone1" / "DermAI_Milestone1" / "outputs" / "splits"

OUTPUT_DIR = PROJECT_DIR / "training" / "outputs" / "swin_t"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BEST_CKPT = OUTPUT_DIR / "swin_t_best.pth"
LAST_CKPT = OUTPUT_DIR / "swin_t_last.pth"
HIST_CSV = OUTPUT_DIR / "swin_t_history.csv"
CURVES_PNG = OUTPUT_DIR / "swin_t_curves.png"
LOG_FILE = OUTPUT_DIR / "swin_t_train.log"

BATCH_SIZE = 16
HEAD_EPOCHS = 25
HEAD_LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 5
SEED = 42
CLASSES_EXPECTED = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]

logger = logging.getLogger("swin_t")
logger.setLevel(logging.INFO)
logger.handlers.clear()
fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
fh.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(fh)
logger.addHandler(sh)


def log(msg: str):
    logger.info(msg)
    for h in logger.handlers:
        h.flush()


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)
DEVICE = torch.device("cpu")

log("=" * 64)
log("DermAI - Swin-T Vision Transformer (Frozen Backbone + Linear Head)")
log(f"Device: {DEVICE} | torch_threads={torch.get_num_threads()}")
log("=" * 64)

train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "val.csv")
classes = sorted(train_df["diagnostic"].astype(str).unique())
assert classes == CLASSES_EXPECTED
assert len(set(train_df["patient_id"].astype(str)) & set(val_df["patient_id"].astype(str))) == 0
class_to_idx = {c: i for i, c in enumerate(classes)}

needed = set(train_df["img_id"].astype(str)) | set(val_df["img_id"].astype(str))
image_map = {}
for p in IMAGE_DIR.rglob("*"):
    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"} and p.name in needed:
        image_map[p.name] = p

eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class ImgDS(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        with Image.open(image_map[str(row["img_id"])]) as im:
            t = eval_tf(ImageOps.exif_transpose(im).convert("RGB"))
        return t, class_to_idx[str(row["diagnostic"])]


train_loader = DataLoader(ImgDS(train_df), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
val_loader = DataLoader(ImgDS(val_df), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

log("Loading pretrained Swin-T (ImageNet)...")
model = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)
in_features = model.head.in_features
model.head = nn.Linear(in_features, len(classes))
for p in model.parameters():
    p.requires_grad = False
for p in model.head.parameters():
    p.requires_grad = True
model.to(DEVICE).eval()

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
log(f"Swin-T total_params={total_params:,}, trainable_head_params={trainable_params:,}")


def extract_features(loader, split_label):
    feats, lbls = [], []
    t0 = time.time()
    with torch.inference_mode():
        for i, (imgs, y) in enumerate(loader):
            # Forward up to model.head (exact torchvision SwinTransformer feature path)
            x = model.features(imgs.to(DEVICE))
            x = model.norm(x)
            x = model.permute(x)
            x = model.avgpool(x)
            x = model.flatten(x)
            feats.append(x.cpu())
            lbls.append(y)
            if (i + 1) % 25 == 0:
                log(f"  [{split_label}] extracted {(i + 1) * BATCH_SIZE} images ({time.time() - t0:.1f}s)")
    return torch.cat(feats, dim=0), torch.cat(lbls, dim=0)


t_start = time.time()
log("Extracting frozen Swin-T 768-D embeddings for train & val splits...")
X_train, y_train = extract_features(train_loader, "train")
X_val, y_val = extract_features(val_loader, "val")
log(f"Feature extraction completed in {time.time() - t_start:.1f}s | X_train={tuple(X_train.shape)}, X_val={tuple(X_val.shape)}")

counts = train_df["diagnostic"].astype(str).value_counts()
weights = torch.tensor([len(train_df) / (len(classes) * counts[c]) for c in classes], dtype=torch.float32)
criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.head.parameters(), lr=HEAD_LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)

head_train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)

best_val_f1 = -1.0
best_val_acc = 0.0
best_epoch = 0
best_head_state = None
no_improve = 0
history = []

for ep in range(HEAD_EPOCHS):
    model.head.train()
    tr_loss = 0.0
    tr_true, tr_pred = [], []
    for bx, by in head_train_loader:
        optimizer.zero_grad()
        out = model.head(bx)
        loss = criterion(out, by)
        loss.backward()
        optimizer.step()
        tr_loss += loss.item() * bx.size(0)
        tr_true.extend(by.tolist())
        tr_pred.extend(out.argmax(dim=1).tolist())
    tr_loss /= len(X_train)
    tr_acc = accuracy_score(tr_true, tr_pred)
    tr_f1 = f1_score(tr_true, tr_pred, average="macro", zero_division=0)

    model.head.eval()
    with torch.inference_mode():
        v_out = model.head(X_val)
        v_loss = criterion(v_out, y_val).item()
        v_pred = v_out.argmax(dim=1).tolist()
        v_true = y_val.tolist()
    v_acc = accuracy_score(v_true, v_pred)
    v_f1 = f1_score(v_true, v_pred, average="macro", zero_division=0)
    v_wf1 = f1_score(v_true, v_pred, average="weighted", zero_division=0)
    lr = optimizer.param_groups[0]["lr"]

    history.append({
        "epoch": ep + 1,
        "train_loss": round(tr_loss, 6),
        "train_accuracy": round(tr_acc, 6),
        "train_macro_f1": round(tr_f1, 6),
        "val_loss": round(v_loss, 6),
        "val_accuracy": round(v_acc, 6),
        "val_macro_f1": round(v_f1, 6),
        "val_weighted_f1": round(v_wf1, 6),
        "learning_rate": lr,
    })
    log(f"Head Epoch {ep+1:02d}/{HEAD_EPOCHS} | TrainLoss={tr_loss:.4f} | TrainAcc={tr_acc:.4f} | ValLoss={v_loss:.4f} | ValAcc={v_acc:.4f} | ValMacroF1={v_f1:.4f}")
    scheduler.step(v_f1)

    if v_f1 > best_val_f1:
        best_val_f1 = v_f1
        best_val_acc = v_acc
        best_epoch = ep + 1
        best_head_state = copy.deepcopy(model.head.state_dict())
        no_improve = 0
    else:
        no_improve += 1
        if no_improve >= PATIENCE:
            log(f"Early stopping triggered at epoch {ep+1}.")
            break

total_time = time.time() - t_start
model.head.load_state_dict(best_head_state)

best_payload = {
    "model_state_dict": model.state_dict(),
    "architecture": "swin_t",
    "training_strategy": "frozen_backbone_linear_head",
    "classes": classes,
    "class_to_idx": class_to_idx,
    "epoch": best_epoch,
    "epochs_completed": len(history),
    "val_accuracy": best_val_acc,
    "val_macro_f1": best_val_f1,
    "num_params": total_params,
    "trainable_params": trainable_params,
    "training_duration_seconds": round(total_time, 2),
}
torch.save(best_payload, BEST_CKPT)
torch.save({**best_payload, "history": history, "optimizer_state_dict": optimizer.state_dict()}, LAST_CKPT)

hist_df = pd.DataFrame(history)
hist_df.to_csv(HIST_CSV, index=False)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(hist_df["epoch"], hist_df["train_loss"], label="Train")
axes[0].plot(hist_df["epoch"], hist_df["val_loss"], label="Val")
axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(hist_df["epoch"], hist_df["train_accuracy"], label="Train")
axes[1].plot(hist_df["epoch"], hist_df["val_accuracy"], label="Val")
axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
axes[2].plot(hist_df["epoch"], hist_df["train_macro_f1"], label="Train MacroF1")
axes[2].plot(hist_df["epoch"], hist_df["val_macro_f1"], label="Val MacroF1")
axes[2].set_title("Macro F1"); axes[2].legend(); axes[2].grid(True, alpha=0.3)
fig.suptitle("DermAI — Swin-T Vision Transformer (Frozen Backbone + Head Training)")
fig.tight_layout()
fig.savefig(CURVES_PNG, dpi=200)
plt.close(fig)

log(f"Swin-T complete in {total_time:.1f}s ({total_time/60:.2f} min) | Best Epoch={best_epoch} | ValAcc={best_val_acc:.4f} | ValMacroF1={best_val_f1:.4f}")
