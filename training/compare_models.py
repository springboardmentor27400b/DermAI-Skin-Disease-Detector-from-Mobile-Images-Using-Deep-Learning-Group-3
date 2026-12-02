"""
DermAI - Two-Architecture Model Comparison (Milestone 2 Phase 3)
Compares the two completed distinct CNN architectures:
  1. EfficientNet-B0 Baseline (training/outputs/efficientnet_b0_best.pth)
  2. MobileNet-V3-Large       (training/outputs/mobilenet_v3_5epoch/mobilenet_v3_5epoch_best.pth)

ResNet-50 is explicitly documented as Deferred due to local CPU constraints
(training/train_resnet50.py preserved for future experiments).

Outputs in training/outputs/model_comparison/:
  - model_comparison_summary.json
  - model_comparison_summary.csv
  - comparison_predictions.csv
  - efficientnet_b0_classification_report.csv
  - mobilenet_v3_classification_report.csv
  - efficientnet_b0_confusion_matrix.png
  - mobilenet_v3_confusion_matrix.png
  - architecture_comparison_chart.png

NOTE:
  - Baseline selection uses VALIDATION macro F1-score only.
  - Test split (329 images) is evaluated strictly once for final comparison.
"""

from pathlib import Path
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    ConfusionMatrixDisplay,
)
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

# ============================================================
# 1. PATHS & HARDWARE CONFIGURATION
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

OUTPUTS = PROJECT_DIR / "training" / "outputs"

CHECKPOINT_EFFICIENTNET = OUTPUTS / "efficientnet_b0_best.pth"
CHECKPOINT_MOBILENET = OUTPUTS / "mobilenet_v3_5epoch" / "mobilenet_v3_5epoch_best.pth"
MOBILENET_HISTORY_CSV = OUTPUTS / "mobilenet_v3_5epoch" / "mobilenet_v3_5epoch_history.csv"

RESULTS_DIR = OUTPUTS / "model_comparison"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
WARMUP_BATCHES = 5
torch.set_num_threads(4)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 64)
print("DermAI - Two-Architecture Model Comparison")
print(f"Device: {DEVICE} | torch_threads={torch.get_num_threads()} | batch_size={BATCH_SIZE}")
print("=" * 64)

# ============================================================
# 2. VERIFY REQUIRED PATHS
# ============================================================

for path in [
    IMAGE_DIR,
    SPLIT_DIR / "train.csv",
    SPLIT_DIR / "val.csv",
    SPLIT_DIR / "test.csv",
    CHECKPOINT_EFFICIENTNET,
    CHECKPOINT_MOBILENET,
]:
    if not Path(path).exists():
        raise FileNotFoundError(f"Required path not found: {path}")

# ============================================================
# 3. LOAD & VERIFY SPLITS (NO PATIENT OR IMAGE OVERLAP)
# ============================================================

train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "val.csv")
test_df = pd.read_csv(SPLIT_DIR / "test.csv")

required = {"img_id", "diagnostic", "patient_id"}
for split_name, frame in [("train", train_df), ("val", val_df), ("test", test_df)]:
    if not required.issubset(frame.columns):
        raise ValueError(f"{split_name}.csv must contain columns: {required}")
    if frame[list(required)].isna().any().any() or frame["img_id"].duplicated().any():
        raise ValueError(f"{split_name}.csv contains missing values or duplicate img_id.")

if (
    set(train_df["patient_id"].astype(str)) & set(val_df["patient_id"].astype(str))
    or set(train_df["patient_id"].astype(str)) & set(test_df["patient_id"].astype(str))
    or set(val_df["patient_id"].astype(str)) & set(test_df["patient_id"].astype(str))
):
    raise ValueError("Patient leakage detected across dataset splits.")

# ============================================================
# 4. VERIFY CONSISTENT CLASS ORDERING ACROSS CHECKPOINTS
# ============================================================

eff_ckpt = torch.load(CHECKPOINT_EFFICIENTNET, map_location=DEVICE, weights_only=False)
mob_ckpt = torch.load(CHECKPOINT_MOBILENET, map_location=DEVICE, weights_only=False)

classes = eff_ckpt.get("classes")
if not classes:
    raise ValueError("EfficientNet-B0 checkpoint missing 'classes' key.")
classes = [str(c) for c in classes]

mob_classes = [str(c) for c in (mob_ckpt.get("classes") or [])]
if mob_classes != classes:
    raise ValueError(f"MobileNetV3 classes {mob_classes} != EfficientNet-B0 classes {classes}.")

unknown = set(test_df["diagnostic"].astype(str)) - set(classes)
if unknown:
    raise ValueError(f"Unknown labels in test.csv: {unknown}")

print(f"Classes: {classes}")
print(f"Val images: {len(val_df)} | Test images: {len(test_df)}")

# ============================================================
# 5. INDEX VALIDATION AND TEST IMAGES
# ============================================================

needed = set(val_df["img_id"].astype(str)) | set(test_df["img_id"].astype(str))
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
image_map = {}

for path in IMAGE_DIR.rglob("*"):
    if path.is_file() and path.suffix.lower() in extensions and path.name in needed:
        if path.name in image_map:
            raise ValueError(f"Duplicate image filename: {path.name}")
        image_map[path.name] = path

missing = sorted(needed - set(image_map))
if missing:
    raise FileNotFoundError(f"Missing {len(missing)} images; examples: {missing[:5]}")

# ============================================================
# 6. DATASET & DATALOADERS
# ============================================================

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class EvalDataset(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(image_map[str(row["img_id"])]) as im:
            tensor = eval_transform(ImageOps.exif_transpose(im).convert("RGB"))
        return tensor, classes.index(str(row["diagnostic"]))


val_loader = DataLoader(EvalDataset(val_df), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(EvalDataset(test_df), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ============================================================
# 7. MODEL BUILDERS
# ============================================================

def build_efficientnet_b0(checkpoint):
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(classes))
    m.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    return m.to(DEVICE).eval()


def build_mobilenet_v3(checkpoint):
    m = models.mobilenet_v3_large(weights=None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(classes))
    m.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    return m.to(DEVICE).eval()


def evaluate_split(model, loader, expected_len, measure_latency=False):
    if measure_latency:
        with torch.no_grad():
            for i, (images, _) in enumerate(loader):
                if i >= WARMUP_BATCHES:
                    break
                _ = model(images.to(DEVICE))

    actual_ids, predicted_ids = [], []
    start = time.perf_counter()
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(DEVICE))
            actual_ids.extend(labels.tolist())
            predicted_ids.extend(logits.argmax(dim=1).cpu().tolist())
    elapsed = time.perf_counter() - start

    if len(actual_ids) != expected_len:
        raise RuntimeError(f"Prediction count {len(actual_ids)} != expected {expected_len}")

    actual_labels = [classes[i] for i in actual_ids]
    pred_labels = [classes[i] for i in predicted_ids]
    latency_ms = (elapsed / expected_len) * 1000.0
    return actual_labels, pred_labels, latency_ms


# ============================================================
# 8. EVALUATE VALIDATION & HELD-OUT TEST SPLITS
# ============================================================

eff_model = build_efficientnet_b0(eff_ckpt)
mob_model = build_mobilenet_v3(mob_ckpt)

# Validation split (used for baseline selection)
val_actual_eff, val_pred_eff, _ = evaluate_split(eff_model, val_loader, len(val_df), measure_latency=False)
val_actual_mob, val_pred_mob, _ = evaluate_split(mob_model, val_loader, len(val_df), measure_latency=False)

eff_val_acc = accuracy_score(val_actual_eff, val_pred_eff)
eff_val_f1 = f1_score(val_actual_eff, val_pred_eff, labels=classes, average="macro", zero_division=0)
mob_val_acc = accuracy_score(val_actual_mob, val_pred_mob)
mob_val_f1 = f1_score(val_actual_mob, val_pred_mob, labels=classes, average="macro", zero_division=0)

# Select recommended baseline strictly from validation macro F1
if eff_val_f1 >= mob_val_f1:
    recommended_key = "baseline"
    recommended_name = "EfficientNet-B0 Baseline"
else:
    recommended_key = "mobilenet_v3"
    recommended_name = "MobileNet-V3-Large (5-Epoch)"

print(f"\nValidation selection (val_macro_f1):")
print(f"  EfficientNet-B0:   val_acc={eff_val_acc:.4f} | val_macro_f1={eff_val_f1:.4f} (ckpt epoch {eff_ckpt.get('epoch')})")
print(f"  MobileNet-V3-Large: val_acc={mob_val_acc:.4f} | val_macro_f1={mob_val_f1:.4f} (ckpt epoch {mob_ckpt.get('epoch')})")
print(f"  Recommended Baseline (strictly via validation macro F1): {recommended_name}")

# Held-out test split (with warm-up runs)
print("\nBenchmarking on 329 held-out test images (5 warm-up batches each)...")
test_actual_eff, eff_pred, eff_lat = evaluate_split(eff_model, test_loader, len(test_df), measure_latency=True)
test_actual_mob, mob_pred, mob_lat = evaluate_split(mob_model, test_loader, len(test_df), measure_latency=True)

if test_actual_eff != test_actual_mob:
    raise RuntimeError("Actual label sequences differ between test passes.")
actual = test_actual_eff


def save_model_artifacts(model_key, display_name, arch_tag, model, checkpoint, ckpt_path,
                         val_acc, val_macro_f1, predictions, latency_ms,
                         epochs_trained, duration_seconds):
    acc = accuracy_score(actual, predictions)
    macro = f1_score(actual, predictions, labels=classes, average="macro", zero_division=0)
    weighted = f1_score(actual, predictions, labels=classes, average="weighted", zero_division=0)
    report_dict = classification_report(actual, predictions, labels=classes, output_dict=True, zero_division=0)

    pd.DataFrame([
        {
            "class": c,
            "precision": report_dict[c]["precision"],
            "recall": report_dict[c]["recall"],
            "f1_score": report_dict[c]["f1-score"],
            "support": report_dict[c]["support"],
        }
        for c in classes
    ]).to_csv(RESULTS_DIR / f"{model_key}_classification_report.csv", index=False)

    cm = confusion_matrix(actual, predictions, labels=classes)
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False
    )
    ax.set_title(f"DermAI - {display_name} Confusion Matrix")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{model_key}_confusion_matrix.png", dpi=200)
    plt.close(fig)

    param_count = sum(p.numel() for p in model.parameters())
    ckpt_size_mb = round(Path(ckpt_path).stat().st_size / (1024 ** 2), 2)

    print(f"\n--- {display_name} ---")
    print(f"  Best Epoch:      {checkpoint.get('epoch')} / {epochs_trained}")
    print(f"  Val Accuracy:    {val_acc:.4f} | Val Macro F1: {val_macro_f1:.4f}")
    print(f"  Test Accuracy:   {acc:.4f} | Test Macro F1: {macro:.4f} | Weighted F1: {weighted:.4f}")
    print(f"  Parameters:      {param_count:,} | Ckpt Size: {ckpt_size_mb} MB | Latency: {latency_ms:.2f} ms/img")
    print(classification_report(actual, predictions, labels=classes, zero_division=0))

    return {
        "model_key": model_key,
        "model": display_name,
        "architecture": arch_tag,
        "status": "Evaluated",
        "training_epochs": epochs_trained,
        "best_epoch": checkpoint.get("epoch"),
        "val_images": len(val_df),
        "val_accuracy": round(val_acc, 6),
        "val_macro_f1": round(val_macro_f1, 6),
        "test_images": len(actual),
        "accuracy": round(acc, 6),
        "macro_f1": round(macro, 6),
        "weighted_f1": round(weighted, 6),
        "num_parameters": param_count,
        "checkpoint_size_mb": ckpt_size_mb,
        "latency_ms_per_image": round(latency_ms, 3),
        "training_duration_seconds": duration_seconds,
    }


mob_epochs_completed = mob_ckpt.get("epochs_completed")
if mob_epochs_completed is None and MOBILENET_HISTORY_CSV.exists():
    mob_epochs_completed = len(pd.read_csv(MOBILENET_HISTORY_CSV))

eff_metrics = save_model_artifacts(
    "efficientnet_b0",
    "EfficientNet-B0 Baseline",
    "EfficientNet-B0",
    eff_model,
    eff_ckpt,
    CHECKPOINT_EFFICIENTNET,
    eff_val_acc,
    eff_val_f1,
    eff_pred,
    eff_lat,
    epochs_trained=10,
    duration_seconds=None,  # Pre-existing Milestone 1 baseline checkpoint; duration not logged in train.py
)

mob_metrics = save_model_artifacts(
    "mobilenet_v3",
    "MobileNet-V3-Large (5-Epoch)",
    "MobileNet-V3-Large",
    mob_model,
    mob_ckpt,
    CHECKPOINT_MOBILENET,
    mob_val_acc,
    mob_val_f1,
    mob_pred,
    mob_lat,
    epochs_trained=mob_epochs_completed or 5,
    duration_seconds=mob_ckpt.get("training_duration_seconds"),
)

# ============================================================
# 9. SAVE COMPARISON CSV, PREDICTIONS CSV, & SUMMARY JSON
# ============================================================

pd.DataFrame({
    "img_id": test_df["img_id"].astype(str),
    "actual": actual,
    "efficientnet_b0_pred": eff_pred,
    "mobilenet_v3_pred": mob_pred,
}).to_csv(RESULTS_DIR / "comparison_predictions.csv", index=False)

summary_df = pd.DataFrame([eff_metrics, mob_metrics])
summary_df.to_csv(RESULTS_DIR / "model_comparison_summary.csv", index=False)

summary_json = {
    "test_images": len(actual),
    "val_images": len(val_df),
    "classes": classes,
    "preprocessing": "EXIF transpose, RGB, Resize(224,224), ImageNet normalization",
    "benchmark_conditions": f"CPU ({torch.get_num_threads()} threads), batch_size={BATCH_SIZE}, warm_up_batches={WARMUP_BATCHES}",
    "recommended_baseline": {
        "key": recommended_key,
        "model": recommended_name,
        "selection_criterion": "Highest validation macro F1-score on val.csv (329 images)",
        "val_macro_f1": round(max(eff_val_f1, mob_val_f1), 6),
    },
    "baseline": {k: v for k, v in eff_metrics.items() if k != "model_key"},
    "mobilenet_v3": {k: v for k, v in mob_metrics.items() if k != "model_key"},
    "resnet50": {
        "model": "ResNet-50",
        "architecture": "ResNet-50",
        "status": "Deferred",
        "reason": "Deferred due to local CPU resource constraints; training/train_resnet50.py preserved for future experiments.",
        "test_images": None,
        "accuracy": None,
        "macro_f1": None,
        "weighted_f1": None,
        "num_parameters": 23520326,
        "checkpoint_size_mb": None,
        "latency_ms_per_image": None,
    },
    "note": (
        "Both completed architectures (EfficientNet-B0 and MobileNet-V3-Large) evaluated on the same "
        "independent 329-image test split with identical preprocessing and CPU warm-up benchmarking. "
        "Baseline selection used validation macro F1 only. ResNet-50 is deferred."
    ),
}

with open(RESULTS_DIR / "model_comparison_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary_json, f, indent=4)

# ============================================================
# 10. COMPARISON CHART (TWO EVALUATED ARCHITECTURES)
# ============================================================

arch_names = ["EfficientNet-B0\n(Baseline)", "MobileNet-V3-Large\n(5-Epoch)"]
accuracies = [eff_metrics["accuracy"], mob_metrics["accuracy"]]
macro_f1s = [eff_metrics["macro_f1"], mob_metrics["macro_f1"]]
weighted_f1s = [eff_metrics["weighted_f1"], mob_metrics["weighted_f1"]]
latencies = [eff_metrics["latency_ms_per_image"], mob_metrics["latency_ms_per_image"]]

x = np.arange(len(arch_names))
width = 0.24

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].bar(x - width, accuracies, width, label="Accuracy", color="steelblue")
axes[0].bar(x, macro_f1s, width, label="Macro F1", color="darkorange")
axes[0].bar(x + width, weighted_f1s, width, label="Weighted F1", color="seagreen")
axes[0].set_title("Test-Set Performance (329 Held-Out Images)")
axes[0].set_xticks(x)
axes[0].set_xticklabels(arch_names)
axes[0].set_ylabel("Score")
axes[0].set_ylim(0, 1.0)
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)
for i, (a, m, w) in enumerate(zip(accuracies, macro_f1s, weighted_f1s)):
    axes[0].text(i - width, a + 0.015, f"{a:.3f}", ha="center", fontsize=8)
    axes[0].text(i, m + 0.015, f"{m:.3f}", ha="center", fontsize=8)
    axes[0].text(i + width, w + 0.015, f"{w:.3f}", ha="center", fontsize=8)

axes[1].bar(arch_names, latencies, width=0.45, color=["steelblue", "darkorange"])
axes[1].set_title("CPU Inference Latency (Warm-Up + Batch=16)")
axes[1].set_ylabel("Latency (ms / image)")
axes[1].grid(axis="y", alpha=0.3)
for i, lat in enumerate(latencies):
    axes[1].text(i, lat + max(latencies) * 0.02, f"{lat:.2f} ms", ha="center", fontsize=9)

fig.suptitle("DermAI - Multi-Architecture Comparison (ResNet-50 Deferred)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "architecture_comparison_chart.png", dpi=200)
plt.close(fig)

print("\n" + "=" * 64)
print("FINAL MODEL COMPARISON SUMMARY")
print("=" * 64)
print(summary_df[[
    "model", "val_accuracy", "val_macro_f1", "accuracy", "macro_f1",
    "weighted_f1", "latency_ms_per_image", "num_parameters", "checkpoint_size_mb"
]].to_string(index=False))
print(f"\nSaved to: {RESULTS_DIR}")
print("=" * 64)
