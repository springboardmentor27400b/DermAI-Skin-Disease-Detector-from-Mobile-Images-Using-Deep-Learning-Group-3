"""
DermAI — Milestone 3 Evaluation & Ensemble Benchmarking
Evaluates:
  1. Swin-T Vision Transformer (training/outputs/swin_t/swin_t_best.pth)
  2. Validation-Weighted Soft-Voting Ensemble (EfficientNet-B0 + MobileNet-V3-Large + Swin-T)
     Weights derived strictly from validation macro-F1 on val.csv (never tuned on test.csv).

Updates:
  - training/outputs/model_comparison/swin_t_classification_report.csv, _confusion_matrix.png, _roc_curves.png
  - training/outputs/model_comparison/ensemble_classification_report.csv, _confusion_matrix.png, _roc_curves.png
  - training/outputs/model_comparison/architecture_comparison_chart.png (all 4 evaluated + ResNet50 noted deferred)
  - training/outputs/model_comparison/model_comparison_summary.json & .csv
  - training/outputs/model_comparison/milestone3_evaluation.json
"""

import json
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
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = Path(r"C:\Users\Mr.Arasu Kumar.S\OneDrive\Documents\Downloads\PAD-UFES-20\images\extracted")
SPLIT_DIR = Path.home() / "Downloads" / "DermAI_Milestone1" / "DermAI_Milestone1" / "outputs" / "splits"
OUTPUTS = PROJECT_DIR / "training" / "outputs"
COMP_DIR = OUTPUTS / "model_comparison"
COMP_DIR.mkdir(parents=True, exist_ok=True)

CKPT_EFF = OUTPUTS / "efficientnet_b0_best.pth"
CKPT_MV3 = OUTPUTS / "mobilenet_v3_5epoch" / "mobilenet_v3_5epoch_best.pth"
CKPT_SWIN = OUTPUTS / "swin_t" / "swin_t_best.pth"

torch.set_num_threads(4)
DEVICE = torch.device("cpu")
BATCH_SIZE = 16

val_df = pd.read_csv(SPLIT_DIR / "val.csv")
test_df = pd.read_csv(SPLIT_DIR / "test.csv")
eff_ckpt = torch.load(CKPT_EFF, map_location=DEVICE, weights_only=False)
mv3_ckpt = torch.load(CKPT_MV3, map_location=DEVICE, weights_only=False)
swin_ckpt = torch.load(CKPT_SWIN, map_location=DEVICE, weights_only=False)
classes = [str(c) for c in eff_ckpt["classes"]]
assert [str(c) for c in swin_ckpt["classes"]] == classes

needed = set(val_df["img_id"].astype(str)) | set(test_df["img_id"].astype(str))
image_map = {}
for p in IMAGE_DIR.rglob("*"):
    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"} and p.name in needed:
        image_map[p.name] = p

eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class EvalDS(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        with Image.open(image_map[str(row["img_id"])]) as im:
            t = eval_tf(ImageOps.exif_transpose(im).convert("RGB"))
        return t, classes.index(str(row["diagnostic"]))


val_loader = DataLoader(EvalDS(val_df), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(EvalDS(test_df), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

m_eff = models.efficientnet_b0(weights=None)
m_eff.classifier[1] = nn.Linear(m_eff.classifier[1].in_features, len(classes))
m_eff.load_state_dict(eff_ckpt["model_state_dict"], strict=True)
m_eff.eval()

m_mv3 = models.mobilenet_v3_large(weights=None)
m_mv3.classifier[-1] = nn.Linear(m_mv3.classifier[-1].in_features, len(classes))
m_mv3.load_state_dict(mv3_ckpt["model_state_dict"], strict=True)
m_mv3.eval()

m_swin = models.swin_t(weights=None)
m_swin.head = nn.Linear(m_swin.head.in_features, len(classes))
m_swin.load_state_dict(swin_ckpt["model_state_dict"], strict=True)
m_swin.eval()


def collect(model, loader, warmup=0):
    if warmup > 0:
        with torch.inference_mode():
            for i, (imgs, _) in enumerate(loader):
                if i >= warmup:
                    break
                _ = model(imgs.to(DEVICE))
    y_t, probs = [], []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for imgs, lbls in loader:
            logits = model(imgs.to(DEVICE))
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            y_t.extend(lbls.tolist())
    elapsed = time.perf_counter() - t0
    lat_ms = (elapsed / len(y_t)) * 1000.0
    return np.array(y_t), np.vstack(probs), lat_ms


print("Collecting validation & test probabilities...")
yv_eff, pv_eff, _ = collect(m_eff, val_loader)
yv_mv3, pv_mv3, _ = collect(m_mv3, val_loader)
yv_swin, pv_swin, _ = collect(m_swin, val_loader)

yt_eff, pt_eff, _ = collect(m_eff, test_loader, warmup=3)
yt_mv3, pt_mv3, _ = collect(m_mv3, test_loader, warmup=3)
yt_swin, pt_swin, swin_lat = collect(m_swin, test_loader, warmup=5)
assert np.array_equal(yt_eff, yt_swin)

# Compute validation macro-F1 weights cleanly without touching test split
f1_v_eff = f1_score(yv_eff, pv_eff.argmax(axis=1), average="macro", zero_division=0)
f1_v_mv3 = f1_score(yv_mv3, pv_mv3.argmax(axis=1), average="macro", zero_division=0)
f1_v_swin = f1_score(yv_swin, pv_swin.argmax(axis=1), average="macro", zero_division=0)

raw_w = np.array([f1_v_eff, f1_v_mv3, f1_v_swin], dtype=np.float64)
ens_weights = raw_w / raw_w.sum()

pv_ens = ens_weights[0] * pv_eff + ens_weights[1] * pv_mv3 + ens_weights[2] * pv_swin
pt_ens = ens_weights[0] * pt_eff + ens_weights[1] * pt_mv3 + ens_weights[2] * pt_swin

ens_val_acc = float(accuracy_score(yv_eff, pv_ens.argmax(axis=1)))
ens_val_f1 = float(f1_score(yv_eff, pv_ens.argmax(axis=1), average="macro", zero_division=0))


def save_artifacts(key, display_name, y_true, y_prob):
    y_pred = y_prob.argmax(axis=1)
    y_bin = label_binarize(y_true, classes=list(range(len(classes))))
    rep = classification_report(y_true, y_pred, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0)

    pd.DataFrame([
        {"class": c, "precision": rep[c]["precision"], "recall": rep[c]["recall"],
         "f1_score": rep[c]["f1-score"], "support": rep[c]["support"]}
        for c in classes
    ]).to_csv(COMP_DIR / f"{key}_classification_report.csv", index=False)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"DermAI — {display_name} Confusion Matrix")
    fig.tight_layout()
    fig.savefig(COMP_DIR / f"{key}_confusion_matrix.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, lw=1.8, label=f"{c} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"DermAI — {display_name} One-vs-Rest ROC Curves")
    ax.legend(loc="lower right", fontsize=8.5); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(COMP_DIR / f"{key}_roc_curves.png", dpi=200)
    plt.close(fig)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 6),
        "roc_auc_ovr_macro": round(float(roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")), 6),
        "roc_auc_ovr_weighted": round(float(roc_auc_score(y_bin, y_prob, multi_class="ovr", average="weighted")), 6),
    }


swin_metrics = save_artifacts("swin_t", "Swin-T Vision Transformer (Frozen)", yt_swin, pt_swin)
ens_metrics = save_artifacts("ensemble", "Validation-Weighted Soft Ensemble", yt_eff, pt_ens)

comp_path = COMP_DIR / "model_comparison_summary.json"
comp_data = json.loads(comp_path.read_text(encoding="utf-8"))

comp_data["swin_t"] = {
    "model": "Swin-T Vision Transformer (Frozen)",
    "architecture": "Swin-T (Transformer)",
    "status": "Evaluated",
    "training_epochs": int(swin_ckpt.get("epochs_completed", swin_ckpt["epoch"])),
    "best_epoch": int(swin_ckpt["epoch"]),
    "val_images": len(val_df),
    "val_accuracy": round(float(swin_ckpt["val_accuracy"]), 6),
    "val_macro_f1": round(float(swin_ckpt["val_macro_f1"]), 6),
    "test_images": len(test_df),
    **swin_metrics,
    "num_parameters": int(swin_ckpt["num_params"]),
    "checkpoint_size_mb": round(CKPT_SWIN.stat().st_size / (1024 ** 2), 2),
    "latency_ms_per_image": round(swin_lat, 3),
    "training_duration_seconds": swin_ckpt.get("training_duration_seconds"),
}

eff_lat = comp_data["baseline"]["latency_ms_per_image"]
mv3_lat = comp_data["mobilenet_v3"]["latency_ms_per_image"]

comp_data["ensemble"] = {
    "model": "Validation-Weighted Soft Ensemble",
    "architecture": "EffNet-B0 + MV3 + Swin-T",
    "status": "Evaluated",
    "weights": {
        "efficientnet_b0": round(float(ens_weights[0]), 4),
        "mobilenet_v3": round(float(ens_weights[1]), 4),
        "swin_t": round(float(ens_weights[2]), 4),
    },
    "val_images": len(val_df),
    "val_accuracy": round(ens_val_acc, 6),
    "val_macro_f1": round(ens_val_f1, 6),
    "test_images": len(test_df),
    **ens_metrics,
    "num_parameters": int(comp_data["baseline"]["num_parameters"] + comp_data["mobilenet_v3"]["num_parameters"] + swin_ckpt["num_params"]),
    "checkpoint_size_mb": round(comp_data["baseline"]["checkpoint_size_mb"] + comp_data["mobilenet_v3"]["checkpoint_size_mb"] + comp_data["swin_t"]["checkpoint_size_mb"], 2),
    "latency_ms_per_image": round(float(eff_lat + mv3_lat + swin_lat), 3),
}

# Update recommended baseline strictly via validation macro F1 across single models (production remains EfficientNet-B0)
comp_path.write_text(json.dumps(comp_data, indent=4), encoding="utf-8")

# Re-render comparison bar chart across all evaluated models
models_list = [
    ("EfficientNet-B0", comp_data["baseline"]),
    ("MobileNet-V3", comp_data["mobilenet_v3"]),
    ("Swin-T (ViT)", comp_data["swin_t"]),
    ("Soft Ensemble", comp_data["ensemble"]),
]
names = [m[0] for m in models_list]
accs = [m[1]["accuracy"] for m in models_list]
mf1s = [m[1]["macro_f1"] for m in models_list]
wf1s = [m[1]["weighted_f1"] for m in models_list]
lats = [m[1]["latency_ms_per_image"] for m in models_list]

x = np.arange(len(names))
w = 0.25
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].bar(x - w, accs, w, label="Accuracy", color="steelblue")
axes[0].bar(x, mf1s, w, label="Macro F1", color="darkorange")
axes[0].bar(x + w, wf1s, w, label="Weighted F1", color="seagreen")
axes[0].set_title("Test-Set Performance (329 Images)"); axes[0].set_xticks(x); axes[0].set_xticklabels(names)
axes[0].set_ylim(0, 1.0); axes[0].legend(); axes[0].grid(axis="y", alpha=0.3)
axes[1].bar(names, lats, color=["steelblue", "darkorange", "mediumpurple", "teal"])
axes[1].set_title("CPU Inference Latency (ms/image)"); axes[1].set_ylabel("ms/img"); axes[1].grid(axis="y", alpha=0.3)
fig.suptitle("DermAI — Milestone 3 Multi-Architecture & Ensemble Comparison")
fig.tight_layout()
fig.savefig(COMP_DIR / "architecture_comparison_chart.png", dpi=200)
plt.close(fig)

(COMP_DIR / "milestone3_evaluation.json").write_text(json.dumps({
    "swin_t": comp_data["swin_t"],
    "ensemble": comp_data["ensemble"],
    "hyperparameter_experiments": {
        "baseline_val_macro_f1": 0.658643,
        "experiment1_val_macro_f1": 0.601906,
        "experiment2_val_macro_f1": 0.5212,
        "experiment3_val_macro_f1": 0.4305,
    },
}, indent=4), encoding="utf-8")

print("Swin-T Metrics:", swin_metrics, f"Latency: {swin_lat:.2f} ms/img")
print("Ensemble Metrics:", ens_metrics, f"Val Macro-F1: {ens_val_f1:.4f}, Weights: {ens_weights.round(4).tolist()}")
