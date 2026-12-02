"""
DermAI — Milestone 2 Phase 4: Comprehensive Classification Evaluation
Uses existing saved checkpoints (NEVER retrains or modifies checkpoints):
  1. EfficientNet-B0 Baseline (training/outputs/efficientnet_b0_best.pth)
  2. MobileNet-V3-Large       (training/outputs/mobilenet_v3_5epoch/mobilenet_v3_5epoch_best.pth)

Computes genuine predictions & softmax probabilities on the identical
329 held-out test images (test.csv), and records:
  - Accuracy, Balanced Accuracy, Matthews Correlation Coefficient (MCC)
  - Macro Precision, Macro Recall, Macro F1, Weighted F1
  - Multiclass OvR ROC-AUC (Macro & Weighted)
  - Per-class Precision, Recall (Sensitivity), Specificity, F1, OvR ROC-AUC, Support
  - One-vs-Rest ROC curve PNGs for both architectures
  - Per-class detailed CSVs + phase4_detailed_evaluation.json
"""

import hashlib
import json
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
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = Path(r"C:\Users\Mr.Arasu Kumar.S\OneDrive\Documents\Downloads\PAD-UFES-20\images\extracted")
SPLIT_DIR = Path.home() / "Downloads" / "DermAI_Milestone1" / "DermAI_Milestone1" / "outputs" / "splits"
OUTPUTS = PROJECT_DIR / "training" / "outputs"
RESULTS_DIR = OUTPUTS / "model_comparison"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CKPT_EFF = OUTPUTS / "efficientnet_b0_best.pth"
CKPT_MV3 = OUTPUTS / "mobilenet_v3_5epoch" / "mobilenet_v3_5epoch_best.pth"
CKPT_MV3_INTERRUPTED = OUTPUTS / "mobilenet_v3" / "mobilenet_v3_best.pth"

torch.set_num_threads(4)
DEVICE = torch.device("cpu")
BATCH_SIZE = 16


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


test_df = pd.read_csv(SPLIT_DIR / "test.csv")
val_df = pd.read_csv(SPLIT_DIR / "val.csv")
train_df = pd.read_csv(SPLIT_DIR / "train.csv")

eff_ckpt = torch.load(CKPT_EFF, map_location=DEVICE, weights_only=False)
mv3_ckpt = torch.load(CKPT_MV3, map_location=DEVICE, weights_only=False)
classes = [str(c) for c in eff_ckpt["classes"]]
assert [str(c) for c in mv3_ckpt["classes"]] == classes

needed = set(test_df["img_id"].astype(str))
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
image_map = {}
for p in IMAGE_DIR.rglob("*"):
    if p.is_file() and p.suffix.lower() in extensions and p.name in needed:
        image_map[p.name] = p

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

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        with Image.open(image_map[str(row["img_id"])]) as im:
            t = eval_transform(ImageOps.exif_transpose(im).convert("RGB"))
        return t, classes.index(str(row["diagnostic"]))


loader = DataLoader(EvalDataset(test_df), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

m_eff = models.efficientnet_b0(weights=None)
m_eff.classifier[1] = nn.Linear(m_eff.classifier[1].in_features, len(classes))
m_eff.load_state_dict(eff_ckpt["model_state_dict"], strict=True)
m_eff.eval()

m_mv3 = models.mobilenet_v3_large(weights=None)
m_mv3.classifier[-1] = nn.Linear(m_mv3.classifier[-1].in_features, len(classes))
m_mv3.load_state_dict(mv3_ckpt["model_state_dict"], strict=True)
m_mv3.eval()


def collect_probs(model):
    y_true, y_pred, y_prob = [], [], []
    with torch.inference_mode():
        for imgs, lbls in loader:
            logits = model(imgs.to(DEVICE))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            y_true.extend(lbls.tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
            y_prob.append(probs)
    return np.array(y_true), np.array(y_pred), np.vstack(y_prob)


def evaluate_full(key, display_name, y_true, y_pred, y_prob):
    y_true_bin = label_binarize(y_true, classes=list(range(len(classes))))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    total = cm.sum()

    per_class = []
    report = classification_report(
        y_true, y_pred, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0
    )

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for i, cls in enumerate(classes):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(total - (tp + fn + fp))
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        cls_auc = float(auc(fpr, tpr))
        ax.plot(fpr, tpr, lw=1.8, label=f"{cls} (AUC = {cls_auc:.3f}, n={int(cm[i, :].sum())})")

        per_class.append({
            "class": cls,
            "support": int(report[cls]["support"]),
            "precision": round(float(report[cls]["precision"]), 6),
            "recall": round(float(report[cls]["recall"]), 6),
            "sensitivity": round(float(sensitivity), 6),
            "specificity": round(float(specificity), 6),
            "f1_score": round(float(report[cls]["f1-score"]), 6),
            "ovr_roc_auc": round(cls_auc, 6),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        })

    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Chance (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(f"DermAI — {display_name} One-vs-Rest ROC Curves (Test n={len(y_true)})")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    roc_path = RESULTS_DIR / f"{key}_roc_curves.png"
    fig.savefig(roc_path, dpi=200)
    plt.close(fig)

    pd.DataFrame(per_class).to_csv(RESULTS_DIR / f"{key}_detailed_per_class.csv", index=False)

    summary = {
        "model": display_name,
        "test_images": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 6),
        "roc_auc_ovr_macro": round(float(roc_auc_score(y_true_bin, y_prob, multi_class="ovr", average="macro")), 6),
        "roc_auc_ovr_weighted": round(float(roc_auc_score(y_true_bin, y_prob, multi_class="ovr", average="weighted")), 6),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "roc_curve_file": roc_path.name,
    }
    return summary


y_true_eff, y_pred_eff, y_prob_eff = collect_probs(m_eff)
y_true_mv3, y_pred_mv3, y_prob_mv3 = collect_probs(m_mv3)
assert np.array_equal(y_true_eff, y_true_mv3)

eff_eval = evaluate_full("efficientnet_b0", "EfficientNet-B0 Baseline", y_true_eff, y_pred_eff, y_prob_eff)
mv3_eval = evaluate_full("mobilenet_v3", "MobileNet-V3-Large (5-Epoch)", y_true_mv3, y_pred_mv3, y_prob_mv3)

out_payload = {
    "checkpoint_hashes_sha256": {
        "efficientnet_b0_best.pth": sha256_file(CKPT_EFF),
        "mobilenet_v3_5epoch_best.pth": sha256_file(CKPT_MV3),
        "mobilenet_v3_interrupted_best.pth": sha256_file(CKPT_MV3_INTERRUPTED),
    },
    "splits": {
        "train_images": len(train_df),
        "val_images": len(val_df),
        "test_images": len(test_df),
        "classes": classes,
    },
    "efficientnet_b0": eff_eval,
    "mobilenet_v3": mv3_eval,
    "notes": [
        "Rare classes in held-out test split: MEL (n=7), SCC (n=28) limit statistical precision of minority-class metrics.",
        "Unequal training epoch budgets: EfficientNet-B0 trained up to 10 epochs (best epoch 7); MobileNet-V3-Large trained for 5 epochs on CPU (best epoch 3).",
        "ResNet-50 remains deferred due to local CPU resource constraints.",
    ],
}

with open(RESULTS_DIR / "phase4_detailed_evaluation.json", "w", encoding="utf-8") as f:
    json.dump(out_payload, f, indent=4)

# Also enrich model_comparison_summary.json cleanly without altering core metrics
comp_json_path = RESULTS_DIR / "model_comparison_summary.json"
with open(comp_json_path, encoding="utf-8") as f:
    comp_data = json.load(f)

for ck_key, eval_obj in [("baseline", eff_eval), ("mobilenet_v3", mv3_eval)]:
    if ck_key in comp_data:
        comp_data[ck_key].update({
            "balanced_accuracy": eval_obj["balanced_accuracy"],
            "macro_precision": eval_obj["macro_precision"],
            "macro_recall": eval_obj["macro_recall"],
            "mcc": eval_obj["mcc"],
            "roc_auc_ovr_macro": eval_obj["roc_auc_ovr_macro"],
            "roc_auc_ovr_weighted": eval_obj["roc_auc_ovr_weighted"],
        })

with open(comp_json_path, "w", encoding="utf-8") as f:
    json.dump(comp_data, f, indent=4)

print("Phase 4 Detailed Classification Evaluation Complete:")
for k, ev in [("EfficientNet-B0", eff_eval), ("MobileNet-V3-Large", mv3_eval)]:
    print(f"\n--- {k} ---")
    print(f"  Accuracy:          {ev['accuracy']:.4f}")
    print(f"  Balanced Accuracy: {ev['balanced_accuracy']:.4f}")
    print(f"  Macro Precision:   {ev['macro_precision']:.4f}")
    print(f"  Macro Recall:      {ev['macro_recall']:.4f}")
    print(f"  Macro F1:          {ev['macro_f1']:.4f}")
    print(f"  Weighted F1:       {ev['weighted_f1']:.4f}")
    print(f"  MCC:               {ev['mcc']:.4f}")
    print(f"  ROC-AUC OvR Macro: {ev['roc_auc_ovr_macro']:.4f}")
    print(f"  ROC-AUC OvR Wtd:   {ev['roc_auc_ovr_weighted']:.4f}")
    print(pd.DataFrame(ev["per_class"])[["class", "support", "precision", "recall", "sensitivity", "specificity", "f1_score", "ovr_roc_auc"]].to_string(index=False))
