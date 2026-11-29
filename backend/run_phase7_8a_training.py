"""
backend/run_phase7_8a_training.py

DermAI Module 7 – Phase 7.8A: ResNet18-CBAM Controlled Training
==============================================================
Trains ResNet18-CBAM on PAD-UFES-20 using cached ImageNet ResNet-18 weights,
monitored validation Macro F1, class-weighted cross-entropy, and early stopping.

Strict Safety & Compliance Rules:
- CPU-only execution.
- Evaluates strictly on validation split (val.csv, N=327).
- NEVER access dataset/processed/test.csv.
- Saves checkpoint to backend/experiments/phase7_8/resnet18_cbam.pth.
- Production best_model.pth remains completely untouched.
"""

from pathlib import Path
import ctypes
import json
import os
import shutil
import sys
import time
import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from train_model import train_pipeline
from benchmark_engine import evaluate_predictions, _sanitize_for_strict_json
from model_factory import create_model
from augmentations import get_eval_transform
from train_model import SkinLesionDataset
from torch.utils.data import DataLoader
import torch.nn.functional as F

OUTPUT_DIR = BASE_DIR / "experiments" / "phase7_8"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_NAME = "resnet18_cbam.pth"
HISTORY_NAME = "history_resnet18_cbam.json"
VAL_CSV = PROJECT_DIR / "dataset" / "processed" / "val.csv"

PAD_CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(PAD_CLASSES)}


def get_available_ram_gb() -> float:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return stat.ullAvailPhys / (1024 ** 3)


def main():
    print("=" * 70)
    print("DermAI Phase 7.8A: ResNet18-CBAM Controlled Training")
    print("=" * 70)

    # Pre-training RAM safety check
    avail_ram = get_available_ram_gb()
    print(f"Pre-flight Available RAM: {avail_ram:.2f} GB")
    if avail_ram < 2.0:
        raise RuntimeError(f"ABORT: Available RAM ({avail_ram:.2f} GB) is below 2.0 GB threshold.")

    out_ckpt_path = OUTPUT_DIR / CHECKPOINT_NAME
    out_hist_path = OUTPUT_DIR / HISTORY_NAME

    device = torch.device("cpu")
    print(f"Compute Device: {device}")
    print(f"Output Checkpoint: {out_ckpt_path}")
    print(f"Output History: {out_hist_path}")
    print("Training Configuration:")
    print("  - Architecture: resnet18_cbam")
    print("  - Max Epochs: 8")
    print("  - Batch Size: 16")
    print("  - Optimizer: Adam (lr=0.0005, top_lr_ratio=0.2)")
    print("  - Scheduler: ReduceLROnPlateau (factor=0.5, patience=2)")
    print("  - Early Stopping Patience: 4")
    print("  - Loss: Weighted Cross-Entropy")
    print("  - Pretrained: True (from cached resnet18-f37072fd.pth)")
    print("  - Evaluate Test: False (Held-out test set completely protected)")

    t_start = time.time()

    # Launch controlled training pipeline
    saved_ckpt = train_pipeline(
        arch="resnet18_cbam",
        epochs=8,
        batch_size=16,
        lr=0.0005,
        output_model_name=CHECKPOINT_NAME,
        output_history_name=HISTORY_NAME,
        unfreeze_layer4=True,
        device=device,
        loss_type="weighted_cross_entropy",
        aug_mode="standard",
        output_dir=OUTPUT_DIR,
        evaluate_test=False,  # CRITICAL: Never touch test.csv
        early_stopping_patience=4,
        lr_scheduler_type="plateau",
    )

    t_train = round(time.time() - t_start, 2)
    print(f"\nTraining execution finished in {t_train}s.")

    # Post-training evaluation on validation split using benchmark_engine
    print("\n--- Running Detailed Validation Benchmarking on Trained Checkpoint ---")
    eval_transform = get_eval_transform(image_size=224)
    val_dataset = SkinLesionDataset(VAL_CSV, "val", CLASS_TO_IDX, eval_transform)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    y_true = np.array([CLASS_TO_IDX[d] for d in val_dataset.data["diagnostic"]])

    model = create_model("resnet18_cbam", num_classes=6, pretrained=False)
    state_dict = torch.load(out_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    all_preds = []
    all_probs = []
    with torch.inference_mode():
        for images, _ in val_loader:
            images = images.to(device)
            out = model(images)
            p = F.softmax(out, dim=1)
            all_probs.append(p.cpu().numpy().astype(np.float64))
            all_preds.extend(out.argmax(dim=1).cpu().numpy().tolist())

    y_probs = np.concatenate(all_probs, axis=0)
    y_pred = np.array(all_preds, dtype=np.int64)

    eval_record = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
        model_name="ResNet18-CBAM (Trained)",
        architecture="resnet18_cbam",
        split="val",
        checkpoint_path=out_ckpt_path,
        model=model,
    )

    eval_json_path = OUTPUT_DIR / "evaluation_resnet18_cbam.json"
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_for_strict_json(eval_record), f, indent=2)
    print(f"Saved evaluation metrics to: {eval_json_path}")

    print("\n--- Phase 7.8A ResNet18-CBAM Validation Results ---")
    print(f"  Accuracy:          {eval_record['accuracy']:.2f}%")
    print(f"  Balanced Accuracy: {eval_record['balanced_accuracy']:.2f}%")
    print(f"  Macro F1:          {eval_record['macro_f1']:.4f}")
    print(f"  Weighted F1:       {eval_record['weighted_f1']:.4f}")
    print(f"  MCC:               {eval_record['mcc']:.4f}")
    print(f"  Macro ROC-AUC:     {eval_record['macro_roc_auc']}")
    print(f"  Avg Precision:     {eval_record['macro_average_precision']}")
    print(f"  MEL Recall:        {eval_record['mel_recall']}%")
    print(f"  SCC Recall:        {eval_record['scc_recall']}%")
    print("=" * 70)


if __name__ == "__main__":
    main()

