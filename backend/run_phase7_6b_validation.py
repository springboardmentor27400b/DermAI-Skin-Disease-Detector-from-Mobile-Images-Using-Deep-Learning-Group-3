"""
backend/run_phase7_6b_validation.py

DermAI Module 7 – Phase 7.6B: Multi-Model Validation Harness & Benchmarking
==========================================================================
Evaluates existing ResNet-18 experiment checkpoints (A, B, C, D, E) on the
validation dataset (dataset/processed/val.csv, N=327), computes full scientific
metrics using benchmark_engine.py, and evaluates soft-voting and logit-averaging
ensemble combinations.

Strict Rules:
- CPU-only execution.
- Evaluates one checkpoint at a time and calls gc.collect() between models.
- ZERO access to dataset/processed/test.csv.
- Exact preservation of sample IDs and 6-class order: ACK, BCC, MEL, NEV, SCC, SEK.
"""

from pathlib import Path
import gc
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Ensure backend root is on sys.path
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model_factory import create_model
from augmentations import get_eval_transform
from train_model import SkinLesionDataset
from ensemble import (
    PAD_CLASSES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    NUM_CLASSES,
    soft_voting,
    logit_averaging,
)
from benchmark_engine import (
    evaluate_predictions,
    compute_confusion_matrix,
    _sanitize_for_strict_json,
)

VAL_CSV = PROJECT_DIR / "dataset" / "processed" / "val.csv"
EXPERIMENTS_DIR = BASE_DIR / "experiments" / "phase7_2c"
OUTPUT_DIR = BASE_DIR / "experiments" / "phase7_6b"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_CONFIGS = [
    {
        "id": "expA",
        "name": "Exp A: Baseline (Weighted CE)",
        "file": EXPERIMENTS_DIR / "resnet18_expA_baseline.pth",
        "arch": "resnet18",
    },
    {
        "id": "expB",
        "name": "Exp B: Unweighted Focal Loss",
        "file": EXPERIMENTS_DIR / "resnet18_expB_focal_unweighted.pth",
        "arch": "resnet18",
    },
    {
        "id": "expC",
        "name": "Exp C: Class-Weighted Focal Loss",
        "file": EXPERIMENTS_DIR / "resnet18_expC_focal_weighted.pth",
        "arch": "resnet18",
    },
    {
        "id": "expD",
        "name": "Exp D: Advanced Augmentation (Weighted CE)",
        "file": EXPERIMENTS_DIR / "resnet18_expD_advanced_aug.pth",
        "arch": "resnet18",
    },
    {
        "id": "expE",
        "name": "Exp E: Focal + Weights + Advanced Aug",
        "file": EXPERIMENTS_DIR / "resnet18_expE_focal_weighted_advanced_aug.pth",
        "arch": "resnet18",
    },
]


def extract_model_predictions(
    checkpoint_path: Path,
    arch: str,
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Load a single model on CPU, evaluate validation split, and return logits, probs, preds, and img_ids.
    Releases model memory immediately after execution.
    """
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = create_model(arch=arch, num_classes=NUM_CLASSES, pretrained=False)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    all_logits: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    all_preds: List[int] = []

    with torch.inference_mode():
        for images, labels in data_loader:
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)

            all_logits.append(outputs.cpu().numpy().astype(np.float64))
            all_probs.append(probs.cpu().numpy().astype(np.float64))
            all_preds.extend(outputs.argmax(dim=1).cpu().numpy().tolist())

    # Explicit memory cleanup
    del model, state_dict
    gc.collect()

    logits_arr = np.concatenate(all_logits, axis=0)
    probs_arr = np.concatenate(all_probs, axis=0)
    preds_arr = np.array(all_preds, dtype=np.int64)

    return logits_arr, probs_arr, preds_arr


def run_phase_7_6b_validation():
    print("=" * 70)
    print("DermAI Phase 7.6B: Multi-Model Validation Harness & Benchmarking")
    print("=" * 70)

    device = torch.device("cpu")
    print(f"Device: {device}")
    print(f"Validation CSV: {VAL_CSV}")

    # Load dataset and prepare deterministic DataLoader
    eval_transform = get_eval_transform(image_size=224)
    val_dataset = SkinLesionDataset(VAL_CSV, "val", CLASS_TO_IDX, eval_transform)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    y_true = np.array([CLASS_TO_IDX[diag] for diag in val_dataset.data["diagnostic"]])
    sample_ids = [str(x) for x in val_dataset.data["img_id"]]
    num_samples = len(y_true)
    print(f"Loaded {num_samples} validation samples. Classes: {CLASS_TO_IDX}")

    # Step 1: Sequential model inference
    model_outputs: Dict[str, Dict[str, Any]] = {}
    individual_benchmarks: Dict[str, Any] = {}

    for cfg in CHECKPOINT_CONFIGS:
        cid = cfg["id"]
        cname = cfg["name"]
        cpath = cfg["file"]
        carch = cfg["arch"]

        print(f"\n--- Evaluating Checkpoint: {cname} ---")
        t0 = time.time()
        logits, probs, preds = extract_model_predictions(cpath, carch, val_loader, device)
        elapsed = round(time.time() - t0, 2)
        print(f"Completed inference on {num_samples} samples in {elapsed}s.")

        model_outputs[cid] = {
            "name": cname,
            "arch": carch,
            "checkpoint": str(cpath),
            "logits": logits,
            "probs": probs,
            "preds": preds,
        }

        # Benchmark using benchmark_engine
        bench_rec = evaluate_predictions(
            y_true=y_true,
            y_pred=preds,
            y_probs=probs,
            model_name=cname,
            architecture=carch,
            split="val",
            checkpoint_path=cpath,
        )
        individual_benchmarks[cid] = bench_rec
        print(f"  Acc: {bench_rec['accuracy']:.2f}% | Bal Acc: {bench_rec['balanced_accuracy']}% | "
              f"Macro F1: {bench_rec['macro_f1']:.4f} | MEL Rec: {bench_rec['mel_recall']}% | "
              f"SCC Rec: {bench_rec['scc_recall']}% | MCC: {bench_rec['mcc']:.4f}")

    # Step 2: Evaluate Ensemble Combinations
    print("\n" + "=" * 70)
    print("Evaluating Ensemble Combinations on Validation Split")
    print("=" * 70)

    ensemble_definitions = [
        # Required pair and triplet combinations (equal weights)
        {
            "id": "ens_A_C_equal",
            "name": "Ensemble A+C (Equal)",
            "models": ["expA", "expC"],
            "weights": [0.5, 0.5],
            "method": "soft_voting",
            "justification": "Equal weighting of baseline weighted CE (A) and class-weighted focal loss (C).",
        },
        {
            "id": "ens_A_E_equal",
            "name": "Ensemble A+E (Equal)",
            "models": ["expA", "expE"],
            "weights": [0.5, 0.5],
            "method": "soft_voting",
            "justification": "Equal weighting of baseline (A) and regularized focal + advanced augmentation (E).",
        },
        {
            "id": "ens_A_C_E_equal",
            "name": "Ensemble A+C+E (Equal)",
            "models": ["expA", "expC", "expE"],
            "weights": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            "method": "soft_voting",
            "justification": "Equal triplet combining baseline, weighted focal loss, and regularized augmentations.",
        },
        {
            "id": "ens_all_equal",
            "name": "Ensemble A+B+C+D+E (Equal)",
            "models": ["expA", "expB", "expC", "expD", "expE"],
            "weights": [0.2, 0.2, 0.2, 0.2, 0.2],
            "method": "soft_voting",
            "justification": "Uniform average across all 5 loss/augmentation paradigms.",
        },
        # Justified alternative weights
        {
            "id": "ens_A_C_weighted",
            "name": "Ensemble A+C (0.6 A / 0.4 C)",
            "models": ["expA", "expC"],
            "weights": [0.6, 0.4],
            "method": "soft_voting",
            "justification": "60% to highest Macro F1 baseline (A), 40% to highest MEL F1 and minority recall (C).",
        },
        {
            "id": "ens_A_C_E_weighted",
            "name": "Ensemble A+C+E (0.5 A / 0.3 C / 0.2 E)",
            "models": ["expA", "expC", "expE"],
            "weights": [0.5, 0.3, 0.2],
            "method": "soft_voting",
            "justification": "50% baseline A, 30% focal weighted C, 20% regularized augmented E.",
        },
        {
            "id": "ens_A_B_weighted",
            "name": "Ensemble A+B (0.5 A / 0.5 B)",
            "models": ["expA", "expB"],
            "weights": [0.5, 0.5],
            "method": "soft_voting",
            "justification": "Combines highest Macro F1 model (A, 0.6220) with highest accuracy model (B, 71.56%).",
        },
        # Logit averaging variant
        {
            "id": "ens_A_C_E_logit",
            "name": "Ensemble A+C+E (Logit Averaging)",
            "models": ["expA", "expC", "expE"],
            "weights": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            "method": "logit_averaging",
            "justification": "Logit averaging triplet A+C+E with temperature 1.0.",
        },
    ]

    ensemble_benchmarks: Dict[str, Any] = {}

    for ens_def in ensemble_definitions:
        eid = ens_def["id"]
        ename = ens_def["name"]
        m_ids = ens_def["models"]
        weights = ens_def["weights"]
        method = ens_def["method"]

        print(f"\n--- Evaluating Ensemble: {ename} ---")
        if method == "soft_voting":
            probs_list = [model_outputs[mid]["probs"] for mid in m_ids]
            ens_probs = soft_voting(probs_list, weights=weights)
        elif method == "logit_averaging":
            logits_list = [model_outputs[mid]["logits"] for mid in m_ids]
            ens_probs = logit_averaging(logits_list, weights=weights)
        else:
            raise ValueError(f"Unsupported method: {method}")

        ens_preds = np.argmax(ens_probs, axis=1)

        bench_rec = evaluate_predictions(
            y_true=y_true,
            y_pred=ens_preds,
            y_probs=ens_probs,
            model_name=ename,
            architecture="resnet18_ensemble",
            split="val",
        )
        bench_rec["ensemble_details"] = {
            "method": method,
            "constituent_models": m_ids,
            "weights": [round(float(w), 4) for w in weights],
            "justification": ens_def["justification"],
        }
        ensemble_benchmarks[eid] = bench_rec

        print(f"  Acc: {bench_rec['accuracy']:.2f}% | Bal Acc: {bench_rec['balanced_accuracy']}% | "
              f"Macro F1: {bench_rec['macro_f1']:.4f} | MEL Rec: {bench_rec['mel_recall']}% | "
              f"SCC Rec: {bench_rec['scc_recall']}% | MCC: {bench_rec['mcc']:.4f}")

    # Step 3: Save results
    print("\n" + "=" * 70)
    print("Saving Reproducible Results to backend/experiments/phase7_6b/")
    print("=" * 70)

    # 1. Individual evaluations
    indiv_save_path = OUTPUT_DIR / "individual_evaluations.json"
    with open(indiv_save_path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_for_strict_json(individual_benchmarks), f, indent=2)
    print(f"Saved: {indiv_save_path}")

    # 2. Ensemble evaluations
    ens_save_path = OUTPUT_DIR / "ensemble_evaluations.json"
    with open(ens_save_path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_for_strict_json(ensemble_benchmarks), f, indent=2)
    print(f"Saved: {ens_save_path}")

    # 3. Validation per-sample predictions matrix
    per_sample_records = []
    for b in range(num_samples):
        rec = {
            "index": b,
            "img_id": sample_ids[b],
            "true_class": val_dataset.data["diagnostic"].iloc[b],
            "true_idx": int(y_true[b]),
        }
        for mid in model_outputs:
            rec[f"{mid}_pred"] = IDX_TO_CLASS[int(model_outputs[mid]["preds"][b])]
            rec[f"{mid}_conf"] = round(float(np.max(model_outputs[mid]["probs"][b])) * 100.0, 2)
        per_sample_records.append(rec)

    per_sample_path = OUTPUT_DIR / "validation_per_sample_predictions.json"
    with open(per_sample_path, "w", encoding="utf-8") as f:
        json.dump(per_sample_records, f, indent=2)
    print(f"Saved: {per_sample_path}")

    # 4. Summary JSON
    summary_path = OUTPUT_DIR / "phase7_6b_summary.json"
    summary_data = {
        "dataset_split": "val",
        "sample_count": num_samples,
        "class_distribution": {
            cls_name: int(np.sum(y_true == idx))
            for cls_name, idx in CLASS_TO_IDX.items()
        },
        "best_individual": {
            "model_id": max(individual_benchmarks.keys(), key=lambda k: individual_benchmarks[k]["macro_f1"]),
            "macro_f1": max(v["macro_f1"] for v in individual_benchmarks.values()),
        },
        "best_ensemble": {
            "ensemble_id": max(ensemble_benchmarks.keys(), key=lambda k: ensemble_benchmarks[k]["macro_f1"]),
            "macro_f1": max(v["macro_f1"] for v in ensemble_benchmarks.values()),
        },
        "individual_summary": {
            k: {
                "name": v["model_name"],
                "accuracy": v["accuracy"],
                "balanced_accuracy": v["balanced_accuracy"],
                "macro_f1": v["macro_f1"],
                "mel_recall": v["mel_recall"],
                "scc_recall": v["scc_recall"],
                "mcc": v["mcc"],
            }
            for k, v in individual_benchmarks.items()
        },
        "ensemble_summary": {
            k: {
                "name": v["model_name"],
                "accuracy": v["accuracy"],
                "balanced_accuracy": v["balanced_accuracy"],
                "macro_f1": v["macro_f1"],
                "mel_recall": v["mel_recall"],
                "scc_recall": v["scc_recall"],
                "mcc": v["mcc"],
            }
            for k, v in ensemble_benchmarks.items()
        },
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_for_strict_json(summary_data), f, indent=2)
    print(f"Saved: {summary_path}")

    print("\nPhase 7.6B Multi-Model Validation completed successfully!")
    return individual_benchmarks, ensemble_benchmarks


if __name__ == "__main__":
    run_phase_7_6b_validation()

