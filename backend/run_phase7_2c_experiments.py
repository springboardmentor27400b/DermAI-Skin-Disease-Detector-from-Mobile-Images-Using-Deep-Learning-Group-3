"""
backend/run_phase7_2c_experiments.py

DermAI Module 7 – Phase 7.2c: Controlled Loss & Augmentation Experiments
========================================================================
Executes sequential, reproducible experiments on the six-class ResNet-18 PAD-UFES-20
classification pipeline under strict controls:
  A. Baseline: Weighted CrossEntropy + Standard Augmentation
  B. Focal Loss (Unweighted alpha): Focal Loss (gamma=2.0, alpha=none) + Standard Augmentation
  C. Class-weighted Focal Loss: Focal Loss (gamma=2.0, alpha=class_weights) + Standard Augmentation
  D. Advanced Augmentation: Weighted CrossEntropy + Bounded Affine + Erasing + MixUp (p=0.3)
  E. Combined Configuration: Winning Focal Loss alpha + Bounded Affine + Erasing + MixUp (p=0.3)

Strict Controls & Protections:
- Never touches or overwrites backend/models/best_model.pth.
- Writes all checkpoints, history files, and evaluation reports to backend/experiments/phase7_2c/.
- Uses identical random seeds (seed 42), architecture (ResNet-18), splits, epochs (8), batch size (16), lr (0.0005).
- Test-set protection: test set is evaluated ONLY once on Baseline and Selected Candidate after validation comparison.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch

# Ensure backend directory is in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from experiment_evaluator import evaluate_checkpoint, PAD_CLASSES
from train_model import train_pipeline


EXPERIMENT_OUTPUT_DIR = SCRIPT_DIR / "experiments" / "phase7_2c"
RANDOM_SEED = 42

EXPERIMENT_SPECS = {
    "A": {
        "name": "Experiment A (Baseline)",
        "description": "Weighted CrossEntropy loss with standard data augmentation",
        "model_file": "resnet18_expA_baseline.pth",
        "history_file": "history_expA_baseline.json",
        "loss_type": "weighted_cross_entropy",
        "focal_gamma": 2.0,
        "focal_alpha": "class_weights",
        "aug_mode": "standard",
        "use_affine": False,
        "use_erasing": False,
        "mixup_prob": 0.0,
        "mixup_alpha": 0.2,
        "cutmix_prob": 0.0,
        "cutmix_alpha": 1.0,
    },
    "B": {
        "name": "Experiment B (Focal Loss - Unweighted Alpha)",
        "description": "Focal Loss (gamma=2.0, alpha=none) with standard data augmentation",
        "model_file": "resnet18_expB_focal_unweighted.pth",
        "history_file": "history_expB_focal_unweighted.json",
        "loss_type": "focal_loss",
        "focal_gamma": 2.0,
        "focal_alpha": "none",
        "aug_mode": "standard",
        "use_affine": False,
        "use_erasing": False,
        "mixup_prob": 0.0,
        "mixup_alpha": 0.2,
        "cutmix_prob": 0.0,
        "cutmix_alpha": 1.0,
    },
    "C": {
        "name": "Experiment C (Class-Weighted Focal Loss)",
        "description": "Focal Loss (gamma=2.0, alpha=class_weights) with standard data augmentation",
        "model_file": "resnet18_expC_focal_weighted.pth",
        "history_file": "history_expC_focal_weighted.json",
        "loss_type": "focal_loss",
        "focal_gamma": 2.0,
        "focal_alpha": "class_weights",
        "aug_mode": "standard",
        "use_affine": False,
        "use_erasing": False,
        "mixup_prob": 0.0,
        "mixup_alpha": 0.2,
        "cutmix_prob": 0.0,
        "cutmix_alpha": 1.0,
    },
    "D": {
        "name": "Experiment D (Advanced Augmentation)",
        "description": "Weighted CrossEntropy with conservative RandomAffine, RandomErasing, and MixUp (p=0.3)",
        "model_file": "resnet18_expD_advanced_aug.pth",
        "history_file": "history_expD_advanced_aug.json",
        "loss_type": "weighted_cross_entropy",
        "focal_gamma": 2.0,
        "focal_alpha": "class_weights",
        "aug_mode": "advanced",
        "use_affine": True,
        "use_erasing": True,
        "mixup_prob": 0.3,
        "mixup_alpha": 0.2,
        "cutmix_prob": 0.0,
        "cutmix_alpha": 1.0,
    },
    "E": {
        "name": "Experiment E (Class-Weighted Focal Loss + Advanced Augmentation)",
        "description": "Class-Weighted Focal Loss (gamma=2.0, alpha=class_weights) + Advanced Augmentation (Affine, Erasing, MixUp p=0.3)",
        "model_file": "resnet18_expE_focal_weighted_advanced_aug.pth",
        "history_file": "history_expE_focal_weighted_advanced_aug.json",
        "loss_type": "focal_loss",
        "focal_gamma": 2.0,
        "focal_alpha": "class_weights",
        "aug_mode": "advanced",
        "use_affine": True,
        "use_erasing": True,
        "mixup_prob": 0.3,
        "mixup_alpha": 0.2,
        "cutmix_prob": 0.0,
        "cutmix_alpha": 1.0,
    },
}


def set_deterministic_seeds(seed: int = RANDOM_SEED):
    """Ensure strict reproducibility across all runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_single_experiment(
    exp_id: str,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 0.0005,
    override_focal_alpha: Optional[str] = None,
) -> Path:
    """Execute training pipeline for a single experiment configuration."""
    spec = copy.deepcopy(EXPERIMENT_SPECS[exp_id])
    if override_focal_alpha is not None and exp_id == "E":
        spec["focal_alpha"] = override_focal_alpha

    print(f"\n{'='*75}")
    print(f"RUNNING: {spec['name']}")
    print(f"Description: {spec['description']}")
    print(f"Loss: {spec['loss_type']} (gamma={spec['focal_gamma']}, alpha={spec['focal_alpha']})")
    print(f"Augmentation: mode={spec['aug_mode']}, affine={spec['use_affine']}, erasing={spec['use_erasing']}, mixup_p={spec['mixup_prob']}")
    print(f"Output Checkpoint: {EXPERIMENT_OUTPUT_DIR / spec['model_file']}")
    print(f"{'='*75}\n")

    set_deterministic_seeds(RANDOM_SEED)

    t0 = time.time()
    out_model_path = train_pipeline(
        arch="resnet18",
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        output_model_name=spec["model_file"],
        output_history_name=spec["history_file"],
        unfreeze_layer4=True,
        loss_type=spec["loss_type"],
        focal_gamma=spec["focal_gamma"],
        focal_alpha=spec["focal_alpha"],
        aug_mode=spec["aug_mode"],
        use_affine=spec["use_affine"],
        use_erasing=spec["use_erasing"],
        mixup_alpha=spec["mixup_alpha"],
        mixup_prob=spec["mixup_prob"],
        cutmix_alpha=spec["cutmix_alpha"],
        cutmix_prob=spec["cutmix_prob"],
        output_dir=EXPERIMENT_OUTPUT_DIR,
        evaluate_test=False,  # Test-set protection: do not evaluate test split during training!
    )
    duration = time.time() - t0
    print(f"\n--> {spec['name']} finished in {duration:.1f}s ({duration/60:.2f} min)\n")
    return out_model_path


def evaluate_all_validation() -> Dict[str, Any]:
    """Evaluate all completed experiments on the validation split."""
    print(f"\n{'='*75}")
    print("EVALUATING ALL COMPLETED EXPERIMENTS ON VALIDATION SPLIT")
    print(f"{'='*75}\n")

    results: Dict[str, Any] = {}
    for exp_id, spec in EXPERIMENT_SPECS.items():
        model_path = EXPERIMENT_OUTPUT_DIR / spec["model_file"]
        if not model_path.is_file():
            print(f"  [SKIPPED] {spec['name']} - Checkpoint not found: {model_path.name}")
            continue

        print(f"Evaluating {spec['name']} on validation set...")
        val_res = evaluate_checkpoint(model_path, split="val", arch="resnet18")

        # Load history to get best epoch and training duration
        hist_path = EXPERIMENT_OUTPUT_DIR / spec["history_file"]
        best_epoch = None
        duration = None
        train_loss = None
        val_loss = None
        if hist_path.is_file():
            with open(hist_path, "r", encoding="utf-8") as f:
                h_data = json.load(f)
                best_epoch = h_data.get("config", {}).get("best_epoch")
                duration = h_data.get("config", {}).get("training_duration_seconds")
                history_list = h_data.get("history", [])
                if history_list and best_epoch is not None and best_epoch <= len(history_list):
                    target_rec = history_list[best_epoch - 1]
                    train_loss = target_rec.get("train_loss")
                    val_loss = target_rec.get("val_loss")

        results[exp_id] = {
            "name": spec["name"],
            "model_file": spec["model_file"],
            "best_epoch": best_epoch,
            "duration_seconds": duration,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "validation": val_res,
        }

    # Save validation summary
    summary_path = EXPERIMENT_OUTPUT_DIR / "validation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nValidation summary written to: {summary_path}")

    return results


def run_final_test_evaluation(candidate_id: str) -> Dict[str, Any]:
    """
    Perform final held-out test set evaluation for ONLY the Baseline (A)
    and the selected winning candidate.
    """
    print(f"\n{'='*75}")
    print("FINAL HELD-OUT TEST EVALUATION (PROTECTED)")
    print(f"Comparing Baseline (Experiment A) vs Selected Candidate (Experiment {candidate_id})")
    print(f"{'='*75}\n")

    test_results: Dict[str, Any] = {}

    # 1. Baseline
    base_spec = EXPERIMENT_SPECS["A"]
    base_model = EXPERIMENT_OUTPUT_DIR / base_spec["model_file"]
    print(f"Evaluating Baseline ({base_spec['name']}) on Test Split...")
    test_results["Baseline"] = {
        "exp_id": "A",
        "name": base_spec["name"],
        "metrics": evaluate_checkpoint(base_model, split="test", arch="resnet18"),
    }

    # 2. Selected Candidate
    cand_spec = EXPERIMENT_SPECS[candidate_id]
    cand_model = EXPERIMENT_OUTPUT_DIR / cand_spec["model_file"]
    print(f"Evaluating Candidate ({cand_spec['name']}) on Test Split...")
    test_results["Selected_Candidate"] = {
        "exp_id": candidate_id,
        "name": cand_spec["name"],
        "metrics": evaluate_checkpoint(cand_model, split="test", arch="resnet18"),
    }

    out_test_path = EXPERIMENT_OUTPUT_DIR / "final_test_comparison.json"
    with open(out_test_path, "w", encoding="utf-8") as f:
        json.dump(test_results, f, indent=2)
    print(f"\nFinal test comparison written to: {out_test_path}")

    return test_results


def main():
    parser = argparse.ArgumentParser(description="Phase 7.2c Controlled Experiments Runner")
    parser.add_argument(
        "--exp",
        type=str,
        default="all",
        choices=["all", "A", "B", "C", "D", "E", "eval_val", "final_test"],
        help="Experiment stage to execute (default: all)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="Number of epochs per experiment (default: 8)",
    )
    parser.add_argument(
        "--candidate",
        type=str,
        default=None,
        choices=["A", "B", "C", "D", "E"],
        help="Candidate experiment ID for final test evaluation (default: auto-selected by validation macro F1)",
    )

    args = parser.parse_args()
    EXPERIMENT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.exp in ("all", "A", "B", "C", "D", "E"):
        if args.exp in ("all", "A"):
            run_single_experiment("A", epochs=args.epochs)
        if args.exp in ("all", "B"):
            run_single_experiment("B", epochs=args.epochs)
        if args.exp in ("all", "C"):
            run_single_experiment("C", epochs=args.epochs)
        if args.exp in ("all", "D"):
            run_single_experiment("D", epochs=args.epochs)

        if args.exp in ("all", "E"):
            # Enforce user-approved class_weights configuration for Experiment E
            run_single_experiment("E", epochs=args.epochs, override_focal_alpha="class_weights")

    if args.exp in ("all", "eval_val"):
        val_summary = evaluate_all_validation()

    if args.exp in ("all", "final_test"):
        # Auto-select best candidate by Validation Macro F1 and minority recall
        val_summary_path = EXPERIMENT_OUTPUT_DIR / "validation_summary.json"
        if not val_summary_path.is_file():
            val_summary = evaluate_all_validation()
        else:
            with open(val_summary_path, "r", encoding="utf-8") as f:
                val_summary = json.load(f)

        cand_id = args.candidate
        if cand_id is None:
            # Rank candidates excluding baseline A
            candidates = {k: v for k, v in val_summary.items() if k != "A"}
            if candidates:
                # Sort primarily by macro_f1, secondarily by mel_recall + scc_recall
                def score_candidate(item):
                    m = item[1]["validation"]
                    return (m["macro_f1"], (m["mel_recall"] + m["scc_recall"]))
                best_tuple = max(candidates.items(), key=score_candidate)
                cand_id = best_tuple[0]
                print(f"\nAuto-selected winning candidate: Experiment {cand_id} ({best_tuple[1]['name']})")
            else:
                cand_id = "A"

        run_final_test_evaluation(cand_id)


if __name__ == "__main__":
    main()

