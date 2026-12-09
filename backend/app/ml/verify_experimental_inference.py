"""
DermAI - Experimental Checkpoint Single-Image Inference Verification
Executes isolated single-image inference benchmarks for newly trained experimental models:
- MobileNetV3-Small (exp_comparative_20261103_063710_mobilenet_v3_small_best_val.pth)
- ResNet18 (exp_comparative_20261103_063710_resnet18_best_val.pth)

Safety Guarantees:
- Zero Held-Out Test Contamination: Evaluates only verified Validation/Training samples.
- Reuses official preprocessing pipeline (process_single_image).
- Zero writes to MongoDB or production checkpoints.
- Production checkpoint SHA-256 integrity verification.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from backend.app.ml.inference import (
    CLASS_ORDER,
    DISEASE_TAXONOMY,
    load_model_from_checkpoint,
    run_single_image_inference,
)
from backend.app.ml.preprocessing import PreprocessingError

logger = logging.getLogger("dermai.verify_inference")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

MODELS_DIR = PROJECT_ROOT / "models"
EXPERIMENTS_DIR = MODELS_DIR / "experiments"
BACKUP_DIR = MODELS_DIR / "baseline_backup"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
RAW_IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "images"

# Baseline production checkpoint filenames
BASELINE_CHECKPOINTS = ["best_model.pth", "mobilenet_v3_small_derm.pth", "resnet18_derm.pth"]

# Experimental checkpoints to verify
EXPERIMENTAL_MODELS = {
    "mobilenet_v3_small": EXPERIMENTS_DIR / "exp_comparative_20261103_063710_mobilenet_v3_small_best_val.pth",
    "resnet18": EXPERIMENTS_DIR / "exp_comparative_20261103_063710_resnet18_best_val.pth",
}

# Standard non-test benchmark verification images (strictly from val and train)
DEFAULT_VERIFICATION_IMAGES = [
    "ISIC_0025843",  # Validation, nv (Melanocytic Nevus)
    "ISIC_0025767",  # Validation, bkl (Benign Keratosis)
    "ISIC_0027419",  # Training, bkl (Benign Keratosis)
    "ISIC_0027613",  # Validation, df (Dermatofibroma)
]


def compute_file_sha256(path: Path) -> str:
    """Computes SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_production_checkpoints() -> Dict[str, Any]:
    """
    Verifies that the production baseline checkpoints in models/ match their
    immutable backups in models/baseline_backup/ bit-for-bit.
    """
    report: Dict[str, Any] = {}
    all_valid = True

    for name in BASELINE_CHECKPOINTS:
        src = MODELS_DIR / name
        backup = BACKUP_DIR / name

        if not src.exists() or not backup.exists():
            report[name] = {"valid": False, "error": "file_missing"}
            all_valid = False
            continue

        src_hash = compute_file_sha256(src)
        backup_hash = compute_file_sha256(backup)
        src_size = src.stat().st_size
        backup_size = backup.stat().st_size

        matches = (src_hash == backup_hash) and (src_size == backup_size)
        if not matches:
            all_valid = False

        report[name] = {
            "valid": matches,
            "size_bytes": src_size,
            "sha256": src_hash,
        }

    return {"all_valid": all_valid, "checkpoints": report}


def check_zero_test_leakage(image_ids: List[str]) -> Dict[str, Any]:
    """
    Asserts that none of the candidate verification images are present in test_manifest.csv.
    """
    test_manifest_p = SPLITS_DIR / "test_manifest.csv"
    if not test_manifest_p.exists():
        raise FileNotFoundError(f"test_manifest.csv missing at {test_manifest_p}")

    test_df = pd.read_csv(test_manifest_p)
    test_set = set(test_df["image_id"].dropna().astype(str).unique())

    leakage_found = [img_id for img_id in image_ids if img_id in test_set]
    if leakage_found:
        raise ValueError(
            f"SAFETY VIOLATION: Held-out test image(s) detected in verification candidates: {leakage_found}"
        )

    return {
        "zero_leakage_verified": True,
        "test_manifest_total_records": len(test_df),
        "verified_non_test_count": len(image_ids),
        "evaluated_image_ids": image_ids,
    }


def run_experimental_verification(
    image_ids: Optional[List[str]] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Executes full single-image inference verification across both experimental checkpoints
    on non-test images. Returns comprehensive results dictionary.
    """
    selected_ids = image_ids or DEFAULT_VERIFICATION_IMAGES

    # 1. Enforce zero test leakage
    leakage_check = check_zero_test_leakage(selected_ids)
    logger.info(f"Verified zero test set leakage for {len(selected_ids)} candidate images.")

    # 2. Verify existence of experimental checkpoints
    for arch, ckpt_p in EXPERIMENTAL_MODELS.items():
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Experimental checkpoint missing for {arch} at: {ckpt_p}")

    # 3. Pre-load both models safely into eval() mode
    loaded_models: Dict[str, Any] = {}
    for arch, ckpt_p in EXPERIMENTAL_MODELS.items():
        model, resolved_arch = load_model_from_checkpoint(ckpt_p, arch=arch, device=device)
        loaded_models[arch] = {
            "model": model,
            "resolved_arch": resolved_arch,
            "checkpoint_path": str(ckpt_p),
        }
        logger.info(f"Loaded experimental model '{resolved_arch}' from {ckpt_p.name} (mode=eval)")

    # 4. Resolve image filepaths
    image_entries: List[Dict[str, Any]] = []
    for img_id in selected_ids:
        raw_p = RAW_IMAGES_DIR / f"{img_id}.jpg"
        if not raw_p.exists():
            raise FileNotFoundError(f"Image file not found: {raw_p}")
        image_entries.append({"image_id": img_id, "filepath": raw_p})

    # 5. Execute inference per model per image
    results_by_model: Dict[str, List[Dict[str, Any]]] = {}

    for arch, m_info in loaded_models.items():
        results_by_model[arch] = []
        model = m_info["model"]

        for entry in image_entries:
            img_id = entry["image_id"]
            img_path = entry["filepath"]

            inf_res = run_single_image_inference(
                image_input=img_path,
                model=model,
                arch=arch,
                checkpoint_path=m_info["checkpoint_path"],
                device=device,
            )

            res_record = {
                "image_id": img_id,
                "architecture": arch,
                "predicted_class": inf_res["predicted_class"],
                "predicted_name": inf_res["predicted_name"],
                "category": inf_res["category"],
                "confidence_score": inf_res["confidence_score"],
                "confidence_percentage": inf_res["confidence_percentage"],
                "top_3_predictions": inf_res["top_3_predictions"],
                "class_probabilities": inf_res["class_probabilities"],
                "probability_sum": inf_res["probability_sum"],
                "probabilities_valid": inf_res["probabilities_valid"],
                "inference_time_ms": inf_res["inference_time_ms"],
            }
            results_by_model[arch].append(res_record)

    # 6. Verify production checkpoint integrity post-inference
    post_integrity = verify_production_checkpoints()

    verification_payload = {
        "status": "success",
        "verified_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "leakage_verification": leakage_check,
        "experimental_checkpoints": {k: str(v) for k, v in EXPERIMENTAL_MODELS.items()},
        "results": results_by_model,
        "production_integrity": post_integrity,
        "disclaimer": (
            "DermAI single-image inference verification is strictly for academic research and "
            "engineering verification. These experimental checkpoints are evaluated on a benchmark "
            "subset and DO NOT claim clinical or diagnostic reliability."
        ),
    }

    return verification_payload


def print_formatted_report(report: Dict[str, Any]) -> None:
    """Pretty prints the verification findings."""
    print("\n" + "=" * 80)
    print(" DERMAI EXPERIMENTAL SINGLE-IMAGE INFERENCE VERIFICATION REPORT")
    print("=" * 80)
    print(f"Status: {report['status'].upper()}")
    print(f"Verified At: {report['verified_at']}")
    print(f"Zero Test Leakage Verified: {report['leakage_verification']['zero_leakage_verified']}")
    print(f"Images Tested: {', '.join(report['leakage_verification']['evaluated_image_ids'])}")

    for arch, records in report["results"].items():
        print("\n" + "-" * 80)
        print(f" ARCHITECTURE: {arch.upper()}")
        print(f" Checkpoint: {report['experimental_checkpoints'][arch]}")
        print("-" * 80)

        for rec in records:
            print(f"\n[Image: {rec['image_id']}]")
            print(f"  Predicted Class:   {rec['predicted_class']} ({rec['predicted_name']})")
            print(f"  Category:          {rec['category']}")
            print(f"  Confidence:        {rec['confidence_score']:.4f} ({rec['confidence_percentage']}%)")
            print(f"  Inference Time:    {rec['inference_time_ms']:.2f} ms")
            print(f"  Probability Sum:   {rec['probability_sum']:.6f} [Valid 7-Class: {rec['probabilities_valid']}]")
            print("  Top-3 Predictions:")
            for rank, p in enumerate(rec["top_3_predictions"], 1):
                print(f"    {rank}. {p['class']} ({p['name']}): {p['probability']:.4f} ({p['percentage']}%)")

    print("\n" + "=" * 80)
    print(" PRODUCTION CHECKPOINT INTEGRITY")
    print("=" * 80)
    print(f"All Baseline Checkpoints Intact: {report['production_integrity']['all_valid']}")
    for name, info in report["production_integrity"]["checkpoints"].items():
        print(f"  {name}: Valid={info['valid']} | Size={info['size_bytes']} bytes | SHA256={info['sha256'][:16]}...")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    rep = run_experimental_verification()
    print_formatted_report(rep)
