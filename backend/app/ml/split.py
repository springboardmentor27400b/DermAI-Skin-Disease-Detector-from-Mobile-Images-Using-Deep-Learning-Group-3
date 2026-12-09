"""
DermAI - Data Splitting and Leakage Prevention Module
Implements reproducible, patient/lesion-aware train/val/test partitioning.
Guarantees that multiple images of the same lesion never cross split boundaries.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.app.ml.dataset import DATA_SPLITS_DIR, load_metadata

logger = logging.getLogger("dermai.split")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

DEFAULT_RANDOM_SEED = 42
DEFAULT_RATIOS = (0.70, 0.15, 0.15)  # Train / Val / Test


def create_grouped_splits(
    metadata_df: Optional[pd.DataFrame] = None,
    output_dir: Optional[Path] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Dict[str, Any]:
    """
    Partitions the dataset into Train, Validation, and Test subsets based on `lesion_id`.
    Guarantees:
    1. Zero leakage of lesions across splits (train_lesions ∩ val_lesions ∩ test_lesions = ∅).
    2. Stratified class distribution across the lesion-level partitions.
    3. Reproducibility using fixed random seed.
    4. Independent test set preserved without artificial balancing/duplication.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Split ratios must sum to 1.0"

    out_dir = output_dir or DATA_SPLITS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    df = metadata_df if metadata_df is not None else load_metadata()
    logger.info(f"Initiating lesion-grouped splitting for {len(df)} images across {df['lesion_id'].nunique()} lesions.")

    # 1. Group by lesion_id and determine the dominant diagnostic class for each lesion
    lesion_groups = df.groupby("lesion_id").agg({
        "dx": "first",
        "image_id": "count",
    }).rename(columns={"image_id": "image_count"}).reset_index()

    # 2. First Split: Train vs (Val + Test)
    val_test_ratio = val_ratio + test_ratio
    train_lesions, val_test_lesions = train_test_split(
        lesion_groups,
        test_size=val_test_ratio,
        random_state=random_seed,
        stratify=lesion_groups["dx"],
    )

    # 3. Second Split: Val vs Test
    test_fraction_of_remaining = test_ratio / val_test_ratio
    val_lesions, test_lesions = train_test_split(
        val_test_lesions,
        test_size=test_fraction_of_remaining,
        random_state=random_seed,
        stratify=val_test_lesions["dx"],
    )

    train_lesion_set = set(train_lesions["lesion_id"])
    val_lesion_set = set(val_lesions["lesion_id"])
    test_lesion_set = set(test_lesions["lesion_id"])

    # 4. Strict Leakage Verification Check
    inter_train_val = train_lesion_set.intersection(val_lesion_set)
    inter_train_test = train_lesion_set.intersection(test_lesion_set)
    inter_val_test = val_lesion_set.intersection(test_lesion_set)

    if inter_train_val or inter_train_test or inter_val_test:
        raise RuntimeError("Critical Data Leakage Detected: Lesions overlap between splits!")

    # 5. Map back to individual images
    train_df = df[df["lesion_id"].isin(train_lesion_set)].copy()
    val_df = df[df["lesion_id"].isin(val_lesion_set)].copy()
    test_df = df[df["lesion_id"].isin(test_lesion_set)].copy()

    # Verify image-level disjointness
    train_img_set = set(train_df["image_id"])
    val_img_set = set(val_df["image_id"])
    test_img_set = set(test_df["image_id"])

    assert len(train_img_set.intersection(val_img_set)) == 0, "Image overlap between Train and Val!"
    assert len(train_img_set.intersection(test_img_set)) == 0, "Image overlap between Train and Test!"
    assert len(val_img_set.intersection(test_img_set)) == 0, "Image overlap between Val and Test!"

    # 6. Save Manifests
    train_path = out_dir / "train_manifest.csv"
    val_path = out_dir / "val_manifest.csv"
    test_path = out_dir / "test_manifest.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    # 7. Compute Split Statistics
    summary = {
        "random_seed": random_seed,
        "planned_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "lesion_counts": {
            "train": len(train_lesion_set),
            "val": len(val_lesion_set),
            "test": len(test_lesion_set),
            "total": len(lesion_groups),
        },
        "image_counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
            "total": len(df),
        },
        "actual_image_percentages": {
            "train": round(len(train_df) / len(df) * 100, 2),
            "val": round(len(val_df) / len(df) * 100, 2),
            "test": round(len(test_df) / len(df) * 100, 2),
        },
        "class_distributions": {
            "train": train_df["dx"].value_counts().to_dict(),
            "val": val_df["dx"].value_counts().to_dict(),
            "test": test_df["dx"].value_counts().to_dict(),
        },
        "leakage_check_passed": True,
        "manifest_paths": {
            "train": str(train_path),
            "val": str(val_path),
            "test": str(test_path),
        },
    }

    summary_file = out_dir / "split_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Data splits successfully generated with 0% leakage:")
    logger.info(f" - Train images: {len(train_df)} ({summary['actual_image_percentages']['train']}%)")
    logger.info(f" - Val images:   {len(val_df)} ({summary['actual_image_percentages']['val']}%)")
    logger.info(f" - Test images:  {len(test_df)} ({summary['actual_image_percentages']['test']}%)")

    return summary


def verify_manifest_leakage(splits_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Audits existing static manifests in data/splits to guarantee 0% lesion and image leakage.
    """
    out_dir = splits_dir or DATA_SPLITS_DIR
    train_path = out_dir / "train_manifest.csv"
    val_path = out_dir / "val_manifest.csv"
    test_path = out_dir / "test_manifest.csv"

    if not (train_path.exists() and val_path.exists() and test_path.exists()):
        raise FileNotFoundError(f"One or more manifest files missing in {out_dir}")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    tr_les = set(train_df["lesion_id"])
    val_les = set(val_df["lesion_id"])
    te_les = set(test_df["lesion_id"])

    tr_img = set(train_df["image_id"])
    val_img = set(val_df["image_id"])
    te_img = set(test_df["image_id"])

    leakage_lesions = {
        "train_val": list(tr_les & val_les),
        "train_test": list(tr_les & te_les),
        "val_test": list(val_les & te_les),
    }

    leakage_images = {
        "train_val": list(tr_img & val_img),
        "train_test": list(tr_img & te_img),
        "val_test": list(val_img & te_img),
    }

    is_clean = not any(leakage_lesions.values()) and not any(leakage_images.values())

    return {
        "is_clean": is_clean,
        "train_images": len(train_df),
        "val_images": len(val_df),
        "test_images": len(test_df),
        "train_lesions": len(tr_les),
        "val_lesions": len(val_les),
        "test_lesions": len(te_les),
        "leakage_lesions": leakage_lesions,
        "leakage_images": leakage_images,
    }


if __name__ == "__main__":
    split_summary = create_grouped_splits()
    print("Data splitting complete. Summary:")
    print(json.dumps(split_summary, indent=2))
