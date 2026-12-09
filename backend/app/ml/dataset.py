"""
DermAI - Dataset Management and Ingestion Module
Handles HAM10000 metadata loading, class taxonomy mapping, integrity verification,
and authentic image acquisition from the ISIC Archive / Harvard Dataverse.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import urllib.request
import pandas as pd
from PIL import Image

logger = logging.getLogger("dermai.dataset")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATA_SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
REPORTS_DIR = PROJECT_ROOT / "reports"
METADATA_FILE = DATA_RAW_DIR / "HAM10000_metadata.csv"
RAW_IMAGES_DIR = DATA_RAW_DIR / "images"

# Official 7 diagnostic categories in HAM10000
CLASS_MAPPING: Dict[str, Dict[str, str]] = {
    "nv": {
        "name": "Melanocytic Nevi",
        "category": "Benign",
        "description": "Common harmless mole formed by melanocyte clusters.",
    },
    "mel": {
        "name": "Melanoma",
        "category": "Malignant",
        "description": "High-risk skin cancer arising from melanocytes requiring immediate clinical intervention.",
    },
    "bkl": {
        "name": "Benign Keratosis-like Lesions",
        "category": "Benign",
        "description": "Seborrheic keratoses, solar lentigines, and lichen-planus-like keratoses.",
    },
    "bcc": {
        "name": "Basal Cell Carcinoma",
        "category": "Malignant",
        "description": "Common slow-growing non-melanoma skin cancer.",
    },
    "akiec": {
        "name": "Actinic Keratoses & Bowen's Disease",
        "category": "Pre-cancerous",
        "description": "Sun-induced pre-cancerous scaly patches or intraepithelial carcinoma.",
    },
    "vasc": {
        "name": "Vascular Lesions",
        "category": "Benign",
        "description": "Angiomas, pyogenic granulomas, angiokeratomas, and localized hemorrhage.",
    },
    "df": {
        "name": "Dermatofibroma",
        "category": "Benign",
        "description": "Harmless fibrous skin nodule typically occurring on lower legs.",
    },
}

# Ground truth verification type mapping
DX_TYPE_MAPPING: Dict[str, str] = {
    "histo": "Histopathology (Biopsy confirmed - Gold Standard)",
    "follow_up": "Digital Dermatoscopic Follow-up (Stable over time)",
    "consensus": "Expert Dermatologist Consensus",
    "confocal": "In-vivo Confocal Microscopy",
}


def load_metadata(file_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Loads and standardizes HAM10000 metadata from CSV/TSV.
    """
    path = file_path or METADATA_FILE
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found at: {path}")

    # Read tab or comma separated file automatically
    df = pd.read_csv(path, sep=None, engine="python")

    expected_cols = {"lesion_id", "image_id", "dx", "dx_type", "age", "sex", "localization"}
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Metadata missing expected columns: {missing_cols}")

    # Standardize column types
    df["image_id"] = df["image_id"].astype(str).str.strip()
    df["lesion_id"] = df["lesion_id"].astype(str).str.strip()
    df["dx"] = df["dx"].astype(str).str.strip().str.lower()
    df["dx_type"] = df["dx_type"].astype(str).str.strip().str.lower()

    # Add enriched descriptive columns
    df["dx_name"] = df["dx"].map(lambda code: CLASS_MAPPING.get(code, {}).get("name", code))
    df["category"] = df["dx"].map(lambda code: CLASS_MAPPING.get(code, {}).get("category", "Unknown"))
    df["dx_type_desc"] = df["dx_type"].map(lambda t: DX_TYPE_MAPPING.get(t, t))

    return df


def get_metadata_summary(df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """
    Computes rigorous metadata statistics from the loaded HAM10000 records.
    """
    if df is None:
        df = load_metadata()

    total_records = len(df)
    unique_lesions = int(df["lesion_id"].nunique())
    unique_images = int(df["image_id"].nunique())
    duplicate_identifiers = total_records - unique_images
    lesions_with_multi_images = int((df["lesion_id"].value_counts() > 1).sum())

    # Class breakdown
    class_counts = df["dx"].value_counts().to_dict()
    class_proportions = (df["dx"].value_counts(normalize=True) * 100).round(2).to_dict()

    # Missing values
    missing_counts = {col: int(cnt) for col, cnt in df.isnull().sum().items() if cnt > 0}

    # Demographics
    sex_distribution = df["sex"].value_counts().to_dict()
    localization_distribution = df["localization"].value_counts().to_dict()
    age_stats = {
        "mean": float(df["age"].mean()),
        "median": float(df["age"].median()),
        "std": float(df["age"].std()),
        "min": float(df["age"].min()),
        "max": float(df["age"].max()),
        "missing_count": int(df["age"].isnull().sum()),
    }

    return {
        "dataset_name": "HAM10000",
        "total_records": total_records,
        "unique_images": unique_images,
        "unique_lesions": unique_lesions,
        "duplicate_identifiers": duplicate_identifiers,
        "lesions_with_multi_images": lesions_with_multi_images,
        "class_counts": class_counts,
        "class_proportions_pct": class_proportions,
        "missing_counts": missing_counts,
        "sex_distribution": sex_distribution,
        "localization_distribution": localization_distribution,
        "age_statistics": age_stats,
    }


def download_sample_images(
    samples_per_class: int = 10,
    output_dir: Optional[Path] = None,
    force: bool = False,
) -> List[Dict[str, Any]]:
    """
    Downloads an authentic, balanced benchmark subset of HAM10000 images directly
    from the official ISIC Archive S3 bucket for local testing and EDA.
    """
    target_dir = output_dir or RAW_IMAGES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    df = load_metadata()
    downloaded_records: List[Dict[str, Any]] = []

    # Select representative samples per class
    sample_df = pd.concat([g.head(samples_per_class) for _, g in df.groupby("dx")]).reset_index(drop=True)

    logger.info(f"Downloading {len(sample_df)} authentic images ({samples_per_class} per class) to {target_dir}")

    headers = {"User-Agent": "DermAI-Educational-Research/1.0"}

    for idx, row in sample_df.iterrows():
        image_id = row["image_id"]
        dx = row["dx"]
        dest_path = target_dir / f"{image_id}.jpg"

        # Check existing
        if dest_path.exists() and not force:
            try:
                with Image.open(dest_path) as img:
                    img.verify()
                downloaded_records.append({
                    "image_id": image_id,
                    "dx": dx,
                    "file_path": str(dest_path),
                    "size_bytes": dest_path.stat().st_size,
                    "status": "cached",
                })
                continue
            except Exception:
                logger.warning(f"Existing file {dest_path} is corrupt. Re-downloading.")

        # S3 URL for official ISIC archive images
        img_url = f"https://isic-archive.s3.amazonaws.com/images/{image_id}.jpg"
        try:
            req = urllib.request.Request(img_url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as response:
                content = response.read()

            with open(dest_path, "wb") as f:
                f.write(content)

            # Validate PIL readability
            with Image.open(dest_path) as img:
                img.verify()

            downloaded_records.append({
                "image_id": image_id,
                "dx": dx,
                "file_path": str(dest_path),
                "size_bytes": len(content),
                "status": "downloaded",
            })
            logger.info(f"[{idx+1}/{len(sample_df)}] Downloaded {image_id}.jpg ({dx}) - {len(content)} bytes")
        except Exception as e:
            logger.error(f"Failed to download {image_id} from {img_url}: {e}")
            downloaded_records.append({
                "image_id": image_id,
                "dx": dx,
                "status": f"failed: {e}",
            })

    return downloaded_records


def verify_local_images(images_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Checks the local images folder against the loaded metadata.
    """
    target_dir = images_dir or RAW_IMAGES_DIR
    if not target_dir.exists():
        return {
            "images_directory": str(target_dir),
            "directory_exists": False,
            "total_local_files": 0,
            "readable_images": 0,
            "corrupted_images": 0,
        }

    df = load_metadata()
    valid_ids = set(df["image_id"])

    local_files = list(target_dir.glob("*.jpg")) + list(target_dir.glob("*.png")) + list(target_dir.glob("*.jpeg"))
    readable = 0
    corrupt = 0
    matched_metadata = 0
    corrupt_files = []
    dimensions_list = []

    for f in local_files:
        stem = f.stem
        if stem in valid_ids:
            matched_metadata += 1
        try:
            with Image.open(f) as img:
                img.verify()
            # Open again to get size (verify invalidates img state)
            with Image.open(f) as img:
                dimensions_list.append((img.width, img.height))
            readable += 1
        except Exception:
            corrupt += 1
            corrupt_files.append(f.name)

    return {
        "images_directory": str(target_dir),
        "directory_exists": True,
        "total_local_files": len(local_files),
        "matched_metadata": matched_metadata,
        "readable_images": readable,
        "corrupted_images": corrupt,
        "corrupt_filenames": corrupt_files,
        "sample_dimensions": dimensions_list[:5] if dimensions_list else [],
    }


if __name__ == "__main__":
    print("=== DermAI Metadata Inspection ===")
    summary = get_metadata_summary()
    print(json.dumps(summary, indent=2))

    print("\n=== Downloading Sample Benchmark Subset (70 images) ===")
    records = download_sample_images(samples_per_class=10)
    print(f"Acquisition finished. Processed {len(records)} sample images.")

    print("\n=== Local Image Verification ===")
    verification = verify_local_images()
    print(json.dumps(verification, indent=2))
