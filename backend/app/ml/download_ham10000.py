"""
DermAI - Authorized Resumable Downloader for HAM10000 Dataset
Downloads the missing images from the official Harvard Dataverse archive:
- Part 1: HAM10000_images_part_1.zip (ID 3172585, 1,366,522,108 bytes, 5,000 images)
  MD5: 4639bfa73ab251610530a97c898e6e46
- Part 2: HAM10000_images_part_2.zip (ID 3172584, 1,403,566,547 bytes, 5,015 images)
  MD5: da43d6cc50f6613013be07e8986b384b

Features:
- Resumable downloading with HTTP Range headers and automatic retry.
- Pre-extraction MD5 checksum validation.
- Non-duplicating extraction into data/raw/HAM10000_images/.
- Comprehensive post-download verification across all 10,015 records.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional
import urllib.request
import zipfile

from PIL import Image
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dermai.download")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
HAM_IMAGES_DIR = RAW_DIR / "HAM10000_images"
LEGACY_IMAGES_DIR = RAW_DIR / "images"
METADATA_PATH = RAW_DIR / "HAM10000_metadata.csv"
SPLITS_DIR = DATA_DIR / "splits"
REPORTS_DIR = PROJECT_ROOT / "reports"

DATAVERSE_FILES = [
    {
        "name": "HAM10000_images_part_1.zip",
        "url": "https://dataverse.harvard.edu/api/access/datafile/3172585",
        "expected_bytes": 1366522108,
        "expected_md5": "4639bfa73ab251610530a97c898e6e46",
        "image_count": 5000,
        "first_image": "ISIC_0024306",
        "last_image": "ISIC_0029305",
    },
    {
        "name": "HAM10000_images_part_2.zip",
        "url": "https://dataverse.harvard.edu/api/access/datafile/3172584",
        "expected_bytes": 1403566547,
        "expected_md5": "da43d6cc50f6613013be07e8986b384b",
        "image_count": 5015,
        "first_image": "ISIC_0029306",
        "last_image": "ISIC_0034320",
    },
]


def compute_file_md5(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Computes MD5 hash of a file efficiently using 4MB chunks."""
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_file_resumable(
    url: str,
    dest_path: Path,
    expected_bytes: int,
    expected_md5: Optional[str] = None,
    chunk_size: int = 1024 * 1024,
    max_retries: int = 10,
) -> bool:
    """
    Downloads a file with resume support, retry logic, and MD5 checksum validation.
    """
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Check existing file
    if dest_path.exists():
        downloaded = dest_path.stat().st_size
        if downloaded == expected_bytes:
            logger.info(f"File {dest_path.name} already fully downloaded ({downloaded:,} bytes).")
            if expected_md5:
                logger.info(f"Verifying MD5 for {dest_path.name}...")
                actual_md5 = compute_file_md5(dest_path)
                if actual_md5.lower() == expected_md5.lower():
                    logger.info(f"MD5 verified successfully ({actual_md5}).")
                    return True
                else:
                    logger.warning(f"MD5 mismatch ({actual_md5} != {expected_md5}). Re-downloading from scratch.")
                    dest_path.unlink()
            else:
                return True
        elif downloaded > expected_bytes:
            logger.warning(f"File {dest_path.name} size {downloaded} > expected {expected_bytes}. Restarting.")
            dest_path.unlink()

    retry_count = 0
    while retry_count < max_retries:
        downloaded = dest_path.stat().st_size if dest_path.exists() else 0
        if downloaded == expected_bytes:
            break

        req_headers = dict(headers)
        if downloaded > 0:
            req_headers["Range"] = f"bytes={downloaded}-"
            logger.info(f"Resuming {dest_path.name} from byte {downloaded:,} of {expected_bytes:,} ({downloaded/expected_bytes*100:.1f}%)")
        else:
            logger.info(f"Starting download of {dest_path.name} ({expected_bytes:,} bytes)")

        req = urllib.request.Request(url, headers=req_headers)
        start_time = time.time()
        last_log_time = start_time
        bytes_this_session = 0

        mode = "ab" if downloaded > 0 else "wb"
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                status = resp.status
                if status not in (200, 206):
                    raise RuntimeError(f"Unexpected HTTP status {status}")

                with open(dest_path, mode) as f:
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        bytes_this_session += len(chunk)

                        now = time.time()
                        if now - last_log_time >= 10:
                            pct = (downloaded / expected_bytes) * 100
                            mb_done = downloaded / (1024 * 1024)
                            mb_total = expected_bytes / (1024 * 1024)
                            speed = (bytes_this_session / (1024 * 1024)) / (now - start_time)
                            logger.info(f"[{dest_path.name}] {pct:.1f}% ({mb_done:.1f}/{mb_total:.1f} MB) - Avg: {speed:.2f} MB/s")
                            last_log_time = now

            # If loop completed normally, check size
            if dest_path.stat().st_size == expected_bytes:
                logger.info(f"Download completed successfully: {dest_path.name} ({dest_path.stat().st_size:,} bytes)")
                break

        except Exception as e:
            retry_count += 1
            curr_size = dest_path.stat().st_size if dest_path.exists() else 0
            logger.warning(
                f"Download interrupted at {curr_size:,} bytes: {e}. "
                f"Retrying ({retry_count}/{max_retries}) in 5 seconds..."
            )
            time.sleep(5)

    final_size = dest_path.stat().st_size if dest_path.exists() else 0
    if final_size != expected_bytes:
        logger.error(f"Failed to download complete file after {max_retries} attempts: {final_size}/{expected_bytes} bytes")
        return False

    # Checksum validation
    if expected_md5:
        logger.info(f"Verifying MD5 checksum for {dest_path.name}...")
        actual_md5 = compute_file_md5(dest_path)
        if actual_md5.lower() != expected_md5.lower():
            logger.error(f"MD5 validation failed for {dest_path.name}: expected {expected_md5}, got {actual_md5}")
            return False
        logger.info(f"MD5 verified: {actual_md5} matches expected {expected_md5}!")

    return True


def extract_zip_safely(zip_path: Path, target_dir: Path, delete_zip_after: bool = True) -> int:
    """Extracts images into target_dir skipping any files that already exist."""
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    skipped = 0

    logger.info(f"Extracting {zip_path.name} into {target_dir}...")
    with zipfile.ZipFile(zip_path, "r") as z:
        for member in z.namelist():
            if not member.lower().endswith((".jpg", ".jpeg")):
                continue
            fname = Path(member).name
            dst_file = target_dir / fname
            if dst_file.exists():
                skipped += 1
                continue
            with z.open(member) as src, open(dst_file, "wb") as dst:
                shutil.copyfileobj(src, dst)
                extracted += 1

    logger.info(f"Extraction complete for {zip_path.name}: {extracted} new images extracted, {skipped} existing preserved.")
    if delete_zip_after and zip_path.exists():
        zip_path.unlink()
        logger.info(f"Removed archive {zip_path.name} to free disk space.")
    return extracted


def verify_complete_dataset() -> Dict[str, Any]:
    """
    Performs full verification of the dataset after download:
    - Verifies 10,015 images.
    - Matches against HAM10000_metadata.csv.
    - Checks for missing, duplicate, or corrupted images.
    - Checks 7 disease categories.
    - Validates train, val, and test manifest paths.
    - Validates zero lesion and image leakage.
    """
    logger.info("Executing comprehensive post-download dataset verification...")
    df = pd.read_csv(METADATA_PATH, sep=None, engine="python")
    df.columns = [c.strip() for c in df.columns]
    total_expected = len(df)
    meta_image_ids = set(df["image_id"].str.strip())

    local_images = list(HAM_IMAGES_DIR.glob("*.jpg")) + list(HAM_IMAGES_DIR.glob("*.jpeg"))
    local_image_map = {p.stem: p for p in local_images}

    present_ids = meta_image_ids.intersection(set(local_image_map.keys()))
    missing_ids = sorted(list(meta_image_ids - set(local_image_map.keys())))

    # Corruption & Hash check on all present images
    corrupted = []
    content_hashes = {}
    duplicates = []
    dimensions = {}
    color_modes = {}

    for idx, (img_id, path) in enumerate(sorted(local_image_map.items())):
        # MD5 Hash check
        try:
            h = compute_file_md5(path)
            if h in content_hashes:
                duplicates.append({"original": content_hashes[h], "duplicate": path.name})
            else:
                content_hashes[h] = path.name
        except Exception as e:
            logger.warning(f"Hash error on {path.name}: {e}")

        # PIL validation
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                dim = f"{img.width}x{img.height}"
                dimensions[dim] = dimensions.get(dim, 0) + 1
                color_modes[img.mode] = color_modes.get(img.mode, 0) + 1
        except Exception as e:
            corrupted.append({"image_id": img_id, "file": path.name, "error": str(e)})

    # Disease taxonomy check
    meta_classes = sorted(df["dx"].str.strip().unique())
    expected_classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    classes_valid = meta_classes == expected_classes

    # Manifests check
    manifest_status = {}
    for name in ["train_manifest.csv", "val_manifest.csv", "test_manifest.csv"]:
        m_path = SPLITS_DIR / name
        if m_path.exists():
            m_df = pd.read_csv(m_path)
            # Verify every image exists on disk
            missing_in_manifest = [img_id for img_id in m_df["image_id"] if img_id not in local_image_map]
            manifest_status[name] = {
                "rows": len(m_df),
                "unique_lesions": m_df["lesion_id"].nunique(),
                "all_images_exist": len(missing_in_manifest) == 0,
                "missing_count": len(missing_in_manifest),
            }
        else:
            manifest_status[name] = {"rows": 0, "exists": False}

    # Lesion leakage recheck
    train_df = pd.read_csv(SPLITS_DIR / "train_manifest.csv")
    val_df = pd.read_csv(SPLITS_DIR / "val_manifest.csv")
    test_df = pd.read_csv(SPLITS_DIR / "test_manifest.csv")

    t_les = set(train_df["lesion_id"])
    v_les = set(val_df["lesion_id"])
    te_les = set(test_df["lesion_id"])

    leakage_train_val = len(t_les.intersection(v_les))
    leakage_train_test = len(t_les.intersection(te_les))
    leakage_val_test = len(v_les.intersection(te_les))

    t_img = set(train_df["image_id"])
    v_img = set(val_df["image_id"])
    te_img = set(test_df["image_id"])

    img_overlap_tv = len(t_img.intersection(v_img))
    img_overlap_tt = len(t_img.intersection(te_img))
    img_overlap_vt = len(v_img.intersection(te_img))

    verification_summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "expected_images_count": total_expected,
        "available_images_count": len(present_ids),
        "unique_image_ids_in_metadata": df["image_id"].nunique(),
        "unique_lesions_in_metadata": df["lesion_id"].nunique(),
        "total_local_files": len(local_images),
        "missing_images_count": len(missing_ids),
        "corrupted_images_count": len(corrupted),
        "duplicate_images_count": len(duplicates),
        "is_dataset_complete": len(present_ids) == total_expected,
        "dimensions_distribution": dimensions,
        "color_modes": color_modes,
        "classes_valid": classes_valid,
        "classes": meta_classes,
        "manifest_status": manifest_status,
        "leakage_audit": {
            "train_val_lesion_leakage": leakage_train_val,
            "train_test_lesion_leakage": leakage_train_test,
            "val_test_lesion_leakage": leakage_val_test,
            "train_val_image_leakage": img_overlap_tv,
            "train_test_image_leakage": img_overlap_tt,
            "val_test_image_leakage": img_overlap_vt,
            "zero_leakage_verified": (
                leakage_train_val == 0
                and leakage_train_test == 0
                and leakage_val_test == 0
                and img_overlap_tv == 0
                and img_overlap_tt == 0
                and img_overlap_vt == 0
            ),
        },
    }

    # Save to json
    out_json = DATA_DIR / "dataset_verification.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(verification_summary, f, indent=2)
    logger.info(f"Saved dataset verification summary to {out_json}")

    return verification_summary


def execute_download_and_verify() -> Dict[str, Any]:
    """Orchestrates downloading both parts, extraction, and verification."""
    HAM_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    initial_count = len(list(HAM_IMAGES_DIR.glob("*.jpg")))
    logger.info(f"=== INITIATING HAM10000 ACQUISITION ===")
    logger.info(f"Current initial images in HAM10000_images: {initial_count}")

    download_results = []
    for item in DATAVERSE_FILES:
        zip_path = RAW_DIR / item["name"]
        logger.info(f"\n--- [Archive] {item['name']} ({item['expected_bytes']/(1024**3):.2f} GB) ---")
        logger.info(f"URL: {item['url']}")
        logger.info(f"Expected MD5: {item['expected_md5']}")

        success = download_file_resumable(
            url=item["url"],
            dest_path=zip_path,
            expected_bytes=item["expected_bytes"],
            expected_md5=item["expected_md5"],
        )

        if not success:
            logger.error(f"CRITICAL: Failed to acquire {item['name']}. Aborting extraction.")
            return {
                "status": "failed",
                "failed_archive": item["name"],
                "initial_count": initial_count,
            }

        # Safe extraction
        extracted = extract_zip_safely(zip_path, HAM_IMAGES_DIR, delete_zip_after=True)
        download_results.append({
            "name": item["name"],
            "status": "success",
            "extracted": extracted,
        })

    # Run complete verification
    verification = verify_complete_dataset()

    # Re-run dataset preparation report generator
    from backend.app.ml.dataset_pipeline import analyze_class_distribution, create_leakage_free_splits, generate_preparation_report
    dist = analyze_class_distribution()
    splits = create_leakage_free_splits()
    report_path = generate_preparation_report(verification, dist, splits)

    logger.info(f"All operations finished! Verification report updated at: {report_path}")
    return {
        "status": "success",
        "download_results": download_results,
        "verification": verification,
        "report_path": str(report_path),
    }


if __name__ == "__main__":
    execute_download_and_verify()
