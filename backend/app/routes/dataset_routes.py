"""
DermAI - Dataset, EDA, and Media Serving Endpoints
Provides real dataset telemetry, EDA summaries, sample galleries, and safe media delivery.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.app.ml.dataset import (
    CLASS_MAPPING,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DATA_SPLITS_DIR,
    PROJECT_ROOT,
    RAW_IMAGES_DIR,
    REPORTS_DIR,
    load_metadata,
)
from backend.app.schemas import DatasetStatusResponse

logger = logging.getLogger("dermai.routes.dataset")
router = APIRouter(prefix="/api", tags=["Dataset & Media"])


@router.get("/dataset/status", response_model=DatasetStatusResponse)
def get_dataset_status():
    """
    Returns authentic live telemetry regarding dataset files, preprocessing state, and splits.
    """
    metadata_exists = (DATA_RAW_DIR / "HAM10000_metadata.csv").exists()
    total_records = 0
    if metadata_exists:
        try:
            df = load_metadata()
            total_records = len(df)
        except Exception:
            pass

    raw_images_count = len(list(RAW_IMAGES_DIR.glob("*.jpg"))) if RAW_IMAGES_DIR.exists() else 0
    processed_dir = DATA_PROCESSED_DIR / "images"
    processed_count = len(list(processed_dir.glob("*.jpg"))) if processed_dir.exists() else 0

    # Read split summary
    train_c, val_c, test_c = 0, 0, 0
    split_summary_p = DATA_SPLITS_DIR / "split_summary.json"
    if split_summary_p.exists():
        try:
            with open(split_summary_p, "r", encoding="utf-8") as f:
                s_data = json.load(f)
                train_c = s_data["image_counts"]["train"]
                val_c = s_data["image_counts"]["val"]
                test_c = s_data["image_counts"]["test"]
        except Exception:
            pass

    eda_available = (REPORTS_DIR / "eda_summary.json").exists()

    return DatasetStatusResponse(
        dataset_name="HAM10000 (Human Against Machine)",
        total_metadata_records=total_records,
        available_raw_images=raw_images_count,
        processed_images_count=processed_count,
        train_split_count=train_c,
        val_split_count=val_c,
        test_split_count=test_c,
        eda_summary_available=eda_available,
        diagnostic_classes=CLASS_MAPPING,
    )


@router.get("/dataset/eda-summary")
def get_eda_summary():
    """
    Returns the generated EDA report summary JSON.
    """
    json_path = REPORTS_DIR / "eda_summary.json"
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="EDA report has not yet been generated.")

    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/dataset/sample-gallery")
def get_sample_gallery():
    """
    Returns metadata for authentic benchmark images currently available in the raw images directory.
    """
    if not RAW_IMAGES_DIR.exists():
        return []

    df = load_metadata()
    image_dict = {row["image_id"]: row for _, row in df.iterrows()}

    files = sorted(list(RAW_IMAGES_DIR.glob("*.jpg")))
    gallery: List[Dict[str, Any]] = []

    for f in files:
        img_id = f.stem
        meta = image_dict.get(img_id)
        if meta is not None:
            dx = meta["dx"]
            gallery.append({
                "image_id": img_id,
                "lesion_id": meta["lesion_id"],
                "dx": dx,
                "dx_name": CLASS_MAPPING.get(dx, {}).get("name", dx),
                "category": CLASS_MAPPING.get(dx, {}).get("category", "Unknown"),
                "anatomical_site": meta["localization"],
                "age": meta["age"] if not pd.isna(meta["age"]) else None,
                "sex": meta["sex"],
                "raw_url": f"/api/images/sample/{img_id}",
                "processed_url": f"/api/images/processed/{img_id}",
            })

    return gallery


@router.get("/images/{image_type}/{image_id}")
def serve_image(image_type: str, image_id: str):
    """
    Secure image proxy preventing directory traversal:
    - image_type: 'sample', 'processed', or 'upload'
    """
    # Sanitize input: allow only alphanumeric and underscore/hyphen
    safe_id = "".join(c for c in image_id if c.isalnum() or c in ("_", "-", "."))
    if not safe_id:
        raise HTTPException(status_code=400, detail="Invalid image identifier.")

    if image_type == "sample":
        filename = f"{safe_id}.jpg" if not safe_id.endswith(".jpg") else safe_id
        target = RAW_IMAGES_DIR / filename
    elif image_type == "processed":
        filename = f"{safe_id}.jpg" if not safe_id.endswith(".jpg") else safe_id
        target = DATA_PROCESSED_DIR / "images" / filename
    elif image_type == "upload":
        target = PROJECT_ROOT / "data" / "uploads" / safe_id
    elif image_type == "report":
        target = REPORTS_DIR / safe_id
    else:
        raise HTTPException(status_code=400, detail="Invalid image type category.")

    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Requested image not found on server.")

    # Determine media type
    ext = target.suffix.lower()
    media_types = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
    media_type = media_types.get(ext, "application/octet-stream")

    return FileResponse(target, media_type=media_type)
