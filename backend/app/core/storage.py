from pathlib import Path
import os

# Images stay on disk; the database stores paths and filenames only.
STORAGE_ROOT = Path(
    os.getenv("DERMAI_STORAGE_ROOT", str(Path(__file__).resolve().parents[2] / "storage"))
).expanduser()
PROCESSED_DIR = STORAGE_ROOT / "processed"
ORIGINAL_DIR = STORAGE_ROOT / "original"
PROFILES_DIR = STORAGE_ROOT / "profiles"
SEGMENTATION_DIR = STORAGE_ROOT / "segmentations"
PREDICTION_DIR = STORAGE_ROOT / "predictions"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)
PROFILES_DIR.mkdir(parents=True, exist_ok=True)
SEGMENTATION_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
