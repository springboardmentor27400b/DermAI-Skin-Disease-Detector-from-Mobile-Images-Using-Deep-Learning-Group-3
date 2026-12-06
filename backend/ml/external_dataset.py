"""Isolated, provenance-preserving ingestion for explicitly approved datasets.

This module never changes the frozen Phase A/B source data or manifests. A
dataset is ingestible only when a human-reviewed config records usable terms
and an explicit source-diagnosis mapping.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

try:
    from backend.ml.provenance import EXPECTED_CLASSES
except ModuleNotFoundError:
    from ml.provenance import EXPECTED_CLASSES


def _required_text(config: dict, field: str) -> str:
    value = config.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Dataset config requires non-empty {field!r}.")
    return value.strip()


def validate_dataset_config(config: dict) -> dict:
    """Validate license/access declarations and a lossless explicit mapping."""
    if not isinstance(config, dict):
        raise ValueError("Dataset config must be an object.")
    dataset_id = _required_text(config, "dataset_id")
    source_url = _required_text(config, "source_url")
    license_name = _required_text(config, "license")
    mapping = config.get("label_mapping")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("An explicit source label_mapping is required.")
    if any(not isinstance(k, str) or not k.strip() for k in mapping):
        raise ValueError("Source diagnosis labels must be non-empty strings.")
    if any(target not in EXPECTED_CLASSES for target in mapping.values()):
        raise ValueError("Every mapped diagnosis must name one of the frozen six classes.")
    if config.get("license_verified") is not True or config.get("usage_allowed") is not True:
        raise ValueError("Dataset license and permitted use must be verified before ingestion.")
    for field in ("image_column", "label_column"):
        _required_text(config, field)
    return {
        **config,
        "dataset_id": dataset_id,
        "source_url": source_url,
        "license": license_name,
        "label_mapping": {key.strip(): value for key, value in mapping.items()},
    }


def _average_hash(image: Image.Image) -> int:
    gray = ImageOps.exif_transpose(image).convert("L").resize((8, 8), Image.Resampling.LANCZOS)
    values = list(gray.get_flattened_data())
    average = sum(values) / len(values)
    result = 0
    for value in values:
        result = (result << 1) | int(value >= average)
    return result


def _hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _baseline_fingerprints(metadata_path: Path, image_dir: Path, config: dict) -> tuple[set[str], list[tuple[str, int]], set[str]]:
    exact: set[str] = set()
    perceptual: list[tuple[str, int]] = []
    patients: set[str] = set()
    if not metadata_path.is_file():
        return exact, perceptual, patients
    patient_col = config.get("baseline_patient_column", "patient_id")
    filename_col = config.get("baseline_image_column", "img_id")
    for row in _load_csv(metadata_path):
        if row.get(patient_col):
            patients.add(row[patient_col].strip().casefold())
        filename = row.get(filename_col, "").strip()
        path = image_dir / filename
        if not filename or not path.is_file():
            continue
        try:
            raw = path.read_bytes()
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                perceptual.append((filename, _average_hash(image)))
            exact.add(hashlib.sha256(raw).hexdigest())
        except (OSError, UnidentifiedImageError, ValueError):
            continue
    return exact, perceptual, patients


def ingest_external_dataset(
    *,
    metadata_path: Path,
    image_dir: Path,
    config: dict,
    output_dir: Path,
    baseline_metadata_path: Path | None = None,
    baseline_image_dir: Path | None = None,
    near_duplicate_distance: int = 6,
) -> dict:
    """Create a new dataset version with manifests and quality/leakage reports.

    Existing outputs are never overwritten. Images remain at their source
    locations; the generated manifest records their relative source paths and
    hashes.
    """
    cfg = validate_dataset_config(config)
    metadata_path, image_dir, output_dir = map(Path, (metadata_path, image_dir, output_dir))
    if not metadata_path.is_file() or not image_dir.is_dir():
        raise FileNotFoundError("Dataset metadata or image directory is unavailable.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Dataset version output directory is not empty; choose a new version path.")
    if not 0 <= near_duplicate_distance <= 64:
        raise ValueError("near_duplicate_distance must be between 0 and 64.")
    rows = _load_csv(metadata_path)
    if not rows:
        raise ValueError("Dataset metadata contains no records.")
    image_col, label_col = cfg["image_column"], cfg["label_column"]
    patient_col = cfg.get("patient_column")
    required_columns = {image_col, label_col}
    if rows and not required_columns.issubset(rows[0]):
        raise ValueError(f"Metadata must contain configured columns: {sorted(required_columns)}")
    unknown = sorted({(r.get(label_col) or "").strip() for r in rows} - set(cfg["label_mapping"]))
    if unknown:
        raise ValueError(f"Unmapped source diagnoses prevent ingestion: {unknown}")

    baseline_exact, baseline_hashes, baseline_patients = (set(), [], set())
    if baseline_metadata_path is not None and baseline_image_dir is not None:
        baseline_exact, baseline_hashes, baseline_patients = _baseline_fingerprints(
            Path(baseline_metadata_path), Path(baseline_image_dir), cfg
        )

    manifest: list[dict] = []
    failures: list[dict] = []
    class_counts: Counter[str] = Counter()
    patient_labels: dict[str, set[str]] = defaultdict(set)
    source_hashes: dict[str, int] = {}
    source_phashes: list[tuple[int, int]] = []
    exact_duplicates: list[dict] = []
    near_duplicates: list[dict] = []
    baseline_exact_overlaps: list[dict] = []
    baseline_near_overlaps: list[dict] = []

    for row_number, row in enumerate(rows, start=2):
        filename = (row.get(image_col) or "").strip()
        source_label = (row.get(label_col) or "").strip()
        target_label = cfg["label_mapping"][source_label]
        path = image_dir / filename
        record = {
            "dataset_id": cfg["dataset_id"], "row_number": row_number,
            "image_path": filename.replace("\\", "/"),
            "source_label": source_label, "target_label": target_label,
            "patient_id": (row.get(patient_col) or "").strip() if patient_col else "",
            "valid_image": False, "sha256": "", "average_hash": "",
            "duplicate_of_row": "", "near_duplicate_rows": "",
            "overlaps_existing_exact": False, "overlaps_existing_near": False,
        }
        try:
            if not filename or Path(filename).is_absolute() or ".." in Path(filename).parts:
                raise ValueError("Image path must be a safe relative path.")
            path = (image_dir / filename).resolve()
            path.relative_to(image_dir.resolve())
            raw = path.read_bytes()
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
                phash = _average_hash(image)
                width, height = ImageOps.exif_transpose(image).size
            digest = hashlib.sha256(raw).hexdigest()
            previous_row = source_hashes.get(digest)
            matches = [n for n, value in source_phashes if _hamming_distance(phash, value) <= near_duplicate_distance]
            base_near = [name for name, value in baseline_hashes if _hamming_distance(phash, value) <= near_duplicate_distance]
            record.update({
                "valid_image": True, "sha256": digest, "average_hash": f"{phash:016x}",
                "width": width, "height": height,
                "duplicate_of_row": previous_row or "",
                "near_duplicate_rows": ";".join(map(str, matches)),
                "overlaps_existing_exact": digest in baseline_exact,
                "overlaps_existing_near": bool(base_near),
            })
            if previous_row:
                exact_duplicates.append({"row": row_number, "duplicate_of_row": previous_row, "sha256": digest})
            if matches:
                near_duplicates.append({"row": row_number, "near_duplicate_rows": matches})
            if digest in baseline_exact:
                baseline_exact_overlaps.append({"row": row_number, "sha256": digest})
            if base_near:
                baseline_near_overlaps.append({"row": row_number, "baseline_images": base_near})
            source_hashes.setdefault(digest, row_number)
            source_phashes.append((row_number, phash))
            class_counts[target_label] += 1
            if record["patient_id"]:
                patient_labels[record["patient_id"].casefold()].add(target_label)
        except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
            failures.append({"row": row_number, "image_path": filename, "reason": str(error)})
        manifest.append(record)

    conflicting_patients = sorted(patient for patient, labels in patient_labels.items() if len(labels) > 1)
    patient_overlaps = sorted(patient for patient in patient_labels if patient in baseline_patients)
    metadata_hash = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    report = {
        "dataset_id": cfg["dataset_id"], "source_url": cfg["source_url"],
        "license": cfg["license"], "usage_allowed": True,
        "metadata_sha256": metadata_hash, "source_rows": len(rows),
        "valid_images": sum(bool(item["valid_image"]) for item in manifest),
        "invalid_images": len(failures), "mapped_class_counts": dict(sorted(class_counts.items())),
        "exact_duplicates_within_source": exact_duplicates,
        "near_duplicates_within_source": near_duplicates,
        "exact_overlaps_with_existing_dataset": baseline_exact_overlaps,
        "near_overlaps_with_existing_dataset": baseline_near_overlaps,
        "patients_with_multiple_mapped_labels": conflicting_patients,
        "patient_ids_overlapping_existing_dataset": patient_overlaps,
        "near_duplicate_method": "64-bit average grayscale hash; candidate threshold configured by caller",
        "patient_level_split_check": "not_applicable; ingestion does not assign train/validation/test splits",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(manifest[0]) if manifest else [
        "dataset_id", "row_number", "image_path", "source_label", "target_label", "patient_id",
        "valid_image", "sha256", "average_hash", "duplicate_of_row", "near_duplicate_rows",
        "overlaps_existing_exact", "overlaps_existing_near",
    ]
    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)
    (output_dir / "data_quality_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "invalid_images.json").write_text(json.dumps(failures, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "dataset_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an isolated, provenance-preserving dataset version.")
    parser.add_argument("--metadata", type=Path, required=True, help="Source metadata CSV")
    parser.add_argument("--images", type=Path, required=True, help="Source image directory")
    parser.add_argument("--config", type=Path, required=True, help="Human-reviewed dataset/license/label mapping JSON")
    parser.add_argument("--output", type=Path, required=True, help="New, empty dataset-version output directory")
    parser.add_argument("--baseline-metadata", type=Path, help="Optional existing dataset metadata CSV for overlap checks")
    parser.add_argument("--baseline-images", type=Path, help="Image directory matching --baseline-metadata")
    parser.add_argument("--near-duplicate-distance", type=int, default=6)
    args = parser.parse_args(argv)
    if bool(args.baseline_metadata) != bool(args.baseline_images):
        parser.error("--baseline-metadata and --baseline-images must be supplied together")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    report = ingest_external_dataset(
        metadata_path=args.metadata,
        image_dir=args.images,
        config=config,
        output_dir=args.output,
        baseline_metadata_path=args.baseline_metadata,
        baseline_image_dir=args.baseline_images,
        near_duplicate_distance=args.near_duplicate_distance,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
