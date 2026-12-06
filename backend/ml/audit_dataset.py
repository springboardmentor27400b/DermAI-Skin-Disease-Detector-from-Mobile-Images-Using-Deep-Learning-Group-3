"""Reproducible, aggregate-only audit for the local Mendeley dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

from backend.ml.dataset import SUPPORTED_EXTENSIONS


def audit(metadata_path: Path, image_dir: Path, output_dir: Path) -> dict:
    frame = pd.read_csv(metadata_path)
    patient_by_img = {
        str(image_id).casefold(): str(patient_id)
        for image_id, patient_id in zip(frame["img_id"], frame["patient_id"])
        if pd.notna(image_id) and pd.notna(patient_id)
    }
    files = [p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    by_name = {p.name.casefold(): p for p in files}
    ids = frame["img_id"].dropna().astype(str).str.strip()
    id_keys = ids.str.casefold()
    matched = id_keys.isin(by_name)

    # Hash content in streaming chunks so duplicate detection does not load 3+ GB into memory.
    content_hashes: Counter[str] = Counter()
    hash_patients: dict[str, set[str]] = {}
    corrupt: list[str] = []
    formats: Counter[str] = Counter()
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        content_hashes[digest.hexdigest()] += 1
        if path.name.casefold() in patient_by_img:
            hash_patients.setdefault(digest.hexdigest(), set()).add(
                patient_by_img[path.name.casefold()]
            )
        try:
            with Image.open(path) as image:
                image.verify()
                formats[str(image.format)] += 1
        except Exception:
            corrupt.append(path.name)

    duplicate_id = ids[ids.duplicated(keep=False)].nunique()
    patient_id = frame.get("patient_id", pd.Series(dtype="string"))
    lesion_id = frame.get("lesion_id", pd.Series(dtype="string"))
    annotation_files = 0
    archives = list(image_dir.parent.rglob("*.zip"))
    annotation_archive_members = 0
    for archive in archives:
        try:
            with zipfile.ZipFile(archive) as zipped:
                annotation_archive_members += sum(
                    any(word in Path(name).name.casefold() for word in ("mask", "segmentation", "annotation"))
                    for name in zipped.namelist()
                )
        except (OSError, zipfile.BadZipFile):
            pass
    annotation_files = sum(
        any(word in path.name.casefold() for word in ("mask", "segmentation", "annotation"))
        for path in image_dir.parent.rglob("*")
        if path.is_file()
    )

    result = {
        "metadata_rows": len(frame),
        "metadata_columns": list(frame.columns),
        "missing_values": {str(key): int(value) for key, value in frame.isna().sum().items() if value},
        "duplicate_metadata_rows": int(frame.duplicated().sum()),
        "duplicate_image_ids": int(duplicate_id),
        "image_files": len(files),
        "matched_metadata_ids": int(matched.sum()),
        "unmatched_metadata_ids": int((~matched).sum()),
        "unreferenced_images": sum(path.name.casefold() not in set(id_keys) for path in files),
        "corrupt_images": len(corrupt),
        "corrupt_image_names": corrupt,
        "image_formats": dict(formats),
        "duplicate_content_groups": sum(count > 1 for count in content_hashes.values()),
        "duplicate_content_excess_files": sum(count - 1 for count in content_hashes.values() if count > 1),
        "duplicate_content_groups_crossing_patients": sum(
            len(patient_ids) > 1
            for digest, patient_ids in hash_patients.items()
            if content_hashes[digest] > 1
        ),
        "diagnostic_counts": {str(key): int(value) for key, value in frame["diagnostic"].fillna("<MISSING>").value_counts().sort_index().items()},
        "patient_id_missing": int(patient_id.isna().sum()),
        "patient_id_unique": int(patient_id.nunique(dropna=True)),
        "lesion_id_missing": int(lesion_id.isna().sum()),
        "lesion_id_unique": int(lesion_id.nunique(dropna=True)),
        "annotation_like_files": int(annotation_files),
        "annotation_like_zip_members": int(annotation_archive_members),
        "segmentation_ground_truth_found": bool(annotation_files or annotation_archive_members),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.Series(result["diagnostic_counts"], name="records").to_csv(output_dir / "diagnostic_counts.csv")
    pd.Series(result["missing_values"], name="missing_rows").to_csv(output_dir / "missing_values.csv")
    import matplotlib.pyplot as plt

    pd.Series(result["diagnostic_counts"]).sort_index().plot(kind="bar", rot=30)
    plt.title("Diagnostic label distribution")
    plt.xlabel("Diagnostic label")
    plt.ylabel("Metadata rows")
    plt.tight_layout()
    plt.savefig(output_dir / "diagnostic_distribution.png", dpi=150)
    plt.close()
    if result["missing_values"]:
        pd.Series(result["missing_values"]).sort_values().plot(kind="barh")
        plt.title("Metadata missing values")
        plt.xlabel("Missing rows")
        plt.tight_layout()
        plt.savefig(output_dir / "missing_values.png", dpi=150)
        plt.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=Path("dataset/metadata.csv"))
    parser.add_argument("--images", type=Path, default=Path("dataset/images"))
    parser.add_argument("--output", type=Path, default=Path("backend/eda_outputs"))
    args = parser.parse_args()
    print(json.dumps(audit(args.metadata, args.images, args.output), indent=2))


if __name__ == "__main__":
    main()
