"""Audit combined DermAI datasets and write tables, charts, and a sample gallery.

Usage: python ml/dataset_audit.py --data data/combined_datasets --out deliverables/dataset_audit
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset as dataset_module
from dataset import load_metadata, split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/combined_datasets")
    ap.add_argument("--out", default="deliverables/dataset_audit")
    ap.add_argument("--quality-sample", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_metadata(root, validate_images=False)
    CLASSES = dataset_module.CLASSES
    raw_files = sorted(set(root.rglob("metadata.csv")) | set(root.rglob("derm12345_supplemental.csv")))
    no_group_ids = 0
    for source_file in raw_files:
        raw = pd.read_csv(source_file, dtype=str, keep_default_na=False)
        patient_col = "study_patient_id" if "study_patient_id" in raw else "patient_id" if "patient_id" in raw else None
        if patient_col:
            no_group_ids += int(raw[patient_col].astype(str).str.strip().eq("").sum())

    # Metadata-level missingness is reported before the loader drops anything.
    raw_reports = []
    for f in raw_files:
        raw = pd.read_csv(f, dtype=str, keep_default_na=False)
        label_cols = [col for col in ("diagnostic", "diagnosis_3", "label", "sub_class") if col in raw]
        raw_reports.append({"file": str(f), "rows": len(raw),
                            "empty_cells": int((raw == "").sum().sum()),
                            "empty_by_column": {k: int(v) for k, v in (raw == "").sum().items() if v},
                            "empty_label_cells": {k: int(raw[k].astype(str).str.strip().eq("").sum()) for k in label_cols}})
    (out / "metadata_missingness.json").write_text(json.dumps(raw_reports, indent=2), encoding="utf-8")

    # Inspect every supported row's image header and exact byte hash.
    dimensions, errors, hashes = [], [], defaultdict(list)
    for row in df.itertuples():
        p = Path(row.path)
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                w, h, fmt = im.width, im.height, im.format
            dimensions.append({"dataset": row.dataset, "class_name": row.class_name,
                               "path": str(p), "width": w, "height": h, "format": fmt,
                               "bytes": p.stat().st_size})
            digest = hashlib.sha256()
            with p.open("rb") as fh:
                for block in iter(lambda: fh.read(1024 * 1024), b""):
                    digest.update(block)
            hashes[digest.hexdigest()].append(str(p))
        except (OSError, UnidentifiedImageError, ValueError) as e:
            errors.append({"path": str(p), "error": str(e)})
    corrupt_paths = {row["path"] for row in errors}
    df = df[~df.path.map(str).isin(corrupt_paths)].copy()
    tr, va, te = split(df, a.seed)
    groups = [set(x.patient_group) for x in (tr, va, te)]
    split_for_path = {str(p): name for name, frame in (("train", tr), ("validation", va), ("test", te))
                      for p in frame.path}
    assignments = []
    for part, frame in (("train", tr), ("validation", va), ("test", te)):
        source_id = frame["isic_id"].fillna(frame["img_id"])
        assignments.append(pd.DataFrame({"path": frame.path.astype(str), "source_dataset": frame.dataset,
                                         "source_image_id": source_id, "original_label": frame.original_label,
                                         "class_name": frame.class_name, "patient_group": frame.patient_group,
                                         "split": part}))
    pd.concat(assignments, ignore_index=True).to_csv(out / "split_assignments.csv", index=False)
    dim = pd.DataFrame(dimensions)
    dim.to_csv(out / "image_dimensions.csv", index=False)
    duplicates = [{"sha256": h, "paths": ps} for h, ps in hashes.items() if len(ps) > 1]
    duplicate_cross_split = [d for d in duplicates if len({split_for_path.get(p) for p in d["paths"]}) > 1]
    (out / "exact_duplicates.json").write_text(json.dumps(duplicates, indent=2), encoding="utf-8")
    (out / "duplicate_split_overlap.json").write_text(json.dumps(duplicate_cross_split, indent=2), encoding="utf-8")
    (out / "invalid_images.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")

    # Use reproducible stratified sample for the comparatively expensive visual quality check.
    sample_parts = []
    per_group = max(1, a.quality_sample // max(1, df.groupby(["dataset", "class_name"]).ngroups))
    for _, group in df.groupby(["dataset", "class_name"]):
        sample_parts.append(group.sample(min(len(group), per_group), random_state=a.seed))
    sample = pd.concat(sample_parts).sort_index()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
    from app.services.quality import assess
    quality_rows = []
    for row in sample.itertuples():
        try:
            with Image.open(row.path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                q = assess(im)
            quality_rows.append({"dataset": row.dataset, "class_name": row.class_name,
                                 "path": str(row.path), "label": q["label"],
                                 "failed": ";".join(q["failed"]), "blur": q["blur"],
                                 "brightness": q["brightness"], "contrast": q["contrast"]})
        except Exception as e:  # audit records unreadable sample files rather than stopping
            quality_rows.append({"dataset": row.dataset, "class_name": row.class_name,
                                 "path": str(row.path), "label": "error", "failed": str(e)})
    qdf = pd.DataFrame(quality_rows)
    qdf.to_csv(out / "quality_sample.csv", index=False)

    counts = df.groupby(["dataset", "class_name"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
    counts.to_csv(out / "class_counts_by_dataset.csv")
    all_counts = df.class_name.value_counts().reindex(CLASSES, fill_value=0)
    underrepresented = {c: int(n) for c, n in all_counts.items() if n < 100}
    fig, ax = plt.subplots(figsize=(9, 5))
    counts.T.plot(kind="bar", ax=ax, color=["#155e4b", "#a4c7b6"][:len(counts.columns)])
    ax.set(title="DermAI combined dataset: samples by class and source", xlabel="Class", ylabel="Images")
    ax.legend(title="Dataset", frameon=False)
    fig.tight_layout(); fig.savefig(out / "class_distribution.png", dpi=180); plt.close(fig)

    # Contact sheet: fixed random state, at most two examples per dataset/class.
    gallery = df.groupby(["dataset", "class_name"], group_keys=False).sample(
        n=1, random_state=a.seed).reset_index(drop=True)
    cols = 6
    fig, axs = plt.subplots(len(gallery), 1, figsize=(12, max(4, len(gallery) * 1.3)))
    if len(gallery) == 1: axs = [axs]
    for ax, row in zip(axs, gallery.itertuples()):
        with Image.open(row.path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((500, 170))
            ax.imshow(im)
        ax.set_title(f"{row.dataset} — {row.class_name}", loc="left", fontsize=9)
        ax.axis("off")
    fig.tight_layout(); fig.savefig(out / "sample_gallery.png", dpi=160); plt.close(fig)

    report = {
        "supported_rows": int(len(df)), "class_counts": {k: int(v) for k, v in all_counts.items()},
        "underrepresented_classes_below_100": underrepresented,
        "source_class_counts": {ds: {k: int(v) for k, v in row.items()} for ds, row in counts.iterrows()},
        "split_sizes": {"train": len(tr), "validation": len(va), "test": len(te)},
        "patient_groups_by_split": [len(g) for g in groups],
        "patient_group_overlap": {"train_validation": len(groups[0] & groups[1]),
                                  "train_test": len(groups[0] & groups[2]), "validation_test": len(groups[1] & groups[2])},
        "empty_patient_id_cells_in_raw_metadata": no_group_ids,
        "valid_images_inspected": len(dim), "invalid_images": len(errors),
        "exact_duplicate_groups": len(duplicates), "quality_sample_n": len(qdf),
        "exact_duplicate_groups_crossing_splits": len(duplicate_cross_split),
        "dimensions": {"width_min": int(dim.width.min()) if len(dim) else None,
                       "height_min": int(dim.height.min()) if len(dim) else None,
                       "width_median": float(dim.width.median()) if len(dim) else None,
                       "height_median": float(dim.height.median()) if len(dim) else None},
        "quality_sample_labels": {k: int(v) for k, v in qdf.label.value_counts().items()},
        "raw_metadata": raw_reports,
        "load_exclusions": dataset_module.LOAD_AUDIT,
        "excluded_corrupt_rows": len(corrupt_paths),
    }
    (out / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Dataset audit results", "", f"Supported labeled images: **{len(df):,}**", "",
             "| Class | Count |", "|---|---:|"]
    lines += [f"| {c} | {int(all_counts[c]):,} |" for c in CLASSES]
    lines += ["", f"Split: train {len(tr):,}, validation {len(va):,}, test {len(te):,}.",
              f"Patient-group overlap counts (train/validation, train/test, validation/test): "
              f"{len(groups[0]&groups[1])}, {len(groups[0]&groups[2])}, {len(groups[1]&groups[2])}.",
              f"Raw rows with empty patient identifiers in metadata: {no_group_ids:,}; missing IDs are isolated by image ID and cannot guarantee patient-level separation.",
              f"Load exclusions: {json.dumps(dataset_module.LOAD_AUDIT)}; corrupt rows excluded before counts and splitting: {len(corrupt_paths)}.",
              f"Underrepresented classes (<100 images total): {json.dumps(underrepresented)}.",
              f"Images header/hash inspected: {len(dim):,}; invalid images: {len(errors)}; exact duplicate groups: {len(duplicates)}; exact duplicate groups crossing splits: {len(duplicate_cross_split)}.",
              f"Heuristic quality sample size: {len(qdf)}; results are not clinical quality labels.", "",
              "See `metadata_missingness.json`, `image_dimensions.csv`, `invalid_images.json`, `exact_duplicates.json`, `duplicate_split_overlap.json`, `split_assignments.csv`, `quality_sample.csv`, `class_distribution.png`, and `sample_gallery.png`."]
    (out / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("supported_rows", "class_counts", "split_sizes", "patient_group_overlap",
                                                "empty_patient_id_cells_in_raw_metadata", "invalid_images",
                                                "exact_duplicate_groups", "exact_duplicate_groups_crossing_splits",
                                                "quality_sample_labels")}, indent=2))


if __name__ == "__main__":
    main()
