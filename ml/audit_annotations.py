"""Inspect metadata and files for lesion-localization annotations."""
import argparse
import json
import re
from pathlib import Path

import pandas as pd


ANNOTATION_TERMS = re.compile(r"mask|segment|bounding.?box|\bbbox\b|polygon|contour|lesion.?region|roi", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/combined_datasets")
    ap.add_argument("--out", default="deliverables/model_training/annotation_audit.json")
    args = ap.parse_args()
    root = Path(args.data)
    metadata_reports = []
    for path in sorted(set(root.rglob("metadata.csv")) | set(root.rglob("derm12345_supplemental.csv"))):
        frame = pd.read_csv(path, nrows=1)
        columns = [str(column) for column in frame.columns]
        matches = [column for column in columns if ANNOTATION_TERMS.search(column)]
        metadata_reports.append({"file": str(path), "columns": columns, "localization_annotation_columns": matches})
    annotation_files = []
    for path in root.rglob("*"):
        if path.is_file() and ANNOTATION_TERMS.search(path.name):
            annotation_files.append(str(path))
    found = any(row["localization_annotation_columns"] for row in metadata_reports) or bool(annotation_files)
    result = {
        "dataset_root": str(root),
        "metadata": metadata_reports,
        "localization_annotation_files": annotation_files,
        "decision": "feasible_with_current_annotations" if found else "blocked_by_missing_localization_annotations",
        "reason": ("Potential localization annotations were found and require format review." if found else
                   "Metadata contains image-level diagnoses/clinical fields but no bounding boxes, polygons, masks, or lesion-region sidecars were found."),
        "recommended_path": ("Validate annotation semantics and coordinates, then build a detector or segmenter." if found else
                             "Use the current data for image-level classification only. For lesion detection/segmentation, obtain an approved annotated dataset or collect expert masks/boxes with consent and document the protocol before training."),
        "mentor_approval_required_for_alternative_dataset": True,
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("decision", "reason", "localization_annotation_files", "mentor_approval_required_for_alternative_dataset")}, indent=2))


if __name__ == "__main__":
    main()
