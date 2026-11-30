"""Audit patient-group overlap and source-specific split counts before training."""
import argparse
import hashlib
import json
from pathlib import Path

import dataset


def frame_hash(frame):
    cols = [c for c in ("dataset", "original_label", "class_name", "patient_group", "isic_id", "img_id") if c in frame]
    payload = frame[cols].sort_values(cols).to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/combined_datasets")
    ap.add_argument("--out", default="deliverables/model_training/patient_split_audit.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    df = dataset.load_metadata(args.data)
    train, validation, test = dataset.split(df, args.seed)
    parts = {"train": train, "validation": validation, "test": test}
    overlap_report = {}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap_report[f"{left}_x_{right}"] = {}
        for source in sorted(df.dataset.unique()):
            a = set(parts[left].loc[parts[left].dataset == source, "patient_group"])
            b = set(parts[right].loc[parts[right].dataset == source, "patient_group"])
            overlap_report[f"{left}_x_{right}"][source] = sorted(a & b)

    expected_derm_test = set(df.loc[(df.dataset == "DERM12345") & (df.official_split == "test"), "isic_id"])
    actual_derm_test = set(test.loc[test.dataset == "DERM12345", "isic_id"])
    if expected_derm_test != actual_derm_test:
        raise RuntimeError("DERM12345 official test rows were not preserved")
    leaks = [(pair, source, ids) for pair, by_source in overlap_report.items()
             for source, ids in by_source.items() if ids]
    if leaks:
        raise RuntimeError(f"Patient-group leakage remains after splitting: {leaks}")

    result = {
        "seed": args.seed,
        "metadata_sha256": frame_hash(df),
        "split_method": {"DERM12345": "official patient split; overlapping train rows excluded from train/validation",
                         "PAD-UFES-20": "StratifiedGroupKFold by patient_group"},
        "split_audit": dataset.SPLIT_AUDIT,
        "rows_by_split_and_source": {
            part: {source: int(n) for source, n in frame.groupby("dataset").size().items()}
            for part, frame in parts.items()},
        "class_rows_by_split_and_source": {
            part: {f"{source}/{label}": int(n) for (source, label), n in frame.groupby(["dataset", "class_name"]).size().items()}
            for part, frame in parts.items()},
        "patient_group_overlaps": overlap_report,
        "derm_official_test_rows_preserved": len(expected_derm_test),
        "leakage_free": True,
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"rows_by_split_and_source": result["rows_by_split_and_source"],
                      "split_audit": result["split_audit"], "leakage_free": result["leakage_free"],
                      "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
