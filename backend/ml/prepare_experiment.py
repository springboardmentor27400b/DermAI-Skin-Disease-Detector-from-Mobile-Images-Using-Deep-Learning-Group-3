"""Phase A: Isolated Experiment Data Preparation for DermAI.

This script executes Phase A only:
1. Verifies original dataset metadata and image integrity (provenance).
2. Verifies the 12 conflicting duplicate-image pairs from DERMAI_DUPLICATE_LABEL_INVESTIGATION.md.
3. Excludes both rows of all 12 conflicting pairs (24 rows total).
4. Retains the 3 same-label duplicate pairs with documentation.
5. Validates the derived dataset row count (2,274) and exact class distribution.
6. Writes isolated experiment artifacts to backend/models/experiments/<experiment_name>/:
   - exclusion_ledger.csv
   - experiment_metadata.csv
   - provenance.json
   - phase_a_validation_report.md
   - experiment_index_sha256.txt

Does NOT generate splits, train models, evaluate models, or modify any source files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any

import pandas as pd

EXPECTED_SOURCE_METADATA_SHA256 = (
    "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
)

EXPECTED_SOURCE_ROWS = 2298
EXPECTED_EXCLUDED_ROWS = 24
EXPECTED_EXCLUDED_PAIRS = 12
EXPECTED_DERIVED_ROWS = 2274

EXPECTED_DERIVED_CLASS_COUNTS = {
    "ACK": 724,
    "BCC": 834,
    "MEL": 52,
    "NEV": 243,
    "SCC": 186,
    "SEK": 235,
}

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file streaming in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_canonical_index_bytes(
    metadata_df: pd.DataFrame, img_to_hash: dict[str, str]
) -> bytes:
    """Serialize the canonical index as deterministic UTF-8 CSV with LF endings."""
    canonical_rows = []
    for _, row in metadata_df.iterrows():
        img_id = str(row["img_id"]).strip()
        canonical_rows.append(
            (
                img_id,
                str(row["diagnostic"]).strip(),
                str(row["patient_id"]).strip(),
                str(row["lesion_id"]).strip(),
                img_to_hash[img_id.casefold()],
            )
        )
    canonical_rows.sort(key=lambda row: row[0])

    buffer = io.StringIO(newline="")
    writer = csv.writer(
        buffer,
        delimiter=",",
        quotechar='"',
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\n",
    )
    writer.writerow(["img_id", "diagnostic", "patient_id", "lesion_id", "image_sha256"])
    writer.writerows(canonical_rows)
    return buffer.getvalue().encode("utf-8")


def parse_investigation_report(report_path: Path) -> list[dict[str, Any]]:
    """Parse the 12 conflicting duplicate pairs from DERMAI_DUPLICATE_LABEL_INVESTIGATION.md."""
    if not report_path.is_file():
        raise FileNotFoundError(f"Investigation report not found: {report_path}")

    text = report_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    pairs: list[dict[str, Any]] = []

    def parse_item(item_str: str) -> dict[str, str]:
        pieces = [p.strip() for p in item_str.split(";")]
        if len(pieces) < 5:
            raise ValueError(f"Malformed item entry in table: {item_str}")
        return {
            "img_id": pieces[0].strip("` "),
            "diagnostic": pieces[1].strip(),
            "patient_id": pieces[2].strip(),
            "lesion_id": pieces[3].strip(),
            "biopsed": pieces[4].strip(),
        }

    for line in lines:
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 10 and parts[1].isdigit():
            pair_id = int(parts[1])
            sha = parts[4].strip("` ")
            item_a = parse_item(parts[2])
            item_b = parse_item(parts[3])
            archive_part = parts[8] if len(parts) > 8 else ""
            existing_split = parts[9] if len(parts) > 9 else ""

            pairs.append(
                {
                    "pair_id": pair_id,
                    "image_a": item_a,
                    "image_b": item_b,
                    "sha256": sha,
                    "archive_part": archive_part,
                    "existing_split": existing_split,
                }
            )

    if len(pairs) != EXPECTED_EXCLUDED_PAIRS:
        raise ValueError(
            f"Expected {EXPECTED_EXCLUDED_PAIRS} conflicting pairs from report, but found {len(pairs)}"
        )

    pair_ids = [pair["pair_id"] for pair in pairs]
    if len(set(pair_ids)) != EXPECTED_EXCLUDED_PAIRS or set(pair_ids) != set(
        range(1, EXPECTED_EXCLUDED_PAIRS + 1)
    ):
        raise ValueError(
            f"Investigation report pair IDs must be unique and equal "
            f"1..{EXPECTED_EXCLUDED_PAIRS}; got {pair_ids}"
        )

    seen_img_ids: set[str] = set()
    for pair in pairs:
        sha = pair["sha256"]
        if not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
            raise ValueError(
                f"Pair {pair['pair_id']} has invalid SHA-256 digest: {sha!r}"
            )
        for image_key in ("image_a", "image_b"):
            img_id = pair[image_key]["img_id"]
            folded_id = img_id.casefold()
            if folded_id in seen_img_ids:
                raise ValueError(
                    f"Conflicting image ID is reused across investigation pairs: {img_id}"
                )
            seen_img_ids.add(folded_id)

    return pairs


def prepare_experiment(
    metadata_path: Path,
    image_dir: Path,
    investigation_report_path: Path,
    experiments_dir: Path,
    experiment_name: str,
    check_only: bool = False,
) -> dict[str, Any]:
    validation_results: list[dict[str, str]] = []

    if (
        not isinstance(experiment_name, str)
        or not experiment_name.strip()
        or experiment_name in {".", ".."}
        or "/" in experiment_name
        or "\\" in experiment_name
        or Path(experiment_name).is_absolute()
        or PureWindowsPath(experiment_name).is_absolute()
        or ".." in Path(experiment_name).parts
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", experiment_name) is None
    ):
        raise ValueError(f"Unsafe experiment directory name: {experiment_name!r}")
    resolved_experiments_dir = experiments_dir.resolve()
    target_experiment_dir = experiments_dir / experiment_name
    resolved_target_dir = target_experiment_dir.resolve()
    if resolved_target_dir.parent != resolved_experiments_dir:
        raise ValueError(
            f"Experiment directory must be directly inside {resolved_experiments_dir}"
        )

    def record_check(name: str, passed: bool, detail: str) -> None:
        validation_results.append(
            {
                "check": name,
                "status": "PASS" if passed else "FAIL",
                "detail": detail,
            }
        )
        if not passed:
            raise ValueError(f"Validation FAILED: {name} - {detail}")

    # 1. Verify Source Metadata File and Hash
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Source metadata file not found at {metadata_path}")

    actual_metadata_sha256 = compute_file_sha256(metadata_path)
    if actual_metadata_sha256 != EXPECTED_SOURCE_METADATA_SHA256:
        record_check(
            "Source Metadata SHA-256",
            False,
            f"Expected {EXPECTED_SOURCE_METADATA_SHA256}, got {actual_metadata_sha256}",
        )
    record_check(
        "Source Metadata SHA-256",
        True,
        f"Matches expected {EXPECTED_SOURCE_METADATA_SHA256}",
    )

    # Read original metadata without altering
    source_df = pd.read_csv(metadata_path)
    total_source_rows = len(source_df)
    record_check(
        "Source Metadata Row Count",
        total_source_rows == EXPECTED_SOURCE_ROWS,
        f"Total rows: {total_source_rows} (expected {EXPECTED_SOURCE_ROWS})",
    )

    non_null_img_ids = source_df["img_id"].dropna().astype(str).str.strip()
    record_check(
        "Source Metadata Non-null Image IDs",
        len(non_null_img_ids) == EXPECTED_SOURCE_ROWS,
        f"Non-null img_id values: {len(non_null_img_ids)} (expected {EXPECTED_SOURCE_ROWS})",
    )
    duplicate_img_ids = non_null_img_ids[non_null_img_ids.duplicated(keep=False)]
    record_check(
        "Unique Source Image IDs",
        len(non_null_img_ids) == EXPECTED_SOURCE_ROWS
        and not non_null_img_ids.eq("").any()
        and duplicate_img_ids.empty,
        f"Unique IDs: {non_null_img_ids.nunique()} (expected {EXPECTED_SOURCE_ROWS}); "
        f"duplicate rows: {len(duplicate_img_ids)}; blank IDs: {int(non_null_img_ids.eq('').sum())}",
    )
    casefolded_img_ids = non_null_img_ids.str.casefold()
    casefold_duplicates = casefolded_img_ids[casefolded_img_ids.duplicated(keep=False)]
    record_check(
        "Case-insensitively Unique Source Image IDs",
        casefold_duplicates.empty,
        f"Case-insensitive duplicate rows: {len(casefold_duplicates)}; "
        f"unique folded IDs: {casefolded_img_ids.nunique()}",
    )

    # 2. Enumerate Image Files and Match
    image_files = [
        p
        for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    total_image_files = len(image_files)

    image_map: dict[str, Path] = {}
    ambiguous_matches: list[str] = []
    for p in image_files:
        key = p.name.casefold()
        if key in image_map:
            ambiguous_matches.append(key)
        else:
            image_map[key] = p

    record_check(
        "Ambiguous Image Basename Matches",
        len(ambiguous_matches) == 0,
        f"Ambiguous matches: {len(ambiguous_matches)}",
    )

    metadata_img_ids = source_df["img_id"].dropna().astype(str).str.strip()
    matched_count = sum(img_id.casefold() in image_map for img_id in metadata_img_ids)
    unmatched_ids = [
        img_id for img_id in metadata_img_ids if img_id.casefold() not in image_map
    ]

    record_check(
        "Metadata Image ID Matching",
        matched_count == EXPECTED_SOURCE_ROWS and len(unmatched_ids) == 0,
        f"Matched: {matched_count}/{EXPECTED_SOURCE_ROWS}, Unmatched IDs: {len(unmatched_ids)}",
    )

    # 3. Parse and Verify the Investigation Report
    report_pairs = parse_investigation_report(investigation_report_path)
    record_check(
        "Investigation Report Parsing",
        len(report_pairs) == EXPECTED_EXCLUDED_PAIRS,
        f"Parsed {len(report_pairs)} conflicting pairs",
    )

    # Build metadata lookup map
    meta_by_id = {row["img_id"]: row for _, row in source_df.iterrows()}

    excluded_image_ids: list[str] = []
    exclusion_ledger_records: list[dict[str, Any]] = []

    for pair in report_pairs:
        pair_id = pair["pair_id"]
        reported_sha = pair["sha256"]
        item_a = pair["image_a"]
        item_b = pair["image_b"]

        # Validate that Image A and Image B are distinct and have conflicting labels.
        record_check(
            f"Pair {pair_id} Distinct Image IDs",
            item_a["img_id"] != item_b["img_id"],
            f"Image IDs: {item_a['img_id']} and {item_b['img_id']}",
        )
        if item_a["diagnostic"] == item_b["diagnostic"]:
            record_check(
                f"Pair {pair_id} Label Conflict",
                False,
                f"Pair {pair_id} labels are identical: {item_a['diagnostic']}",
            )
        record_check(
            f"Pair {pair_id} Report Patient Agreement",
            item_a["patient_id"] == item_b["patient_id"],
            f"Reported patient IDs: {item_a['patient_id']} and {item_b['patient_id']}",
        )

        for role, item in (("Image A", item_a), ("Image B", item_b)):
            img_id = item["img_id"]
            if img_id not in meta_by_id:
                record_check(
                    f"Pair {pair_id} {role} in Metadata",
                    False,
                    f"Image ID {img_id} not found in metadata",
                )
            row = meta_by_id[img_id]

            # Verify fields match
            if row["diagnostic"] != item["diagnostic"]:
                record_check(
                    f"Pair {pair_id} {role} Diagnostic Match",
                    False,
                    f"Metadata diagnostic {row['diagnostic']} != report {item['diagnostic']}",
                )
            if str(row["patient_id"]) != item["patient_id"]:
                record_check(
                    f"Pair {pair_id} {role} Patient Match",
                    False,
                    f"Metadata patient {row['patient_id']} != report {item['patient_id']}",
                )
            if str(row["lesion_id"]) != item["lesion_id"]:
                record_check(
                    f"Pair {pair_id} {role} Lesion Match",
                    False,
                    f"Metadata lesion {row['lesion_id']} != report {item['lesion_id']}",
                )
            if str(row["biopsed"]) != item["biopsed"]:
                record_check(
                    f"Pair {pair_id} {role} Biopsed Match",
                    False,
                    f"Metadata biopsed {row['biopsed']} != report {item['biopsed']}",
                )

            # Verify actual image file and sha256
            img_path = image_map[img_id.casefold()]
            actual_sha = compute_file_sha256(img_path)
            if actual_sha != reported_sha:
                record_check(
                    f"Pair {pair_id} {role} SHA-256 Match",
                    False,
                    f"Actual {actual_sha} != report {reported_sha}",
                )
            record_check(
                f"Pair {pair_id} {role} SHA-256 Match",
                actual_sha == reported_sha,
                f"Image {img_id} SHA-256: {actual_sha}",
            )

            excluded_image_ids.append(img_id)
            exclusion_ledger_records.append(
                {
                    "pair_id": pair_id,
                    "img_id": img_id,
                    "diagnostic": row["diagnostic"],
                    "patient_id": row["patient_id"],
                    "lesion_id": row["lesion_id"],
                    "image_sha256": actual_sha,
                    "exclusion_reason": (
                        f"Conflicting duplicate image pair {pair_id}: identical byte hash ({actual_sha}) "
                        f"with contradictory diagnostic labels ({item_a['diagnostic']} vs {item_b['diagnostic']}) "
                        f"under patient {row['patient_id']}"
                    ),
                }
            )

    record_check(
        "All 12 Pairs Independently Verified",
        True,
        "All 24 conflicting images verified against metadata, disk bytes, and investigation report",
    )

    # 4. Exclusion Policy Validation
    unique_excluded_ids = set(excluded_image_ids)
    record_check(
        "Unique Excluded Image IDs",
        len(unique_excluded_ids) == EXPECTED_EXCLUDED_ROWS
        and len(excluded_image_ids) == EXPECTED_EXCLUDED_ROWS,
        f"Unique excluded IDs: {len(unique_excluded_ids)} (expected {EXPECTED_EXCLUDED_ROWS})",
    )

    # 5. Partition Source Metadata into Excluded and Retained
    is_excluded = source_df["img_id"].isin(unique_excluded_ids)
    excluded_df = source_df[is_excluded].copy()
    derived_df = source_df[~is_excluded].copy()

    record_check(
        "Partition Completeness",
        len(excluded_df) + len(derived_df) == total_source_rows,
        f"Excluded: {len(excluded_df)}, Retained: {len(derived_df)}, Sum: {len(excluded_df) + len(derived_df)}",
    )

    record_check(
        "Partition Disjointness",
        len(set(excluded_df["img_id"]).intersection(set(derived_df["img_id"]))) == 0,
        "Retained and excluded sets have zero overlap",
    )

    record_check(
        "Derived Dataset Row Count",
        len(derived_df) == EXPECTED_DERIVED_ROWS,
        f"Derived rows: {len(derived_df)} (expected {EXPECTED_DERIVED_ROWS})",
    )

    # 6. Verify Exact Class Counts on Derived Dataset
    actual_derived_class_counts = (
        derived_df["diagnostic"].value_counts().sort_index().to_dict()
    )
    for class_name, expected_count in EXPECTED_DERIVED_CLASS_COUNTS.items():
        actual_count = actual_derived_class_counts.get(class_name, 0)
        record_check(
            f"Class Count: {class_name}",
            actual_count == expected_count,
            f"Actual: {actual_count}, Expected: {expected_count}",
        )

    # Check for any unexpected classes
    unexpected_classes = set(actual_derived_class_counts.keys()).difference(
        EXPECTED_DERIVED_CLASS_COUNTS.keys()
    )
    record_check(
        "No Unexpected Classes",
        len(unexpected_classes) == 0,
        f"Unexpected classes: {unexpected_classes if unexpected_classes else 'None'}",
    )

    # 7. Duplicate Content Hash Verification Across Whole Dataset
    # Compute image content hashes for all images
    img_to_hash = {}
    hash_to_imgs = defaultdict(list)
    for p in image_files:
        h = compute_file_sha256(p)
        img_to_hash[p.name.casefold()] = h
        hash_to_imgs[h].append(p.name)

    all_duplicate_groups = {h: imgs for h, imgs in hash_to_imgs.items() if len(imgs) > 1}
    record_check(
        "Total Duplicate Hash Groups in Dataset",
        len(all_duplicate_groups) == 15,
        f"Found {len(all_duplicate_groups)} duplicate hash groups (expected 15)",
    )

    # Inspect retained duplicate groups
    retained_hash_to_imgs = defaultdict(list)
    for img_id in derived_df["img_id"]:
        h = img_to_hash[img_id.casefold()]
        retained_hash_to_imgs[h].append(img_id)

    retained_duplicate_groups = {
        h: imgs for h, imgs in retained_hash_to_imgs.items() if len(imgs) > 1
    }
    record_check(
        "Retained Duplicate Groups (Same-Label)",
        len(retained_duplicate_groups) == 3,
        f"Retained duplicate groups: {len(retained_duplicate_groups)} (expected 3 same-label pairs)",
    )

    # Verify that the 3 retained duplicate pairs are indeed same-label
    retained_same_label_details = []
    for h, imgs in retained_duplicate_groups.items():
        rows = [meta_by_id[img] for img in imgs]
        labels = [r["diagnostic"] for r in rows]
        pats = [r["patient_id"] for r in rows]
        les = [r["lesion_id"] for r in rows]
        prefix = f"Retained Duplicate Hash {h[:8]}"
        record_check(
            f"{prefix} Exactly Two Images",
            len(imgs) == 2,
            f"Image count: {len(imgs)} (expected 2)",
        )
        record_check(
            f"{prefix} Distinct Image IDs",
            len(set(imgs)) == 2,
            f"Distinct image IDs: {len(set(imgs))} (expected 2)",
        )
        record_check(
            f"{prefix} Same Diagnostic",
            len(set(labels)) == 1,
            f"Diagnostic labels: {labels}",
        )
        record_check(
            f"{prefix} Same Patient",
            len(set(pats)) == 1,
            f"Patient IDs: {pats}",
        )
        retained_same_label_details.append(
            {
                "sha256": h,
                "images": imgs,
                "diagnostic": labels[0],
                "patient_id": pats[0],
                "lesion_ids": les,
            }
        )

    record_check(
        "Retained Duplicate Pairs Consistency",
        len(retained_same_label_details) == 3
        and all(len(item["images"]) == 2 for item in retained_same_label_details),
        f"Validated {len(retained_same_label_details)} retained pairs; each must contain exactly two images",
    )

    # 8. Check Destination Folder and Ensure Non-Overwrite
    if target_experiment_dir.exists():
        raise FileExistsError(
            f"Target experiment directory already exists: {target_experiment_dir}. "
            "Never overwrite existing experiment output."
        )

    if check_only:
        print("[CHECK-ONLY] All validations passed successfully. No files written.")
        return {
            "validation_results": validation_results,
            "total_source_rows": total_source_rows,
            "derived_rows": len(derived_df),
            "excluded_rows": len(excluded_df),
        }

    # Build beside the final directory so finalization can be an atomic rename.
    experiments_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{experiment_name}.tmp-", dir=experiments_dir)
    )
    output_dir = staging_dir

    try:
        # 9. Write exclusion_ledger.csv
        exclusion_ledger_df = pd.DataFrame(exclusion_ledger_records)
        exclusion_ledger_path = output_dir / "exclusion_ledger.csv"
        exclusion_ledger_df.to_csv(exclusion_ledger_path, index=False)

        # 10. Write experiment_metadata.csv
        # Preserve original column order and exact values
        experiment_metadata_path = output_dir / "experiment_metadata.csv"
        derived_df.to_csv(experiment_metadata_path, index=False)

        # Read back and validate the serialized metadata before using it for the index.
        staged_metadata = pd.read_csv(experiment_metadata_path)
        record_check(
            "Staged Metadata Column Order",
            staged_metadata.columns.tolist() == derived_df.columns.tolist(),
            f"Staged columns: {staged_metadata.columns.tolist()}",
        )
        record_check(
            "Staged Metadata Row Count",
            len(staged_metadata) == EXPECTED_DERIVED_ROWS,
            f"Staged rows: {len(staged_metadata)} (expected {EXPECTED_DERIVED_ROWS})",
        )

        expected_round_trip = pd.read_csv(io.StringIO(derived_df.to_csv(index=False)))
        metadata_content_error = ""
        try:
            pd.testing.assert_frame_equal(
                staged_metadata,
                expected_round_trip,
                check_dtype=False,
                check_exact=True,
                check_like=False,
            )
            metadata_content_matches = True
        except AssertionError as exc:
            metadata_content_matches = False
            metadata_content_error = str(exc).splitlines()[0]
        record_check(
            "Staged Metadata Content",
            metadata_content_matches,
            "CSV round-trip content matches source-derived rows and column order"
            if metadata_content_matches
            else metadata_content_error,
        )

        staged_class_counts = (
            staged_metadata["diagnostic"].value_counts().sort_index().to_dict()
        )
        record_check(
            "Staged Metadata Class Counts",
            staged_class_counts == EXPECTED_DERIVED_CLASS_COUNTS
            and staged_class_counts == actual_derived_class_counts,
            f"Staged class counts: {staged_class_counts}",
        )

        # Validate the serialized exclusion ledger and its relationship to retained rows.
        staged_ledger = pd.read_csv(output_dir / "exclusion_ledger.csv")
        staged_excluded_ids = staged_ledger["img_id"].astype(str).str.strip()
        record_check(
            "Staged Exclusion Ledger IDs",
            len(staged_ledger) == EXPECTED_EXCLUDED_ROWS
            and staged_excluded_ids.nunique() == EXPECTED_EXCLUDED_ROWS,
            f"Ledger rows: {len(staged_ledger)}; unique IDs: {staged_excluded_ids.nunique()} "
            f"(expected {EXPECTED_EXCLUDED_ROWS} each)",
        )
        staged_pair_ids = staged_ledger["pair_id"]
        record_check(
            "Staged Exclusion Ledger Pairs",
            staged_pair_ids.nunique() == EXPECTED_EXCLUDED_PAIRS
            and set(staged_pair_ids.tolist()) == set(range(1, EXPECTED_EXCLUDED_PAIRS + 1))
            and staged_pair_ids.value_counts().eq(2).all(),
            f"Ledger pair counts: {staged_pair_ids.value_counts().sort_index().to_dict()}",
        )
        record_check(
            "Staged Excluded IDs Absent from Metadata",
            set(staged_excluded_ids).isdisjoint(
                set(staged_metadata["img_id"].astype(str).str.strip())
            ),
            "No excluded image IDs occur in staged retained metadata",
        )

        # 11. Compute experiment_index_sha256.txt
        # Canonical index format: csv.writer comma-separated CSV, minimal quoting,
        # UTF-8 bytes, LF terminators, fixed header, and rows sorted by img_id.
        staged_canonical_bytes = build_canonical_index_bytes(staged_metadata, img_to_hash)
        experiment_index_sha256 = hashlib.sha256(staged_canonical_bytes).hexdigest()

        experiment_index_sha_path = output_dir / "experiment_index_sha256.txt"
        experiment_index_sha_path.write_text(f"{experiment_index_sha256}\n", encoding="utf-8")

        # 12. Write provenance.json
        now_iso = datetime.now(timezone.utc).isoformat()
        provenance_data = {
            "experiment_name": experiment_name,
            "phase": "Phase A - Isolated Experiment Data Preparation",
            "created_at_utc": now_iso,
            "preparation_script": "backend/ml/prepare_experiment.py",
            "scope_limitation_statement": (
                "Phase A data preparation only. No train/validation/test splits were generated. "
                "No split manifests were created. No model training, evaluation, or inference was performed."
            ),
            "source_dataset": {
                "metadata_path": str(metadata_path.as_posix()),
                "metadata_sha256": actual_metadata_sha256,
                "total_rows": total_source_rows,
                "image_files_matched": matched_count,
                "unmatched_ids": len(unmatched_ids),
                "ambiguous_matches": len(ambiguous_matches),
                "source_diagnostic_counts": source_df["diagnostic"].value_counts().sort_index().to_dict(),
            },
            "investigation_report": {
                "path": str(investigation_report_path.as_posix()),
                "parsed_conflicting_pairs": len(report_pairs),
                "verified_against_raw_bytes": True,
            },
            "exclusion_policy": {
                "policy": "Exclude both metadata rows of every conflicting duplicate pair",
                "excluded_pairs_count": EXPECTED_EXCLUDED_PAIRS,
                "excluded_rows_count": EXPECTED_EXCLUDED_ROWS,
                "unique_excluded_img_ids": sorted(list(unique_excluded_ids)),
                "reason": (
                    "Conflicting diagnostic labels for identical image byte content. Upstream provenance does "
                    "not identify which label is ground truth; neither label can be favored without introducing bias."
                ),
            },
            "derived_dataset": {
                "metadata_path": str(experiment_metadata_path.name),
                "total_rows": len(derived_df),
                "expected_rows": EXPECTED_DERIVED_ROWS,
                "actual_class_counts": actual_derived_class_counts,
                "expected_class_counts": EXPECTED_DERIVED_CLASS_COUNTS,
                "class_counts_match": actual_derived_class_counts == EXPECTED_DERIVED_CLASS_COUNTS,
                "canonical_index_sha256": experiment_index_sha256,
                "canonical_representation": (
                    "Python csv.writer CSV; comma delimiter; double-quote quotechar; "
                    "QUOTE_MINIMAL; header img_id,diagnostic,patient_id,lesion_id,image_sha256; "
                    "rows sorted by img_id ascending; LF (\\n) line terminators; UTF-8 encoded."
                ),
            },
            "retained_same_label_duplicates": {
                "count_pairs": len(retained_same_label_details),
                "pairs": retained_same_label_details,
                "decision_documentation": (
                    "Three duplicate-image pairs have identical diagnostic labels and identical patient IDs. "
                    "Because they do not provide contradictory training targets, they are retained in the derived "
                    "metadata. However, any subsequent split generation must group them to avoid cross-split data leakage."
                ),
            },
            "validation_summary": {
                "total_checks": len(validation_results),
                "all_passed": all(r["status"] == "PASS" for r in validation_results),
                "checks": validation_results,
            },
        }

        provenance_path = output_dir / "provenance.json"
        provenance_path.write_text(json.dumps(provenance_data, indent=2), encoding="utf-8")

        # 13. Write phase_a_validation_report.md
        validation_report_path = output_dir / "phase_a_validation_report.md"
        report_lines = [
            f"# Phase A Validation Report — DermAI Training Experiment",
            f"",
            f"**Experiment directory:** `backend/models/experiments/{experiment_name}`  ",
            f"**Execution date (UTC):** {now_iso}  ",
            f"**Scope:** Phase A isolated data preparation only. No splits generated, no models trained.  ",
            f"",
            f"## 1. Validation Results Summary",
            f"",
            f"| Validation Check | Status | Details |",
            f"|---|:---:|---|",
        ]
        for check in validation_results:
            report_lines.append(f"| {check['check']} | **{check['status']}** | {check['detail']} |")

        report_lines.extend(
            [
                f"",
                f"## 2. Excluded Conflicting Duplicate Pairs (12 Pairs, 24 Rows)",
                f"",
                f"Both rows of every conflicting duplicate-image pair were excluded. Neither label was favored, and no image was relabeled.",
                f"",
                f"| Pair | Image A ID | Label A | Image B ID | Label B | Patient ID | Lesion IDs (A / B) | Image SHA-256 |",
                f"|---:|---|:---:|---|:---:|:---:|:---:|---|",
            ]
        )

        for p in report_pairs:
            pid = p["pair_id"]
            sha = p["sha256"]
            ia = p["image_a"]
            ib = p["image_b"]
            report_lines.append(
                f"| {pid} | `{ia['img_id']}` | {ia['diagnostic']} | `{ib['img_id']}` | {ib['diagnostic']} | {ia['patient_id']} | {ia['lesion_id']} / {ib['lesion_id']} | `{sha}` |"
            )

        report_lines.extend(
            [
                f"",
                f"## 3. Retained Same-Label Duplicate Pairs (3 Pairs, 6 Rows)",
                f"",
                f"Three duplicate-image pairs share identical diagnostic labels and the same patient ID. They do not pose contradictory supervision targets and were therefore retained in `experiment_metadata.csv`:",
                f"",
                f"| Pair Index | Image A | Image B | Diagnostic | Patient ID | Lesion IDs | Content SHA-256 |",
                f"|---:|---|---|:---:|:---:|:---:|---|",
            ]
        )

        for idx, s in enumerate(retained_same_label_details, 1):
            report_lines.append(
                f"| {idx} | `{s['images'][0]}` | `{s['images'][1]}` | {s['diagnostic']} | {s['patient_id']} | {s['lesion_ids']} | `{s['sha256']}` |"
            )

        report_lines.extend(
            [
                f"",
                f"> [!IMPORTANT]",
                f"> While same-label duplicates do not provide contradictory labels, downstream split generation MUST use patient- and hash-based leakage grouping to ensure neither pair crosses train/validation/test boundaries.",
                f"",
                f"## 4. Class Distribution Comparison",
                f"",
                f"| Diagnostic Class | Original Count | Excluded Rows | Derived Count | Expected Derived Count | Match Status |",
                f"|---|---:|---:|---:|---:|:---:|",
            ]
        )

        orig_counts = source_df["diagnostic"].value_counts().to_dict()
        excl_counts = excluded_df["diagnostic"].value_counts().to_dict()
        for cls in ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK"):
            orig_c = orig_counts.get(cls, 0)
            excl_c = excl_counts.get(cls, 0)
            der_c = actual_derived_class_counts.get(cls, 0)
            exp_c = EXPECTED_DERIVED_CLASS_COUNTS[cls]
            status = "PASS" if der_c == exp_c else "FAIL"
            report_lines.append(
                f"| **{cls}** | {orig_c} | -{excl_c} | {der_c} | {exp_c} | **{status}** |"
            )

        report_lines.extend(
            [
                f"| **Total** | **{total_source_rows}** | **-{len(excluded_df)}** | **{len(derived_df)}** | **{EXPECTED_DERIVED_ROWS}** | **PASS** |",
                f"",
                f"## 5. Artifact Verification & Index Signature",
                f"",
                f"- **Derived metadata file:** `experiment_metadata.csv` ({len(derived_df)} rows, 26 columns preserved)",
                f"- **Exclusion ledger:** `exclusion_ledger.csv` ({len(excluded_df)} rows, 7 columns)",
                f"- **Provenance record:** `provenance.json`",
                f"- **Deterministic canonical index SHA-256:** `{experiment_index_sha256}`",
                f"",
                f"## 6. Limitations & Warnings",
                f"",
                f"1. **Exploratory nature:** Excluding 24 conflicting rows resolves target ambiguity for those specific instances, but represents a curated subset (2,274 of 2,298 original samples).",
                f"2. **Selection impact:** 11 BCC, 6 ACK, 6 SCC, and 1 NEV samples were removed. Classes MEL and SEK had zero conflicting duplicates and remain at 100% representation.",
                f"3. **Downstream requirement:** No split manifests were generated. Future phases must generate leak-safe splits using patient and content hash grouping.",
                f"4. **Original data preservation:** Original files `dataset/metadata.csv` and all images/archives remain completely unmodified.",
            ]
        )

        with validation_report_path.open("w", encoding="utf-8", newline="\n") as report_file:
            report_file.write("\n".join(report_lines) + "\n")

        # Independently validate every staged artifact before publishing the directory.
        expected_artifacts = {
            "exclusion_ledger.csv",
            "experiment_metadata.csv",
            "experiment_index_sha256.txt",
            "provenance.json",
            "phase_a_validation_report.md",
        }
        staged_entries = list(output_dir.iterdir())
        actual_artifacts = {path.name for path in staged_entries}
        if (
            actual_artifacts != expected_artifacts
            or len(staged_entries) != len(expected_artifacts)
            or any(not path.is_file() for path in staged_entries)
        ):
            raise ValueError(
                f"Staged artifact set mismatch: expected {sorted(expected_artifacts)}, "
                f"got {sorted(actual_artifacts)}"
            )

        # Re-read the final staged CSV and independently reconstruct its signature.
        final_staged_metadata = pd.read_csv(output_dir / "experiment_metadata.csv")
        if final_staged_metadata.columns.tolist() != derived_df.columns.tolist():
            raise ValueError("Final staged metadata columns/order do not match source-derived data")
        if len(final_staged_metadata) != EXPECTED_DERIVED_ROWS:
            raise ValueError(
                f"Final staged metadata row count mismatch: {len(final_staged_metadata)}"
            )
        final_class_counts = (
            final_staged_metadata["diagnostic"].value_counts().sort_index().to_dict()
        )
        if (
            final_class_counts != EXPECTED_DERIVED_CLASS_COUNTS
            or final_class_counts != actual_derived_class_counts
        ):
            raise ValueError(f"Final staged metadata class counts mismatch: {final_class_counts}")
        final_round_trip = pd.read_csv(io.StringIO(derived_df.to_csv(index=False)))
        try:
            pd.testing.assert_frame_equal(
                final_staged_metadata,
                final_round_trip,
                check_dtype=False,
                check_exact=True,
                check_like=False,
            )
        except AssertionError as exc:
            raise ValueError(f"Final staged metadata content mismatch: {exc}") from exc

        final_staged_ledger = pd.read_csv(output_dir / "exclusion_ledger.csv")
        final_excluded_ids = final_staged_ledger["img_id"].astype(str).str.strip()
        final_pair_ids = final_staged_ledger["pair_id"]
        if (
            len(final_staged_ledger) != EXPECTED_EXCLUDED_ROWS
            or final_excluded_ids.nunique() != EXPECTED_EXCLUDED_ROWS
            or final_pair_ids.nunique() != EXPECTED_EXCLUDED_PAIRS
            or set(final_pair_ids.tolist()) != set(range(1, EXPECTED_EXCLUDED_PAIRS + 1))
            or not final_pair_ids.value_counts().eq(2).all()
        ):
            raise ValueError("Final staged exclusion ledger does not contain 24 unique IDs in 12 pairs")
        if not set(final_excluded_ids).isdisjoint(
            set(final_staged_metadata["img_id"].astype(str).str.strip())
        ):
            raise ValueError("An excluded image ID occurs in final staged metadata")

        final_canonical_bytes = build_canonical_index_bytes(
            final_staged_metadata, img_to_hash
        )
        reconstructed_index = hashlib.sha256(final_canonical_bytes).hexdigest()
        staged_index = (output_dir / "experiment_index_sha256.txt").read_text(
            encoding="utf-8"
        ).strip()
        if reconstructed_index != staged_index:
            raise ValueError(
                "Final staged canonical index does not match experiment_index_sha256.txt"
            )
        staged_provenance = json.loads(
            (output_dir / "provenance.json").read_text(encoding="utf-8")
        )
        derived_provenance = staged_provenance["derived_dataset"]
        if (
            derived_provenance["total_rows"] != len(final_staged_metadata)
            or derived_provenance["expected_rows"] != EXPECTED_DERIVED_ROWS
            or derived_provenance["actual_class_counts"] != final_class_counts
            or derived_provenance["expected_class_counts"] != EXPECTED_DERIVED_CLASS_COUNTS
            or derived_provenance["class_counts_match"] is not True
        ):
            raise ValueError(
                "Provenance row counts or class counts do not match final staged metadata"
            )
        if (
            staged_provenance["source_dataset"]["total_rows"] != EXPECTED_SOURCE_ROWS
            or staged_provenance["exclusion_policy"]["excluded_rows_count"]
            != len(final_excluded_ids)
            or staged_provenance["exclusion_policy"]["excluded_pairs_count"]
            != EXPECTED_EXCLUDED_PAIRS
            or set(staged_provenance["exclusion_policy"]["unique_excluded_img_ids"])
            != set(final_excluded_ids)
        ):
            raise ValueError("Provenance source or exclusion counts do not match staged artifacts")

        summary = staged_provenance["validation_summary"]
        if (
            summary["total_checks"] != len(validation_results)
            or summary["checks"] != validation_results
            or summary["all_passed"] is not True
            or not all(result["status"] == "PASS" for result in validation_results)
        ):
            raise ValueError("Provenance validation summary does not match actual validation results")
        if (
            derived_provenance["canonical_index_sha256"] != staged_index
            or derived_provenance["canonical_index_sha256"] != reconstructed_index
        ):
            raise ValueError("Canonical index hash disagrees between staged signature and provenance")

        if target_experiment_dir.exists():
            raise FileExistsError(
                f"Target experiment directory appeared during generation: {target_experiment_dir}. "
                "Never overwrite existing experiment output."
            )
        os.rename(staging_dir, target_experiment_dir)

        return {
            "validation_results": validation_results,
            "experiment_dir": str(target_experiment_dir),
            "total_source_rows": total_source_rows,
            "derived_rows": len(derived_df),
            "excluded_rows": len(excluded_df),
            "actual_class_counts": actual_derived_class_counts,
            "experiment_index_sha256": experiment_index_sha256,
            "files_created": [
                str(target_experiment_dir / exclusion_ledger_path.name),
                str(target_experiment_dir / experiment_metadata_path.name),
                str(target_experiment_dir / provenance_path.name),
                str(target_experiment_dir / validation_report_path.name),
                str(target_experiment_dir / experiment_index_sha_path.name),
            ],
        }

    
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)



def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase A: Isolated Experiment Data Preparation for DermAI"
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=Path("dataset/metadata.csv"),
        help="Path to source metadata.csv",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("dataset/images"),
        help="Path to images directory",
    )
    parser.add_argument(
        "--investigation-report",
        type=Path,
        default=Path("DERMAI_DUPLICATE_LABEL_INVESTIGATION.md"),
        help="Path to investigation report markdown",
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=Path("backend/models/experiments"),
        help="Path to experiments directory",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="phase_a_no_conflicting_duplicates_20261113_s42",
        help="Unique experiment folder name",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run validations without writing output artifacts",
    )

    args = parser.parse_args()

    print("==================================================")
    print("DermAI — Phase A: Isolated Experiment Data Prep")
    print("==================================================")
    print(f"Source metadata: {args.metadata_path}")
    print(f"Image directory: {args.image_dir}")
    print(f"Investigation report: {args.investigation_report}")
    print(f"Experiment name: {args.experiment_name}")
    print("--------------------------------------------------")

    try:
        results = prepare_experiment(
            metadata_path=args.metadata_path,
            image_dir=args.image_dir,
            investigation_report_path=args.investigation_report,
            experiments_dir=args.experiments_dir,
            experiment_name=args.experiment_name,
            check_only=args.check_only,
        )
    except Exception as exc:
        print(f"\n[FATAL ERROR] Phase A preparation aborted: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.check_only:
        print("\nAll checks PASSED successfully (check-only mode).")
        sys.exit(0)

    print("\n[SUCCESS] Phase A data preparation completed successfully!")
    print(f"Target directory: {results['experiment_dir']}")
    print(f"Source rows: {results['total_source_rows']}")
    print(f"Excluded rows: {results['excluded_rows']} (12 pairs)")
    print(f"Derived rows: {results['derived_rows']}")
    print(f"Class counts: {results['actual_class_counts']}")
    print(f"Deterministic Index SHA-256: {results['experiment_index_sha256']}")
    print("\nCreated files:")
    for path in results["files_created"]:
        print(f"  - {path}")
    print("==================================================")


if __name__ == "__main__":
    main()
