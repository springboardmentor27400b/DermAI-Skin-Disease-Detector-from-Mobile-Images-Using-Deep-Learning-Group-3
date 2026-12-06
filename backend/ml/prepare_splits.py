"""Prepare one validated, reusable Phase B split set from corrected Phase A data."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import re

import pandas as pd

from backend.ml.dataset import (
    SPLIT_NAMES,
    build_records,
    load_split_manifests,
    make_balanced_group_splits,
    summarize_split_support,
    validate_split_manifests,
)
from backend.ml.prepare_experiment import (
    build_canonical_index_bytes,
    compute_file_sha256,
)

PHASE_A_EXPERIMENT_NAME = "phase_a_no_conflicting_duplicates_20261113_s42_corrected"
PHASE_A_INDEX_SHA256 = "ac41e7f7892d50b4a1cc424c9db78dc5c07d6688fb321e130339d6b2c9ef0164"
EXPECTED_PHASE_A_ROWS = 2274
EXPECTED_CLASSES = {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
EXPECTED_CLASS_COUNTS = {
    "ACK": 724,
    "BCC": 834,
    "MEL": 52,
    "NEV": 243,
    "SCC": 186,
    "SEK": 235,
}
EXPECTED_MEL_PATIENTS = 36
ARTIFACT_NAMES = {
    "train.csv",
    "validation.csv",
    "test.csv",
    "split_manifest.json",
    "phase_b_validation_report.md",
}


def _validate_experiment_name(
    name: str, experiments_dir: Path, *, allow_existing: bool = False
) -> Path:
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or Path(name).is_absolute()
        or ".." in Path(name).parts
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) is None
    ):
        raise ValueError(f"Unsafe Phase B experiment directory name: {name!r}")
    root = experiments_dir.resolve()
    target = (experiments_dir / name).resolve()
    if target.parent != root:
        raise ValueError(f"Phase B output must be directly inside {root}")
    if target.exists() and not allow_existing:
        raise FileExistsError(f"Phase B output already exists; refusing to overwrite: {target}")
    return target


def _package_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _frame_ids(frame: pd.DataFrame) -> list[str]:
    return frame["img_id"].astype("string").str.strip().tolist()


def _validate_staged_split_summary(
    records: pd.DataFrame,
    split_dir: Path,
    actual_splits: dict,
    *,
    min_class_patients_per_split: int = 1,
    min_mel_patients_per_split: int = 3,
) -> tuple[dict[str, dict], dict[str, str]]:
    """Recompute staged split counts, fractions, and hashes from disk bytes."""
    if not isinstance(actual_splits, dict) or set(actual_splits) != set(SPLIT_NAMES):
        raise ValueError("Manifest actual_splits must contain train, validation, and test")
    staged = {}
    hashes = {}
    for name in SPLIT_NAMES:
        path = split_dir / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Staged {name}.csv is missing")
        try:
            staged[name] = pd.read_csv(path)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            raise ValueError(f"Staged {name}.csv is malformed: {exc}") from exc
        hashes[name] = compute_file_sha256(path)

    support = validate_split_manifests(
        records,
        staged,
        min_class_patients_per_split=min_class_patients_per_split,
        min_mel_patients_per_split=min_mel_patients_per_split,
    )
    total_rows = sum(item["rows"] for item in support.values())
    for name in SPLIT_NAMES:
        expected = actual_splits[name]
        if not isinstance(expected, dict):
            raise ValueError(f"Manifest actual_splits.{name} must be an object")
        actual = support[name]
        for field in ("rows", "patients", "class_counts", "class_patient_counts"):
            if expected.get(field) != actual[field]:
                raise ValueError(
                    f"Staged {name} {field} mismatch: manifest={expected.get(field)!r}, "
                    f"recomputed={actual[field]!r}"
                )
        expected_fraction = actual["rows"] / total_rows
        manifest_fraction = expected.get("row_fraction")
        if (
            not isinstance(manifest_fraction, (int, float))
            or isinstance(manifest_fraction, bool)
            or not math.isfinite(manifest_fraction)
            or not math.isclose(manifest_fraction, expected_fraction, rel_tol=0.0, abs_tol=1e-12)
        ):
            raise ValueError(
                f"Staged {name} row_fraction mismatch: manifest={manifest_fraction!r}, "
                f"recomputed={expected_fraction!r}"
            )
        if expected.get("csv_sha256") != hashes[name]:
            raise ValueError(
                f"Staged {name} csv_sha256 mismatch: manifest={expected.get('csv_sha256')!r}, "
                f"recomputed={hashes[name]}"
            )
    return support, hashes


def _write_validation_report(
    experiment_name: str,
    created_at_utc: str,
    validation_results: list[dict[str, str]],
    support: dict[str, dict],
    index_sha256: str,
    balance_score: float,
    mel_minimum: int,
    mel_rows: int,
    mel_patients: int,
) -> str:
    lines = [
        "# Phase B Split Validation Report",
        "",
        f"**Experiment:** `{experiment_name}`  ",
        f"**Created (UTC):** {created_at_utc}  ",
        f"**Phase A index SHA-256:** `{index_sha256}`  ",
        f"**Candidate balance score:** `{balance_score:.8f}`  ",
        "**Method:** Seeded GroupShuffleSplit candidate search; candidate selection minimizes normalized squared deviations in row counts, per-class row counts, and distinct patient counts. GroupShuffleSplit itself is not stratified.",
        f"**MEL support floor:** at least {mel_minimum} distinct patients per split. The Phase A input has {mel_rows} MEL rows across {mel_patients} patients. This is a feasibility floor, not evidence of reliable clinical estimates.",
        "",
        "## Split support",
        "",
        "| Split | Rows | Actual row fraction | Patients | Class | Rows | Distinct patients |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    total_rows = sum(support[name]["rows"] for name in SPLIT_NAMES)
    for split_name in SPLIT_NAMES:
        info = support[split_name]
        first = True
        for label in sorted(info["class_counts"]):
            split_cell = split_name if first else ""
            rows_cell = str(info["rows"]) if first else ""
            fraction_cell = f"{info['rows'] / total_rows:.2%}" if first else ""
            patients_cell = str(info["patients"]) if first else ""
            lines.append(
                f"| {split_cell} | {rows_cell} | {fraction_cell} | {patients_cell} | "
                f"{label} | {info['class_counts'][label]} | "
                f"{info['class_patient_counts'][label]} |"
            )
            first = False
    lines.extend(["", "## Validation results", "", "| Check | Status | Details |", "|---|:---:|---|"])
    lines.extend(
        f"| {item['check']} | **{item['status']}** | {item['detail']} |"
        for item in validation_results
    )
    lines.extend(
        [
            "",
            f"> MEL has {mel_rows} rows across {mel_patients} patients in the Phase A dataset. Even with group-aware balancing, small held-out patient counts make MEL metrics imprecise; these splits do not establish clinical performance.",
            "",
        ]
    )
    return "\n".join(lines)


def prepare_shared_splits(
    *,
    phase_a_dir: Path,
    image_dir: Path,
    source_metadata_path: Path,
    experiments_dir: Path,
    experiment_name: str,
    seed: int = 42,
    test_fraction: float = 0.15,
    validation_fraction: float = 0.15,
    test_candidates: int = 96,
    validation_candidates: int = 32,
    min_class_patients_per_split: int = 1,
    min_mel_patients_per_split: int = 3,
    expected_index_sha256: str = PHASE_A_INDEX_SHA256,
    expected_rows: int = EXPECTED_PHASE_A_ROWS,
    expected_classes: set[str] = EXPECTED_CLASSES,
    expected_class_counts: dict[str, int] = EXPECTED_CLASS_COUNTS,
    expected_mel_patients: int = EXPECTED_MEL_PATIENTS,
    expected_source_rows: int = 2298,
    check_only: bool = False,
) -> dict:
    """Validate Phase A inputs, select grouped splits, and publish atomically."""
    target_dir = _validate_experiment_name(
        experiment_name, experiments_dir, allow_existing=check_only
    )
    phase_a_dir = phase_a_dir.resolve()
    metadata_path = phase_a_dir / "experiment_metadata.csv"
    provenance_path = phase_a_dir / "provenance.json"
    ledger_path = phase_a_dir / "exclusion_ledger.csv"
    signature_path = phase_a_dir / "experiment_index_sha256.txt"
    if not all(path.is_file() for path in (metadata_path, provenance_path, ledger_path, signature_path)):
        raise FileNotFoundError(f"Corrected Phase A artifacts are incomplete in {phase_a_dir}")

    checks: list[dict[str, str]] = []

    def record_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})
        if not passed:
            raise ValueError(f"Validation FAILED: {name} - {detail}")

    phase_a_provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    phase_a_signature = signature_path.read_text(encoding="utf-8").strip()
    record_check(
        "Phase A Identity and Canonical Index",
        phase_a_provenance.get("experiment_name") == PHASE_A_EXPERIMENT_NAME
        and phase_a_provenance.get("derived_dataset", {}).get("canonical_index_sha256")
        == expected_index_sha256
        and phase_a_signature == expected_index_sha256,
        f"Phase A name={phase_a_provenance.get('experiment_name')}; index={phase_a_signature}",
    )
    record_check(
        "Phase A Provenance Validation Summary",
        phase_a_provenance.get("validation_summary", {}).get("all_passed") is True,
        "Corrected Phase A provenance reports all checks passed",
    )

    source_info = phase_a_provenance["source_dataset"]
    source_path = source_metadata_path.resolve()
    recorded_source_path = Path(source_info["metadata_path"])
    if not recorded_source_path.is_absolute():
        recorded_source_path = (Path.cwd() / recorded_source_path).resolve()
    else:
        recorded_source_path = recorded_source_path.resolve()
    source_hash = compute_file_sha256(source_path)
    record_check(
        "Phase A Source Metadata Provenance",
        source_path == recorded_source_path
        and source_hash == source_info.get("metadata_sha256")
        and source_info.get("total_rows") == expected_source_rows,
        f"Source metadata SHA-256: {source_hash}; rows: {source_info.get('total_rows')}",
    )

    metadata = pd.read_csv(metadata_path)
    ids = metadata["img_id"].astype("string").str.strip()
    folded_ids = ids.str.casefold()
    record_check(
        "Phase A Metadata Row Count and IDs",
        len(metadata) == expected_rows
        and not ids.isna().any()
        and not ids.eq("").any()
        and not folded_ids.duplicated().any(),
        f"Rows={len(metadata)}; unique non-null casefolded IDs={folded_ids.nunique()}",
    )
    metadata_classes = set(metadata["diagnostic"].astype(str).str.strip())
    metadata_class_counts = {
        str(label): int(count)
        for label, count in metadata["diagnostic"].astype(str).str.strip().value_counts().items()
    }
    record_check(
        "Phase A Expected Classes and Counts",
        metadata_classes == expected_classes
        and metadata_class_counts == expected_class_counts
        and phase_a_provenance["derived_dataset"]["actual_class_counts"]
        == metadata_class_counts
        and phase_a_provenance["derived_dataset"]["expected_class_counts"]
        == expected_class_counts
        and phase_a_provenance["derived_dataset"]["total_rows"] == expected_rows
        and phase_a_provenance["derived_dataset"]["expected_rows"] == expected_rows,
        f"Classes={sorted(metadata_classes)}; counts={metadata_class_counts}",
    )

    phase_a_ledger = pd.read_csv(ledger_path)
    excluded_id_series = phase_a_ledger["img_id"].astype(str).str.strip()
    excluded_ids = set(excluded_id_series)
    ledger_pair_counts = phase_a_ledger["pair_id"].value_counts()
    provenance_excluded_ids = set(
        phase_a_provenance["exclusion_policy"]["unique_excluded_img_ids"]
    )
    record_check(
        "Phase A Excluded IDs Absent",
        len(phase_a_ledger) == 24
        and excluded_id_series.nunique() == 24
        and len(ledger_pair_counts) == 12
        and ledger_pair_counts.eq(2).all()
        and len(excluded_ids) == 24
        and excluded_ids == provenance_excluded_ids
        and excluded_ids.isdisjoint(set(ids.tolist())),
        f"Ledger IDs={len(excluded_ids)}; retained overlap={len(excluded_ids & set(ids.tolist()))}",
    )

    records = build_records(metadata_path, image_dir)
    records = records.sort_values("img_id", kind="mergesort").reset_index(drop=True)
    record_check(
        "Image Match and Decode Completeness",
        len(records) == expected_rows
        and records.attrs.get("invalid_sample_count") == 0
        and set(records["img_id"].astype(str)) == set(ids.tolist()),
        f"Readable matched images={len(records)}; invalid={records.attrs.get('invalid_sample_count')}",
    )
    if "lesion_id" not in records.columns:
        raise ValueError("Corrected Phase A metadata must include lesion_id for canonical indexing")
    img_to_hash = dict(
        zip(records["img_id"].astype(str).str.casefold(), records["image_content_hash"].astype(str))
    )
    canonical_hash = hashlib.sha256(build_canonical_index_bytes(records, img_to_hash)).hexdigest()
    record_check(
        "Phase A Canonical Index Recomputed from Images",
        canonical_hash == expected_index_sha256,
        f"Recomputed canonical index SHA-256: {canonical_hash}",
    )
    mel_patients = int(
        records.loc[records["diagnostic"].astype(str) == "MEL", "patient_id"].nunique()
    )
    mel_rows = int((records["diagnostic"].astype(str) == "MEL").sum())
    record_check(
        "MEL Source Patient Support",
        mel_patients == expected_mel_patients,
        f"MEL rows={metadata_class_counts.get('MEL', 0)}; distinct patients={mel_patients}",
    )

    splits, balance_score = make_balanced_group_splits(
        records,
        seed=seed,
        test_fraction=test_fraction,
        validation_fraction=validation_fraction,
        test_candidates=test_candidates,
        validation_candidates=validation_candidates,
        min_class_patients_per_split=min_class_patients_per_split,
        min_mel_patients_per_split=min_mel_patients_per_split,
    )
    support = validate_split_manifests(
        records,
        splits,
        min_class_patients_per_split=min_class_patients_per_split,
        min_mel_patients_per_split=min_mel_patients_per_split,
    )
    record_check(
        "Split ID Coverage and Group Leakage",
        True,
        f"All {len(records)} IDs partition exactly once; patient IDs, image hashes, and connected components are disjoint",
    )
    record_check(
        "Class and MEL Patient Support",
        all(
            all(counts["class_counts"].get(label, 0) > 0 for label in expected_classes)
            and all(
                counts["class_patient_counts"].get(label, 0)
                >= (min_mel_patients_per_split if label == "MEL" else min_class_patients_per_split)
                for label in expected_classes
            )
            for counts in support.values()
        ),
        f"Per-split MEL patients: "
        f"{[support[name]['class_patient_counts'].get('MEL', 0) for name in SPLIT_NAMES]}; "
        f"minimum={min_mel_patients_per_split}",
    )

    repeat_splits, repeat_score = make_balanced_group_splits(
        records,
        seed=seed,
        test_fraction=test_fraction,
        validation_fraction=validation_fraction,
        test_candidates=test_candidates,
        validation_candidates=validation_candidates,
        min_class_patients_per_split=min_class_patients_per_split,
        min_mel_patients_per_split=min_mel_patients_per_split,
    )
    deterministic = all(
        _frame_ids(splits[name]) == _frame_ids(repeat_splits[name])
        for name in SPLIT_NAMES
    ) and balance_score == repeat_score
    record_check(
        "Fixed-Seed Reproducibility",
        deterministic,
        f"Repeated assignment identical for seed {seed}; balance score={balance_score:.8f}",
    )

    if check_only:
        return {
            "validation_results": checks,
            "support": support,
            "balance_score": balance_score,
            "canonical_index_sha256": canonical_hash,
        }

    experiments_dir.mkdir(parents=True, exist_ok=True)
    if target_dir.exists():
        raise FileExistsError(f"Phase B output appeared during preparation: {target_dir}")
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{experiment_name}.tmp-", dir=experiments_dir)
    )
    try:
        split_paths = {}
        for name in SPLIT_NAMES:
            part = splits[name].sort_values("img_id", kind="mergesort")
            columns = ["img_id", "image_path", "diagnostic", "patient_id"]
            if "lesion_id" in part.columns:
                columns.append("lesion_id")
            path = staging_dir / f"{name}.csv"
            part[columns].to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
            split_paths[name] = path

        # Read the staged files back and independently repeat split validation.
        staged_splits = {
            name: pd.read_csv(staging_dir / f"{name}.csv") for name in SPLIT_NAMES
        }
        staged_support = validate_split_manifests(
            records,
            staged_splits,
            min_class_patients_per_split=min_class_patients_per_split,
            min_mel_patients_per_split=min_mel_patients_per_split,
        )
        record_check(
            "Staged CSV Readback and Split Validation",
            all(_frame_ids(staged_splits[name]) == _frame_ids(splits[name]) for name in SPLIT_NAMES)
            and staged_support == support,
            "Staged CSV rows, coverage, grouping, hashes, and support match the selected assignment",
        )
        split_hashes = {name: compute_file_sha256(path) for name, path in split_paths.items()}
        record_check(
            "Staged CSV SHA-256 Recorded",
            all(len(digest) == 64 for digest in split_hashes.values()),
            f"SHA-256 recorded for {len(split_hashes)} split CSV files",
        )

        now_iso = datetime.now(timezone.utc).isoformat()
        manifest = {
            "experiment_name": experiment_name,
            "phase": "Phase B - Shared Patient-Grouped Splits",
            "phase_a": {
                "experiment_name": phase_a_provenance["experiment_name"],
                "provenance_path": str((phase_a_dir / "provenance.json").as_posix()),
                "metadata_path": str((phase_a_dir / "experiment_metadata.csv").as_posix()),
                "canonical_index_sha256": canonical_hash,
                "source_metadata_sha256": source_hash,
                "exclusion_ledger_sha256": compute_file_sha256(ledger_path),
            },
            "seed": seed,
            "requested_fractions": {
                "train": 1.0 - test_fraction - validation_fraction,
                "validation": validation_fraction,
                "test": test_fraction,
            },
            "balancing": {
                "algorithm": "Seeded GroupShuffleSplit candidate search; GroupShuffleSplit is not stratified",
                "objective": "Minimize normalized squared deviations in total rows, per-class row counts, and per-class distinct-patient counts",
                "test_candidates": test_candidates,
                "validation_candidates_per_test_candidate": validation_candidates,
                "selected_balance_score": balance_score,
            },
            "grouping_method": "Connected components joining records that share patient_id or raw-image SHA-256; transitive closure is kept within one split",
            "support_rules": {
                "minimum_class_patients_per_split": min_class_patients_per_split,
                "minimum_mel_patients_per_split": min_mel_patients_per_split,
                "mel_rows": mel_rows,
                "mel_patients": mel_patients,
                "mel_limitation": "Small MEL patient support limits precision; support floors do not imply reliable clinical estimates.",
            },
            "actual_splits": {
                name: {
                    **staged_support[name],
                    "row_fraction": staged_support[name]["rows"] / len(records),
                    "csv_sha256": split_hashes[name],
                }
                for name in SPLIT_NAMES
            },
            "class_mapping": {
                label: index for index, label in enumerate(sorted(expected_classes))
            },
            "software_versions": {
                "python": sys.version.split()[0],
                "pandas": _package_version("pandas"),
                "numpy": _package_version("numpy"),
                "scikit_learn": _package_version("scikit-learn"),
                "Pillow": _package_version("Pillow"),
            },
            "validation_summary": {
                "total_checks": len(checks),
                "all_passed": all(check["status"] == "PASS" for check in checks),
                "checks": checks,
            },
        }
        manifest_path = staging_dir / "split_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        report_path = staging_dir / "phase_b_validation_report.md"
        report = _write_validation_report(
            experiment_name,
            now_iso,
            checks,
            staged_support,
            canonical_hash,
            balance_score,
            min_mel_patients_per_split,
            mel_rows,
            mel_patients,
        )
        with report_path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(report)

        # Final pre-publication verification uses the staged files, not in-memory bytes.
        entries = list(staging_dir.iterdir())
        if (
            {path.name for path in entries} != ARTIFACT_NAMES
            or len(entries) != len(ARTIFACT_NAMES)
            or any(not path.is_file() for path in entries)
        ):
            raise ValueError("Staged Phase B output does not contain exactly the five expected files")
        final_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        final_support, final_hashes = _validate_staged_split_summary(
            records,
            staging_dir,
            final_manifest.get("actual_splits"),
            min_class_patients_per_split=min_class_patients_per_split,
            min_mel_patients_per_split=min_mel_patients_per_split,
        )
        final_splits = load_split_manifests(
            records,
            staging_dir,
            expected_experiment_name=experiment_name,
            min_class_patients_per_split=min_class_patients_per_split,
            min_mel_patients_per_split=min_mel_patients_per_split,
        )
        if final_support != staged_support or final_hashes != split_hashes:
            raise ValueError("Final staged support differs from the independently checked support")
        summary = final_manifest["validation_summary"]
        if (
            summary["total_checks"] != len(checks)
            or summary["checks"] != checks
            or summary["all_passed"] is not True
            or not all(item["status"] == "PASS" for item in checks)
        ):
            raise ValueError("Staged manifest validation summary does not match actual checks")
        if final_manifest["phase_a"]["canonical_index_sha256"] != canonical_hash:
            raise ValueError("Phase A index hash does not match Phase B provenance")
        report_path.read_text(encoding="utf-8")

        if target_dir.exists():
            raise FileExistsError(f"Phase B destination appeared during preparation: {target_dir}")
        os.rename(staging_dir, target_dir)
        return {
            "experiment_dir": str(target_dir),
            "validation_results": checks,
            "support": staged_support,
            "balance_score": balance_score,
            "canonical_index_sha256": canonical_hash,
            "split_sha256": split_hashes,
        }
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare shared Phase B train/validation/test manifests")
    parser.add_argument(
        "--phase-a-dir",
        type=Path,
        default=Path("backend/models/experiments") / PHASE_A_EXPERIMENT_NAME,
    )
    parser.add_argument("--source-metadata", type=Path, default=Path("dataset/metadata.csv"))
    parser.add_argument("--image-dir", type=Path, default=Path("dataset/images"))
    parser.add_argument("--experiments-dir", type=Path, default=Path("backend/models/experiments"))
    parser.add_argument("--experiment-name", default="phase_b_shared_splits_20261113_s42")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-candidates", type=int, default=96)
    parser.add_argument("--validation-candidates", type=int, default=32)
    parser.add_argument("--min-class-patients-per-split", type=int, default=1)
    parser.add_argument("--min-mel-patients-per-split", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        results = prepare_shared_splits(
            phase_a_dir=args.phase_a_dir,
            image_dir=args.image_dir,
            source_metadata_path=args.source_metadata,
            experiments_dir=args.experiments_dir,
            experiment_name=args.experiment_name,
            seed=args.seed,
            test_fraction=args.test_fraction,
            validation_fraction=args.validation_fraction,
            test_candidates=args.test_candidates,
            validation_candidates=args.validation_candidates,
            min_class_patients_per_split=args.min_class_patients_per_split,
            min_mel_patients_per_split=args.min_mel_patients_per_split,
            check_only=args.check_only,
        )
    except Exception as exc:
        print(f"[FATAL ERROR] Phase B split preparation aborted: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    if args.check_only:
        print("[CHECK-ONLY] Phase A input and candidate splits validated; no output written.")
    else:
        print(f"[SUCCESS] Phase B shared splits written to {results['experiment_dir']}")
    print(f"Checks passed: {sum(item['status'] == 'PASS' for item in results['validation_results'])}")
    print(f"Phase A index SHA-256: {results['canonical_index_sha256']}")
    for name in SPLIT_NAMES:
        print(f"{name}: {results['support'][name]}")


if __name__ == "__main__":
    main()
