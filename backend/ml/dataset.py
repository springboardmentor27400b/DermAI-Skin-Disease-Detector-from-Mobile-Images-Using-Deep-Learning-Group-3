"""Shared dataset indexing and leakage-safe split utilities."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import pandas as pd
from PIL import Image

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SPLIT_NAMES = ("train", "validation", "test")


def build_class_mapping(labels) -> dict[str, int]:
    classes = sorted({str(label) for label in labels})
    if len(classes) < 2:
        raise ValueError("Classification requires at least two non-empty labels")
    return {label: index for index, label in enumerate(classes)}


def build_records(
    metadata_path: Path,
    image_dir: Path,
    invalid_report_path: Path | None = None,
) -> pd.DataFrame:
    """Match every labeled metadata row to an image by basename."""
    frame = pd.read_csv(metadata_path)
    required = {"img_id", "diagnostic", "patient_id"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")

    image_map: dict[str, Path] = {}
    for path in image_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            key = path.name.casefold()
            if key in image_map:
                raise ValueError(f"Duplicate image basename found for a metadata ID: {key}")
            image_map[key] = path

    frame["img_id"] = frame["img_id"].astype("string").str.strip()
    frame["diagnostic"] = frame["diagnostic"].astype("string").str.strip()
    frame["patient_id"] = frame["patient_id"].astype("string").str.strip()
    invalid = frame[["img_id", "diagnostic", "patient_id"]].isna().any(axis=1)
    if invalid.any():
        raise ValueError(f"{int(invalid.sum())} rows have missing image, label, or patient IDs")
    all_classes = set(frame["diagnostic"].astype(str))

    frame["image_path"] = frame["img_id"].str.casefold().map(
        lambda key: str(image_map[key]) if key in image_map else None
    )
    unmatched = frame["image_path"].isna()
    if unmatched.any():
        raise ValueError(f"{int(unmatched.sum())} metadata image IDs have no matching file")

    invalid_rows: list[dict[str, str]] = []
    valid_indices: list[int] = []
    for index, row in frame.iterrows():
        try:
            with Image.open(row.image_path) as image:
                image.verify()
            valid_indices.append(index)
        except Exception as error:
            invalid_rows.append(
                {
                    "img_id": str(row.img_id),
                    "diagnostic": str(row.diagnostic),
                    "error_type": type(error).__name__,
                }
            )
    invalid_report = pd.DataFrame(
        invalid_rows, columns=("img_id", "diagnostic", "error_type")
    )
    if invalid_report_path is not None:
        invalid_report_path.parent.mkdir(parents=True, exist_ok=True)
        invalid_report.to_csv(invalid_report_path, index=False)
    elif invalid_rows:
        raise ValueError(
            f"{len(invalid_rows)} matched image files are corrupt; provide invalid_report_path to record them"
        )
    frame = frame.loc[valid_indices].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No valid matched images remain after image decoding checks")

    def sha256(path: str) -> str:
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    frame["image_content_hash"] = frame["image_path"].map(sha256)
    frame.attrs["original_classes"] = all_classes
    frame.attrs["invalid_sample_count"] = len(invalid_rows)
    return frame


def build_leakage_groups(records: pd.DataFrame) -> pd.Series:
    """Connect rows sharing a patient or byte-identical image content."""
    required = {"patient_id", "image_content_hash"}
    missing = required.difference(records.columns)
    if missing:
        raise ValueError(f"Records are missing leakage-group columns: {sorted(missing)}")
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    key_owner: dict[tuple[str, str], int] = {}
    for index, row in records[["patient_id", "image_content_hash"]].reset_index(drop=True).iterrows():
        for key in (("patient", str(row.patient_id)), ("image", str(row.image_content_hash))):
            if key in key_owner:
                union(index, key_owner[key])
            else:
                key_owner[key] = index
    return pd.Series([find(index) for index in range(len(records))])


def summarize_split_support(
    splits: dict[str, pd.DataFrame],
) -> dict[str, dict]:
    """Return row and distinct-patient support for each class in each split."""
    summary = {}
    for name in SPLIT_NAMES:
        part = splits[name]
        class_counts = part["diagnostic"].value_counts().sort_index()
        patients_per_class = part.groupby("diagnostic")["patient_id"].nunique().sort_index()
        summary[name] = {
            "rows": int(len(part)),
            "patients": int(part["patient_id"].nunique()),
            "class_counts": {str(label): int(count) for label, count in class_counts.items()},
            "class_patient_counts": {
                str(label): int(count) for label, count in patients_per_class.items()
            },
        }
    return summary


def validate_split_manifests(
    records: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    *,
    min_class_patients_per_split: int = 1,
    min_mel_patients_per_split: int = 3,
) -> dict[str, dict]:
    """Fail closed on incomplete splits, patient/hash leakage, or low class support."""
    required = {"img_id", "diagnostic", "patient_id", "image_content_hash"}
    missing = required.difference(records.columns)
    if missing:
        raise ValueError(f"Records are missing split-validation columns: {sorted(missing)}")
    if set(splits) != set(SPLIT_NAMES):
        raise ValueError(f"Expected exactly {SPLIT_NAMES} split frames")
    if min_class_patients_per_split < 1 or min_mel_patients_per_split < 1:
        raise ValueError("Minimum patient support thresholds must be at least one")

    source_ids = records["img_id"].astype("string").str.strip()
    if source_ids.isna().any() or source_ids.eq("").any():
        raise ValueError("Source records contain missing or blank image IDs")
    folded_source_ids = source_ids.str.casefold()
    if folded_source_ids.duplicated().any():
        raise ValueError("Source records contain duplicate image IDs (case-insensitive)")
    source_id_set = set(source_ids.tolist())

    split_id_sets: dict[str, set[str]] = {}
    for name, part in splits.items():
        if "img_id" not in part.columns:
            raise ValueError(f"{name} manifest is missing img_id")
        ids = part["img_id"].astype("string").str.strip()
        if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
            raise ValueError(f"{name} manifest contains missing or duplicate image IDs")
        split_id_sets[name] = set(ids.tolist())

    for index, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[index + 1 :]:
            overlap = split_id_sets[left] & split_id_sets[right]
            if overlap:
                raise ValueError(f"Image IDs overlap between {left} and {right}: {len(overlap)}")
    all_split_ids = set().union(*split_id_sets.values())
    if all_split_ids != source_id_set:
        missing_ids = source_id_set - all_split_ids
        extra_ids = all_split_ids - source_id_set
        raise ValueError(
            f"Split IDs do not equal source IDs (missing={len(missing_ids)}, extra={len(extra_ids)})"
        )

    source = records.copy().reset_index(drop=True)
    source["img_id"] = source_ids.reset_index(drop=True)
    groups = build_leakage_groups(source).reset_index(drop=True)
    group_by_id = dict(zip(source["img_id"], groups))
    source_by_id = source.set_index("img_id", drop=False)
    group_sets: dict[str, set] = {}
    patient_sets: dict[str, set[str]] = {}
    hash_sets: dict[str, set[str]] = {}
    for name, part in splits.items():
        ids = part["img_id"].astype("string").str.strip().tolist()
        expected = source_by_id.loc[ids]
        if isinstance(expected, pd.Series):
            expected = expected.to_frame().T
        for column in ("diagnostic", "patient_id", "image_path", "image_content_hash"):
            if column in part.columns and column in expected.columns:
                actual_values = part[column].astype("string").str.strip().tolist()
                expected_values = expected[column].astype("string").str.strip().tolist()
                if actual_values != expected_values:
                    raise ValueError(f"{name} manifest {column} values do not match source records")
        group_sets[name] = {group_by_id[img_id] for img_id in ids}
        patient_sets[name] = set(expected["patient_id"].astype(str))
        hash_sets[name] = set(expected["image_content_hash"].astype(str))

    for index, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[index + 1 :]:
            if group_sets[left] & group_sets[right]:
                raise ValueError(f"Connected patient/image groups overlap between {left} and {right}")
            if patient_sets[left] & patient_sets[right]:
                raise ValueError(f"Patient IDs overlap between {left} and {right}")
            if hash_sets[left] & hash_sets[right]:
                raise ValueError(f"Image SHA-256 hashes overlap between {left} and {right}")

    expected_classes = set(records["diagnostic"].astype(str))
    summary = summarize_split_support(splits)
    for name, counts in summary.items():
        absent = expected_classes - set(counts["class_counts"])
        if absent:
            raise ValueError(f"{name} split is missing classes: {sorted(absent)}")
        for label in sorted(expected_classes):
            patient_support = counts["class_patient_counts"].get(label, 0)
            minimum = (
                min_mel_patients_per_split
                if label == "MEL"
                else min_class_patients_per_split
            )
            if patient_support < minimum:
                raise ValueError(
                    f"{name} split has {patient_support} MEL patients, below the minimum "
                    f"of {minimum}"
                    if label == "MEL"
                    else f"{name} split has {patient_support} {label} patients, below the minimum of {minimum}"
                )
    return summary


def _balance_score(
    splits: dict[str, pd.DataFrame],
    full_records: pd.DataFrame,
    fractions: dict[str, float],
) -> float:
    """Score row and per-class patient balance against requested proportions."""
    total_rows = len(full_records)
    class_rows = full_records["diagnostic"].value_counts().to_dict()
    class_patients = full_records.groupby("diagnostic")["patient_id"].nunique().to_dict()
    score = 0.0
    for name, part in splits.items():
        fraction = fractions[name]
        row_target = max(total_rows * fraction, 1.0)
        score += 0.5 * ((len(part) - row_target) / row_target) ** 2
        row_counts = part["diagnostic"].value_counts().to_dict()
        patient_counts = part.groupby("diagnostic")["patient_id"].nunique().to_dict()
        for label, total in class_rows.items():
            target = max(float(total) * fraction, 1.0)
            score += ((row_counts.get(label, 0) - target) / target) ** 2
        for label, total in class_patients.items():
            target = max(float(total) * fraction, 1.0)
            score += ((patient_counts.get(label, 0) - target) / target) ** 2
    return score


def make_balanced_group_splits(
    records: pd.DataFrame,
    *,
    seed: int = 42,
    test_fraction: float = 0.15,
    validation_fraction: float = 0.15,
    test_candidates: int = 128,
    validation_candidates: int = 32,
    min_class_patients_per_split: int = 1,
    min_mel_patients_per_split: int = 3,
) -> tuple[dict[str, pd.DataFrame], float]:
    """Choose the best feasible deterministic grouped split from seeded candidates.

    GroupShuffleSplit supplies candidate partitions only; it is not stratified.
    Candidate selection minimizes normalized squared deviations in total rows,
    class row counts, and distinct patient counts while enforcing support floors.
    """
    from sklearn.model_selection import GroupShuffleSplit

    if not 0 < test_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Test and validation fractions must be between zero and one")
    if test_fraction + validation_fraction >= 1:
        raise ValueError("Test and validation fractions must sum to less than one")
    if test_candidates < 1 or validation_candidates < 1:
        raise ValueError("Candidate counts must be positive")
    required = {"img_id", "diagnostic", "patient_id", "image_content_hash"}
    missing = required.difference(records.columns)
    if missing:
        raise ValueError(f"Records are missing split columns: {sorted(missing)}")

    ordered = records.sort_values("img_id", kind="mergesort").reset_index(drop=True)
    groups = build_leakage_groups(ordered)
    fractions = {
        "train": 1.0 - test_fraction - validation_fraction,
        "validation": validation_fraction,
        "test": test_fraction,
    }
    outer = GroupShuffleSplit(
        n_splits=test_candidates, test_size=test_fraction, random_state=seed
    )
    relative_validation = validation_fraction / (1.0 - test_fraction)
    best_splits: dict[str, pd.DataFrame] | None = None
    best_score = math.inf

    for candidate_index, (train_val_indices, test_indices) in enumerate(
        outer.split(ordered, groups=groups)
    ):
        train_val = ordered.iloc[train_val_indices].reset_index(drop=True)
        train_val_groups = groups.iloc[train_val_indices].reset_index(drop=True)
        inner = GroupShuffleSplit(
            n_splits=validation_candidates,
            test_size=relative_validation,
            random_state=seed + candidate_index + 1,
        )
        for train_indices, validation_indices in inner.split(
            train_val, groups=train_val_groups
        ):
            candidate_splits = {
                "train": train_val.iloc[train_indices].sort_values("img_id").reset_index(drop=True),
                "validation": train_val.iloc[validation_indices].sort_values("img_id").reset_index(drop=True),
                "test": ordered.iloc[test_indices].sort_values("img_id").reset_index(drop=True),
            }
            support = summarize_split_support(candidate_splits)
            expected_classes = set(ordered["diagnostic"].astype(str))
            feasible = all(
                expected_classes.issubset(support[name]["class_counts"])
                and all(
                    support[name]["class_patient_counts"].get(label, 0)
                    >= (
                        min_mel_patients_per_split
                        if label == "MEL"
                        else min_class_patients_per_split
                    )
                    for label in expected_classes
                )
                for name in SPLIT_NAMES
            )
            if not feasible:
                continue
            score = _balance_score(candidate_splits, ordered, fractions)
            if score < best_score:
                best_score = score
                best_splits = candidate_splits

    if best_splits is None:
        raise ValueError(
            f"No split candidate met class coverage and patient support floors "
            f"after {test_candidates} test candidates x {validation_candidates} validation candidates; "
            "no support threshold was relaxed."
        )
    validate_split_manifests(
        ordered,
        best_splits,
        min_class_patients_per_split=min_class_patients_per_split,
        min_mel_patients_per_split=min_mel_patients_per_split,
    )
    return best_splits, best_score


def load_split_manifests(
    records: pd.DataFrame,
    split_dir: Path,
    *,
    expected_experiment_name: str | None = None,
    expected_phase_a_experiment_name: str | None = None,
    expected_phase_a_index_sha256: str | None = None,
    expected_manifest_sha256: str | None = None,
    expected_split_sha256: dict[str, str] | None = None,
    min_class_patients_per_split: int = 1,
    min_mel_patients_per_split: int = 3,
) -> dict[str, pd.DataFrame]:
    """Load shared CSVs after validating their Phase B manifest and source compatibility."""
    manifest_path = split_dir / "split_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Shared split provenance manifest not found: {manifest_path}")
    if expected_manifest_sha256 is not None:
        actual_manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if actual_manifest_sha256 != expected_manifest_sha256:
            raise ValueError("Shared Phase B manifest does not match the frozen experiment hash")
    try:
        split_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Shared split_manifest.json is malformed: {exc}") from exc
    if not isinstance(split_manifest, dict):
        raise ValueError("Shared split_manifest.json must contain a JSON object")

    expected_name = expected_experiment_name or split_dir.name
    if (
        not isinstance(expected_name, str)
        or not expected_name.strip()
        or split_manifest.get("experiment_name") != expected_name
    ):
        raise ValueError(
            "Shared split manifest experiment identity does not match its expected directory name"
        )
    if split_manifest.get("phase") != "Phase B - Shared Patient-Grouped Splits":
        raise ValueError("Shared split manifest has an unexpected phase identity")

    phase_a = split_manifest.get("phase_a")
    if not isinstance(phase_a, dict):
        raise ValueError("Shared split manifest is missing Phase A provenance")
    for key in ("experiment_name", "provenance_path", "metadata_path"):
        if not isinstance(phase_a.get(key), str) or not phase_a[key].strip():
            raise ValueError(f"Shared split manifest has invalid phase_a.{key}")
    for key in ("canonical_index_sha256", "source_metadata_sha256", "exclusion_ledger_sha256"):
        value = phase_a.get(key)
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
            raise ValueError(f"Shared split manifest has invalid phase_a.{key}")
    if (
        expected_phase_a_experiment_name is not None
        and phase_a["experiment_name"] != expected_phase_a_experiment_name
    ):
        raise ValueError("Shared split manifest does not reference the corrected Phase A experiment")
    if (
        expected_phase_a_index_sha256 is not None
        and phase_a["canonical_index_sha256"] != expected_phase_a_index_sha256
    ):
        raise ValueError("Shared split manifest does not reference the expected corrected Phase A index")

    seed = split_manifest.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("Shared split manifest has an invalid seed")
    fractions = split_manifest.get("requested_fractions")
    if not isinstance(fractions, dict) or set(fractions) != set(SPLIT_NAMES):
        raise ValueError("Shared split manifest requested_fractions must define train, validation, and test")
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or not 0 < value < 1
        for value in fractions.values()
    ) or not math.isclose(sum(fractions.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Shared split manifest has invalid requested fractions")

    balancing = split_manifest.get("balancing")
    if (
        not isinstance(balancing, dict)
        or not isinstance(balancing.get("algorithm"), str)
        or not balancing["algorithm"].strip()
        or not isinstance(balancing.get("objective"), str)
        or not balancing["objective"].strip()
    ):
        raise ValueError("Shared split manifest is missing its balancing method")
    for key in ("test_candidates", "validation_candidates_per_test_candidate"):
        value = balancing.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"Shared split manifest has invalid balancing.{key}")
    score = balancing.get("selected_balance_score")
    if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score):
        raise ValueError("Shared split manifest has invalid selected balance score")
    if not isinstance(split_manifest.get("grouping_method"), str) or not split_manifest["grouping_method"].strip():
        raise ValueError("Shared split manifest is missing its grouping method")

    support_rules = split_manifest.get("support_rules")
    if not isinstance(support_rules, dict):
        raise ValueError("Shared split manifest is missing support rules")
    for key in ("minimum_class_patients_per_split", "minimum_mel_patients_per_split"):
        value = support_rules.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"Shared split manifest has invalid support_rules.{key}")

    recorded_splits = split_manifest.get("actual_splits")
    if not isinstance(recorded_splits, dict) or set(recorded_splits) != set(SPLIT_NAMES):
        raise ValueError("Shared split manifest actual_splits must define train, validation, and test")
    for name in SPLIT_NAMES:
        entry = recorded_splits[name]
        if not isinstance(entry, dict):
            raise ValueError(f"Shared split manifest actual_splits.{name} must be an object")
        for key in ("rows", "patients"):
            value = entry.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"Shared split manifest has invalid actual_splits.{name}.{key}")
        for key in ("class_counts", "class_patient_counts"):
            value = entry.get(key)
            if not isinstance(value, dict) or not value:
                raise ValueError(f"Shared split manifest has invalid actual_splits.{name}.{key}")
            if any(
                not isinstance(count, int) or isinstance(count, bool) or count < 1
                for count in value.values()
            ):
                raise ValueError(f"Shared split manifest has non-positive {key} values for {name}")
        if set(entry["class_counts"]) != set(entry["class_patient_counts"]):
            raise ValueError(f"Shared split manifest class summaries disagree for {name}")
        fraction = entry.get("row_fraction")
        if (
            not isinstance(fraction, (int, float))
            or isinstance(fraction, bool)
            or not math.isfinite(fraction)
            or not 0 < fraction <= 1
        ):
            raise ValueError(f"Shared split manifest has invalid actual_splits.{name}.row_fraction")
        digest = entry.get("csv_sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
            raise ValueError(f"Shared split manifest has invalid actual_splits.{name}.csv_sha256")

    class_mapping = split_manifest.get("class_mapping")
    if (
        not isinstance(class_mapping, dict)
        or set(class_mapping) != set(recorded_splits["train"]["class_counts"])
        or any(not isinstance(index, int) or isinstance(index, bool) for index in class_mapping.values())
        or len(set(class_mapping.values())) != len(class_mapping)
    ):
        raise ValueError("Shared split manifest has an invalid class_mapping")
    versions = split_manifest.get("software_versions")
    if not isinstance(versions, dict) or not versions or any(
        not isinstance(value, str) or not value for value in versions.values()
    ):
        raise ValueError("Shared split manifest has invalid software_versions")
    validation = split_manifest.get("validation_summary")
    if (
        not isinstance(validation, dict)
        or validation.get("all_passed") is not True
        or not isinstance(validation.get("total_checks"), int)
        or isinstance(validation.get("total_checks"), bool)
        or validation["total_checks"] < 1
        or not isinstance(validation.get("checks"), list)
        or len(validation["checks"]) != validation["total_checks"]
        or any(not isinstance(check, dict) or check.get("status") != "PASS" for check in validation["checks"])
    ):
        raise ValueError("Shared split manifest validation_summary is missing or unsuccessful")

    required_columns = {"img_id", "image_path", "diagnostic", "patient_id"}
    source = records.copy().reset_index(drop=True)
    source["img_id"] = source["img_id"].astype("string").str.strip()
    source_by_id = source.set_index("img_id", drop=False)
    splits: dict[str, pd.DataFrame] = {}
    for name in SPLIT_NAMES:
        path = split_dir / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Shared {name} manifest not found: {path}")
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_hash != recorded_splits[name]["csv_sha256"]:
            raise ValueError(f"Shared {name}.csv SHA-256 does not match split_manifest.json")
        if expected_split_sha256 is not None and actual_hash != expected_split_sha256.get(name):
            raise ValueError(f"Shared {name}.csv does not match the frozen Phase B hash")
        try:
            manifest = pd.read_csv(path)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            raise ValueError(f"Shared {name}.csv is malformed: {exc}") from exc
        missing = required_columns.difference(manifest.columns)
        if missing:
            raise ValueError(f"Shared {name} manifest is missing columns: {sorted(missing)}")
        ids = manifest["img_id"].astype("string").str.strip()
        if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
            raise ValueError(f"Shared {name} manifest has missing or duplicate IDs")
        unknown = set(ids.tolist()) - set(source_by_id.index)
        if unknown:
            raise ValueError(f"Shared {name} manifest has {len(unknown)} IDs absent from metadata")
        expected = source_by_id.loc[ids.tolist()].reset_index(drop=True)
        for column in ("image_path", "diagnostic", "patient_id", "lesion_id"):
            if column not in manifest.columns or column not in expected.columns:
                continue
            actual_values = manifest[column].astype("string").str.strip().tolist()
            expected_values = expected[column].astype("string").str.strip().tolist()
            if actual_values != expected_values:
                raise ValueError(
                    f"Shared {name} manifest {column} values do not match selected metadata"
                )
        splits[name] = expected

    validate_split_manifests(
        source,
        splits,
        min_class_patients_per_split=min_class_patients_per_split,
        min_mel_patients_per_split=min_mel_patients_per_split,
    )
    summary = summarize_split_support(splits)
    total_rows = sum(item["rows"] for item in summary.values())
    for name in SPLIT_NAMES:
        entry = recorded_splits[name]
        actual = summary[name]
        if entry["rows"] != actual["rows"]:
            raise ValueError(f"Shared {name} row count does not match split_manifest.json")
        if entry["patients"] != actual["patients"]:
            raise ValueError(f"Shared {name} patient count does not match split_manifest.json")
        if entry["class_counts"] != actual["class_counts"]:
            raise ValueError(f"Shared {name} class row counts do not match split_manifest.json")
        if entry["class_patient_counts"] != actual["class_patient_counts"]:
            raise ValueError(f"Shared {name} class patient counts do not match split_manifest.json")
        expected_fraction = actual["rows"] / total_rows
        if not math.isclose(entry["row_fraction"], expected_fraction, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Shared {name} row fraction does not match split_manifest.json")
    return splits


def make_split_manifests(
    records: pd.DataFrame,
    output_dir: Path,
    seed: int = 42,
    test_fraction: float = 0.15,
    validation_fraction: float = 0.15,
) -> dict[str, pd.DataFrame]:
    """Create deterministic patient-grouped train/validation/test manifests."""
    from sklearn.model_selection import GroupShuffleSplit

    if test_fraction <= 0 or validation_fraction <= 0 or test_fraction + validation_fraction >= 1:
        raise ValueError("Test and validation fractions must be positive and sum to less than one")

    groups = build_leakage_groups(records)
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
    train_val_idx, test_idx = next(splitter.split(records, records["diagnostic"], groups))
    train_val = records.iloc[train_val_idx].reset_index(drop=True)
    test = records.iloc[test_idx].reset_index(drop=True)
    relative_val = validation_fraction / (1 - test_fraction)
    splitter = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=seed + 1)
    train_idx, val_idx = next(
        splitter.split(train_val, train_val["diagnostic"], groups.iloc[train_val_idx].reset_index(drop=True))
    )
    splits = {
        "train": train_val.iloc[train_idx].reset_index(drop=True),
        "validation": train_val.iloc[val_idx].reset_index(drop=True),
        "test": test,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part[["img_id", "image_path", "diagnostic", "patient_id", "lesion_id"]
             if "lesion_id" in part.columns
             else ["img_id", "image_path", "diagnostic", "patient_id"]].to_csv(
                 output_dir / f"{name}.csv", index=False
             )

    train_val_groups = groups.iloc[train_val_idx].reset_index(drop=True)
    group_sets = {
        "train": set(train_val_groups.iloc[train_idx]),
        "validation": set(train_val_groups.iloc[val_idx]),
        "test": set(groups.iloc[test_idx]),
    }
    if any(group_sets[a] & group_sets[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise RuntimeError("Patient or identical-image leakage detected between split manifests")
    classes = set(records["diagnostic"])
    absent_train = classes - set(splits["train"]["diagnostic"])
    if absent_train:
        raise ValueError(f"Training split is missing classes: {sorted(absent_train)}")

    manifest = {
        "seed": seed,
        "strategy": "GroupShuffleSplit grouped by connected patient and byte-identical-image groups",
        "fractions": {"test": test_fraction, "validation": validation_fraction, "train": 1 - test_fraction - validation_fraction},
        "class_mapping": {label: index for index, label in enumerate(sorted(classes))},
        "splits": {
            name: {
                "rows": len(part),
                "patients": int(part["patient_id"].nunique()),
                "class_counts": {str(k): int(v) for k, v in part["diagnostic"].value_counts().sort_index().items()},
            }
            for name, part in splits.items()
        },
    }
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return splits
