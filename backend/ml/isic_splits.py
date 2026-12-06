"""Isolated lesion-grouped split preparation for ISIC 2018 Task 3.

This module intentionally does not import or modify DermAI Phase A/B split code.
It preserves the seven native ISIC classes and makes no patient-level split claim.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

ISIC_CLASSES = ("MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC")
SPLIT_NAMES = ("train", "validation", "test")
DEFAULT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def load_isic_records(
    ground_truth_csv: Path,
    lesion_groupings_csv: Path,
    image_dir: Path,
) -> list[dict]:
    """Load native ISIC labels, lesion IDs and verified image SHA-256 values."""
    ground_truth_csv = Path(ground_truth_csv)
    lesion_groupings_csv = Path(lesion_groupings_csv)
    image_dir = Path(image_dir)

    gt_rows = _read_csv(ground_truth_csv)
    lesion_rows = _read_csv(lesion_groupings_csv)

    if not gt_rows:
        raise ValueError("ISIC ground-truth CSV is empty.")
    if not lesion_rows:
        raise ValueError("ISIC lesion-groupings CSV is empty.")

    expected_gt = {"image", *ISIC_CLASSES}
    if set(gt_rows[0]) != expected_gt:
        raise ValueError(f"Ground-truth columns must be exactly: {sorted(expected_gt)}")
    if not {"image", "lesion_id"}.issubset(lesion_rows[0]):
        raise ValueError("Lesion groupings CSV requires image and lesion_id columns.")

    lesion_by_image = {}
    for row in lesion_rows:
        image_id = (row.get("image") or "").strip()
        lesion_id = (row.get("lesion_id") or "").strip()
        if not image_id or not lesion_id:
            raise ValueError("Every image must have a non-empty image ID and lesion ID.")
        if image_id in lesion_by_image:
            raise ValueError(f"Duplicate image ID in lesion groupings: {image_id}")
        lesion_by_image[image_id] = lesion_id

         
    records = []
    seen = set()
    for row in gt_rows:
        image_id = (row.get("image") or "").strip()

        if (
            not image_id
            or Path(image_id).name != image_id
            or Path(image_id).suffix
        ):
            raise ValueError(f"Invalid ISIC image ID: {image_id!r}")

        if not image_id or image_id in seen:
            raise ValueError(f"Empty or duplicate ground-truth image ID: {image_id!r}")
        seen.add(image_id)

        values = {}
        for label in ISIC_CLASSES:
            try:
                values[label] = float(row[label])
            except (TypeError, ValueError):
                raise ValueError(f"Invalid label value for {image_id}: {label}") from None

        positives = [label for label, value in values.items() if value == 1.0]
        if len(positives) != 1 or any(value not in (0.0, 1.0) for value in values.values()):
            raise ValueError(f"Ground-truth row is not one-hot: {image_id}")
        if image_id not in lesion_by_image:
            raise ValueError(f"Missing lesion ID for image: {image_id}")

        image_path = image_dir / f"{image_id}.jpg"
        if not image_path.is_file():
            raise FileNotFoundError(f"ISIC image is missing: {image_path}")

        records.append({
            "img_id": image_id,
            "diagnostic": positives[0],
            "lesion_id": lesion_by_image[image_id],
            "image_path": str(image_path),
            "image_content_hash": sha256_file(image_path),
        })

    extra = sorted(set(lesion_by_image) - seen)
    if extra:
        raise ValueError(f"Lesion groupings contain images absent from ground truth: {extra[:5]}")
    return records


def build_leakage_groups(records: list[dict]) -> list[list[dict]]:
    """Connect records sharing a lesion ID or exact SHA-256 image hash."""
    if not records:
        raise ValueError("Cannot group an empty record collection.")

    parent = list(range(len(records)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    owners = {}
    seen_ids = set()
    for index, record in enumerate(records):
        image_id = record.get("img_id")
        lesion_id = record.get("lesion_id")
        image_hash = record.get("image_content_hash")
        diagnosis = record.get("diagnostic")
        if not all(isinstance(value, str) and value.strip()
                   for value in (image_id, lesion_id, image_hash, diagnosis)):
            raise ValueError("Every record requires img_id, lesion_id, image_content_hash and diagnostic.")
        if image_id in seen_ids:
            raise ValueError(f"Duplicate image ID: {image_id}")
        if diagnosis not in ISIC_CLASSES:
            raise ValueError(f"Unknown ISIC diagnosis: {diagnosis}")
        seen_ids.add(image_id)

        for key in (("lesion", lesion_id), ("hash", image_hash)):
            if key in owners:
                union(index, owners[key])
            else:
                owners[key] = index

    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[find(index)].append(record)
    return sorted(groups.values(), key=lambda group: min(row["img_id"] for row in group))


def _validate_ratios(ratios: dict[str, float]) -> dict[str, float]:
    if set(ratios) != set(SPLIT_NAMES):
        raise ValueError(f"Ratios must define exactly {SPLIT_NAMES}.")
    values = {}
    for name in SPLIT_NAMES:
        value = ratios[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
             raise ValueError("Split ratios must be positive finite numbers.")
        values[name] = float(value)
    if abs(sum(values.values()) - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1.")
    return values


def allocate_group_splits(
    records: list[dict],
    ratios: dict[str, float] | None = None,
    seed: int = 42,
    candidates: int = 3000,
) -> dict[str, list[dict]]:
    """Allocate leakage groups while preserving every class in every split."""
    ratios = _validate_ratios(ratios or DEFAULT_RATIOS)

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Seed must be an integer.")
    if isinstance(candidates, bool) or not isinstance(candidates, int) or candidates < 1:
        raise ValueError("Candidate count must be a positive integer.")

    groups = build_leakage_groups(records)
    if len(groups) < 3:
        raise ValueError("At least three independent leakage groups are required.")

    group_stats = []
    for group in groups:
        counts = Counter(row["diagnostic"] for row in group)
        group_stats.append((group, len(group), counts))

    # Every class must occur in at least three independent groups.
    for label in ISIC_CLASSES:
        independent_groups = sum(
            counts[label] > 0
            for _, _, counts in group_stats
        )
        if independent_groups < len(SPLIT_NAMES):
            raise ValueError(
                f"Class {label} occurs in only {independent_groups} "
                "independent leakage groups; at least three are required."
            )

    total_rows = len(records)
    total_classes = Counter(row["diagnostic"] for row in records)

    target_rows = {
        name: total_rows * ratios[name]
        for name in SPLIT_NAMES
    }
    target_classes = {
        name: {
            label: total_classes[label] * ratios[name]
            for label in ISIC_CLASSES
        }
        for name in SPLIT_NAMES
    }

    rng = random.Random(seed)
    best_assignment = None
    best_score = float("inf")

    for _ in range(candidates):
        order = list(range(len(group_stats)))
        rng.shuffle(order)
        order.sort(
            key=lambda index: group_stats[index][1],
            reverse=True,
        )

        assigned = {name: [] for name in SPLIT_NAMES}
        row_counts = Counter()
        class_counts = {name: Counter() for name in SPLIT_NAMES}

        for group_index in order:
            _, size, counts = group_stats[group_index]
            choices = []

            for split in SPLIT_NAMES:
                row_counts[split] += size
                class_counts[split].update(counts)

                score = sum(
                    ((row_counts[name] - target_rows[name])
                     / max(target_rows[name], 1)) ** 2
                    for name in SPLIT_NAMES
                )
                score += sum(
                    ((class_counts[name][label] - target_classes[name][label])
                     / max(target_classes[name][label], 1)) ** 2
                    for name in SPLIT_NAMES
                    for label in ISIC_CLASSES
                )

                choices.append((score, split))
                row_counts[split] -= size
                class_counts[split].subtract(counts)

            _, selected = min(choices)
            assigned[selected].append(group_index)
            row_counts[selected] += size
            class_counts[selected].update(counts)

        # Reject candidates missing any class in any split.
        if any(
            not assigned[name]
            or any(class_counts[name][label] == 0 for label in ISIC_CLASSES)
            for name in SPLIT_NAMES
        ):
            continue

        score = sum(
            ((row_counts[name] - target_rows[name])
             / max(target_rows[name], 1)) ** 2
            for name in SPLIT_NAMES
        )
        score += sum(
            ((class_counts[name][label] - target_classes[name][label])
             / max(target_classes[name][label], 1)) ** 2
            for name in SPLIT_NAMES
            for label in ISIC_CLASSES
        )

        if score < best_score:
            best_score = score
            best_assignment = assigned

    if best_assignment is None:
        raise ValueError(
            "No valid split allocation found with all seven classes in "
            "train, validation and test."
        )

    result = {
        name: sorted(
            (
                row
                for index in best_assignment[name]
                for row in group_stats[index][0]
            ),
            key=lambda row: row["img_id"],
        )
        for name in SPLIT_NAMES
    }

    validate_split_splits(records, result)
    return result




def validate_split_splits(
    records: list[dict],
    splits: dict[str, list[dict]],
) -> dict:
    """Verify exact source integrity, class coverage and leakage separation."""
    if set(splits) != set(SPLIT_NAMES):
        raise ValueError(f"Splits must define exactly {SPLIT_NAMES}.")

    source_ids = [row["img_id"] for row in records]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Source records contain duplicate image IDs.")

    source_by_id = {row["img_id"]: row for row in records}

    for row in records:
        if row.get("diagnostic") not in ISIC_CLASSES:
            raise ValueError(
                f"Unknown or missing source class for image {row.get('img_id')!r}."
            )
        for key_name in ("lesion_id", "image_content_hash"):
            if not row.get(key_name):
                raise ValueError(
                    f"Missing {key_name} for source image {row['img_id']}."
                )

    seen = {}

    for split_name in SPLIT_NAMES:
        rows = splits[split_name]
        if not rows:
            raise ValueError(f"{split_name} split is empty.")

        classes = {row["diagnostic"] for row in rows}
        if classes != set(ISIC_CLASSES):
            raise ValueError(
                f"{split_name} split does not contain all seven ISIC classes."
            )

        for row in rows:
            image_id = row.get("img_id")

            if image_id not in source_by_id:
                raise ValueError(
                    f"Unknown image in {split_name} split: {image_id!r}"
                )

            if image_id in seen:
                raise ValueError(f"Image appears in multiple splits: {image_id}")

            if row != source_by_id[image_id]:
                raise ValueError(
                    f"Source record integrity mismatch for image: {image_id}"
                )

            seen[image_id] = split_name

    if set(seen) != set(source_ids):
        raise ValueError(
            "Split image coverage does not exactly match source records."
        )

    for key_name in ("lesion_id", "image_content_hash"):
        owners = {}
        for split_name in SPLIT_NAMES:
            for row in splits[split_name]:
                key = row[key_name]
                if key in owners and owners[key] != split_name:
                    raise ValueError(
                        f"{key_name} leakage detected across splits: {key}"
                    )
                owners[key] = split_name

    return {
        "valid": True,
        "source_images": len(records),
        "split_image_counts": {
            name: len(splits[name]) for name in SPLIT_NAMES
        },
        "class_counts": {
            name: dict(sorted(
                Counter(row["diagnostic"] for row in splits[name]).items()
            ))
            for name in SPLIT_NAMES
        },
        "distinct_lesions": {
            name: len({row["lesion_id"] for row in splits[name]})
            for name in SPLIT_NAMES
        },
        "patient_level_separation": (
            "not_claimed; source has no patient identifier"
        ),
        "leakage_checks": ["lesion_id", "image_content_hash"],
    }


def write_isic_splits(
    splits: dict[str, list[dict]],
    output_dir: Path,
    ground_truth_csv: Path,
    lesion_groupings_csv: Path,
    source_records: list[dict],
    ratios: dict[str, float] | None = None,
    seed: int = 42,
    candidates: int = 3000,
) -> dict:
    """Write isolated CSV manifests and provenance into a new output directory."""
    output_dir = Path(output_dir)

    # Validate against original source records before creating output.
    validation = validate_split_splits(source_records, splits)
    validated_ratios = _validate_ratios(ratios or DEFAULT_RATIOS)

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Seed must be an integer.")

    if isinstance(candidates, bool) or not isinstance(candidates, int) or candidates < 1:
        raise ValueError("Candidate count must be a positive integer.")
        ground_truth_csv = Path(ground_truth_csv)
    lesion_groupings_csv = Path(lesion_groupings_csv)

    if not ground_truth_csv.is_file():
        raise FileNotFoundError(f"Ground-truth CSV not found: {ground_truth_csv}")

    if not lesion_groupings_csv.is_file():
        raise FileNotFoundError(f"Lesion-groupings CSV not found: {lesion_groupings_csv}")

    ground_truth_hash = sha256_file(ground_truth_csv)
    lesion_groupings_hash = sha256_file(lesion_groupings_csv)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Output directory must be new or empty.")

    output_dir.mkdir(parents=True, exist_ok=True)
    file_hashes = {}
    for filename, rows in ((f"{name}.csv", splits[name]) for name in SPLIT_NAMES):
        path = output_dir / filename
        fields = ("img_id", "diagnostic", "lesion_id", "image_path", "image_content_hash")
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: row[key] for key in fields} for row in rows)
        file_hashes[filename] = sha256_file(path)

    provenance = {
        "dataset": "ISIC 2018 Task 3",
        "dataset_version": "training",
        "seed": seed,
        "candidate_allocations": candidates,
        "ratios": validated_ratios,
        "grouping_policy": "connected components of lesion_id or identical SHA-256",
        "split_policy": "lesion-grouped; patient-level separation not claimed",
        "ground_truth_sha256": ground_truth_hash,
        "lesion_groupings_sha256": lesion_groupings_hash,
        "split_csv_sha256": file_hashes,
        "validation": validation,
    }
    (output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--lesion-groupings", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates", type=int, default=3000)
    args = parser.parse_args(argv)
    if args.candidates < 1:
        parser.error("--candidates must be a positive integer.")

    records = load_isic_records(args.ground_truth, args.lesion_groupings, args.images)
    splits = allocate_group_splits(records, seed=args.seed, candidates=args.candidates)
    provenance = write_isic_splits(
        splits,
        args.output,
        args.ground_truth,
        args.lesion_groupings,
        source_records=records,
        seed=args.seed,
        candidates=args.candidates,
    )
    print(json.dumps(provenance["validation"], indent=2, sort_keys=True))
    print(f"ISIC splits written to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
