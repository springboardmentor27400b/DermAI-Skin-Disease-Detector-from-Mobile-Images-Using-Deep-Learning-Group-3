from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import pytest

from backend.ml.isic_splits import (
    ISIC_CLASSES,
    _validate_ratios,
    allocate_group_splits,
    build_leakage_groups,
    load_isic_records,
    validate_split_splits,
    write_isic_splits,
)


def make_records():
    records = []
    for class_index, label in enumerate(ISIC_CLASSES):
        for group_index in range(10):
            lesion_id = f"{label}_lesion_{group_index}"
            for image_index in range(2):
                records.append({
                    "img_id": f"{label}_{group_index}_{image_index}",
                    "diagnostic": label,
                    "lesion_id": lesion_id,
                    "image_content_hash": (
                        f"hash_{label}_{group_index}_{image_index}"
                    ),
                    "image_path": f"/synthetic/{label}_{group_index}_{image_index}.jpg",
                })
    return records
def create_loader_files(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    ground_truth_path = tmp_path / "ground_truth.csv"
    lesion_path = tmp_path / "lesion_groupings.csv"

    with ground_truth_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["image", *ISIC_CLASSES])
        writer.writeheader()

        for index, label in enumerate(ISIC_CLASSES):
            image_id = f"synthetic_{index}"
            image_path = image_dir / f"{image_id}.jpg"
            image_path.write_bytes(f"synthetic image {index}".encode())

            row = {"image": image_id, **{name: 0 for name in ISIC_CLASSES}}
            row[label] = 1
            writer.writerow(row)

    with lesion_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["image", "lesion_id"])
        writer.writeheader()

        for index in range(len(ISIC_CLASSES)):
            writer.writerow({
                "image": f"synthetic_{index}",
                "lesion_id": f"lesion_{index}",
            })

    return ground_truth_path, lesion_path, image_dir


def test_load_isic_records_reads_valid_synthetic_dataset(tmp_path):
    ground_truth, lesion_groupings, image_dir = create_loader_files(tmp_path)

    records = load_isic_records(ground_truth, lesion_groupings, image_dir)

    assert len(records) == len(ISIC_CLASSES)
    assert {row["diagnostic"] for row in records} == set(ISIC_CLASSES)

    for row in records:
        image_path = Path(row["image_path"])
        assert image_path.is_file()
        assert row["image_content_hash"] == hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest()
def test_load_isic_records_rejects_non_one_hot_labels(tmp_path):
    ground_truth, lesion_groupings, image_dir = create_loader_files(tmp_path)

    with ground_truth.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    rows[0]["MEL"] = "0"
    rows[0]["NV"] = "0"

    with ground_truth.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["image", *ISIC_CLASSES])
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="not one-hot"):
        load_isic_records(ground_truth, lesion_groupings, image_dir)
def test_load_isic_records_rejects_missing_image_file(tmp_path):
    ground_truth, lesion_groupings, image_dir = create_loader_files(tmp_path)

    (image_dir / "synthetic_0.jpg").unlink()

    with pytest.raises(FileNotFoundError, match="ISIC image is missing"):
        load_isic_records(ground_truth, lesion_groupings, image_dir)
def test_lesion_images_stay_in_same_group():
    records = make_records()
    groups = build_leakage_groups(records)

    for group in groups:
        lesion_ids = {row["lesion_id"] for row in group}
        assert len(lesion_ids) == 1

def test_allocator_keeps_lesions_in_one_split():
    records = make_records()
    splits = allocate_group_splits(records, seed=42, candidates=100)

    lesion_to_splits = {}

    for split_name, rows in splits.items():
        for row in rows:
            lesion_to_splits.setdefault(row["lesion_id"], set()).add(split_name)

    assert all(len(split_names) == 1 for split_names in lesion_to_splits.values())

def test_allocator_keeps_duplicate_image_hashes_in_one_split():
    records = make_records()

    # Simulate a duplicate image with a different lesion ID.
    duplicate = dict(records[0])
    duplicate["img_id"] = "duplicate_image"
    duplicate["lesion_id"] = "different_lesion"
    duplicate["image_path"] = "/synthetic/duplicate_image.jpg"

    records.append(duplicate)

    splits = allocate_group_splits(records, seed=42, candidates=100)

    hash_to_splits = {}

    for split_name, rows in splits.items():
        for row in rows:
            hash_to_splits.setdefault(row["image_content_hash"], set()).add(split_name)

    assert all(len(split_names) == 1 for split_names in hash_to_splits.values())
def test_allocator_preserves_all_classes_and_coverage():
    records = make_records()
    splits = allocate_group_splits(records, seed=42, candidates=100)
    report = validate_split_splits(records, splits)
    
    assert report["valid"] is True
    assert sum(len(rows) for rows in splits.values()) == len(records)

    for rows in splits.values():
        assert {row["diagnostic"] for row in rows} == set(ISIC_CLASSES)
        for label in ISIC_CLASSES:
            assert sum(row["diagnostic"] == label for row in rows) > 0
def test_allocator_is_deterministic():
    records = make_records()

    first = allocate_group_splits(records, seed=42, candidates=100)
    second = allocate_group_splits(records, seed=42, candidates=100)

    for split_name in ("train", "validation", "test"):
        first_ids = [row["img_id"] for row in first[split_name]]
        second_ids = [row["img_id"] for row in second[split_name]]

        assert first_ids == second_ids
def test_allocator_split_sizes_are_approximately_70_15_15():
    records = make_records()
    splits = allocate_group_splits(records, seed=42, candidates=100)
    

    total = len(records)

    train_ratio = len(splits["train"]) / total
    validation_ratio = len(splits["validation"]) / total
    test_ratio = len(splits["test"]) / total

    assert abs(train_ratio - 0.70) <= 0.10
    assert abs(validation_ratio - 0.15) <= 0.10
    assert abs(test_ratio - 0.15) <= 0.10
def test_validation_rejects_missing_source_record():
    records = make_records()
    splits = allocate_group_splits(records, seed=42, candidates=100)

    splits["train"].pop()

    with pytest.raises(ValueError):
        validate_split_splits(records, splits)


def test_validation_rejects_lesion_leakage():
    records = make_records()
    splits = allocate_group_splits(records, seed=42, candidates=100)

    moved = splits["train"].pop()
    splits["validation"].append(moved)

    with pytest.raises(ValueError):
        validate_split_splits(records, splits)

def test_validation_rejects_altered_source_label():
    records = make_records()
    splits = allocate_group_splits(records, seed=42, candidates=100)
    splits = {
            name: [dict(row) for row in rows]
            for name, rows in splits.items()
        }

    row = next(
        row for row in splits["train"]
        if row["diagnostic"] == "MEL"
    )
    row["diagnostic"] = "NV"

    with pytest.raises(ValueError, match="Source record integrity mismatch"):
        validate_split_splits(records, splits)


def test_validation_rejects_unknown_image():
    records = make_records()
    splits = allocate_group_splits(records, seed=42, candidates=100)

    unknown = dict(splits["train"][0])
    unknown["img_id"] = "UNKNOWN_IMAGE"
    splits["train"].append(unknown)

    with pytest.raises(ValueError, match="Unknown image"):
        validate_split_splits(records, splits)


def test_allocator_rejects_insufficient_rare_class_groups():
    records = make_records()

    # Collapse the ten DF lesion groups into only two independent groups.
    for row in records:
        if row["diagnostic"] == "DF":
            group_index = int(row["img_id"].split("_")[1])
            row["lesion_id"] = (
                "DF_shared_group_1"
                if group_index < 5
                else "DF_shared_group_2"
            )

    with pytest.raises(ValueError, match="independent leakage groups"):
        allocate_group_splits(records, seed=42, candidates=100)
def make_loader_files(tmp_path, image_ids=("ISIC_A", "ISIC_B")):
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    gt_path = tmp_path / "ground_truth.csv"
    lesion_path = tmp_path / "lesions.csv"

    with gt_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["image", *ISIC_CLASSES],
        )
        writer.writeheader()

        for index, image_id in enumerate(image_ids):
            row = {"image": image_id, **{label: 0 for label in ISIC_CLASSES}}
            row[ISIC_CLASSES[index % len(ISIC_CLASSES)]] = 1
            writer.writerow(row)

    with lesion_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["image", "lesion_id"],
        )
        writer.writeheader()
        for index, image_id in enumerate(image_ids):
            writer.writerow({
                "image": image_id,
                "lesion_id": f"lesion_{index}",
            })

    image_bytes = {}
    for image_id in image_ids:
        content = f"synthetic image content: {image_id}".encode()
        (image_dir / f"{image_id}.jpg").write_bytes(content)
        image_bytes[image_id] = content

    return gt_path, lesion_path, image_dir, image_bytes


def test_loader_reads_labels_lesions_and_image_hashes(tmp_path):
    gt, lesions, image_dir, image_bytes = make_loader_files(tmp_path)

    records = load_isic_records(gt, lesions, image_dir)

    assert len(records) == 2
    assert records[0]["img_id"] == "ISIC_A"
    assert records[0]["diagnostic"] == ISIC_CLASSES[0]
    assert records[0]["lesion_id"] == "lesion_0"
    assert records[0]["image_content_hash"] == hashlib.sha256(
        image_bytes["ISIC_A"]
    ).hexdigest()


def test_loader_rejects_duplicate_ground_truth_ids(tmp_path):
    gt, lesions, image_dir, _ = make_loader_files(tmp_path)

    with gt.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["image", *ISIC_CLASSES],
        )
        row = {"image": "ISIC_A", **{label: 0 for label in ISIC_CLASSES}}
        row["MEL"] = 1
        writer.writerow(row)

    with pytest.raises(ValueError, match="duplicate ground-truth"):
        load_isic_records(gt, lesions, image_dir)


def test_loader_rejects_non_one_hot_labels(tmp_path):
    gt, lesions, image_dir, _ = make_loader_files(tmp_path)

    rows = list(csv.DictReader(gt.open(encoding="utf-8")))
    rows[0]["MEL"] = "1"
    rows[0]["NV"] = "1"

    with gt.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", *ISIC_CLASSES])
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="not one-hot"):
        load_isic_records(gt, lesions, image_dir)


def test_loader_rejects_missing_image_file(tmp_path):
    gt, lesions, image_dir, _ = make_loader_files(tmp_path)
    (image_dir / "ISIC_A.jpg").unlink()

    with pytest.raises(FileNotFoundError, match="ISIC image is missing"):
        load_isic_records(gt, lesions, image_dir)


def test_loader_rejects_missing_lesion_mapping(tmp_path):
    gt, lesions, image_dir, _ = make_loader_files(tmp_path)

    rows = list(csv.DictReader(lesions.open(encoding="utf-8")))
    rows.pop()

    with lesions.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "lesion_id"])
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="Missing lesion ID"):
        load_isic_records(gt, lesions, image_dir)

@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf"), True],
)
def test_ratio_validation_rejects_non_finite_or_boolean_values(bad_value):
    ratios = {
        "train": 0.7,
        "validation": 0.15,
        "test": 0.15,
    }
    ratios["train"] = bad_value

    with pytest.raises(ValueError):
        _validate_ratios(ratios)
write_isic_splits,
def test_writer_creates_csvs_and_verified_provenance(tmp_path):
    records = make_records()
    splits = allocate_group_splits(records, seed=42, candidates=100)

    gt = tmp_path / "ground_truth.csv"
    lesions = tmp_path / "lesions.csv"
    gt.write_text("synthetic ground truth\n", encoding="utf-8")
    lesions.write_text("synthetic lesion grouping\n", encoding="utf-8")

    output = tmp_path / "output"
    provenance = write_isic_splits(
        splits, output, gt, lesions, records, seed=42, candidates=100
    )

    expected_files = {"train.csv", "validation.csv", "test.csv", "provenance.json"}
    assert {path.name for path in output.iterdir()} == expected_files

    saved = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    assert saved["validation"]["valid"] is True
    assert saved["seed"] == 42
    assert saved["ground_truth_sha256"] == hashlib.sha256(gt.read_bytes()).hexdigest()

    for filename, expected_hash in provenance["split_csv_sha256"].items():
        actual_hash = hashlib.sha256((output / filename).read_bytes()).hexdigest()
        assert actual_hash == expected_hash
def test_writer_refuses_non_empty_output_directory(tmp_path):
    records = make_records()
    splits = allocate_group_splits(records, seed=42, candidates=100)

    gt = tmp_path / "ground_truth.csv"
    lesions = tmp_path / "lesions.csv"
    gt.write_text("ground truth\n", encoding="utf-8")
    lesions.write_text("lesions\n", encoding="utf-8")

    output = tmp_path / "existing"
    output.mkdir()

    marker = output / "keep.txt"
    marker.write_text("preserve me", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_isic_splits(
            splits,
            output,
            gt,
            lesions,
            records,
        )

    assert marker.read_text(encoding="utf-8") == "preserve me"