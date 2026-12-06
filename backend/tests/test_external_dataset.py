import csv
import json

import pytest
from PIL import Image

from backend.ml.external_dataset import ingest_external_dataset, validate_dataset_config


def _config(**updates):
    config = {
        "dataset_id": "synthetic-demo-v1",
        "source_url": "https://example.invalid/dataset",
        "license": "CC BY-NC 4.0",
        "license_verified": True,
        "usage_allowed": True,
        "image_column": "file",
        "label_column": "diagnosis",
        "patient_column": "patient",
        "label_mapping": {"melanoma": "MEL"},
    }
    config.update(updates)
    return config


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_config_requires_explicit_mapping_and_verified_usage():
    with pytest.raises(ValueError, match="verified"):
        validate_dataset_config(_config(license_verified=False))
    with pytest.raises(ValueError, match="explicit"):
        validate_dataset_config(_config(label_mapping={}))
    with pytest.raises(ValueError, match="frozen six classes"):
        validate_dataset_config(_config(label_mapping={"melanoma": "malignant"}))


def test_ingestion_preserves_source_labels_and_reports_duplicates_and_overlaps(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (24, 24), "red").save(images / "one.png")
    (images / "two.png").write_bytes((images / "one.png").read_bytes())
    metadata = tmp_path / "metadata.csv"
    rows = [
        {"file": "one.png", "diagnosis": "melanoma", "patient": "person-1"},
        {"file": "two.png", "diagnosis": "melanoma", "patient": "person-1"},
        {"file": "missing.png", "diagnosis": "melanoma", "patient": "person-2"},
    ]
    _write_csv(metadata, rows)

    baseline_images = tmp_path / "baseline_images"
    baseline_images.mkdir()
    (baseline_images / "baseline.png").write_bytes((images / "one.png").read_bytes())
    baseline_metadata = tmp_path / "baseline.csv"
    _write_csv(baseline_metadata, [{"img_id": "baseline.png", "patient_id": "person-1"}])

    output = tmp_path / "version-1"
    report = ingest_external_dataset(
        metadata_path=metadata,
        image_dir=images,
        config=_config(),
        output_dir=output,
        baseline_metadata_path=baseline_metadata,
        baseline_image_dir=baseline_images,
    )

    assert report["valid_images"] == 2
    assert report["invalid_images"] == 1
    assert report["mapped_class_counts"] == {"MEL": 2}
    assert len(report["exact_duplicates_within_source"]) == 1
    assert len(report["exact_overlaps_with_existing_dataset"]) == 2
    assert report["patient_ids_overlapping_existing_dataset"] == ["person-1"]
    assert report["patient_level_split_check"].startswith("not_applicable")
    manifest = list(csv.DictReader((output / "manifest.csv").open(encoding="utf-8")))
    assert manifest[0]["source_label"] == "melanoma"
    assert manifest[0]["target_label"] == "MEL"
    assert manifest[0]["valid_image"] == "True"
    assert manifest[2]["valid_image"] == "False"
    assert json.loads((output / "invalid_images.json").read_text(encoding="utf-8"))[0]["row"] == 4


def test_ingestion_refuses_unmapped_labels_and_existing_output(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (16, 16), "blue").save(images / "one.png")
    metadata = tmp_path / "metadata.csv"
    _write_csv(metadata, [{"file": "one.png", "diagnosis": "unknown", "patient": "p1"}])
    with pytest.raises(ValueError, match="Unmapped source diagnoses"):
        ingest_external_dataset(
            metadata_path=metadata, image_dir=images, config=_config(), output_dir=tmp_path / "out"
        )

    _write_csv(metadata, [{"file": "one.png", "diagnosis": "melanoma", "patient": "p1"}])
    existing = tmp_path / "occupied"
    existing.mkdir()
    (existing / "keep.txt").write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not empty"):
        ingest_external_dataset(
            metadata_path=metadata, image_dir=images, config=_config(), output_dir=existing
        )
    assert (existing / "keep.txt").read_text(encoding="utf-8") == "preserve"
