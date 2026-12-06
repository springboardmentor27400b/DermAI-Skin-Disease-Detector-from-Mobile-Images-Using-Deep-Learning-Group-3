from __future__ import annotations

import json
import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from backend.ml.compare_models import rank_evaluations
from backend.ml.dataset import (
    build_class_mapping,
    build_leakage_groups,
    build_records,
    load_split_manifests,
    make_balanced_group_splits,
    summarize_split_support,
    validate_split_manifests,
)
from backend.ml.prepare_experiment import build_canonical_index_bytes, compute_file_sha256
from backend.ml.prepare_splits import (
    PHASE_A_EXPERIMENT_NAME,
    _validate_staged_split_summary,
    _validate_experiment_name,
    prepare_shared_splits,
)
from backend.ml.preprocessing import CANVAS_SIZE, prepare_pil_image
from backend.ml.train import build_parser as build_train_parser


def test_class_mapping_is_stable_and_does_not_drop_labels():
    assert build_class_mapping(["BCC", "MEL", "BCC", "ACK"]) == {
        "ACK": 0,
        "BCC": 1,
        "MEL": 2,
    }


def test_records_match_case_insensitively_and_report_corrupt_images(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.new("RGB", (24, 18), "tan").save(image_dir / "valid.PNG")
    (image_dir / "broken.png").write_bytes(b"not a real image")
    metadata_path = tmp_path / "metadata.csv"
    pd.DataFrame(
        [
            {"img_id": "VALID.png", "diagnostic": "BCC", "patient_id": "p1"},
            {"img_id": "broken.png", "diagnostic": "MEL", "patient_id": "p2"},
        ]
    ).to_csv(metadata_path, index=False)

    invalid_path = tmp_path / "reports" / "invalid_samples.csv"
    records = build_records(metadata_path, image_dir, invalid_report_path=invalid_path)

    assert len(records) == 1
    assert records.iloc[0]["diagnostic"] == "BCC"
    assert records.attrs["original_classes"] == {"BCC", "MEL"}
    invalid = pd.read_csv(invalid_path)
    assert invalid["img_id"].tolist() == ["broken.png"]
    assert "patient_id" not in invalid.columns


def test_leakage_groups_join_same_patient_and_identical_image_content():
    rows = pd.DataFrame(
        [
            {"patient_id": "p1", "image_content_hash": "hash-a"},
            {"patient_id": "p1", "image_content_hash": "hash-b"},
            {"patient_id": "p2", "image_content_hash": "hash-b"},
            {"patient_id": "p3", "image_content_hash": "hash-c"},
        ]
    )
    groups = build_leakage_groups(rows)
    assert groups.iloc[0] == groups.iloc[1] == groups.iloc[2]
    assert groups.iloc[3] != groups.iloc[0]


def test_patient_split_manifests_have_no_leakage_when_sklearn_is_installed(tmp_path):
    pytest.importorskip("sklearn")
    from backend.ml.dataset import make_split_manifests

    rows = []
    for patient_index in range(18):
        for class_index, label in enumerate(("ACK", "BCC", "MEL")):
            rows.append(
                {
                    "img_id": f"{patient_index}-{class_index}.png",
                    "image_path": f"{patient_index}-{class_index}.png",
                    "diagnostic": label,
                    "patient_id": f"patient-{patient_index}",
                    "lesion_id": f"lesion-{patient_index}-{class_index}",
                    "image_content_hash": f"hash-{patient_index}-{class_index}",
                }
            )
    records = pd.DataFrame(rows)
    first = make_split_manifests(records, tmp_path / "first", seed=7)
    second = make_split_manifests(records, tmp_path / "second", seed=7)

    patient_sets = {name: set(frame.patient_id) for name, frame in first.items()}
    assert not patient_sets["train"] & patient_sets["validation"]
    assert not patient_sets["train"] & patient_sets["test"]
    assert not patient_sets["validation"] & patient_sets["test"]
    assert all(set(frame.diagnostic) == {"ACK", "BCC", "MEL"} for frame in first.values())
    assert {name: frame.img_id.tolist() for name, frame in first.items()} == {
        name: frame.img_id.tolist() for name, frame in second.items()
    }
    manifest = json.loads((tmp_path / "first" / "split_manifest.json").read_text())
    assert "patient and byte-identical-image" in manifest["strategy"]


def _phase_b_records(patient_count: int = 120) -> pd.DataFrame:
    labels = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
    rows = []
    for patient_index in range(patient_count):
        label = labels[patient_index % len(labels)]
        image_hash = f"image-hash-{patient_index}"
        if patient_index in (0, 6):
            image_hash = "shared-identical-image"
        rows.append(
            {
                "img_id": f"patient-{patient_index:03d}.png",
                "image_path": f"images/patient-{patient_index:03d}.png",
                "diagnostic": label,
                "patient_id": f"patient-{patient_index:03d}",
                "lesion_id": f"lesion-{patient_index:03d}",
                "image_content_hash": image_hash,
            }
        )
    return pd.DataFrame(rows)


def _write_synthetic_shared_manifest(records, split_dir, splits):
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame[["img_id", "image_path", "diagnostic", "patient_id", "lesion_id"]].to_csv(
            split_dir / f"{name}.csv", index=False, encoding="utf-8", lineterminator="\n"
        )
    support = summarize_split_support(splits)
    total_rows = sum(item["rows"] for item in support.values())
    actual_splits = {
        name: {
            **support[name],
            "row_fraction": support[name]["rows"] / total_rows,
            "csv_sha256": compute_file_sha256(split_dir / f"{name}.csv"),
        }
        for name in ("train", "validation", "test")
    }
    manifest = {
        "experiment_name": split_dir.name,
        "phase": "Phase B - Shared Patient-Grouped Splits",
        "phase_a": {
            "experiment_name": PHASE_A_EXPERIMENT_NAME,
            "provenance_path": "phase_a/provenance.json",
            "metadata_path": "phase_a/experiment_metadata.csv",
            "canonical_index_sha256": "a" * 64,
            "source_metadata_sha256": "b" * 64,
            "exclusion_ledger_sha256": "c" * 64,
        },
        "seed": 42,
        "requested_fractions": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "balancing": {
            "algorithm": "synthetic candidate search",
            "objective": "synthetic balance objective",
            "test_candidates": 8,
            "validation_candidates_per_test_candidate": 4,
            "selected_balance_score": 0.125,
        },
        "grouping_method": "connected patient and image-hash components",
        "support_rules": {
            "minimum_class_patients_per_split": 1,
            "minimum_mel_patients_per_split": 3,
        },
        "actual_splits": actual_splits,
        "class_mapping": {
            label: index for index, label in enumerate(sorted(support["train"]["class_counts"]))
        },
        "software_versions": {"python": "3", "pandas": pd.__version__},
        "validation_summary": {
            "total_checks": 1,
            "all_passed": True,
            "checks": [{"check": "synthetic check", "status": "PASS", "detail": "ok"}],
        },
    }
    (split_dir / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_phase_b_group_allocator_is_deterministic_and_balances_patient_support():
    records = _phase_b_records()
    first, first_score = make_balanced_group_splits(
        records,
        seed=19,
        test_fraction=0.2,
        validation_fraction=0.2,
        test_candidates=12,
        validation_candidates=6,
        min_mel_patients_per_split=3,
    )
    second, second_score = make_balanced_group_splits(
        records,
        seed=19,
        test_fraction=0.2,
        validation_fraction=0.2,
        test_candidates=12,
        validation_candidates=6,
        min_mel_patients_per_split=3,
    )

    assert first_score == second_score
    assert {name: frame.img_id.tolist() for name, frame in first.items()} == {
        name: frame.img_id.tolist() for name, frame in second.items()
    }
    support = validate_split_manifests(
        records,
        first,
        min_mel_patients_per_split=3,
    )
    assert all(item["class_counts"].keys() == item["class_patient_counts"].keys() for item in support.values())
    assert all(item["class_patient_counts"]["MEL"] >= 3 for item in support.values())
    shared_image_splits = {
        name
        for name, frame in first.items()
        if set(frame["image_content_hash"]) & {"shared-identical-image"}
    }
    assert len(shared_image_splits) == 1


def test_phase_b_validation_rejects_patient_or_hash_leakage_and_incomplete_coverage():
    records = pd.DataFrame(
        [
            {
                "img_id": f"{split}-{label}.png",
                "diagnostic": label,
                "patient_id": f"{split}-{label}",
                "image_content_hash": f"hash-{split}-{label}",
            }
            for split in ("train", "validation", "test")
            for label in ("ACK", "BCC", "MEL")
        ]
    )
    splits = {
        name: records[records["img_id"].str.startswith(name)].copy()
        for name in ("train", "validation", "test")
    }
    patient_leak = records.copy()
    patient_validation_index = patient_leak.index[
        patient_leak["img_id"].eq("validation-ACK.png")
    ][0]
    patient_leak.loc[patient_validation_index, "patient_id"] = "train-ACK"
    patient_splits = {
        name: patient_leak[patient_leak["img_id"].str.startswith(name)].copy()
        for name in ("train", "validation", "test")
    }
    with pytest.raises(ValueError, match="Connected|Patient IDs"):
        validate_split_manifests(patient_leak, patient_splits, min_mel_patients_per_split=1)

    hash_leak = records.copy()
    hash_validation_index = hash_leak.index[hash_leak["img_id"].eq("validation-ACK.png")][0]
    hash_leak.loc[hash_validation_index, "image_content_hash"] = "hash-train-ACK"
    hash_splits = {name: part.drop(columns=["image_content_hash"]) for name, part in splits.items()}
    with pytest.raises(ValueError, match="Connected|Image SHA-256"):
        validate_split_manifests(hash_leak, hash_splits, min_mel_patients_per_split=1)

    valid = {
        name: records[records["img_id"].str.startswith(name)].copy()
        for name in ("train", "validation", "test")
    }
    valid["test"] = valid["test"].iloc[:-1]
    with pytest.raises(ValueError, match="do not equal source IDs"):
        validate_split_manifests(records, valid, min_mel_patients_per_split=1)


def test_phase_b_validation_enforces_minimum_mel_patient_support():
    records = pd.DataFrame(
        [
            {
                "img_id": f"{split}-{label}.png",
                "diagnostic": label,
                "patient_id": f"{split}-{label}",
                "image_content_hash": f"hash-{split}-{label}",
            }
            for split in ("train", "validation", "test")
            for label in ("ACK", "BCC", "MEL")
        ]
    )
    splits = {
        name: records[records["img_id"].str.startswith(name)].copy()
        for name in ("train", "validation", "test")
    }
    with pytest.raises(ValueError, match="below the minimum of 2"):
        validate_split_manifests(
            records,
            splits,
            min_class_patients_per_split=1,
            min_mel_patients_per_split=2,
        )


def test_phase_b_loads_shared_manifests_and_checks_compatibility(tmp_path):
    records = _phase_b_records()
    splits, _ = make_balanced_group_splits(
        records,
        seed=9,
        test_fraction=0.2,
        validation_fraction=0.2,
        test_candidates=12,
        validation_candidates=6,
    )
    manifest = _write_synthetic_shared_manifest(records, tmp_path, splits)
    loaded = load_split_manifests(records, tmp_path)
    assert {name: frame.img_id.tolist() for name, frame in splits.items()} == {
        name: frame.img_id.tolist() for name, frame in loaded.items()
    }

    train_path = tmp_path / "train.csv"
    train_frame = pd.read_csv(train_path)
    train_frame.loc[0, "diagnostic"] = "wrong-label"
    train_frame.to_csv(train_path, index=False)
    manifest["actual_splits"]["train"]["csv_sha256"] = compute_file_sha256(train_path)
    (tmp_path / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="diagnostic values do not match"):
        load_split_manifests(records, tmp_path)


def test_phase_b_loader_can_require_the_corrected_phase_a_identity(tmp_path):
    records = _phase_b_records()
    splits, _ = make_balanced_group_splits(
        records,
        seed=9,
        test_fraction=0.2,
        validation_fraction=0.2,
        test_candidates=12,
        validation_candidates=6,
    )
    _write_synthetic_shared_manifest(records, tmp_path, splits)

    with pytest.raises(ValueError, match="expected corrected Phase A index"):
        load_split_manifests(
            records,
            tmp_path,
            expected_phase_a_experiment_name=PHASE_A_EXPERIMENT_NAME,
            expected_phase_a_index_sha256="f" * 64,
        )
    with pytest.raises(ValueError, match="frozen experiment hash"):
        load_split_manifests(records, tmp_path, expected_manifest_sha256="f" * 64)
    with pytest.raises(ValueError, match="frozen Phase B hash"):
        load_split_manifests(
            records,
            tmp_path,
            expected_split_sha256={"train": "f" * 64},
        )


def test_phase_b_rejects_tampered_split_csv_hash(tmp_path):
    records = _phase_b_records()
    splits, _ = make_balanced_group_splits(
        records, seed=9, test_fraction=0.2, validation_fraction=0.2,
        test_candidates=12, validation_candidates=6,
    )
    _write_synthetic_shared_manifest(records, tmp_path, splits)
    with (tmp_path / "train.csv").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        load_split_manifests(records, tmp_path)


def test_phase_b_rejects_missing_or_malformed_split_manifest(tmp_path):
    records = _phase_b_records()
    with pytest.raises(FileNotFoundError, match="provenance manifest not found"):
        load_split_manifests(records, tmp_path)
    (tmp_path / "split_manifest.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="split_manifest.json is malformed"):
        load_split_manifests(records, tmp_path)


def test_phase_b_rejects_lesion_id_mismatch(tmp_path):
    records = _phase_b_records()
    splits, _ = make_balanced_group_splits(
        records, seed=9, test_fraction=0.2, validation_fraction=0.2,
        test_candidates=12, validation_candidates=6,
    )
    manifest = _write_synthetic_shared_manifest(records, tmp_path, splits)
    train_path = tmp_path / "train.csv"
    train = pd.read_csv(train_path)
    train.loc[0, "lesion_id"] = "different-lesion"
    train.to_csv(train_path, index=False)
    manifest["actual_splits"]["train"]["csv_sha256"] = compute_file_sha256(train_path)
    (tmp_path / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="lesion_id values do not match"):
        load_split_manifests(records, tmp_path)


def test_phase_b_staged_summary_rejects_incorrect_counts_and_fractions(tmp_path):
    records = _phase_b_records()
    splits, _ = make_balanced_group_splits(
        records, seed=9, test_fraction=0.2, validation_fraction=0.2,
        test_candidates=12, validation_candidates=6,
    )
    manifest = _write_synthetic_shared_manifest(records, tmp_path, splits)
    bad_count = json.loads(json.dumps(manifest["actual_splits"]))
    bad_count["train"]["rows"] += 1
    with pytest.raises(ValueError, match="train rows mismatch"):
        _validate_staged_split_summary(records, tmp_path, bad_count)
    bad_class_patients = json.loads(json.dumps(manifest["actual_splits"]))
    bad_class_patients["train"]["class_patient_counts"]["ACK"] += 1
    with pytest.raises(ValueError, match="train class_patient_counts mismatch"):
        _validate_staged_split_summary(records, tmp_path, bad_class_patients)
    bad_fraction = json.loads(json.dumps(manifest["actual_splits"]))
    bad_fraction["train"]["row_fraction"] += 0.1
    with pytest.raises(ValueError, match="train row_fraction mismatch"):
        _validate_staged_split_summary(records, tmp_path, bad_fraction)


def test_phase_b_refuses_existing_and_unsafe_output_names(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()
    existing = experiments_dir / "already-here"
    existing.mkdir()
    sentinel = existing / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _validate_experiment_name("already-here", experiments_dir)
    assert sentinel.read_text(encoding="utf-8") == "keep"
    for name in ("", ".", "..", "../outside", "nested/name", "nested\\name"):
        with pytest.raises(ValueError):
            _validate_experiment_name(name, experiments_dir)


def test_phase_b_prepares_readback_validated_manifests_and_provenance(tmp_path):
    labels = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    metadata_rows = []
    for index in range(120):
        image_id = f"sample-{index:03d}.png"
        Image.new("RGB", (4, 4), (index, index, index)).save(image_dir / image_id)
        metadata_rows.append(
            {
                "img_id": image_id,
                "diagnostic": labels[index % len(labels)],
                "patient_id": f"patient-{index:03d}",
                "lesion_id": f"lesion-{index:03d}",
            }
        )
    metadata = pd.DataFrame(metadata_rows)
    class_counts = {
        str(label): int(count)
        for label, count in metadata["diagnostic"].value_counts().items()
    }
    image_hashes = {
        row.img_id.casefold(): compute_file_sha256(image_dir / row.img_id)
        for row in metadata.itertuples(index=False)
    }
    index_hash = hashlib.sha256(
        build_canonical_index_bytes(metadata, image_hashes)
    ).hexdigest()

    source_rows = metadata.copy()
    for index in range(24):
        source_rows.loc[len(source_rows)] = {
            "img_id": f"excluded-{index:03d}.png",
            "diagnostic": labels[index % len(labels)],
            "patient_id": f"excluded-patient-{index:03d}",
            "lesion_id": f"excluded-lesion-{index:03d}",
        }
    source_metadata_path = tmp_path / "source_metadata.csv"
    source_rows.to_csv(source_metadata_path, index=False)

    phase_a_dir = tmp_path / "phase_a"
    phase_a_dir.mkdir()
    metadata.to_csv(phase_a_dir / "experiment_metadata.csv", index=False)
    excluded_ids = [f"excluded-{index:03d}.png" for index in range(24)]
    pd.DataFrame(
        [
            {"pair_id": index // 2 + 1, "img_id": image_id}
            for index, image_id in enumerate(excluded_ids)
        ]
    ).to_csv(phase_a_dir / "exclusion_ledger.csv", index=False)
    (phase_a_dir / "experiment_index_sha256.txt").write_text(index_hash + "\n", encoding="utf-8")
    provenance = {
        "experiment_name": PHASE_A_EXPERIMENT_NAME,
        "source_dataset": {
            "metadata_path": str(source_metadata_path),
            "metadata_sha256": compute_file_sha256(source_metadata_path),
            "total_rows": len(source_rows),
        },
        "derived_dataset": {
            "total_rows": len(metadata),
            "expected_rows": len(metadata),
            "actual_class_counts": class_counts,
            "expected_class_counts": class_counts,
            "canonical_index_sha256": index_hash,
        },
        "exclusion_policy": {"unique_excluded_img_ids": excluded_ids},
        "validation_summary": {"all_passed": True},
    }
    (phase_a_dir / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")

    output = prepare_shared_splits(
        phase_a_dir=phase_a_dir,
        image_dir=image_dir,
        source_metadata_path=source_metadata_path,
        experiments_dir=tmp_path / "experiments",
        experiment_name="phase_b_test_output",
        seed=13,
        test_fraction=0.2,
        validation_fraction=0.2,
        test_candidates=8,
        validation_candidates=4,
        min_mel_patients_per_split=2,
        expected_index_sha256=index_hash,
        expected_rows=120,
        expected_classes=set(labels),
        expected_class_counts=class_counts,
        expected_mel_patients=20,
        expected_source_rows=144,
    )

    output_dir = Path(output["experiment_dir"])
    assert {path.name for path in output_dir.iterdir()} == {
        "train.csv",
        "validation.csv",
        "test.csv",
        "split_manifest.json",
        "phase_b_validation_report.md",
    }
    manifest = json.loads((output_dir / "split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["phase_a"]["canonical_index_sha256"] == index_hash
    assert manifest["validation_summary"]["all_passed"] is True
    assert manifest["validation_summary"]["checks"] == output["validation_results"]
    assert manifest["actual_splits"]["train"]["rows"] + manifest["actual_splits"]["validation"]["rows"] + manifest["actual_splits"]["test"]["rows"] == 120
    for name in ("train", "validation", "test"):
        assert compute_file_sha256(output_dir / f"{name}.csv") == manifest["actual_splits"][name]["csv_sha256"]
    assert (output_dir / "phase_b_validation_report.md").read_text(encoding="utf-8")

    before_hashes = {
        path.name: compute_file_sha256(path) for path in output_dir.iterdir()
    }
    check_result = prepare_shared_splits(
        phase_a_dir=phase_a_dir,
        image_dir=image_dir,
        source_metadata_path=source_metadata_path,
        experiments_dir=output_dir.parent,
        experiment_name=output_dir.name,
        seed=13,
        test_fraction=0.2,
        validation_fraction=0.2,
        test_candidates=8,
        validation_candidates=4,
        min_mel_patients_per_split=2,
        expected_index_sha256=index_hash,
        expected_rows=120,
        expected_classes=set(labels),
        expected_class_counts=class_counts,
        expected_mel_patients=20,
        expected_source_rows=144,
        check_only=True,
    )
    assert check_result["canonical_index_sha256"] == index_hash
    assert before_hashes == {
        path.name: compute_file_sha256(path) for path in output_dir.iterdir()
    }


def test_train_parser_defaults_to_the_frozen_phase_a_and_phase_b_inputs():
    args = build_train_parser().parse_args([])
    from backend.ml.train import PHASE_A_METADATA, PHASE_B_SPLIT_DIR

    assert args.split_dir == PHASE_B_SPLIT_DIR
    assert args.metadata == PHASE_A_METADATA
    assert args.lr_scheduler_factor == 0.5
    assert args.lr_scheduler_patience == 2
    assert args.min_learning_rate == pytest.approx(1e-6)
    assert args.loss == "weighted_cross_entropy"
    assert args.focal_gamma == pytest.approx(2.0)


def test_training_scheduler_reduces_learning_rate_after_validation_plateau():
    import torch

    from backend.ml.train import create_validation_scheduler

    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    scheduler = create_validation_scheduler(
        optimizer, factor=0.5, patience=0, min_learning_rate=0.1
    )
    scheduler.step(1.0)
    scheduler.step(1.1)

    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.5)


def test_focal_loss_gamma_zero_matches_weighted_cross_entropy():
    import torch
    from torch.nn import CrossEntropyLoss
    from backend.ml.train import FocalLoss

    logits = torch.tensor([[2.0, 0.5, -0.5], [0.2, 1.5, 0.1]])
    targets = torch.tensor([0, 1])
    weights = torch.tensor([1.0, 2.0, 3.0])
    focal = FocalLoss(weight=weights, gamma=0.0)(logits, targets)
    cross_entropy = CrossEntropyLoss(weight=weights)(logits, targets)

    assert torch.allclose(focal, cross_entropy)


def test_focal_loss_rejects_negative_gamma():
    import torch
    from backend.ml.train import FocalLoss

    with pytest.raises(ValueError, match="non-negative"):
        FocalLoss(weight=torch.ones(3), gamma=-0.1)


def test_training_requires_a_frozen_split_before_reading_or_creating_output(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from backend.ml import train

    output = tmp_path / "new-experiment"
    monkeypatch.setattr(train, "seed_everything", lambda _seed: None)
    monkeypatch.setattr(train, "build_records", lambda *_args, **_kwargs: pytest.fail("must not read data"))
    args = SimpleNamespace(seed=42, split_dir=None, output=output)

    with pytest.raises(ValueError, match="requires the frozen Phase B"):
        train.run(args)
    assert not output.exists()


def test_training_validates_phase_a_hash_before_creating_output(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from backend.ml import train

    records = pd.DataFrame({"diagnostic": ["ACK", "BCC"]})
    records.attrs["original_classes"] = {"ACK", "BCC"}
    output = tmp_path / "new-experiment"
    monkeypatch.setattr(train, "seed_everything", lambda _seed: None)
    monkeypatch.setattr(train, "build_records", lambda *_args, **_kwargs: records)
    monkeypatch.setattr(train, "file_sha256", lambda _path: "tampered-metadata")
    args = SimpleNamespace(
        seed=42,
        split_dir=tmp_path / "frozen-splits",
        output=output,
        metadata=tmp_path / "phase-a.csv",
        images=tmp_path / "images",
    )

    with pytest.raises(ValueError, match="not the frozen corrected Phase A"):
        train.run(args)
    assert not output.exists()


def test_training_validates_exact_split_manifests_before_creating_output(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from backend.ml import train

    records = pd.DataFrame({"diagnostic": ["ACK", "BCC"]})
    records.attrs["original_classes"] = {"ACK", "BCC"}
    output = tmp_path / "new-experiment"
    split_dir = tmp_path / "frozen-splits"
    monkeypatch.setattr(train, "seed_everything", lambda _seed: None)
    monkeypatch.setattr(train, "build_records", lambda *_args, **_kwargs: records)
    monkeypatch.setattr(train, "file_sha256", lambda _path: train.PHASE_A_METADATA_SHA256)
    monkeypatch.setattr(train, "validate_corrected_phase_a_records", lambda *_args: None)

    def reject_synthetic_manifest(_records, received_dir, **kwargs):
        assert received_dir == split_dir
        assert kwargs["expected_experiment_name"] == train.PHASE_B_EXPERIMENT_NAME
        assert kwargs["expected_manifest_sha256"] == train.PHASE_B_MANIFEST_SHA256
        assert kwargs["expected_split_sha256"] == train.PHASE_B_SPLIT_SHA256
        raise ValueError("synthetic frozen manifest rejected")

    monkeypatch.setattr(train, "load_split_manifests", reject_synthetic_manifest)
    args = SimpleNamespace(
        seed=42,
        split_dir=split_dir,
        output=output,
        metadata=tmp_path / "phase-a.csv",
        images=tmp_path / "images",
    )

    with pytest.raises(ValueError, match="synthetic frozen manifest rejected"):
        train.run(args)
    assert not output.exists()


def test_evaluation_rejects_nonempty_output_before_loading_data_or_checkpoint(monkeypatch, tmp_path):
    from backend.ml import evaluate

    output = tmp_path / "existing-evaluation"
    output.mkdir()
    (output / "keep.txt").write_text("existing", encoding="utf-8")
    monkeypatch.setattr(evaluate, "build_records", lambda *_args, **_kwargs: pytest.fail("must not read data"))

    with pytest.raises(FileExistsError, match="output directory is not empty"):
        evaluate.run(tmp_path / "checkpoint.pt", tmp_path / "splits", output)
    assert (output / "keep.txt").read_text(encoding="utf-8") == "existing"


def test_inference_checkpoint_cache_reloads_after_checkpoint_changes(monkeypatch, tmp_path):
    import os
    from backend.ml import inference
    from app.routers import images

    checkpoint = tmp_path / "synthetic-checkpoint.pt"
    checkpoint.write_bytes(b"first")
    calls = []

    def fake_load(path):
        calls.append(Path(path).read_bytes())
        return (None, [], None, None, {"model_version": f"synthetic-{len(calls)}"})

    images._load_inference_model_cached.cache_clear()
    monkeypatch.setattr(inference, "load_classifier", fake_load)
    first = images._load_inference_model(str(checkpoint))
    old_stat = checkpoint.stat()
    checkpoint.write_bytes(b"other")
    os.utime(checkpoint, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 1_000_000_000))
    second = images._load_inference_model(str(checkpoint))
    images._load_inference_model_cached.cache_clear()

    assert first[4]["model_version"] == "synthetic-1"
    assert second[4]["model_version"] == "synthetic-2"
    assert calls == [b"first", b"other"]


def test_shared_preprocessing_preserves_aspect_ratio_and_rgb():
    source = Image.new("L", (80, 40), color=127)
    prepared = prepare_pil_image(source)
    assert prepared.mode == "RGB"
    assert prepared.size == (CANVAS_SIZE, CANVAS_SIZE)
    assert prepared.getpixel((256, 256)) == (127, 127, 127)
    assert prepared.getpixel((256, 0)) == (255, 255, 255)


def test_shared_preprocessing_applies_exif_orientation():
    source = Image.new("RGB", (80, 40), (120, 80, 40))
    exif = Image.Exif()
    exif[274] = 6
    encoded = BytesIO()
    source.save(encoded, format="JPEG", exif=exif)
    encoded.seek(0)
    source = Image.open(encoded)

    prepared = prepare_pil_image(source)

    assert prepared.size == (512, 512)
    oriented_pixel = prepared.getpixel((256, 225))
    assert all(abs(actual - expected) <= 2 for actual, expected in zip(oriented_pixel, (120, 80, 40)))
    assert prepared.getpixel((0, 256)) == (255, 255, 255)


def test_model_selection_uses_validation_metric_not_test_metric():
    result = rank_evaluations(
        [
            {
                "architecture": "resnet18",
                "best_validation_macro_f1": 0.7,
                "best_validation_loss": 0.9,
                "accuracy": 0.95,
                "macro_f1": 0.8,
                "weighted_f1": 0.9,
                "test_rows": 10,
                "test_manifest_sha256": "same",
            },
            {
                "architecture": "efficientnet_b0",
                "best_validation_macro_f1": 0.8,
                "best_validation_loss": 0.8,
                "accuracy": 0.7,
                "macro_f1": 0.6,
                "weighted_f1": 0.65,
                "test_rows": 10,
                "test_manifest_sha256": "same",
            },
        ]
    )
    assert result["selected_model"] == "efficientnet_b0"


def test_classification_metrics_include_balanced_accuracy_mcc_and_one_vs_rest_counts():
    from backend.ml.evaluate import summarize_classification_metrics

    metrics = summarize_classification_metrics(
        [0, 0, 1, 1, 2, 2],
        [0, 1, 1, 1, 0, 2],
        ["ACK", "BCC", "MEL"],
    )
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["balanced_accuracy"] == pytest.approx(2 / 3)
    assert -1 <= metrics["matthews_correlation_coefficient"] <= 1
    assert metrics["per_class"]["ACK"] == {
        "true_positive": 1,
        "true_negative": 3,
        "false_positive": 1,
        "false_negative": 1,
        "precision": 0.5,
        "recall": 0.5,
        "f1-score": 0.5,
        "sensitivity": 0.5,
        "specificity": 0.75,
        "support": 2,
    }
    assert metrics["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]


def test_classification_metrics_leave_missing_class_metrics_unavailable():
    from backend.ml.evaluate import summarize_classification_metrics

    metrics = summarize_classification_metrics([0, 0], [0, 0], ["ACK", "BCC"])

    assert metrics["class_coverage"] == {
        "observed": 1,
        "expected": 2,
        "missing": ["BCC"],
    }
    assert metrics["per_class"]["BCC"]["support"] == 0
    assert metrics["per_class"]["BCC"]["precision"] is None
    assert metrics["per_class"]["BCC"]["recall"] is None
    assert metrics["per_class"]["BCC"]["f1-score"] is None
    assert metrics["macro_precision"] is None
    assert metrics["macro_recall"] is None
    assert metrics["macro_f1"] is None
    assert metrics["balanced_accuracy"] is None
    assert metrics["weighted_f1"] == 1.0
    assert metrics["classification_report"]["BCC"]["precision"] is None


def test_classification_metrics_leave_zero_prediction_denominators_unavailable():
    from backend.ml.evaluate import summarize_classification_metrics

    metrics = summarize_classification_metrics([0, 1], [0, 0], ["ACK", "BCC"])

    assert metrics["per_class"]["BCC"]["precision"] is None
    assert metrics["per_class"]["BCC"]["recall"] == 0.0
    assert metrics["per_class"]["BCC"]["f1-score"] == 0.0
    assert metrics["weighted_precision"] is None
    assert metrics["weighted_recall"] == 0.5


@pytest.mark.parametrize(
    "targets,predictions,classes",
    [
        ([], [], ["ACK", "BCC"]),
        ([0], [], ["ACK", "BCC"]),
        ([0, 1], [0], ["ACK", "BCC"]),
        ([0, 2], [0, 1], ["ACK", "BCC"]),
        ([0, True], [0, 1], ["ACK", "BCC"]),
        ([0, 1], [0, 1], ["ACK", "ACK"]),
    ],
)
def test_classification_metrics_reject_invalid_inputs(targets, predictions, classes):
    from backend.ml.evaluate import summarize_classification_metrics

    with pytest.raises(ValueError):
        summarize_classification_metrics(targets, predictions, classes)


def test_evaluation_rejects_checkpoints_without_frozen_phase_provenance():
    from backend.ml.evaluate import validate_checkpoint_provenance
    from backend.ml.train import (
        PHASE_A_INDEX_SHA256,
        PHASE_A_METADATA_SHA256,
        PHASE_B_EXPERIMENT_NAME,
        PHASE_B_MANIFEST_SHA256,
        PHASE_B_SPLIT_SHA256,
    )

    with pytest.raises(ValueError, match="no experiment provenance"):
        validate_checkpoint_provenance({"architecture": "resnet18"})

    provenance = {
        "phase_a_experiment": PHASE_A_EXPERIMENT_NAME,
        "phase_a_canonical_index_sha256": PHASE_A_INDEX_SHA256,
        "metadata_sha256": PHASE_A_METADATA_SHA256,
        "phase_b_experiment": PHASE_B_EXPERIMENT_NAME,
        "phase_b_manifest_sha256": PHASE_B_MANIFEST_SHA256,
        "split_sha256": PHASE_B_SPLIT_SHA256,
    }
    assert validate_checkpoint_provenance({"model_version": "synthetic-run", "experiment_provenance": provenance}) == provenance


def _synthetic_checkpoint_provenance():
    from backend.ml.provenance import (
        PHASE_A_EXPERIMENT_NAME,
        PHASE_A_INDEX_SHA256,
        PHASE_A_METADATA_SHA256,
        PHASE_B_EXPERIMENT_NAME,
        PHASE_B_MANIFEST_SHA256,
        PHASE_B_SPLIT_SHA256,
    )

    return {
        "phase_a_experiment": PHASE_A_EXPERIMENT_NAME,
        "phase_a_canonical_index_sha256": PHASE_A_INDEX_SHA256,
        "metadata_sha256": PHASE_A_METADATA_SHA256,
        "phase_b_experiment": PHASE_B_EXPERIMENT_NAME,
        "phase_b_manifest_sha256": PHASE_B_MANIFEST_SHA256,
        "split_sha256": PHASE_B_SPLIT_SHA256,
    }


def test_application_checkpoint_loader_rejects_unverified_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from backend.ml.inference import load_classifier
    from backend.ml.models import create_classifier
    from backend.ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE

    model = create_classifier("baseline_cnn", num_classes=6, pretrained=False)
    checkpoint = tmp_path / "legacy.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "architecture": "baseline_cnn",
        "model_version": "legacy-run",
        "classes": ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"],
        "class_to_idx": {"ACK": 0, "BCC": 1, "MEL": 2, "NEV": 3, "SCC": 4, "SEK": 5},
        "input_size": INPUT_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
    }, checkpoint)

    with pytest.raises(ValueError, match="no experiment provenance"):
        load_classifier(checkpoint, device="cpu")


def test_application_checkpoint_loader_accepts_matching_synthetic_provenance(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from backend.ml.inference import load_classifier
    from backend.ml.models import create_classifier
    from backend.ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE

    model = create_classifier("baseline_cnn", num_classes=6, pretrained=False)
    checkpoint = tmp_path / "verified.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "architecture": "baseline_cnn",
        "model_version": "synthetic-run",
        "experiment_provenance": _synthetic_checkpoint_provenance(),
        "classes": ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"],
        "class_to_idx": {"ACK": 0, "BCC": 1, "MEL": 2, "NEV": 3, "SCC": 4, "SEK": 5},
        "input_size": INPUT_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
    }, checkpoint)

    loaded = load_classifier(checkpoint, device="cpu")
    assert loaded[1] == ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
    assert loaded[4]["model_version"] == "synthetic-run"


def test_application_checkpoint_loader_rejects_unrecognized_class_names(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from backend.ml.inference import load_classifier
    from backend.ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE

    checkpoint = tmp_path / "unsupported-classes.pt"
    torch.save({
        "architecture": "baseline_cnn",
        "model_version": "synthetic-run",
        "experiment_provenance": _synthetic_checkpoint_provenance(),
        "classes": ["normal", "abnormal"],
        "class_to_idx": {"normal": 0, "abnormal": 1},
        "input_size": INPUT_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
    }, checkpoint)

    with pytest.raises(ValueError, match="class list does not match"):
        load_classifier(checkpoint, device="cpu")


def test_model_comparison_rejects_different_test_manifests():
    with pytest.raises(ValueError, match="same recorded held-out test manifest"):
        rank_evaluations(
            [
                {"architecture": "a", "best_validation_macro_f1": 0.5, "accuracy": 0.5, "macro_f1": 0.5, "weighted_f1": 0.5, "test_rows": 1, "test_manifest_sha256": "one"},
                {"architecture": "b", "best_validation_macro_f1": 0.6, "accuracy": 0.6, "macro_f1": 0.6, "weighted_f1": 0.6, "test_rows": 1, "test_manifest_sha256": "two"},
            ]
        )


def test_model_evaluation_api_summary_contains_aggregate_metrics_only():
    from app.routers.ml import _evaluation_summary

    summary = _evaluation_summary(
        {
            "architecture": "resnet18",
            "model_version": "seed-42",
            "best_validation_macro_f1": 0.4,
            "test_rows": 12,
            "accuracy": 0.5,
            "macro_f1": 0.3,
            "classes": ["ACK", "BCC"],
            "per_class": {"ACK": {"support": 7, "sensitivity": 0.5}},
            "classification_report": {"ACK": {"precision": 0.6, "recall": 0.5, "f1-score": 0.55, "support": 7}},
            "confusion_matrix": [[4, 3], [3, 2]],
            "test_manifest_path": "private/path/test.csv",
            "sample_predictions": [{"patient_id": "must-not-leak"}],
        },
        {
            "experiment_name": "run-safe-name",
            "seed": 42,
            "batch_size": 2,
            "epochs_completed": 1,
            "private_path": "not-returned",
            "experiment_provenance": {
                "phase_b_experiment": "phase_b_shared_splits_20261113_s42",
                "phase_b_manifest_sha256": "a" * 64,
                "local_path": "not-returned",
            },
        },
        [{"epoch": 1, "train_loss": 1.4, "validation_loss": 1.3, "private_sample": "not-returned"}],
    )

    assert summary["architecture"] == "resnet18"
    assert summary["test_rows"] == 12
    assert summary["per_class"]["ACK"]["support"] == 7
    assert summary["classification_report"]["ACK"]["precision"] == 0.6
    assert summary["training_config"]["batch_size"] == 2
    assert summary["training_config"]["experiment_name"] == "run-safe-name"
    assert summary["experiment_provenance"]["phase_b_manifest_sha256"] == "a" * 64
    assert "local_path" not in summary["experiment_provenance"]
    assert summary["training_history"][0]["validation_loss"] == 1.3
    assert "test_manifest_path" not in summary
    assert "sample_predictions" not in summary
    assert "private_path" not in summary["training_config"]
    assert "private_sample" not in summary["training_history"][0]


def _write_validation_experiment(
    root,
    *,
    architecture="resnet18",
    malformed=False,
    history=None,
    config_updates=None,
    provenance_updates=None,
    class_mapping=None,
    directory_name=None,
):
    from backend.ml.provenance import (
        PHASE_A_EXPERIMENT_NAME,
        PHASE_A_INDEX_SHA256,
        PHASE_A_METADATA_SHA256,
        PHASE_B_EXPERIMENT_NAME,
        PHASE_B_MANIFEST_SHA256,
        PHASE_B_SPLIT_SHA256,
    )

    experiment_name = f"{architecture}_phase_a_b_seed42_run1"
    run_dir = root / (directory_name or experiment_name)
    run_dir.mkdir(parents=True)
    provenance = {
        "phase_a_experiment": PHASE_A_EXPERIMENT_NAME,
        "phase_a_canonical_index_sha256": PHASE_A_INDEX_SHA256,
        "metadata_sha256": PHASE_A_METADATA_SHA256,
        "phase_b_experiment": PHASE_B_EXPERIMENT_NAME,
        "phase_b_manifest_sha256": PHASE_B_MANIFEST_SHA256,
        "split_sha256": dict(PHASE_B_SPLIT_SHA256),
        "local_path": "must-not-leak",
    }
    provenance.update(provenance_updates or {})
    config = {
        "experiment_name": experiment_name,
        "run_id": "safe-run-id",
        "architecture": architecture,
        "pretrained": True,
        "device": "cuda",
        "seed": 42,
        "batch_size": 8,
        "learning_rate": 0.0001,
        "lr_scheduler": "ReduceLROnPlateau on validation loss",
        "lr_scheduler_factor": 0.5,
        "lr_scheduler_patience": 2,
        "min_learning_rate": 0.000001,
        "epochs_requested": 10,
        "epochs_completed": 2,
        "patience": 3,
        "private_path": "must-not-leak",
        "experiment_provenance": provenance,
    }
    config.update(config_updates or {})
    (run_dir / "training_config.json").write_text(json.dumps(config), encoding="utf-8")
    history = history or [
        {"epoch": 1, "train_loss": 1.4, "validation_loss": 1.3, "validation_accuracy": 0.5, "validation_macro_f1": 0.4, "learning_rate": 0.0001},
        {"epoch": 2, "train_loss": 1.2, "validation_loss": 1.1, "validation_accuracy": 0.6, "validation_macro_f1": 0.7, "learning_rate": 0.0001, "image_path": "must-not-leak"},
    ]
    history_path = run_dir / "training_history.json"
    history_path.write_text("{malformed" if malformed else json.dumps(history), encoding="utf-8")
    (run_dir / "class_mapping.json").write_text(json.dumps(class_mapping or {
        "ACK": 0, "BCC": 1, "MEL": 2, "NEV": 3, "SCC": 4, "SEK": 5,
    }), encoding="utf-8")
    return experiment_name


def test_validation_experiment_loader_uses_best_validation_row_and_safe_provenance(monkeypatch, tmp_path):
    from app.routers import ml

    name = _write_validation_experiment(tmp_path)
    monkeypatch.setattr(ml, "MODEL_ROOT", tmp_path)
    result = ml._validation_experiment("resnet18", name)

    assert result["validation_macro_f1"] == 0.7
    assert result["validation_loss"] == 1.1
    assert result["validation_accuracy"] == 0.6
    assert result["best_epoch"] == 2
    assert result["training_config"]["epochs_completed"] == 2
    assert result["experiment_provenance"]["split_sha256"]["validation"] == "dce37e8deb2cd5c3856ad50725d1cacaad0858ffe44a609a8e6d76bbe203948c"
    assert "local_path" not in result["experiment_provenance"]
    assert "private_path" not in result["training_config"]
    assert result["training_config"]["lr_scheduler"] == "ReduceLROnPlateau on validation loss"
    assert result["training_history"][-1]["learning_rate"] == 0.0001
    assert "image_path" not in result["training_history"][-1]


def test_validation_experiment_loader_skips_missing_malformed_and_wrong_architecture(monkeypatch, tmp_path):
    from app.routers import ml

    malformed_name = _write_validation_experiment(tmp_path, malformed=True)
    monkeypatch.setattr(ml, "MODEL_ROOT", tmp_path)
    assert ml._validation_experiment("resnet18", "missing") is None
    assert ml._validation_experiment("resnet18", malformed_name) is None
    assert ml._validation_experiment("efficientnet_b0", malformed_name) is None


@pytest.mark.parametrize("provenance_updates", [
    {"phase_a_experiment": "phase_a_other"},
    {"phase_a_canonical_index_sha256": "0" * 64},
    {"phase_b_experiment": "phase_b_other"},
    {"phase_b_manifest_sha256": "0" * 64},
    {"split_sha256": {"train": "0" * 64, "validation": "dce37e8deb2cd5c3856ad50725d1cacaad0858ffe44a609a8e6d76bbe203948c", "test": "a24b3c7660c2112c0e3811999c9bc6b07b3b88cb68aeba71a1ea14e328ee0856"}},
    {"split_sha256": {"train": "96755a9c1faa7449834e45ec4ac39123dd461181be53aaf7357f2b9a45bf0937", "validation": "dce37e8deb2cd5c3856ad50725d1cacaad0858ffe44a609a8e6d76bbe203948c"}},
])
def test_validation_experiment_loader_rejects_incorrect_frozen_hashes(monkeypatch, tmp_path, provenance_updates):
    from app.routers import ml

    name = _write_validation_experiment(tmp_path, provenance_updates=provenance_updates)
    monkeypatch.setattr(ml, "MODEL_ROOT", tmp_path)
    assert ml._validation_experiment("resnet18", name) is None


def test_validation_experiment_loader_rejects_wrong_names_missing_provenance_and_class_mapping(monkeypatch, tmp_path):
    from app.routers import ml

    wrong_name = _write_validation_experiment(
        tmp_path, config_updates={"experiment_name": "some-other-experiment"}
    )
    no_provenance = _write_validation_experiment(
        tmp_path, directory_name="missing-provenance", config_updates={"experiment_provenance": None}
    )
    bad_mapping = _write_validation_experiment(
        tmp_path,
        directory_name="wrong-class-mapping",
        class_mapping={"ACK": 0, "BCC": 1, "MEL": 2, "NEV": 3, "SCC": 4, "NORMAL": 5},
    )
    monkeypatch.setattr(ml, "MODEL_ROOT", tmp_path)
    assert ml._validation_experiment("resnet18", wrong_name) is None
    assert ml._validation_experiment("resnet18", no_provenance) is None
    assert ml._validation_experiment("resnet18", bad_mapping) is None


@pytest.mark.parametrize("row", [
    {"epoch": 0, "train_loss": 1, "validation_loss": 1, "validation_accuracy": 0.5, "validation_macro_f1": 0.5},
    {"epoch": 1, "train_loss": -0.1, "validation_loss": 1, "validation_accuracy": 0.5, "validation_macro_f1": 0.5},
    {"epoch": 1, "train_loss": 1, "validation_loss": -0.1, "validation_accuracy": 0.5, "validation_macro_f1": 0.5},
    {"epoch": 1, "train_loss": 1, "validation_loss": 1, "validation_accuracy": 1.1, "validation_macro_f1": 0.5},
    {"epoch": 1, "train_loss": 1, "validation_loss": 1, "validation_accuracy": 0.5, "validation_macro_f1": -0.1},
    {"epoch": 1, "train_loss": float("nan"), "validation_loss": 1, "validation_accuracy": 0.5, "validation_macro_f1": 0.5},
    {"epoch": 1, "train_loss": 1, "validation_loss": float("inf"), "validation_accuracy": 0.5, "validation_macro_f1": 0.5},
])
def test_validation_experiment_loader_rejects_invalid_or_nonfinite_metrics(monkeypatch, tmp_path, row):
    from app.routers import ml

    name = _write_validation_experiment(tmp_path, history=[row])
    monkeypatch.setattr(ml, "MODEL_ROOT", tmp_path)
    assert ml._validation_experiment("resnet18", name) is None


def test_validation_experiment_loader_uses_lower_loss_to_break_macro_f1_ties(monkeypatch, tmp_path):
    from app.routers import ml

    history = [
        {"epoch": 1, "train_loss": 1.4, "validation_loss": 0.9, "validation_accuracy": 0.61, "validation_macro_f1": 0.7},
        {"epoch": 2, "train_loss": 1.2, "validation_loss": 0.8, "validation_accuracy": 0.72, "validation_macro_f1": 0.7},
    ]
    name = _write_validation_experiment(tmp_path, history=history)
    monkeypatch.setattr(ml, "MODEL_ROOT", tmp_path)
    result = ml._validation_experiment("resnet18", name)
    assert result["best_epoch"] == 2
    assert result["validation_accuracy"] == 0.72


@pytest.mark.parametrize("config_updates", [
    {"run_id": ""},
    {"experiment_name": ""},
    {"epochs_completed": 0},
    {"epochs_requested": 0},
    {"batch_size": 0},
    {"learning_rate": float("inf")},
    {"patience": 0},
    {"lr_scheduler_factor": 1.0},
    {"lr_scheduler_patience": -1},
    {"min_learning_rate": -0.1},
])
def test_validation_experiment_loader_rejects_invalid_configuration(monkeypatch, tmp_path, config_updates):
    from app.routers import ml

    name = _write_validation_experiment(tmp_path, config_updates=config_updates)
    monkeypatch.setattr(ml, "MODEL_ROOT", tmp_path)
    assert ml._validation_experiment("resnet18", name) is None


def test_validation_experiment_loader_rejects_malformed_history_rows(monkeypatch, tmp_path):
    from app.routers import ml

    name = _write_validation_experiment(tmp_path, history=[{"epoch": 1}])
    monkeypatch.setattr(ml, "MODEL_ROOT", tmp_path)
    assert ml._validation_experiment("resnet18", name) is None


def test_validation_api_separates_latest_validation_from_historical_test_reports(monkeypatch, tmp_path):
    from app.routers import ml

    _write_validation_experiment(tmp_path)
    monkeypatch.setattr(ml, "MODEL_ROOT", tmp_path)
    monkeypatch.setattr(ml, "MODEL_EVALUATION_PATHS", {})
    result = ml.load_model_evaluation()

    assert result["selected_model"] == "resnet18"
    assert len(result["validation_experiments"]) == 1
    assert result["historical_test_reports"] == []
    assert result["latest_test_evaluation"] == "unavailable"
    assert result["models"] == result["historical_test_reports"]


def test_model_evaluation_endpoint_uses_existing_role_permission(monkeypatch):
    from types import SimpleNamespace

    from fastapi import HTTPException

    from app.routers import ml

    monkeypatch.setattr(ml, "load_model_evaluation", lambda: {"status": "unavailable", "models": []})
    with pytest.raises(HTTPException) as denied:
        ml.get_saved_model_evaluation(SimpleNamespace(role="researcher"))
    assert denied.value.status_code == 403
    assert ml.get_saved_model_evaluation(SimpleNamespace(role="data_scientist"))["status"] == "unavailable"


def test_tensor_preprocessing_and_inference_structure_when_torch_is_installed():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import torch
    from backend.ml.preprocessing import build_tensor_transform

    transform = build_tensor_transform(training=False)
    tensor = transform(prepare_pil_image(Image.new("RGB", (40, 20), "gray")))
    assert tuple(tensor.shape) == (3, 224, 224)
    assert torch.isfinite(tensor).all()


def test_inference_transform_is_deterministic_and_imagenet_normalized():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import torch
    from backend.ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD, build_tensor_transform

    transform = build_tensor_transform(training=False)
    canvas = prepare_pil_image(Image.new("RGB", (40, 20), (128, 128, 128)))
    first = transform(canvas)
    second = transform(canvas)
    expected = torch.tensor([
        ((128 / 255) - mean) / std
        for mean, std in zip(IMAGENET_MEAN, IMAGENET_STD)
    ])

    assert tuple(first.shape) == (3, 224, 224)
    assert torch.equal(first, second)
    assert torch.allclose(first[:, 112, 112], expected, atol=1e-5)


def test_each_supported_architecture_returns_one_logit_per_class_when_torch_is_installed():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import torch
    from backend.ml.models import create_classifier

    for architecture in (
        "baseline_cnn", "resnet18", "densenet121", "efficientnet_b0",
        "mobilenet_v3_small", "convnext_tiny", "vit_b_16", "swin_t",
    ):
        model = create_classifier(architecture, num_classes=3, pretrained=False).eval()
        with torch.inference_mode():
            logits = model(torch.zeros(1, 3, 224, 224))
        assert tuple(logits.shape) == (1, 3)


def test_deit_architecture_uses_optional_timm_support_when_installed():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("timm")
    import torch
    from backend.ml.models import create_classifier

    model = create_classifier("deit_tiny_patch16_224", num_classes=3, pretrained=False).eval()
    with torch.inference_mode():
        logits = model(torch.zeros(1, 3, 224, 224))
    assert tuple(logits.shape) == (1, 3)


def test_inference_returns_top_k_uncalibrated_scores_when_torch_is_installed():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import torch
    from backend.ml.inference import predict_image_bytes
    from backend.ml.preprocessing import build_tensor_transform

    class FixedScores(torch.nn.Module):
        def forward(self, _image):
            return torch.tensor([[0.1, 0.8, 0.2]])

    buffer = BytesIO()
    Image.new("RGB", (32, 32), "brown").save(buffer, format="PNG")
    loaded = (
        FixedScores(),
        ["ACK", "BCC", "MEL"],
        torch.device("cpu"),
        build_tensor_transform(training=False),
        {"model_version": "unit-test"},
    )
    result = predict_image_bytes(buffer.getvalue(), loaded, top_n=2)
    assert result["predicted_class"] == "BCC"
    assert [entry["class"] for entry in result["top_predictions"]] == ["BCC", "MEL"]
    assert "uncalibrated" in result["warning"]
    assert result["risk_assessment"]["status"] == "unavailable"
    assert result["risk_assessment"]["category"] is None
    assert "qualified healthcare professional" in result["recommendation"]


@pytest.mark.parametrize(
    "scores, expected_error",
    [
        ([[float("nan"), 0.8, 0.2]], "non-finite"),
        ([[float("inf"), 0.8, 0.2]], "non-finite"),
        ([[0.1, 0.8]], "output shape"),
    ],
)
def test_inference_rejects_nonfinite_or_mismatched_classifier_outputs(scores, expected_error):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import torch
    from backend.ml.inference import predict_image_bytes
    from backend.ml.preprocessing import build_tensor_transform

    class FixedScores(torch.nn.Module):
        def forward(self, _image):
            return torch.tensor(scores)

    buffer = BytesIO()
    Image.new("RGB", (32, 32), "brown").save(buffer, format="PNG")
    loaded = (
        FixedScores(), ["ACK", "BCC", "MEL"], torch.device("cpu"),
        build_tensor_transform(training=False), {"model_version": "unit-test"},
    )
    with pytest.raises(ValueError, match=expected_error):
        predict_image_bytes(buffer.getvalue(), loaded)


def test_grad_cam_returns_visual_explanation_and_predicted_class_when_torch_is_installed():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import torch
    from backend.ml.inference import grad_cam_image_bytes
    from backend.ml.preprocessing import build_tensor_transform

    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, kernel_size=3, padding=1),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(4, 2),
    ).eval()
    buffer = BytesIO()
    Image.new("RGB", (64, 48), "brown").save(buffer, format="PNG")
    loaded = (
        model,
        ["ACK", "BCC"],
        torch.device("cpu"),
        build_tensor_transform(training=False),
        {},
    )

    explanation, class_name = grad_cam_image_bytes(buffer.getvalue(), loaded)
    with Image.open(BytesIO(explanation)) as image:
        assert image.format == "PNG"
        assert image.size == (CANVAS_SIZE, CANVAS_SIZE)
    assert class_name in {"ACK", "BCC"}


def test_grad_cam_supports_all_production_architectures_when_torch_is_installed():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import torch
    from backend.ml.inference import grad_cam_image_bytes
    from backend.ml.models import create_classifier
    from backend.ml.preprocessing import build_tensor_transform

    buffer = BytesIO()
    Image.new("RGB", (64, 48), "brown").save(buffer, format="PNG")
    for architecture in ("baseline_cnn", "resnet18", "efficientnet_b0"):
        model = create_classifier(architecture, num_classes=2, pretrained=False).eval()
        loaded = (model, ["ACK", "BCC"], torch.device("cpu"), build_tensor_transform(False), {})
        explanation, class_name = grad_cam_image_bytes(buffer.getvalue(), loaded)
        with Image.open(BytesIO(explanation)) as image:
            assert image.format == "PNG"
            assert image.size == (CANVAS_SIZE, CANVAS_SIZE)
        assert class_name in {"ACK", "BCC"}


def test_grad_cam_rejects_models_without_convolutional_layers_when_torch_is_installed():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import torch
    from backend.ml.inference import grad_cam_image_bytes
    from backend.ml.preprocessing import build_tensor_transform

    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 224 * 224, 2)).eval()
    buffer = BytesIO()
    Image.new("RGB", (32, 32), "brown").save(buffer, format="PNG")
    loaded = (model, ["ACK", "BCC"], torch.device("cpu"), build_tensor_transform(False), {})
    with pytest.raises(RuntimeError, match="No convolutional layer"):
        grad_cam_image_bytes(buffer.getvalue(), loaded)
