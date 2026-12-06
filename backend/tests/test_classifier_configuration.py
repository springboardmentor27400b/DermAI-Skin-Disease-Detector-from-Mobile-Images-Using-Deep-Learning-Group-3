import logging

import pytest

from app.core import classifier_config
from app.routers import cases, images
from backend.ml.provenance import (
    EXPECTED_CLASSES,
    PHASE_A_EXPERIMENT_NAME,
    PHASE_A_INDEX_SHA256,
    PHASE_A_METADATA_SHA256,
    PHASE_B_EXPERIMENT_NAME,
    PHASE_B_MANIFEST_SHA256,
    PHASE_B_SPLIT_SHA256,
    validate_checkpoint_provenance,
)


def test_unset_checkpoint_configuration_uses_provenance_valid_default(monkeypatch):
    monkeypatch.delenv("DERMAI_MODEL_PATH", raising=False)

    assert classifier_config.configured_classifier_path() == (
        classifier_config.BACKEND_DIR
        / "models"
        / "efficientnet_b0_phase_a_b_seed42_run1"
        / "best_model.pt"
    )


def test_existing_checkpoint_path_configuration_is_shared_by_both_routes(
    monkeypatch, tmp_path
):
    checkpoint = tmp_path / "configured.pt"
    checkpoint.write_bytes(b"metadata-only test fixture")
    monkeypatch.setenv("DERMAI_MODEL_PATH", str(checkpoint))

    assert images.load_configured_classifier is cases.load_configured_classifier
    validated = []

    def safe_loader(path):
        assert path == str(checkpoint.resolve())
        validated.append(validate_checkpoint_provenance({
            "model_version": "configured-model",
            "experiment_provenance": {
                "phase_a_experiment": PHASE_A_EXPERIMENT_NAME,
                "phase_a_canonical_index_sha256": PHASE_A_INDEX_SHA256,
                "metadata_sha256": PHASE_A_METADATA_SHA256,
                "phase_b_experiment": PHASE_B_EXPERIMENT_NAME,
                "phase_b_manifest_sha256": PHASE_B_MANIFEST_SHA256,
                "split_sha256": PHASE_B_SPLIT_SHA256,
            },
        }))
        return "loaded"

    assert classifier_config.load_configured_classifier(safe_loader) == "loaded"
    assert len(validated) == 1


def test_missing_checkpoint_configuration_is_logged_without_path(
    monkeypatch, tmp_path, caplog
):
    missing = tmp_path / "private" / "missing.pt"
    monkeypatch.delenv("DERMAI_MODEL_PATH", raising=False)
    monkeypatch.setattr(classifier_config, "DEFAULT_MODEL_PATH", missing)
    caplog.set_level(logging.ERROR, logger="app.core.classifier_config")

    with pytest.raises(FileNotFoundError):
        classifier_config.load_configured_classifier(lambda _path: pytest.fail("loader called"))

    assert "configuration error" in caplog.text.lower()
    assert str(missing) not in caplog.text


def test_provenance_rejection_has_a_distinct_safe_log(monkeypatch, tmp_path, caplog):
    checkpoint = tmp_path / "legacy.pt"
    checkpoint.write_bytes(b"test fixture")
    monkeypatch.setenv("DERMAI_MODEL_PATH", str(checkpoint))
    caplog.set_level(logging.ERROR, logger="app.core.classifier_config")

    def reject_legacy(_path):
        validate_checkpoint_provenance({"model_version": "legacy"})

    with pytest.raises(ValueError, match="no experiment provenance"):
        classifier_config.load_configured_classifier(reject_legacy)

    assert "provenance validation failed" in caplog.text.lower()
    assert str(checkpoint) not in caplog.text


def test_legacy_checkpoint_is_rejected_when_provenance_is_missing(tmp_path):
    torch = pytest.importorskip("torch")
    from backend.ml.inference import load_classifier

    legacy_checkpoint = tmp_path / "legacy.pt"
    torch.save({"architecture": "resnet18", "model_version": "legacy"}, legacy_checkpoint)

    with pytest.raises(ValueError, match="no experiment provenance"):
        load_classifier(legacy_checkpoint, device="cpu")


def test_frozen_phase_a_b_provenance_validator_accepts_expected_metadata():
    provenance = {
        "phase_a_experiment": PHASE_A_EXPERIMENT_NAME,
        "phase_a_canonical_index_sha256": PHASE_A_INDEX_SHA256,
        "metadata_sha256": PHASE_A_METADATA_SHA256,
        "phase_b_experiment": PHASE_B_EXPERIMENT_NAME,
        "phase_b_manifest_sha256": PHASE_B_MANIFEST_SHA256,
        "split_sha256": PHASE_B_SPLIT_SHA256,
    }

    assert validate_checkpoint_provenance(
        {"model_version": "configured-model", "experiment_provenance": provenance}
    ) == provenance
    assert EXPECTED_CLASSES == ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")


def test_selected_checkpoint_metadata_has_frozen_provenance_without_inference():
    torch = pytest.importorskip("torch")
    checkpoint_path = classifier_config.DEFAULT_MODEL_PATH
    if not checkpoint_path.is_file():
        pytest.skip("Local model artifacts are not present in this checkout.")

    metadata = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    provenance = validate_checkpoint_provenance(metadata)

    assert metadata["architecture"] == "efficientnet_b0"
    assert metadata["classes"] == list(EXPECTED_CLASSES)
    assert metadata["class_to_idx"] == {
        name: index for index, name in enumerate(EXPECTED_CLASSES)
    }
    assert provenance == metadata["experiment_provenance"]
