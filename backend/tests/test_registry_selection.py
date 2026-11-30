import json
from types import SimpleNamespace

from app.routers.registry import select_default_model


def model(version, validation_f1, verified=True):
    config = {}
    classes = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
    if verified:
        config = {
            "dataset_metadata_sha256": "dataset-hash",
            "split_sha256": "split-hash",
            "split_rows": {"train": 10, "validation": 4, "test": 4},
        }
    return SimpleNamespace(
        version=version,
        id=version,
        metrics=json.dumps({
            "classes": classes,
            "config": config,
            "best_validation": {"macro_f1": validation_f1},
        }),
    )


def test_clean_registry_prefers_reviewed_ensemble_to_higher_validation_candidate():
    ensemble = model("pad-ufes20-ensemble-v1", 0.5997)
    candidate = model("pad-ufes20-resnet50_multiscale_fusion", 0.6050)

    assert select_default_model([candidate, ensemble]) is ensemble


def test_registry_falls_back_to_validation_rank_when_reviewed_ensemble_is_unverified():
    unverified_ensemble = model("pad-ufes20-ensemble-v1", 0.5997, verified=False)
    candidate = model("pad-ufes20-resnet50_multiscale_fusion", 0.6050)

    assert select_default_model([unverified_ensemble, candidate]) is candidate
