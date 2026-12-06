"""Opt-in integration check for a trained Task 1 checkpoint and held-out pair."""

from __future__ import annotations

from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from app.core import storage
from backend.ml.segmentation import load_segmentation_model, predict_binary_mask
from tests.conftest import auth_header, create_user


CHECKPOINT = Path(os.environ.get("DERMAI_SEGMENTATION_MODEL_PATH", ""))
IMAGE_PATH = Path(os.environ.get("DERMAI_SEGMENTATION_TEST_IMAGE", ""))
MASK_PATH = Path(os.environ.get("DERMAI_SEGMENTATION_TEST_MASK", ""))
pytestmark = pytest.mark.skipif(
    not (CHECKPOINT.is_file() and IMAGE_PATH.is_file() and MASK_PATH.is_file()),
    reason="Set model, image and mask environment variables for Task 1 integration verification.",
)


def test_trained_task1_model_runs_in_api_and_persists_mask_overlay_roi(
    client, db_session, monkeypatch, tmp_path
):
    from app.core.segmentation_service import _load_model

    default_checkpoint = (
        Path(__file__).resolve().parents[1]
        / "models"
        / "isic2018_task1_unet_cpu"
        / "best_model.pt"
    )
    if CHECKPOINT.resolve() == default_checkpoint.resolve():
        monkeypatch.delenv("DERMAI_SEGMENTATION_MODEL_PATH", raising=False)
    else:
        monkeypatch.setenv("DERMAI_SEGMENTATION_MODEL_PATH", str(CHECKPOINT.resolve()))
    monkeypatch.setattr(storage, "SEGMENTATION_DIR", tmp_path / "segmentation-runs")
    storage.SEGMENTATION_DIR.mkdir(parents=True)
    _load_model.cache_clear()

    loaded = load_segmentation_model(CHECKPOINT)
    assert loaded["device"].type == "cpu"
    with Image.open(IMAGE_PATH) as source:
        image = source.convert("RGB")
    with Image.open(MASK_PATH) as source:
        target = np.asarray(source.convert("L")) >= 128
    predicted_mask, metadata = predict_binary_mask(image, loaded)
    intersection = np.logical_and(predicted_mask, target).sum()
    union = np.logical_or(predicted_mask, target).sum()
    denominator = predicted_mask.sum() + target.sum()
    dice = float(2 * intersection / denominator) if denominator else 1.0
    iou = float(intersection / union) if union else 1.0

    patient = create_user(db_session, "real-segmentation@example.test", "patient")
    headers = auth_header(client, patient.email)
    response = client.post(
        "/images/segment",
        headers=headers,
        files={"file": (IMAGE_PATH.name, IMAGE_PATH.read_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["mode"] == "external_model"
    assert result["model"]["device"] == "cpu"
    assert result["model"]["version"] == metadata["model_version"]
    assert result["candidate_count"] > 0

    stored = client.get(f"/images/segmentations/{result['run_id']}", headers=headers)
    assert stored.status_code == 200
    stored_result = stored.json()
    assert stored_result["run_id"] == result["run_id"]
    for candidate in result["candidates"]:
        for artifact_name in ("mask_url", "overlay_url", "roi_url"):
            artifact = client.get(candidate[artifact_name], headers=headers)
            assert artifact.status_code == 200
            assert artifact.content.startswith(b"\x89PNG")
    overlay = client.get(result["overview_overlay_url"], headers=headers)
    assert overlay.status_code == 200
    assert overlay.content.startswith(b"\x89PNG")

    print(json.dumps({
        "image": IMAGE_PATH.name,
        "model_version": metadata["model_version"],
        "device": "cpu",
        "threshold": metadata["threshold"],
        "held_out_pair_dice": dice,
        "held_out_pair_iou": iou,
        "api_mode": stored_result["mode"],
        "candidate_count": result["candidate_count"],
        "artifacts_verified": ["mask", "overlay", "roi", "overview_overlay"],
    }, sort_keys=True))
