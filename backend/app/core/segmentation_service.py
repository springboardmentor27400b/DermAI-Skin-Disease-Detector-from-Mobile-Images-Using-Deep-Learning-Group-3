"""Run and persist heuristic or externally trained lesion segmentation results."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from PIL import Image
import torch

from app.core import storage
from app.core.lesion_localization import segment_canonical_image


@lru_cache(maxsize=2)
def _load_model(checkpoint_path: str) -> dict:
    try:
        from backend.ml.segmentation import load_segmentation_model
    except ModuleNotFoundError:
        from ml.segmentation import load_segmentation_model
    return load_segmentation_model(Path(checkpoint_path))


def _public_result(result: dict, run_id: str) -> tuple[dict, dict[str, bytes]]:
    artifact_bytes: dict[str, bytes] = {
        "source": result["source_png"],
        "skin_mask": result["skin_region"]["mask_png"],
        "skin_overlay": result["skin_region"]["overlay_png"],
        "overview_overlay": result["overview_overlay_png"],
    }
    base = f"/images/segmentations/{run_id}/artifacts/"
    skin = {
        "status": result["skin_region"]["status"],
        "coverage_ratio": result["skin_region"]["coverage_ratio"],
        "mask_url": f"{base}skin_mask",
        "overlay_url": f"{base}skin_overlay",
    }
    candidates = []
    for candidate in result["candidates"]:
        candidate_key = candidate["id"].replace("-", "_")
        mask_key = f"{candidate_key}_mask"
        overlay_key = f"{candidate_key}_overlay"
        roi_key = f"{candidate_key}_roi"
        artifact_bytes[mask_key] = candidate["mask_png"]
        artifact_bytes[overlay_key] = candidate["overlay_png"]
        artifact_bytes[roi_key] = candidate["roi_png"]
        candidates.append({
            key: value for key, value in candidate.items()
            if not key.endswith("_png")
        } | {
            "mask_url": f"{base}{mask_key}",
            "overlay_url": f"{base}{overlay_key}",
            "roi_url": f"{base}{roi_key}",
        })

    response = {
        "run_id": run_id,
        "status": result["status"],
        "mode": result["mode"],
        "method": result["method"],
        "image_size": result["image_size"],
        "skin_region": skin,
        "candidate_count": result["candidate_count"],
        "candidates": candidates,
        "overview_overlay_url": f"{base}overview_overlay",
        "source_image_url": f"{base}source",
        "model": result["model"],
        "warning": result["warning"],
        "created_at": result["created_at"],
    }
    return response, artifact_bytes


def run_segmentation(
    canonical_image_bytes: bytes,
    *,
    owner_id: int,
    case_id: int | None = None,
    case_image_id: int | None = None,
) -> dict:
    """Run the configured external U-Net or the non-destructive heuristic fallback."""
    from datetime import datetime, timezone

    model_mask = None
    model_details = {
        "kind": "heuristic",
        "status": "checkpoint_not_configured",
        "version": None,
        "device": None,
        "calibrated": False,
    }
    warnings = []
    checkpoint_setting = os.environ.get("DERMAI_SEGMENTATION_MODEL_PATH", "").strip()
    if not checkpoint_setting:
        default_checkpoint = (
            Path(__file__).resolve().parents[2]
            / "models"
            / "isic2018_task1_unet_cpu"
            / "best_model.pt"
        )
        if default_checkpoint.is_file():
            checkpoint_setting = str(default_checkpoint)
    if checkpoint_setting:
        checkpoint_path = Path(checkpoint_setting)
        if not checkpoint_path.is_file():
            model_details["status"] = "checkpoint_missing_heuristic_fallback"
            warnings.append("Configured segmentation checkpoint is unavailable; heuristic candidates were used.")
        else:
            try:
                loaded = _load_model(str(checkpoint_path.resolve()))
                # Never select a workstation GPU implicitly. The API runtime is
                # CPU-only unless a future deployment explicitly opts in.
                loaded["device"] = torch.device("cpu")
                loaded["model"].to("cpu")
                with Image.open(BytesIO(canonical_image_bytes)) as source:
                    canonical = source.convert("RGB")
                try:
                    from backend.ml.segmentation import predict_binary_mask
                except ModuleNotFoundError:
                    from ml.segmentation import predict_binary_mask
                model_mask, prediction_metadata = predict_binary_mask(canonical, loaded)
                model_details = {
                    "kind": "external_unet",
                    "status": "external_checkpoint_inference",
                    "version": prediction_metadata["model_version"],
                    "device": prediction_metadata["device"],
                    "threshold": prediction_metadata["threshold"],
                    "mean_probability": prediction_metadata["mean_probability"],
                    "probabilities_calibrated": False,
                }
            except Exception as error:
                # Segmentation is optional; unexpected checkpoint/runtime failures
                # should not prevent the clearly labelled heuristic result.
                model_details["status"] = "model_unavailable_heuristic_fallback"
                warnings.append(f"The configured model could not run; heuristic candidates were used ({type(error).__name__}).")

    segmentation = segment_canonical_image(canonical_image_bytes, model_mask=model_mask)
    segmentation["mode"] = "external_model" if model_mask is not None else "heuristic"
    segmentation["model"] = model_details
    segmentation["created_at"] = datetime.now(timezone.utc).isoformat()
    if warnings:
        segmentation["warning"] += " " + " ".join(warnings)

    with Image.open(BytesIO(canonical_image_bytes)) as source:
        segmentation["source_png"] = _encode_source_png(source.convert("RGB"))
    run_id = uuid4().hex
    response, artifacts = _public_result(segmentation, run_id)
    run_dir = storage.SEGMENTATION_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    artifact_files = {}
    try:
        for key, content in artifacts.items():
            filename = f"{key}.png"
            (run_dir / filename).write_bytes(content)
            artifact_files[key] = filename
        record = {
            "owner_id": owner_id,
            "case_id": case_id,
            "case_image_id": case_image_id,
            "artifact_files": artifact_files,
            "result": response,
        }
        (run_dir / "result.json").write_text(json.dumps(record), encoding="utf-8")
    except OSError:
        # An incomplete artifact directory has no result.json and is not returned.
        raise
    return response


def _encode_source_png(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def load_segmentation_run(run_id: str) -> dict | None:
    if len(run_id) != 32 or any(character not in "0123456789abcdef" for character in run_id):
        return None
    record_path = storage.SEGMENTATION_DIR / run_id / "result.json"
    try:
        return json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def segmentation_artifact_path(run_id: str, artifact_key: str, record: dict) -> Path | None:
    filename = record.get("artifact_files", {}).get(artifact_key)
    if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith(".png"):
        return None
    path = storage.SEGMENTATION_DIR / run_id / filename
    return path if path.is_file() else None
