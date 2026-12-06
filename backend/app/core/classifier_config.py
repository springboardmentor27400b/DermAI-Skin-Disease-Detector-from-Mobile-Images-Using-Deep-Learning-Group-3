"""Shared configuration and safe loading for the frozen classifier."""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = (
    BACKEND_DIR / "models" / "efficientnet_b0_phase_a_b_seed42_run1" / "best_model.pt"
)


def configured_classifier_path() -> Path:
    """Return the configured checkpoint, or the compatible project default."""
    configured_path = os.environ.get("DERMAI_MODEL_PATH")
    if configured_path and configured_path.strip():
        return Path(configured_path).expanduser()
    return DEFAULT_MODEL_PATH


def log_missing_classifier() -> None:
    logger.error("Classifier configuration error: selected checkpoint is missing or inaccessible.")


def load_configured_classifier(loader):
    """Load the selected checkpoint and log safe, actionable failure categories."""
    checkpoint = configured_classifier_path()
    if not checkpoint.is_file():
        log_missing_classifier()
        raise FileNotFoundError("Configured classifier checkpoint is unavailable.")
    try:
        return loader(str(checkpoint.resolve()))
    except ValueError as error:
        message = str(error).lower()
        if "provenance" in message or "frozen" in message:
            if "no experiment provenance" in message:
                logger.error("Classifier provenance validation failed: checkpoint has no provenance metadata.")
            else:
                logger.error("Classifier provenance validation failed: checkpoint does not match frozen Phase A/B inputs.")
        else:
            logger.error("Classifier checkpoint validation failed: metadata or model format is incompatible.")
        raise
    except OSError:
        logger.error("Classifier configuration error: selected checkpoint could not be read.")
        raise
