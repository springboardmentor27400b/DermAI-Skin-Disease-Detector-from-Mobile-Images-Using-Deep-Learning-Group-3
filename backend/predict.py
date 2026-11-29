from pathlib import Path
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple, Union
import threading

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

from preprocessing import (
    SkinImagePreprocessor,
    DEFAULT_TARGET_SIZE,
    get_default_preprocessor,
)


# File locations
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(
    os.environ.get("DERMAI_MODEL_PATH", str(BASE_DIR / "models" / "best_model.pth"))
)
MAPPING_PATH = BASE_DIR / "models" / "class_mapping.json"

DEVICE = torch.device("cpu")

# Canonical torchvision transform preserved for backward compatibility and Grad-CAM direct parity
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Production default preprocessor instance: direct resize, zero optical filters (100% legacy parity)
DEFAULT_PREPROCESSOR = SkinImagePreprocessor(
    target_size=DEFAULT_TARGET_SIZE,
    mode="direct_resize",
    enable_hair_removal=False,
    enable_clahe=False,
    enable_color_constancy=False,
    enable_lighting_normalization=False,
)

PREDICTION_DISCLAIMER = (
    "Experimental AI prediction only. "
    "This result is not a medical diagnosis."
)

# Canonical production model specification (Module 18 Harmonization)
CANONICAL_MODEL_VERSION = "1.0.0-resnet18-baseline"
MODEL_VERSION = CANONICAL_MODEL_VERSION
MODEL_ARCHITECTURE = "ResNet-18"

# -----------------------------------------------------------------------------
# Module 6 Phase 6.1: PAD-UFES-20 Clinical Disease Metadata & Categorization
# -----------------------------------------------------------------------------
DISEASE_METADATA: Dict[str, Dict[str, Any]] = {
    "ACK": {
        "code": "ACK",
        "name": "Actinic Keratosis",
        "category": "Pre-Malignant",
        "risk_level": "moderate",
        "clinical_description": (
            "Dysplastic keratinocytic lesion induced by chronic ultraviolet radiation; "
            "carries risk of malignant progression to squamous cell carcinoma."
        ),
    },
    "BCC": {
        "code": "BCC",
        "name": "Basal Cell Carcinoma",
        "category": "Malignant Neoplasm",
        "risk_level": "high",
        "clinical_description": (
            "Most common form of skin cancer; slow-growing locally destructive malignant "
            "neoplasm originating in epidermal basal cells."
        ),
    },
    "MEL": {
        "code": "MEL",
        "name": "Melanoma",
        "category": "Malignant Neoplasm",
        "risk_level": "high",
        "clinical_description": (
            "High-risk malignant neoplasm of melanocytic origin with rapid progression "
            "and potential for lymphatic and systemic metastasis."
        ),
    },
    "NEV": {
        "code": "NEV",
        "name": "Melanocytic Nevus",
        "category": "Benign Melanocytic",
        "risk_level": "low",
        "clinical_description": (
            "Common benign proliferation of melanocytes ('mole') presenting with uniform "
            "coloration, regular borders, and symmetrical geometry."
        ),
    },
    "SCC": {
        "code": "SCC",
        "name": "Squamous Cell Carcinoma",
        "category": "Malignant Neoplasm",
        "risk_level": "high",
        "clinical_description": (
            "Second most frequent skin cancer; malignant proliferation of squamous "
            "keratinocytes with invasive potential and regional nodal metastasis risk."
        ),
    },
    "SEK": {
        "code": "SEK",
        "name": "Seborrheic Keratosis",
        "category": "Benign Keratinocytic",
        "risk_level": "low",
        "clinical_description": (
            "Common non-cancerous benign keratinocytic skin growth with waxy or 'stuck-on' "
            "morphology, frequently observed on aging skin."
        ),
    },
}


def get_disease_metadata(class_code: str) -> Dict[str, Any]:
    """Return clinical metadata, category, and risk tier for a disease class code."""
    code_upper = str(class_code).upper().strip()
    if code_upper not in DISEASE_METADATA:
        raise ValueError(
            f"Unknown disease class code '{class_code}'. "
            f"Valid PAD-UFES-20 codes: {sorted(DISEASE_METADATA.keys())}"
        )
    return DISEASE_METADATA[code_upper].copy()


# Canonical 6 classes and validation tolerance
PAD_UFES_20_CLASSES = frozenset({"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"})
PROBABILITY_SUM_TOLERANCE = 0.05  # Absolute tolerance in percentage points for 6 two-decimal percentages


def validate_probability_distribution(
    probabilities: Dict[str, float],
    tolerance: float = PROBABILITY_SUM_TOLERANCE,
) -> None:
    """
    Validate that input is a valid 6-class PAD-UFES-20 percentage distribution.

    Requirements:
    1. Must be a dict containing exactly the six PAD-UFES-20 class codes:
       ACK, BCC, MEL, NEV, SCC, SEK.
    2. Each probability must be a finite numeric value (not bool, not string, not NaN, not +/-inf) between 0 and 100.
    3. The sum of all six probabilities must total approximately 100.0%, within tolerance.
    """
    if not isinstance(probabilities, dict):
        raise ValueError(
            f"Probabilities must be a dictionary, got {type(probabilities).__name__}."
        )

    provided_keys = set(probabilities.keys())
    if provided_keys != PAD_UFES_20_CLASSES:
        missing = sorted(list(PAD_UFES_20_CLASSES - provided_keys))
        unexpected = sorted(list(provided_keys - PAD_UFES_20_CLASSES))
        err_parts = []
        if missing:
            err_parts.append(f"missing classes: {missing}")
        if unexpected:
            err_parts.append(f"unexpected classes: {unexpected}")
        raise ValueError(
            f"Probabilities distribution must contain exactly the 6 PAD-UFES-20 classes {sorted(list(PAD_UFES_20_CLASSES))}. "
            f"Invalid keys ({'; '.join(err_parts)})."
        )

    for class_code, val in probabilities.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"Probability for class '{class_code}' must be a numeric value, got {type(val).__name__} ({val!r})."
            )
        if not math.isfinite(val):
            raise ValueError(
                f"Probability for class '{class_code}' must be finite, got {val!r}."
            )
        if val < 0.0 or val > 100.0:
            raise ValueError(
                f"Probability for class '{class_code}' must be between 0.0 and 100.0, got {val}."
            )

    total_prob = sum(float(val) for val in probabilities.values())
    if abs(total_prob - 100.0) > tolerance:
        raise ValueError(
            f"Probability distribution sum must be approximately 100.0% (within +/-{tolerance}% tolerance). "
            f"Got total sum of {total_prob:.4f}%. "
            f"(Note: raw 0-1 decimal distributions or unnormalized inputs are rejected; scale to 0-100%)."
        )


def get_top_n_predictions(
    probabilities: Dict[str, float],
    top_n: int = 3,
) -> List[Dict[str, Any]]:
    """
    Sort probabilities and return the Top-N ranked predictions.

    Parameters:
    -----------
    probabilities: Dict[str, float]
        Dictionary mapping disease class code to probability percentage (0-100).
    top_n: int
        Number of ranked predictions to return (must be between 1 and 6).

    Returns:
    --------
    List[Dict[str, Any]] containing rank, class_code, disease_name, probability, category, risk_level.
    """
    if not isinstance(top_n, int) or isinstance(top_n, bool):
        raise ValueError(f"top_n must be an integer, got {type(top_n).__name__}")

    # Validate full 6-class probability distribution
    validate_probability_distribution(probabilities)

    n_classes = len(probabilities)
    if top_n < 1 or top_n > n_classes:
        raise ValueError(
            f"top_n must be between 1 and {n_classes} (got {top_n})."
        )

    # Sort items descending by probability, breaking ties alphabetically by class code
    sorted_items = sorted(
        probabilities.items(),
        key=lambda item: (-float(item[1]), item[0])
    )

    ranked_predictions = []
    for rank, (code, prob) in enumerate(sorted_items[:top_n], start=1):
        meta = DISEASE_METADATA.get(code, {})
        ranked_predictions.append({
            "rank": rank,
            "class_code": code,
            "disease_name": meta.get("name", code),
            "probability": round(float(prob), 2),
            "category": meta.get("category", "Unknown"),
            "risk_level": meta.get("risk_level", "unknown"),
        })

    return ranked_predictions


def is_valid_probability_distribution(
    probabilities: Any,
    tolerance: float = PROBABILITY_SUM_TOLERANCE,
) -> bool:
    """
    Check if an input object is a valid 6-class PAD-UFES-20 percentage distribution.

    Returns True if valid, False otherwise without raising exceptions.
    Requires:
    1. A dictionary containing exactly the 6 PAD-UFES-20 class codes:
       ACK, BCC, MEL, NEV, SCC, SEK.
    2. Finite numeric values between 0.0 and 100.0 (no bool, no NaN, no inf).
    3. Sum totals approximately 100.0% within the specified tolerance.
    """
    if not isinstance(probabilities, dict):
        return False
    try:
        validate_probability_distribution(probabilities, tolerance=tolerance)
        return True
    except (ValueError, TypeError):
        return False


def compute_same_image_comparison(
    current_probabilities: Dict[str, float],
    current_risk_level: str,
    prior_prediction: Optional[Any] = None,
    current_quality_tier: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute descriptive same-image evaluation comparison for repeated model runs.
    Labels observations strictly as repeated model evaluations of the same photograph,
    never as biological lesion progression or healing.

    Three mutually exclusive states:
    1. baseline_only: When prior_prediction is None (initial run on this photograph).
    2. historical_record_limited: When prior_prediction exists but its probabilities
       are missing, incomplete, or invalid. Never substitutes missing probabilities with zero.
    3. same_image_compared: When both prior and current probabilities are valid 6-class
       distributions. Computes exact per-class deltas (current - prior).
    """
    disclaimer = (
        "Model output comparison across repeated evaluations of the same photograph. "
        "Score variations reflect computational inference and do not represent biological lesion progression."
    )
    evaluation_scope = "same_photograph_re_evaluation"

    # State 1: baseline_only
    if prior_prediction is None:
        quality_note = (
            f"Current photograph quality assessed as {current_quality_tier}."
            if current_quality_tier
            else None
        )
        return {
            "status": "baseline_only",
            "prior_prediction_id": None,
            "prior_created_at": None,
            "prior_prediction_timestamp": None,
            "prior_predicted_class": None,
            "prior_confidence": None,
            "prior_risk_level": None,
            "tier_changed": False,
            "class_probability_deltas": None,
            "probability_deltas": None,
            "evaluation_scope": evaluation_scope,
            "summary": "Initial model evaluation for this photograph. No prior evaluations available for comparison.",
            "disclaimer": disclaimer,
            "quality_note": quality_note,
        }

    # Helper to extract attributes from dict or ORM model
    def _extract_field(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    prior_id_raw = _extract_field(prior_prediction, "id")
    prior_id: Optional[int] = None
    if prior_id_raw is not None:
        try:
            prior_id = int(prior_id_raw)
        except (ValueError, TypeError):
            prior_id = None

    prior_created_raw = _extract_field(prior_prediction, "created_at")
    prior_created_str: Optional[str] = None
    if hasattr(prior_created_raw, "isoformat"):
        prior_created_str = prior_created_raw.isoformat()
    elif isinstance(prior_created_raw, str):
        prior_created_str = prior_created_raw.strip()

    prior_predicted_class_raw = _extract_field(prior_prediction, "predicted_class")
    prior_predicted_class = str(prior_predicted_class_raw) if prior_predicted_class_raw is not None else None

    prior_conf_raw = _extract_field(prior_prediction, "confidence")
    prior_confidence: Optional[float] = None
    if prior_conf_raw is not None:
        if isinstance(prior_conf_raw, (int, float)):
            prior_confidence = round(float(prior_conf_raw), 4)
        elif isinstance(prior_conf_raw, str):
            try:
                prior_confidence = round(float(prior_conf_raw.strip().rstrip("%")), 4)
            except (ValueError, TypeError):
                prior_confidence = None

    # Extract prior risk level from risk_stratification or directly
    prior_risk_strat = _extract_field(prior_prediction, "risk_stratification")
    prior_risk_level: Optional[str] = None
    if isinstance(prior_risk_strat, dict):
        prior_risk_level = prior_risk_strat.get("overall_risk_level")
    elif hasattr(prior_risk_strat, "overall_risk_level"):
        prior_risk_level = getattr(prior_risk_strat, "overall_risk_level")
    if not prior_risk_level:
        prior_risk_level = _extract_field(prior_prediction, "overall_risk_level")
    if prior_risk_level is not None:
        prior_risk_level = str(prior_risk_level).lower()

    # Tier changed check
    tier_changed = False
    if prior_risk_level and current_risk_level:
        tier_changed = (prior_risk_level.lower() != current_risk_level.lower())

    # Extract and validate prior probabilities
    prior_probs = _extract_field(prior_prediction, "probabilities")
    has_valid_prior_probs = is_valid_probability_distribution(prior_probs)
    has_valid_current_probs = is_valid_probability_distribution(current_probabilities)

    quality_note_parts = []
    if current_quality_tier:
        quality_note_parts.append(f"Current photograph quality: {current_quality_tier}.")

    # State 2: historical_record_limited (never substitute missing probabilities with zero)
    if not has_valid_prior_probs or not has_valid_current_probs:
        quality_note_parts.append(
            "Preceding evaluation does not contain a complete, validated 6-class probability distribution."
        )
        return {
            "status": "historical_record_limited",
            "prior_prediction_id": prior_id,
            "prior_created_at": prior_created_str,
            "prior_prediction_timestamp": prior_created_str,
            "prior_predicted_class": prior_predicted_class,
            "prior_confidence": prior_confidence,
            "prior_risk_level": prior_risk_level,
            "tier_changed": tier_changed,
            "class_probability_deltas": None,
            "probability_deltas": None,
            "evaluation_scope": evaluation_scope,
            "summary": "Prior evaluation recorded, but full probability distribution is unavailable. Class-level score deltas cannot be computed.",
            "disclaimer": disclaimer,
            "quality_note": " ".join(quality_note_parts) if quality_note_parts else None,
        }

    # State 3: same_image_compared
    deltas: Dict[str, float] = {}
    for code in sorted(PAD_UFES_20_CLASSES):
        curr_val = float(current_probabilities[code])
        prev_val = float(prior_probs[code])
        deltas[code] = round(curr_val - prev_val, 2)

    tier_labels = {"high": "High Risk", "moderate": "Moderate Risk", "low": "Low Risk"}
    prior_label = tier_labels.get(prior_risk_level, prior_risk_level.capitalize() if prior_risk_level else "Unknown")
    curr_label = tier_labels.get(current_risk_level.lower(), current_risk_level.capitalize())

    if tier_changed:
        summary = (
            f"Repeated evaluation of the same photograph shows risk tier change from {prior_label} to {curr_label}. "
            f"Probability deltas computed across all 6 classes."
        )
    else:
        summary = (
            f"Repeated evaluation of the same photograph shows risk tier remains {curr_label}. "
            f"Probability deltas computed across all 6 classes."
        )

    return {
        "status": "same_image_compared",
        "prior_prediction_id": prior_id,
        "prior_created_at": prior_created_str,
        "prior_prediction_timestamp": prior_created_str,
        "prior_predicted_class": prior_predicted_class,
        "prior_confidence": prior_confidence,
        "prior_risk_level": prior_risk_level,
        "tier_changed": tier_changed,
        "class_probability_deltas": deltas,
        "probability_deltas": deltas,
        "evaluation_scope": evaluation_scope,
        "summary": summary,
        "disclaimer": disclaimer,
        "quality_note": " ".join(quality_note_parts) if quality_note_parts else None,
    }


def calculate_risk_stratification(
    probabilities: Dict[str, float],
    quality_tier: Optional[str] = None,
    quality_gate_passed: Optional[bool] = None,
    override_used: bool = False,
    prediction_scope: Optional[str] = None,
    morphometrics: Optional[Dict[str, Any]] = None,
    quality_assessed: Optional[bool] = None,
    prior_prediction: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Compute aggregate category risk distribution and clinical risk tier (Module 8).

    Scientific aggregate categories:
    - Malignant Neoplasm Risk: MEL + BCC + SCC
    - Pre-Malignant Risk: ACK
    - Benign Lesion Risk: NEV + SEK

    Tier precedence:
    1. If malignant_prob >= 40.0% => overall_risk = "high"
    2. Otherwise, if any of:
       - premalignant_prob >= 40.0%
       - malignant_prob >= 15.0%
       - (malignant_prob + premalignant_prob) >= 25.0% (experimental engineering heuristic)
       => overall_risk = "moderate"
    3. Otherwise => overall_risk = "low"
    """
    # Validate full 6-class probability distribution
    validate_probability_distribution(probabilities)

    malignant_prob = round(
        float(probabilities["MEL"] + probabilities["BCC"] + probabilities["SCC"]),
        2,
    )
    premalignant_prob = round(float(probabilities["ACK"]), 2)
    benign_prob = round(
        float(probabilities["NEV"] + probabilities["SEK"]),
        2,
    )

    # Determine overall clinical risk tier based on biological severity and aggregate probabilities
    combined_non_benign = malignant_prob + premalignant_prob

    if malignant_prob >= 40.0:
        overall_risk = "high"
    elif (
        premalignant_prob >= 40.0
        or malignant_prob >= 15.0
        or combined_non_benign >= 25.0
    ):
        overall_risk = "moderate"
    else:
        overall_risk = "low"

    # Clinical contextual explanation distinguishing statistical score grouping from clinical risk
    clinical_risk_note = (
        "Model confidence reflects statistical classifier certainty across 6 trained classes. "
        "Clinical risk tier reflects experimental score aggregation across disease groups (Malignant, Pre-Malignant, Benign) "
        "using experimental engineering thresholds. This is not a medical diagnosis; these thresholds are not clinically validated."
    )

    # Authoritative review triggers determination
    review_reasons: List[str] = []
    review_required: Optional[bool] = None
    review_status: str = "unspecified"

    # Context assessment:
    # 1. Explicit unassessed quality: quality_assessed is explicitly False or quality_tier indicates unassessed
    if quality_assessed is False or quality_tier in ("quality_unassessed", "unassessed", "Not Assessed"):
        review_required = True
        review_status = "quality_unassessed"
        review_reasons.append("Photographic quality was not assessed; input image integrity cannot be verified.")
    elif quality_tier == "Poor Quality":
        review_required = True
        review_status = "requires_clinical_review"
        review_reasons.append(
            "Photographic quality was classified as Poor Quality (processed under authorized clinical override). "
            "Optical artifacts may impair automated feature extraction."
        )
    elif quality_tier in ("Good Quality", "Acceptable Quality"):
        review_required = False
        review_status = "not_required"

    # 2. Single-image full-frame fallback review trigger
    if prediction_scope == "full_frame_fallback":
        review_required = True
        if review_status != "quality_unassessed":
            review_status = "requires_clinical_review"
        review_reasons.append("No localized lesion candidate detected; inference performed on full-frame fallback.")

    # 3. Descriptive morphometrics summary (remains strictly descriptive, does NOT trigger review_required)
    morphometrics_summary: Optional[Dict[str, Any]] = None
    if morphometrics is not None and isinstance(morphometrics, dict):
        m_status = morphometrics.get("status", "available")
        m_notes = list(morphometrics.get("limitations", []))
        if m_status == "unreliable_mask" and not m_notes:
            m_notes.append("Segmentation mask is unreliable; geometric morphometrics omitted.")
        morphometrics_summary = {
            "status": m_status,
            "asymmetry_observed": morphometrics.get("asymmetry"),
            "border_observed": morphometrics.get("border"),
            "color_observed": morphometrics.get("color"),
            "diameter_observed": morphometrics.get("diameter"),
            "notes": m_notes,
        }
    elif morphometrics is None and (quality_tier is not None or quality_assessed is not None or prediction_scope is not None):
        morphometrics_summary = {
            "status": "not_evaluated",
            "asymmetry_observed": None,
            "border_observed": None,
            "color_observed": None,
            "diameter_observed": None,
            "notes": ["Morphometric analysis was not requested for this evaluation."],
        }

    # 4. Deterministic derived presentation model
    clinical_decision_support: Optional[Dict[str, Any]] = None
    if review_required is not None:
        tier_labels = {"high": "High Risk", "moderate": "Moderate Risk", "low": "Low Risk"}
        baseline_label = tier_labels.get(overall_risk, "Low Risk")

        if review_required:
            display_tier = "Requires Clinical Review"
            summary_stmt = (
                f"Requires Clinical Review ({baseline_label} Baseline): Automated assessment requires clinical review "
                f"due to contextual or photographic quality limitations ({'; '.join(review_reasons)})."
            )
        else:
            display_tier = baseline_label
            summary_stmt = (
                f"Experimental model output indicates {baseline_label} based on aggregate class scores. "
                f"Input photographic quality verified as {quality_tier}."
            )

        clinical_decision_support = {
            "display_tier": display_tier,
            "baseline_tier_label": baseline_label,
            "summary_statement": summary_stmt,
            "guidance_statement": (
                "Clinical interpretation and any follow-up decisions should be determined by a qualified healthcare professional. "
                "This experimental model output is an investigational decision-support aid and must not replace professional clinical assessment."
            ),
            "disclaimer": "DermAI is an investigational decision-support tool, not a certified medical diagnostic device.",
        }

    # 5. Same-image historical comparison (Module 8 longitudinal context)
    historical_analysis = compute_same_image_comparison(
        current_probabilities=probabilities,
        current_risk_level=overall_risk,
        prior_prediction=prior_prediction,
        current_quality_tier=quality_tier,
    )

    return {
        "overall_risk_level": overall_risk,
        "risk_distribution": {
            "malignant": malignant_prob,
            "pre_malignant": premalignant_prob,
            "benign": benign_prob,
        },
        "clinical_risk_note": clinical_risk_note,
        "review_required": review_required,
        "review_status": review_status,
        "review_reasons": review_reasons,
        "morphometrics_summary": morphometrics_summary,
        "clinical_decision_support": clinical_decision_support,
        "historical_analysis": historical_analysis,
    }


# Thread-safe singleton model cache to prevent duplicate PyTorch model instances in RAM
_MODEL_LOCK = threading.Lock()
_CACHED_MODEL: Optional[Tuple[nn.Module, Dict[int, str]]] = None


def load_model(reload: bool = False) -> Tuple[nn.Module, Dict[int, str]]:
    """Load the saved DermAI classification model with thread-safe singleton caching."""
    global _CACHED_MODEL

    if _CACHED_MODEL is not None and not reload:
        return _CACHED_MODEL

    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and not reload:
            return _CACHED_MODEL

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        if not MAPPING_PATH.is_file():
            raise FileNotFoundError(f"Class mapping not found: {MAPPING_PATH}")

        with open(MAPPING_PATH, "r", encoding="utf-8") as file:
            class_to_idx = json.load(file)

        idx_to_class = {
            int(index): name for name, index in class_to_idx.items()
        }

        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))

        state_dict = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()

        _CACHED_MODEL = (model, idx_to_class)
        return _CACHED_MODEL


def predict_image(
    image_path: Union[str, Path],
    preprocessor: Optional[SkinImagePreprocessor] = None,
    top_n: int = 3,
    quality_tier: Optional[str] = None,
    quality_gate_passed: Optional[bool] = None,
    override_used: bool = False,
    prediction_scope: Optional[str] = None,
    morphometrics: Optional[Dict[str, Any]] = None,
    quality_assessed: Optional[bool] = None,
    prior_prediction: Optional[Any] = None,
) -> Dict[str, Any]:
    """Return an experimental prediction, Top-N differential, and class probabilities for a skin image file."""

    model, idx_to_class = load_model()
    engine = preprocessor or DEFAULT_PREPROCESSOR

    # Ingest file, apply standardized direct-resize preprocessing, and extract normalized tensor
    image_tensor, _ = engine.preprocess_tensor(
        image_path,
        normalize=True,
        add_batch_dim=True,
    )
    image_tensor = image_tensor.to(DEVICE)

    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

        predicted_index = int(probabilities.argmax().item())
        predicted_class = idx_to_class[predicted_index]
        confidence = float(probabilities[predicted_index].item())

        class_probabilities = {
            idx_to_class[idx]: round(float(prob.item()) * 100, 2)
            for idx, prob in enumerate(probabilities)
        }

    meta = get_disease_metadata(predicted_class)
    top_predictions = get_top_n_predictions(class_probabilities, top_n=top_n)
    risk_stratification = calculate_risk_stratification(
        class_probabilities,
        quality_tier=quality_tier,
        quality_gate_passed=quality_gate_passed,
        override_used=override_used,
        prediction_scope=prediction_scope,
        morphometrics=morphometrics,
        quality_assessed=quality_assessed,
        prior_prediction=prior_prediction,
    )

    return {
        "predicted_class": predicted_class,
        "disease_name": meta["name"],
        "disease_category": meta["category"],
        "risk_level": meta["risk_level"],
        "confidence": round(confidence * 100, 2),
        "model_version": CANONICAL_MODEL_VERSION,
        "model_architecture": MODEL_ARCHITECTURE,
        "probabilities": class_probabilities,
        "top_predictions": top_predictions,
        "risk_stratification": risk_stratification,
        "message": PREDICTION_DISCLAIMER,
    }


def predict_uploaded_image(
    image: Image.Image,
    preprocessor: Optional[SkinImagePreprocessor] = None,
    top_n: int = 3,
    quality_tier: Optional[str] = None,
    quality_gate_passed: Optional[bool] = None,
    override_used: bool = False,
    prediction_scope: Optional[str] = None,
    morphometrics: Optional[Dict[str, Any]] = None,
    quality_assessed: Optional[bool] = None,
    prior_prediction: Optional[Any] = None,
) -> Dict[str, Any]:
    """Predict the class, Top-N differential, and 6-class probability distribution of an uploaded PIL image."""

    model, idx_to_class = load_model()
    engine = preprocessor or DEFAULT_PREPROCESSOR

    # Ingest PIL image, apply standardized direct-resize preprocessing, and extract normalized tensor
    image_tensor, _ = engine.preprocess_tensor(
        image,
        normalize=True,
        add_batch_dim=True,
    )
    image_tensor = image_tensor.to(DEVICE)

    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

        predicted_index = int(probabilities.argmax().item())
        predicted_class = idx_to_class[predicted_index]
        confidence = float(probabilities[predicted_index].item())

        class_probabilities = {
            idx_to_class[idx]: round(float(prob.item()) * 100, 2)
            for idx, prob in enumerate(probabilities)
        }

    meta = get_disease_metadata(predicted_class)
    top_predictions = get_top_n_predictions(class_probabilities, top_n=top_n)
    risk_stratification = calculate_risk_stratification(
        class_probabilities,
        quality_tier=quality_tier,
        quality_gate_passed=quality_gate_passed,
        override_used=override_used,
        prediction_scope=prediction_scope,
        morphometrics=morphometrics,
        quality_assessed=quality_assessed,
        prior_prediction=prior_prediction,
    )

    return {
        "predicted_class": predicted_class,
        "disease_name": meta["name"],
        "disease_category": meta["category"],
        "risk_level": meta["risk_level"],
        "confidence": round(confidence * 100, 2),
        "model_version": CANONICAL_MODEL_VERSION,
        "model_architecture": MODEL_ARCHITECTURE,
        "probabilities": class_probabilities,
        "top_predictions": top_predictions,
        "risk_stratification": risk_stratification,
        "message": PREDICTION_DISCLAIMER,
    }


def predict_roi_crop(
    roi_crop: Union[np.ndarray, Image.Image],
    top_n: int = 3,
    model: Optional[nn.Module] = None,
    idx_to_class: Optional[Dict[int, str]] = None,
    preprocessor: Optional[SkinImagePreprocessor] = None,
    quality_tier: Optional[str] = None,
    quality_gate_passed: Optional[bool] = None,
    override_used: bool = False,
    prediction_scope: Optional[str] = None,
    morphometrics: Optional[Dict[str, Any]] = None,
    quality_assessed: Optional[bool] = None,
    prior_prediction: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Run 6-class disease classification, Top-N differential, and risk stratification
    on an individual lesion ROI crop.

    Parameters:
    -----------
    roi_crop: Union[np.ndarray, Image.Image]
        In-memory cropped lesion patch as a 3-channel RGB NumPy array [H, W, 3] or PIL Image.
    top_n: int
        Number of ranked predictions to return (1 to 6).
    model: Optional[nn.Module]
        Pre-loaded ResNet-18 model (if None, loaded via load_model()).
    idx_to_class: Optional[Dict[int, str]]
        Mapping of model class indices to 6 class codes (if None, loaded via load_model()).
    preprocessor: Optional[SkinImagePreprocessor]
        Skin image preprocessor instance (if None, DEFAULT_PREPROCESSOR is used).

    Returns:
    --------
    Dict containing:
        - classification_status: 'success'
        - predicted_class: str
        - disease_name: str
        - disease_category: str
        - risk_level: str
        - confidence: float
        - probabilities: dict
        - top_predictions: list
        - risk_stratification: dict
        - error_message: None
        - message: Medical disclaimer
    """
    if roi_crop is None:
        raise ValueError("ROI crop input cannot be None.")

    # Validate input type and geometry
    if isinstance(roi_crop, np.ndarray):
        if roi_crop.size == 0:
            raise ValueError("ROI crop array is empty (0 elements).")
        if roi_crop.ndim not in (2, 3):
            raise ValueError(f"Invalid ROI array dimensions: {roi_crop.shape}. Expected 2D or 3D.")
        if roi_crop.shape[0] < 4 or roi_crop.shape[1] < 4:
            raise ValueError(f"ROI crop dimensions {roi_crop.shape[:2]} are too small (minimum 4x4 px).")
    elif isinstance(roi_crop, Image.Image):
        if roi_crop.width < 4 or roi_crop.height < 4:
            raise ValueError(f"ROI crop dimensions {roi_crop.size} are too small (minimum 4x4 px).")
    else:
        raise TypeError(
            f"Unsupported ROI crop type: {type(roi_crop).__name__}. Expected np.ndarray or PIL.Image.Image."
        )

    # Use provided model/idx_to_class or load from disk (reused across crops)
    if model is None or idx_to_class is None:
        model, idx_to_class = load_model()

    engine = preprocessor or DEFAULT_PREPROCESSOR

    # Standardize image crop, resize to 224x224, and normalize with ImageNet mean/std
    image_tensor, _ = engine.preprocess_tensor(
        roi_crop,
        normalize=True,
        add_batch_dim=True,
    )
    image_tensor = image_tensor.to(DEVICE)

    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

        predicted_index = int(probabilities.argmax().item())
        predicted_class = idx_to_class[predicted_index]
        confidence = float(probabilities[predicted_index].item())

        class_probabilities = {
            idx_to_class[idx]: round(float(prob.item()) * 100, 2)
            for idx, prob in enumerate(probabilities)
        }

    # Validate probabilities and calculate Phase 6.1 differentials
    validate_probability_distribution(class_probabilities)
    meta = get_disease_metadata(predicted_class)
    top_predictions = get_top_n_predictions(class_probabilities, top_n=top_n)
    risk_stratification = calculate_risk_stratification(
        class_probabilities,
        quality_tier=quality_tier,
        quality_gate_passed=quality_gate_passed,
        override_used=override_used,
        prediction_scope=prediction_scope,
        morphometrics=morphometrics,
        quality_assessed=quality_assessed,
        prior_prediction=prior_prediction,
    )

    return {
        "classification_status": "success",
        "predicted_class": predicted_class,
        "disease_name": meta["name"],
        "disease_category": meta["category"],
        "risk_level": meta["risk_level"],
        "confidence": round(confidence * 100, 2),
        "model_version": CANONICAL_MODEL_VERSION,
        "model_architecture": MODEL_ARCHITECTURE,
        "probabilities": class_probabilities,
        "top_predictions": top_predictions,
        "risk_stratification": risk_stratification,
        "error_message": None,
        "message": PREDICTION_DISCLAIMER,
    }


def classify_multiple_rois(
    multi_roi_input: Union[Dict[str, Any], List[Dict[str, Any]]],
    top_n: int = 3,
    model: Optional[nn.Module] = None,
    idx_to_class: Optional[Dict[int, str]] = None,
    preprocessor: Optional[SkinImagePreprocessor] = None,
    quality_tier: Optional[str] = None,
    quality_gate_passed: Optional[bool] = None,
    override_used: bool = False,
    quality_assessed: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Classify multiple extracted lesion ROIs independently using the ResNet-18 model.

    - Processes each candidate lesion ROI independently.
    - Classifies only ROIs with status == 'success' and valid crop data.
    - Skips failed extractions without calling the classifier.
    - Preserves candidate ordering and associates predictions strictly by lesion ID.
    - Isolates individual classification failures from successful candidates.
    - Does not call model loading or inference if zero valid ROIs exist.

    Parameters:
    -----------
    multi_roi_input: Union[Dict[str, Any], List[Dict[str, Any]]]
        Either the dictionary returned by LesionROIPipeline.extract_multiple_rois(),
        or a list of individual lesion ROI dictionaries.
    top_n: int
        Number of ranked predictions to return per lesion (1 to 6).
    model: Optional[nn.Module]
        Pre-loaded model instance to avoid redundant reloads.
    idx_to_class: Optional[Dict[int, str]]
        Pre-loaded index-to-class mapping.
    preprocessor: Optional[SkinImagePreprocessor]
        Skin image preprocessor instance.

    Returns:
    --------
    Dict containing:
        - status: 'success' | 'partial_success' | 'no_candidates' | 'failed'
        - total_detected: int
        - successful_extractions: int
        - failed_extractions: int
        - successful_classifications: int
        - failed_classifications: int
        - skipped_classifications: int
        - rois: list of enriched candidate ROI classification dictionaries
        - composite_mask: preserved composite mask array or None
        - composite_mask_base64: preserved composite mask base64 or None
        - original_dimensions: dict
        - disclaimer: PREDICTION_DISCLAIMER
        - message: str
    """
    # 1. Unpack input and preserve top-level metadata
    if isinstance(multi_roi_input, dict):
        raw_rois = multi_roi_input.get("rois", [])
        original_dimensions = multi_roi_input.get("original_dimensions", {"width": 0, "height": 0})
        composite_mask = multi_roi_input.get("composite_mask")
        composite_mask_base64 = multi_roi_input.get("composite_mask_base64")
        orig_successful_extractions = multi_roi_input.get("successful_extractions")
        orig_failed_extractions = multi_roi_input.get("failed_extractions")
    elif isinstance(multi_roi_input, list):
        raw_rois = multi_roi_input
        original_dimensions = {"width": 0, "height": 0}
        composite_mask = None
        composite_mask_base64 = None
        orig_successful_extractions = None
        orig_failed_extractions = None
    else:
        raise TypeError(
            f"multi_roi_input must be a dict or list, got {type(multi_roi_input).__name__}."
        )

    total_detected = len(raw_rois)

    # 2. Handle zero candidates case immediately (zero model forward passes)
    if total_detected == 0:
        return {
            "status": "no_candidates",
            "total_detected": 0,
            "successful_extractions": 0,
            "failed_extractions": 0,
            "successful_classifications": 0,
            "failed_classifications": 0,
            "skipped_classifications": 0,
            "rois": [],
            "composite_mask": composite_mask,
            "composite_mask_base64": composite_mask_base64,
            "original_dimensions": original_dimensions,
            "disclaimer": PREDICTION_DISCLAIMER,
            "message": "No lesion candidates detected or provided for classification.",
        }

    # 3. Identify candidates eligible for classification
    # Only classify ROIs where extraction status is 'success' and crop data is present
    eligible_indices = []
    for idx, r in enumerate(raw_rois):
        ext_status = r.get("status", "failed")
        crop = r.get("roi_crop_array")
        b64_crop = r.get("roi_image_base64")
        if ext_status == "success" and (crop is not None or b64_crop is not None):
            eligible_indices.append(idx)

    # 4. If all extractions failed: do not call model loading or inference
    if len(eligible_indices) == 0:
        classified_rois = []
        for idx, r in enumerate(raw_rois, start=1):
            lesion_id = r.get("lesion_id", f"lesion_{idx}")
            is_primary = r.get("is_primary", idx == 1)
            classified_rois.append({
                "lesion_id": lesion_id,
                "index": r.get("index", idx),
                "is_primary": is_primary,
                "extraction_status": "failed",
                "classification_status": "skipped",
                "lesion_bounding_box": r.get("lesion_bounding_box"),
                "roi_bounding_box": r.get("roi_bounding_box"),
                "roi_dimensions": r.get("roi_dimensions"),
                "padding": r.get("padding"),
                "roi_image_base64": r.get("roi_image_base64"),
                "roi_mask_base64": r.get("roi_mask_base64"),
                "morphometrics": r.get("morphometrics"),
                "prediction": None,
                "predicted_class": None,
                "disease_name": None,
                "disease_category": None,
                "risk_level": None,
                "confidence": None,
                "probabilities": None,
                "top_predictions": None,
                "risk_stratification": None,
                "error_message": r.get("error_message"),
                "classification_error": "Extraction failed; classification skipped.",
            })

        failed_ext = orig_failed_extractions if orig_failed_extractions is not None else total_detected
        succ_ext = orig_successful_extractions if orig_successful_extractions is not None else 0

        return {
            "status": "failed",
            "total_detected": total_detected,
            "successful_extractions": succ_ext,
            "failed_extractions": failed_ext,
            "successful_classifications": 0,
            "failed_classifications": 0,
            "skipped_classifications": total_detected,
            "rois": classified_rois,
            "composite_mask": composite_mask,
            "composite_mask_base64": composite_mask_base64,
            "original_dimensions": original_dimensions,
            "disclaimer": PREDICTION_DISCLAIMER,
            "message": "All lesion extractions failed. Per-ROI classification skipped.",
        }

    # 5. Load model ONCE for all eligible candidates (reuse model instance)
    active_model = model
    active_idx_to_class = idx_to_class
    if active_model is None or active_idx_to_class is None:
        active_model, active_idx_to_class = load_model()

    classified_rois = []
    successful_classifications = 0
    failed_classifications = 0
    skipped_classifications = 0
    successful_extractions = 0
    failed_extractions = 0

    for idx, r in enumerate(raw_rois, start=1):
        lesion_id = r.get("lesion_id", f"lesion_{idx}")
        is_primary = r.get("is_primary", idx == 1)
        ext_status = r.get("status", "failed")
        crop = r.get("roi_crop_array")
        b64_crop = r.get("roi_image_base64")

        # Base candidate entry preserving all Module 5 geometry and morphometrics
        item_entry = {
            "lesion_id": lesion_id,
            "index": r.get("index", idx),
            "is_primary": is_primary,
            "extraction_status": ext_status,
            "classification_status": "skipped",
            "lesion_bounding_box": r.get("lesion_bounding_box"),
            "roi_bounding_box": r.get("roi_bounding_box"),
            "roi_dimensions": r.get("roi_dimensions"),
            "padding": r.get("padding"),
            "roi_image_base64": b64_crop,
            "roi_mask_base64": r.get("roi_mask_base64"),
            "morphometrics": r.get("morphometrics"),
            "prediction": None,
            "predicted_class": None,
            "disease_name": None,
            "disease_category": None,
            "risk_level": None,
            "confidence": None,
            "probabilities": None,
            "top_predictions": None,
            "risk_stratification": None,
            "error_message": r.get("error_message"),
            "classification_error": None,
        }

        # Check if extraction failed
        if ext_status != "success":
            failed_extractions += 1
            skipped_classifications += 1
            item_entry["classification_status"] = "skipped"
            item_entry["classification_error"] = "Extraction failed; classification skipped."
            classified_rois.append(item_entry)
            continue

        successful_extractions += 1

        # Resolve crop input: prefer in-memory NumPy array; fallback to decoding base64 if needed
        crop_to_classify = crop
        if crop_to_classify is None and b64_crop:
            try:
                from roi_pipeline import decode_base64_to_image
                crop_to_classify = decode_base64_to_image(b64_crop)
            except Exception:
                crop_to_classify = None

        if crop_to_classify is None:
            failed_classifications += 1
            item_entry["classification_status"] = "failed"
            item_entry["classification_error"] = "ROI crop data unavailable for classification."
            classified_rois.append(item_entry)
            continue

        # Classify independently with error isolation
        try:
            pred_res = predict_roi_crop(
                crop_to_classify,
                top_n=top_n,
                model=active_model,
                idx_to_class=active_idx_to_class,
                preprocessor=preprocessor,
                quality_tier=quality_tier,
                quality_gate_passed=quality_gate_passed,
                override_used=override_used,
                morphometrics=r.get("morphometrics"),
                quality_assessed=quality_assessed,
            )
            successful_classifications += 1
            item_entry["classification_status"] = "success"
            item_entry["prediction"] = pred_res
            item_entry["predicted_class"] = pred_res["predicted_class"]
            item_entry["disease_name"] = pred_res["disease_name"]
            item_entry["disease_category"] = pred_res["disease_category"]
            item_entry["risk_level"] = pred_res["risk_level"]
            item_entry["confidence"] = pred_res["confidence"]
            item_entry["probabilities"] = pred_res["probabilities"]
            item_entry["top_predictions"] = pred_res["top_predictions"]
            item_entry["risk_stratification"] = pred_res["risk_stratification"]
            item_entry["classification_error"] = None
        except Exception as pred_err:
            failed_classifications += 1
            item_entry["classification_status"] = "failed"
            item_entry["classification_error"] = f"Classification inference failed: {type(pred_err).__name__}."
            item_entry["prediction"] = None

        classified_rois.append(item_entry)

    # 6. Overall status determination
    if successful_classifications == total_detected:
        overall_status = "success"
        summary_msg = f"Successfully classified all {total_detected} lesion ROIs."
    elif successful_classifications > 0:
        overall_status = "partial_success"
        summary_msg = (
            f"Partially classified lesion ROIs: {successful_classifications} succeeded, "
            f"{failed_classifications} failed, {skipped_classifications} skipped out of {total_detected} candidates."
        )
    else:
        overall_status = "failed"
        summary_msg = f"Failed to classify lesion ROIs (0 of {total_detected} succeeded)."

    return {
        "status": overall_status,
        "total_detected": total_detected,
        "successful_extractions": successful_extractions,
        "failed_extractions": failed_extractions,
        "successful_classifications": successful_classifications,
        "failed_classifications": failed_classifications,
        "skipped_classifications": skipped_classifications,
        "rois": classified_rois,
        "composite_mask": composite_mask,
        "composite_mask_base64": composite_mask_base64,
        "original_dimensions": original_dimensions,
        "disclaimer": PREDICTION_DISCLAIMER,
        "message": summary_msg,
    }


if __name__ == "__main__":
    print("DermAI prediction module loaded successfully.")
    print("Model file:", MODEL_PATH)
    print("Class mapping:", MAPPING_PATH)
    print("Device:", DEVICE)
