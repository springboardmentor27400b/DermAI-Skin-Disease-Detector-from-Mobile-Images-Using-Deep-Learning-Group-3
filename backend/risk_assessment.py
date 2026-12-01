
"""
DermAI - Skin Disease Severity & Risk Assessment

This module provides a structured research assessment.
It does NOT diagnose disease or independently determine
clinical severity or risk.
"""

from datetime import datetime
# Validated clinical risk protocol configuration.
# Keep disabled until your project has approved criteria
# supported by dataset labels or a validated research protocol.

RISK_PROTOCOL = {
    "enabled": False,
    "name": None,
    "version": None,
    "validated_categories": [
        "Low Risk",
        "Moderate Risk",
        "High Risk",
        "Requires Clinical Review",
    ],
}

# Research-only AI-estimated risk mapping
# Based on the predicted skin-disease category.

PREDICTION_RISK_MAPPING = {
    "MEL": "High Risk",
    "SCC": "High Risk",
    "BCC": "High Risk",
    "ACK": "Moderate Risk",
    "NEV": "Low Risk",
    "SEK": "Low Risk",
}

def build_risk_assessment(
    prediction_result: dict,
    image_validation: dict,
    lesion_detection: dict,
    history: list | None = None,
    clinical_risk_data: dict | None = None,
):
    """
    Build a structured assessment using existing DermAI outputs.

    Risk categories are intentionally not assigned because
    validated clinical risk criteria have not yet been supplied.
    """

    if not isinstance(prediction_result, dict):
        raise ValueError("Prediction result must be a dictionary.")

    if not isinstance(image_validation, dict):
        raise ValueError("Image validation must be a dictionary.")

    if not isinstance(lesion_detection, dict):
        raise ValueError("Lesion detection must be a dictionary.")

    history = history or []
    # Clinical risk labels supplied by an approved dataset
    # or validated research protocol.
    clinical_risk_data = clinical_risk_data or {}

    clinical_risk_category = clinical_risk_data.get("category")
    clinical_risk_source = clinical_risk_data.get("source")
    clinical_risk_protocol = clinical_risk_data.get("protocol")
    # Accept a clinical category only when the approved
    # protocol is enabled and its details match the configuration.
    valid_risk_categories = RISK_PROTOCOL["validated_categories"]

    clinical_risk_label_valid = (
        RISK_PROTOCOL["enabled"] is True
        and clinical_risk_category in valid_risk_categories
        and clinical_risk_source is not None
        and clinical_risk_protocol == {
            "name": RISK_PROTOCOL["name"],
            "version": RISK_PROTOCOL["version"],
        }
     )
    # 1. Prediction information
    predicted_condition = prediction_result.get("prediction")
    confidence = prediction_result.get("confidence")
    top_predictions = prediction_result.get("top_predictions", [])

    if not predicted_condition:
        raise ValueError("Predicted condition is missing.")

    if confidence is None:
        raise ValueError("Model confidence is missing.")

    # 2. Image quality information
    quality_status = image_validation.get(
        "quality_status",
        "Not available"
    )

    suitable_for_analysis = image_validation.get(
        "suitable_for_analysis"
    )

    quality_metrics = image_validation.get(
        "metrics",
        {}
    )

    quality_warnings = image_validation.get(
        "warnings",
        []
    )

    # 3. Lesion localization information
    lesion_count = lesion_detection.get("lesion_count")

    candidate_regions = lesion_detection.get(
        "candidate_regions",
        []
    )

    # This describes detected candidates only.
    # It does not establish disease severity.
    candidate_count = (
        len(candidate_regions)
        if isinstance(candidate_regions, (list, tuple))
        else None
    )

    # 4. Historical analysis information
    previous_count = len(history)

    previous_prediction = None

    if history:
        previous_record = history[0]

        if isinstance(previous_record, dict):
            previous_prediction = previous_record.get(
                "prediction"
            )


    # 5. Risk assessment factor availability
    assessment_factors = {
        "predicted_disease": {
            "available": bool(predicted_condition),
            "value": predicted_condition,
        },
        "model_confidence": {
            "available": True,
            "value": float(confidence),
        },
        "image_quality": {
            "available": suitable_for_analysis is not None,
            "value": quality_status,
        },
        "lesion_characteristics": {
            "available": (
                lesion_count is not None
                or candidate_count is not None
            ),
            "detected_candidate_count": candidate_count,
        },
        "historical_analysis": {
            "available": previous_count > 0,
            "previous_analysis_count": previous_count,
        },
        "clinical_risk_labels": {
    "available": clinical_risk_label_valid,
    "category": (
        clinical_risk_category
        if clinical_risk_label_valid
        else None
    ),
    "source": (
        clinical_risk_source
        if clinical_risk_label_valid
        else None
    ),
    "protocol": (
        clinical_risk_protocol
        if clinical_risk_label_valid
        else None
    ),
    "reason": (
        "Validated clinical risk information is available."
        if clinical_risk_label_valid
        else (
            "No approved and configured clinical risk "
            "protocol is currently available."
        )
    ),
},
    }

    # 6. Risk category
    # Do not assign unsupported clinical risk categories.

    # 6. AI-estimated risk category based on prediction
    predicted_risk = PREDICTION_RISK_MAPPING.get(
        str(predicted_condition).strip().upper()
    )

    risk_assessment = {
        "category": (
        clinical_risk_category
        if clinical_risk_label_valid
        else (
            predicted_risk
            if predicted_risk
            else "Requires Clinical Review"
        )
    ),
    "status": (
        "assigned_under_validated_protocol"
        if clinical_risk_label_valid
        else (
            "ai_estimated_research_category"
            if predicted_risk
            else "clinical_review_recommended"
        )
    ),
    "reason": (
        "Risk category supplied by the configured "
        "validated dataset or research protocol."
        if clinical_risk_label_valid
        else (
            "AI-estimated research category based on the "
            "predicted skin-disease class. Not a clinical diagnosis."
            if predicted_risk
            else "Prediction class is not mapped. Clinical review is recommended."
        )
    ),
    "protocol": (
        clinical_risk_protocol
        if clinical_risk_label_valid
        else None
    ),
    "assessment_factors": assessment_factors,
}



    # 6. Professional recommendation
    recommendation = (
        "Arrange evaluation by a qualified dermatologist. "
        "This AI output is for research support and must not "
        "replace professional medical assessment."
    )

    # 7. Final assessment
    return {
        "module": "Skin Disease Severity & Risk Assessment",
        "assessment_time": datetime.now().astimezone().isoformat(),

        "predicted_condition": predicted_condition,

        "model_confidence": {
            "score": float(confidence),
            "unit": "percent",
            "interpretation": (
                "Model output score; not a calibrated "
                "clinical probability or severity measure."
            ),
        },

        "top_predictions": top_predictions,

        "image_quality": {
            "status": quality_status,
            "suitable_for_analysis": suitable_for_analysis,
            "metrics": quality_metrics,
            "warnings": quality_warnings,
        },

        "lesion_characteristics": {
            "detected_candidate_count": lesion_count,
            "candidate_region_count": candidate_count,
            "interpretation": (
                "Candidate regions detected by the localization "
                "algorithm; these are not confirmed lesions "
                "or clinical severity measurements."
            ),
        },

        "historical_analysis": {
            "previous_analysis_count": previous_count,
            "most_recent_previous_prediction": previous_prediction,
            "interpretation": (
                "Historical predictions provide context only; "
                "they do not establish disease progression."
            ),
        },

        "risk_assessment": risk_assessment,

        "recommendation": recommendation,

        "medical_disclaimer": (
            "DermAI is a research-support tool, not a diagnostic "
            "system. Consult a qualified healthcare professional "
            "for clinical interpretation."
        ),
    }
