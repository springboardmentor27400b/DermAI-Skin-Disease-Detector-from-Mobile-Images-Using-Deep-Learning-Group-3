"""
DermAI - Module 8 | Phase 8.3A Focused Test Suite
Backend Risk Assessment and Clinical Review Integration Tests.

Validates the approved Phase 8.2-E design:
1. Legacy response defaults (review_required=None, review_status='unspecified').
2. Explicit review state for new predictions (review_required=False, review_status='not_required').
3. Low-risk prediction with review required.
4. High-risk prediction with review required (baseline overall_risk_level preserved).
5. Unassessed image quality (review_required=True, review_status='quality_unassessed').
6. Poor-quality authorized override.
7. Single-image full-frame fallback.
8. Multi-lesion zero-candidate fail-closed behavior (HTTP 422).
9. Morphometric notes remaining descriptive (unreliable mask does not trigger review_required).
10. Existing risk thresholds and risk-distribution keys remaining unchanged.
11. Response construction paths including ensemble consensus path.
"""

import pytest
from typing import Dict, Any

from predict import (
    calculate_risk_stratification,
    validate_probability_distribution,
    PAD_UFES_20_CLASSES,
)
from schemas import (
    RiskStratification,
    ClinicalDecisionSupport,
    DescriptiveMorphometricsSummary,
)


# Standard test probability distributions
MOCK_LOW_PROBS: Dict[str, float] = {
    "ACK": 1.0,
    "BCC": 2.0,
    "MEL": 2.0,
    "NEV": 85.0,
    "SCC": 1.0,
    "SEK": 9.0,
}

MOCK_MODERATE_PROBS: Dict[str, float] = {
    "ACK": 42.0,
    "BCC": 4.0,
    "MEL": 5.0,
    "NEV": 30.0,
    "SCC": 4.0,
    "SEK": 15.0,
}

MOCK_HIGH_PROBS: Dict[str, float] = {
    "ACK": 5.0,
    "BCC": 25.0,
    "MEL": 45.0,
    "NEV": 10.0,
    "SCC": 10.0,
    "SEK": 5.0,
}


# =============================================================================
# 1. Legacy Response Defaults
# =============================================================================

def test_legacy_response_defaults():
    """
    When calculate_risk_stratification is called without review context,
    it must return legacy defaults to avoid falsely claiming review was completed.
    """
    strat = calculate_risk_stratification(MOCK_LOW_PROBS)

    assert strat["overall_risk_level"] == "low"
    assert strat["review_required"] is None
    assert strat["review_status"] == "unspecified"
    assert strat["review_reasons"] == []
    assert strat["morphometrics_summary"] is None
    assert strat["clinical_decision_support"] is None

    # Verify Pydantic parsing with legacy payload
    pydantic_strat = RiskStratification(
        overall_risk_level=strat["overall_risk_level"],
        risk_distribution=strat["risk_distribution"],
        clinical_risk_note=strat["clinical_risk_note"],
    )
    assert pydantic_strat.review_required is None
    assert pydantic_strat.review_status == "unspecified"
    assert pydantic_strat.review_reasons == []


# =============================================================================
# 2. Explicit Review State for New Predictions (Good Quality)
# =============================================================================

def test_explicit_review_state_good_quality():
    """
    New predictions with Good Quality and localized candidate must explicitly
    set review_required=False and review_status='not_required'.
    """
    strat = calculate_risk_stratification(
        MOCK_LOW_PROBS,
        quality_tier="Good Quality",
        quality_gate_passed=True,
        override_used=False,
        prediction_scope="localized_candidate",
        quality_assessed=True,
    )

    assert strat["overall_risk_level"] == "low"
    assert strat["review_required"] is False
    assert strat["review_status"] == "not_required"
    assert strat["review_reasons"] == []

    # Check presentation model
    cds = strat["clinical_decision_support"]
    assert cds is not None
    assert cds["display_tier"] == "Low Risk"
    assert cds["baseline_tier_label"] == "Low Risk"
    assert "Low Risk" in cds["summary_statement"]
    assert "Good Quality" in cds["summary_statement"]


# =============================================================================
# 3. Low-Risk Prediction with Review Required (Poor Quality Override)
# =============================================================================

def test_low_risk_prediction_with_review_required():
    """
    Low risk probabilities on Poor Quality image under override must set
    review_required=True while preserving overall_risk_level='low'.
    """
    strat = calculate_risk_stratification(
        MOCK_LOW_PROBS,
        quality_tier="Poor Quality",
        quality_gate_passed=False,
        override_used=True,
        prediction_scope="localized_candidate",
        quality_assessed=True,
    )

    assert strat["overall_risk_level"] == "low"
    assert strat["review_required"] is True
    assert strat["review_status"] == "requires_clinical_review"
    assert len(strat["review_reasons"]) > 0
    assert any("Poor Quality" in r for r in strat["review_reasons"])

    cds = strat["clinical_decision_support"]
    assert cds is not None
    assert cds["display_tier"] == "Requires Clinical Review"
    assert cds["baseline_tier_label"] == "Low Risk"
    assert "Requires Clinical Review (Low Risk Baseline)" in cds["summary_statement"]


# =============================================================================
# 4. High-Risk Prediction with Review Required (Poor Quality Override)
# =============================================================================

def test_high_risk_prediction_with_review_required():
    """
    High risk probabilities on Poor Quality image under override must set
    review_required=True while strictly preserving overall_risk_level='high'.
    """
    strat = calculate_risk_stratification(
        MOCK_HIGH_PROBS,
        quality_tier="Poor Quality",
        quality_gate_passed=False,
        override_used=True,
        prediction_scope="localized_candidate",
        quality_assessed=True,
    )

    assert strat["overall_risk_level"] == "high"
    assert strat["review_required"] is True
    assert strat["review_status"] == "requires_clinical_review"
    assert len(strat["review_reasons"]) > 0

    cds = strat["clinical_decision_support"]
    assert cds is not None
    assert cds["display_tier"] == "Requires Clinical Review"
    assert cds["baseline_tier_label"] == "High Risk"
    assert "Requires Clinical Review (High Risk Baseline)" in cds["summary_statement"]


# =============================================================================
# 5. Unassessed Image Quality
# =============================================================================

def test_unassessed_image_quality_triggers_review():
    """
    If image quality was not assessed, review_required must be True with
    review_status='quality_unassessed'.
    """
    strat = calculate_risk_stratification(
        MOCK_LOW_PROBS,
        quality_assessed=False,
    )

    assert strat["review_required"] is True
    assert strat["review_status"] == "quality_unassessed"
    assert any("not assessed" in r for r in strat["review_reasons"])

    cds = strat["clinical_decision_support"]
    assert cds is not None
    assert cds["display_tier"] == "Requires Clinical Review"


# =============================================================================
# 6. Poor-Quality Authorized Override
# =============================================================================

def test_poor_quality_authorized_override_trigger():
    """
    Images marked as Poor Quality processed under clinical override must
    trigger requires_clinical_review.
    """
    strat = calculate_risk_stratification(
        MOCK_MODERATE_PROBS,
        quality_tier="Poor Quality",
        override_used=True,
        quality_assessed=True,
    )

    assert strat["overall_risk_level"] == "moderate"
    assert strat["review_required"] is True
    assert strat["review_status"] == "requires_clinical_review"
    assert any("authorized clinical override" in r for r in strat["review_reasons"])


# =============================================================================
# 7. Single-Image Full-Frame Fallback Trigger
# =============================================================================

def test_single_image_full_frame_fallback_trigger():
    """
    When prediction_scope='full_frame_fallback', review_required must be True.
    """
    strat = calculate_risk_stratification(
        MOCK_LOW_PROBS,
        quality_tier="Acceptable Quality",
        prediction_scope="full_frame_fallback",
        quality_assessed=True,
    )

    assert strat["overall_risk_level"] == "low"
    assert strat["review_required"] is True
    assert strat["review_status"] == "requires_clinical_review"
    assert any("full-frame fallback" in r for r in strat["review_reasons"])


# =============================================================================
# 8. Multi-Lesion Candidate Check Behavior
# =============================================================================

def test_multi_lesion_zero_candidate_handling():
    """
    classify_multiple_rois must fail closed with 'no_candidates' status
    when empty candidate list is provided.
    """
    from predict import classify_multiple_rois

    res = classify_multiple_rois({"rois": []})
    assert res["status"] == "no_candidates"
    assert res["total_detected"] == 0
    assert res["rois"] == []


# =============================================================================
# 9. Morphometric Notes Remain Descriptive Only
# =============================================================================

def test_morphometrics_unreliable_mask_is_descriptive_only():
    """
    An unreliable segmentation mask in morphometrics must populate
    morphometrics_summary.notes but must NOT set review_required=True.
    """
    unreliable_morph = {
        "status": "unreliable_mask",
        "asymmetry": None,
        "border": None,
        "color": None,
        "diameter": None,
        "limitations": ["Lesion area (45 px) is below minimum threshold (100 px)."],
    }

    strat = calculate_risk_stratification(
        MOCK_LOW_PROBS,
        quality_tier="Good Quality",
        morphometrics=unreliable_morph,
        quality_assessed=True,
    )

    assert strat["overall_risk_level"] == "low"
    assert strat["review_required"] is False
    assert strat["review_status"] == "not_required"
    assert strat["morphometrics_summary"] is not None
    assert strat["morphometrics_summary"]["status"] == "unreliable_mask"
    assert "below minimum threshold" in strat["morphometrics_summary"]["notes"][0]


# =============================================================================
# 10. Existing Risk Thresholds and Distribution Keys Unchanged
# =============================================================================

def test_risk_thresholds_and_keys_strictly_preserved():
    """
    Verify exact thresholds:
    - Malignant >= 40.0% => high
    - Pre-malignant >= 40.0% => moderate
    - Malignant >= 15.0% => moderate
    - Combined non-benign >= 25.0% => moderate
    - Else => low
    And exact keys: 'malignant', 'pre_malignant', 'benign'.
    """
    # 1. High threshold (Malignant exactly 40.0%)
    high_input = {"ACK": 10.0, "BCC": 20.0, "MEL": 15.0, "SCC": 5.0, "NEV": 25.0, "SEK": 25.0}
    high_res = calculate_risk_stratification(high_input)
    assert high_res["overall_risk_level"] == "high"
    assert set(high_res["risk_distribution"].keys()) == {"malignant", "pre_malignant", "benign"}
    assert high_res["risk_distribution"]["malignant"] == 40.0

    # 2. Moderate threshold (Malignant exactly 15.0%)
    mod_mal = {"ACK": 5.0, "BCC": 5.0, "MEL": 5.0, "SCC": 5.0, "NEV": 40.0, "SEK": 40.0}
    mod_res = calculate_risk_stratification(mod_mal)
    assert mod_res["overall_risk_level"] == "moderate"

    # 3. Moderate threshold (Pre-malignant exactly 40.0%)
    mod_prem = {"ACK": 40.0, "BCC": 2.0, "MEL": 2.0, "SCC": 1.0, "NEV": 30.0, "SEK": 25.0}
    mod_prem_res = calculate_risk_stratification(mod_prem)
    assert mod_prem_res["overall_risk_level"] == "moderate"

    # 4. Moderate threshold (Combined non-benign exactly 25.0%)
    comb_25 = {"ACK": 13.0, "BCC": 4.0, "MEL": 4.0, "SCC": 4.0, "NEV": 40.0, "SEK": 35.0}
    comb_res = calculate_risk_stratification(comb_25)
    assert comb_res["overall_risk_level"] == "moderate"

    # 5. Low threshold (Combined non-benign 24.9%)
    comb_24_9 = {"ACK": 12.9, "BCC": 4.0, "MEL": 4.0, "SCC": 4.0, "NEV": 40.0, "SEK": 35.1}
    low_res = calculate_risk_stratification(comb_24_9)
    assert low_res["overall_risk_level"] == "low"


# =============================================================================
# 11. Schema Compatibility with Pydantic Models
# =============================================================================

def test_schema_serialization_roundtrip():
    """
    Ensure enhanced RiskStratification serializes and validates cleanly with Pydantic.
    """
    strat = calculate_risk_stratification(
        MOCK_HIGH_PROBS,
        quality_tier="Good Quality",
        quality_assessed=True,
    )

    schema_obj = RiskStratification(**strat)
    assert schema_obj.overall_risk_level == "high"
    assert schema_obj.review_required is False
    assert schema_obj.review_status == "not_required"
    assert schema_obj.clinical_decision_support is not None
    assert schema_obj.clinical_decision_support.display_tier == "High Risk"
    assert schema_obj.clinical_decision_support.baseline_tier_label == "High Risk"


# =============================================================================
# 12. Ensemble Predictor Integration & Review Consistency Tests (Phase 8.3A.3)
# =============================================================================

import torch
import torch.nn as nn
from typing import Sequence
from ensemble import EnsemblePredictor


class MockSkinModelForTest(nn.Module):
    """Lightweight deterministic mock model outputting fixed 6-class logits."""

    def __init__(self, fixed_logits: Sequence[float], arch_name: str = "mock_cnn"):
        super().__init__()
        self.arch_name = arch_name
        self.register_buffer(
            "fixed_logits",
            torch.tensor(fixed_logits, dtype=torch.float32).unsqueeze(0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        return self.fixed_logits.repeat(batch_size, 1)


@pytest.fixture
def mock_ensemble_predictor():
    """Deterministic 2-model ensemble predicting High Risk BCC/MEL."""
    # Class order: [ACK, BCC, MEL, NEV, SCC, SEK]
    # High BCC/MEL logits produce High Risk
    m1 = MockSkinModelForTest([0.0, 4.0, 1.0, 0.0, 0.0, 0.0], arch_name="mock_resnet")
    m2 = MockSkinModelForTest([0.0, 3.0, 2.0, 0.0, 0.0, 0.0], arch_name="mock_densenet")
    return EnsemblePredictor(models=[m1, m2], method="soft_voting")


def test_ensemble_prediction_legacy_defaults(mock_ensemble_predictor):
    """Ensemble prediction called without quality context retains legacy unspecified defaults."""
    x = torch.randn(1, 3, 224, 224)
    res = mock_ensemble_predictor.predict_tensor(x, top_n=3)

    # 1. Verify existing ensemble response keys remain intact
    expected_keys = {
        "predicted_class",
        "disease_name",
        "disease_category",
        "risk_level",
        "confidence",
        "probabilities",
        "top_predictions",
        "risk_stratification",
        "ensemble_details",
        "message",
    }
    assert expected_keys.issubset(set(res.keys()))

    # 2. Verify legacy risk defaults
    rs = res["risk_stratification"]
    assert rs["overall_risk_level"] == "high"
    assert rs["review_required"] is None
    assert rs["review_status"] == "unspecified"
    assert rs["review_reasons"] == []
    assert rs["clinical_decision_support"] is None


def test_ensemble_prediction_good_quality(mock_ensemble_predictor):
    """Explicit Good Quality context populates review_required=False and displays baseline tier."""
    x = torch.randn(1, 3, 224, 224)
    res = mock_ensemble_predictor.predict_tensor(
        x,
        top_n=3,
        quality_tier="Good Quality",
        quality_gate_passed=True,
        quality_assessed=True,
    )

    rs = res["risk_stratification"]
    assert rs["overall_risk_level"] == "high"
    assert rs["review_required"] is False
    assert rs["review_status"] == "not_required"
    assert rs["review_reasons"] == []

    cds = rs["clinical_decision_support"]
    assert cds is not None
    assert cds["display_tier"] == "High Risk"
    assert cds["baseline_tier_label"] == "High Risk"


def test_ensemble_prediction_acceptable_quality(mock_ensemble_predictor):
    """Explicit Acceptable Quality context populates review_required=False."""
    x = torch.randn(1, 3, 224, 224)
    res = mock_ensemble_predictor.predict_tensor(
        x,
        top_n=3,
        quality_tier="Acceptable Quality",
        quality_gate_passed=True,
        quality_assessed=True,
    )

    rs = res["risk_stratification"]
    assert rs["review_required"] is False
    assert rs["review_status"] == "not_required"
    assert rs["clinical_decision_support"]["display_tier"] == "High Risk"


def test_ensemble_prediction_poor_quality_override(mock_ensemble_predictor):
    """Poor Quality processed under clinical override sets review_required=True and Requires Clinical Review."""
    x = torch.randn(1, 3, 224, 224)
    res = mock_ensemble_predictor.predict_tensor(
        x,
        top_n=3,
        quality_tier="Poor Quality",
        quality_gate_passed=False,
        override_used=True,
        quality_assessed=True,
    )

    rs = res["risk_stratification"]
    # Baseline risk strictly preserved
    assert rs["overall_risk_level"] == "high"
    assert rs["review_required"] is True
    assert rs["review_status"] == "requires_clinical_review"
    assert any("Poor Quality" in r for r in rs["review_reasons"])

    cds = rs["clinical_decision_support"]
    assert cds is not None
    assert cds["display_tier"] == "Requires Clinical Review"
    assert cds["baseline_tier_label"] == "High Risk"


def test_ensemble_prediction_unassessed_quality(mock_ensemble_predictor):
    """Unassessed quality context sets review_required=True and quality_unassessed status."""
    x = torch.randn(1, 3, 224, 224)
    res = mock_ensemble_predictor.predict_tensor(
        x,
        top_n=3,
        quality_assessed=False,
    )

    rs = res["risk_stratification"]
    assert rs["review_required"] is True
    assert rs["review_status"] == "quality_unassessed"
    assert any("not assessed" in r for r in rs["review_reasons"])
    assert rs["clinical_decision_support"]["display_tier"] == "Requires Clinical Review"


def test_ensemble_batch_predictions_remain_unaltered(mock_ensemble_predictor):
    """Multi-sample batch predictions remain unchanged and do not acquire risk stratification."""
    batch_x = torch.randn(3, 3, 224, 224)
    res = mock_ensemble_predictor.predict_tensor(
        batch_x,
        quality_tier="Good Quality",
        quality_assessed=True,
    )

    # Batch response contract must remain intact
    assert res["batch_size"] == 3
    assert len(res["predictions"]) == 3
    assert "consensus_probabilities" in res
    assert "consensus_indices" in res
    assert "ensemble_details" in res
    assert "risk_stratification" not in res


