"""
Tests for DermAI Module 6 Phase 6.1:
Skin Disease Classification Engine - Top-N Predictions, Disease Metadata, and Risk Calculations.
"""

import io
import pytest
from PIL import Image

from predict import (
    DISEASE_METADATA,
    PAD_UFES_20_CLASSES,
    PROBABILITY_SUM_TOLERANCE,
    get_disease_metadata,
    get_top_n_predictions,
    calculate_risk_stratification,
    validate_probability_distribution,
    predict_uploaded_image,
    load_model,
)
from schemas import (
    TopPredictionItem,
    RiskStratification,
    PredictionResponse,
)
from tests.conftest import make_test_image


# =============================================================================
# 1. Disease Metadata & PAD-UFES-20 Class Consistency Tests
# =============================================================================

def test_disease_metadata_all_six_classes():
    """Verify all 6 PAD-UFES-20 classes are present with complete clinical metadata."""
    expected_classes = {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    assert set(DISEASE_METADATA.keys()) == expected_classes

    for code in expected_classes:
        meta = get_disease_metadata(code)
        assert meta["code"] == code
        assert isinstance(meta["name"], str) and len(meta["name"]) > 0
        assert meta["category"] in {
            "Pre-Malignant",
            "Malignant Neoplasm",
            "Benign Melanocytic",
            "Benign Keratinocytic",
        }
        assert meta["risk_level"] in {"high", "moderate", "low"}
        assert isinstance(meta["clinical_description"], str) and len(meta["clinical_description"]) > 10


def test_disease_metadata_case_insensitivity():
    """Verify get_disease_metadata handles lower/mixed-case input and whitespace."""
    meta = get_disease_metadata("  mel  ")
    assert meta["code"] == "MEL"
    assert meta["name"] == "Melanoma"
    assert meta["risk_level"] == "high"


def test_disease_metadata_invalid_code_raises():
    """Unknown disease code must raise ValueError."""
    with pytest.raises(ValueError, match="Unknown disease class code"):
        get_disease_metadata("NORMAL")

    with pytest.raises(ValueError, match="Unknown disease class code"):
        get_disease_metadata("UNKNOWN")


def test_no_normal_or_seventh_class_in_classifier():
    """Verify model classifier and mapping strictly contain only the 6 PAD-UFES-20 classes."""
    model, idx_to_class = load_model()
    assert len(idx_to_class) == 6
    assert set(idx_to_class.values()) == {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    assert "Normal" not in idx_to_class.values()
    assert "normal" not in idx_to_class.values()


# =============================================================================
# 2. Top-N Differential Predictions Tests
# =============================================================================

def test_top_n_predictions_default_three():
    """Verify Top-3 returns exactly 3 ranked items in descending probability order."""
    mock_probs = {
        "ACK": 5.2,
        "BCC": 12.8,
        "MEL": 65.4,
        "NEV": 8.1,
        "SCC": 6.3,
        "SEK": 2.2,
    }
    top3 = get_top_n_predictions(mock_probs, top_n=3)
    assert len(top3) == 3

    assert top3[0]["rank"] == 1
    assert top3[0]["class_code"] == "MEL"
    assert top3[0]["disease_name"] == "Melanoma"
    assert top3[0]["probability"] == 65.4
    assert top3[0]["risk_level"] == "high"

    assert top3[1]["rank"] == 2
    assert top3[1]["class_code"] == "BCC"
    assert top3[1]["disease_name"] == "Basal Cell Carcinoma"
    assert top3[1]["probability"] == 12.8

    assert top3[2]["rank"] == 3
    assert top3[2]["class_code"] == "NEV"
    assert top3[2]["disease_name"] == "Melanocytic Nevus"
    assert top3[2]["probability"] == 8.1


def test_top_n_predictions_k_one_and_k_six():
    """Verify Top-N handles edge bounds: k=1 and k=6."""
    mock_probs = {
        "ACK": 10.0,
        "BCC": 20.0,
        "MEL": 30.0,
        "NEV": 15.0,
        "SCC": 15.0,
        "SEK": 10.0,
    }
    top1 = get_top_n_predictions(mock_probs, top_n=1)
    assert len(top1) == 1
    assert top1[0]["class_code"] == "MEL"
    assert top1[0]["rank"] == 1

    top6 = get_top_n_predictions(mock_probs, top_n=6)
    assert len(top6) == 6
    assert [item["rank"] for item in top6] == [1, 2, 3, 4, 5, 6]
    # Check descending order
    probs = [item["probability"] for item in top6]
    assert probs == sorted(probs, reverse=True)


def test_top_n_predictions_deterministic_tie_breaking():
    """Equal probabilities must tie-break deterministically alphabetically by class code."""
    mock_probs = {
        "ACK": 20.0,
        "BCC": 20.0,
        "MEL": 20.0,
        "NEV": 20.0,
        "SCC": 10.0,
        "SEK": 10.0,
    }
    top4 = get_top_n_predictions(mock_probs, top_n=4)
    codes = [item["class_code"] for item in top4]
    assert codes == ["ACK", "BCC", "MEL", "NEV"]


@pytest.mark.parametrize("invalid_n", [0, 7, -1, 100, 2.5, "3", True, False])
def test_top_n_predictions_invalid_n_raises(invalid_n):
    """Out-of-range or non-integer top_n must raise ValueError."""
    mock_probs = {"ACK": 10.0, "BCC": 20.0, "MEL": 30.0, "NEV": 15.0, "SCC": 15.0, "SEK": 10.0}
    with pytest.raises(ValueError):
        get_top_n_predictions(mock_probs, top_n=invalid_n)


def test_top_n_predictions_distribution_validation_issue_i3():
    """Verify get_top_n_predictions validates the probability distribution before sorting."""
    # NaN in probability
    nan_probs = {"ACK": float("nan"), "BCC": 20.0, "MEL": 30.0, "NEV": 15.0, "SCC": 15.0, "SEK": 20.0}
    with pytest.raises(ValueError, match="finite"):
        get_top_n_predictions(nan_probs, top_n=3)

    # Positive infinity
    inf_probs = {"ACK": float("inf"), "BCC": 20.0, "MEL": 30.0, "NEV": 15.0, "SCC": 15.0, "SEK": 20.0}
    with pytest.raises(ValueError, match="finite"):
        get_top_n_predictions(inf_probs, top_n=3)

    # Negative infinity
    neginf_probs = {"ACK": float("-inf"), "BCC": 20.0, "MEL": 30.0, "NEV": 15.0, "SCC": 15.0, "SEK": 20.0}
    with pytest.raises(ValueError, match="finite"):
        get_top_n_predictions(neginf_probs, top_n=3)

    # Missing class
    missing_probs = {"ACK": 20.0, "BCC": 20.0, "MEL": 30.0, "NEV": 15.0, "SCC": 15.0}
    with pytest.raises(ValueError, match="missing classes"):
        get_top_n_predictions(missing_probs, top_n=3)

    # Negative probability
    neg_probs = {"ACK": -5.0, "BCC": 25.0, "MEL": 30.0, "NEV": 15.0, "SCC": 15.0, "SEK": 20.0}
    with pytest.raises(ValueError, match="between 0.0 and 100.0"):
        get_top_n_predictions(neg_probs, top_n=3)

    # Probability > 100
    over_probs = {"ACK": 105.0, "BCC": 0.0, "MEL": 0.0, "NEV": 0.0, "SCC": 0.0, "SEK": 0.0}
    with pytest.raises(ValueError, match="between 0.0 and 100.0"):
        get_top_n_predictions(over_probs, top_n=3)

    # Raw 0-1 probabilities rejected
    raw_probs = {"ACK": 0.1, "BCC": 0.2, "MEL": 0.3, "NEV": 0.15, "SCC": 0.15, "SEK": 0.1}
    with pytest.raises(ValueError, match="sum must be approximately 100.0%"):
        get_top_n_predictions(raw_probs, top_n=3)


# =============================================================================
# 3. Probability Distribution Validation Tests (Issue I-2)
# =============================================================================

def test_validate_probability_distribution_valid():
    """Valid six-class distributions summing to approximately 100% pass validation."""
    # Exactly 100.0%
    exact_probs = {"ACK": 10.0, "BCC": 20.0, "MEL": 30.0, "NEV": 15.0, "SCC": 15.0, "SEK": 10.0}
    validate_probability_distribution(exact_probs)

    # Legitimate two-decimal rounded outputs with minor rounding variance (+/-0.02%)
    rounded_high = {"ACK": 16.67, "BCC": 16.67, "MEL": 16.67, "NEV": 16.67, "SCC": 16.67, "SEK": 16.67}
    # Sum is 100.02% (|100.02 - 100.0| = 0.02 <= 0.05)
    validate_probability_distribution(rounded_high)

    rounded_low = {"ACK": 16.66, "BCC": 16.66, "MEL": 16.66, "NEV": 16.67, "SCC": 16.67, "SEK": 16.66}
    # Sum is 99.98% (|99.98 - 100.0| = 0.02 <= 0.05)
    validate_probability_distribution(rounded_low)


def test_validate_probability_distribution_keys():
    """Dictionaries missing classes or containing unexpected classes are rejected."""
    # Missing SEK
    missing = {"ACK": 20.0, "BCC": 20.0, "MEL": 30.0, "NEV": 15.0, "SCC": 15.0}
    with pytest.raises(ValueError, match="missing classes"):
        validate_probability_distribution(missing)

    # Unexpected class
    unexpected = {"ACK": 10.0, "BCC": 20.0, "MEL": 30.0, "NEV": 15.0, "SCC": 15.0, "SEK": 10.0, "EXTRA": 0.0}
    with pytest.raises(ValueError, match="unexpected classes"):
        validate_probability_distribution(unexpected)

    # Empty dictionary
    with pytest.raises(ValueError, match="missing classes"):
        validate_probability_distribution({})

    # Non-dict input
    with pytest.raises(ValueError, match="must be a dictionary"):
        validate_probability_distribution([10, 20, 30, 15, 15, 10])


@pytest.mark.parametrize("bad_val", [
    -1.0,
    105.0,
    float("nan"),
    float("inf"),
    float("-inf"),
    True,
    False,
    "20.0",
])
def test_validate_probability_distribution_invalid_values(bad_val):
    """Rejects booleans, strings, negative numbers, out-of-bounds values, NaN, and +/-infinity."""
    probs = {"ACK": bad_val, "BCC": 20.0, "MEL": 30.0, "NEV": 15.0, "SCC": 15.0, "SEK": 20.0}
    with pytest.raises(ValueError):
        validate_probability_distribution(probs)


def test_validate_probability_distribution_totals():
    """Rejects sums outside tolerance and raw 0-1 distributions."""
    # Raw 0-1 probabilities summing to 1.0
    raw_0_1 = {"ACK": 0.1, "BCC": 0.2, "MEL": 0.3, "NEV": 0.15, "SCC": 0.15, "SEK": 0.1}
    with pytest.raises(ValueError, match="sum must be approximately 100.0%"):
        validate_probability_distribution(raw_0_1)

    # Sum exceeds tolerance (100.10% > 100.05%)
    sum_too_high = {"ACK": 10.1, "BCC": 20.0, "MEL": 30.0, "NEV": 15.0, "SCC": 15.0, "SEK": 10.0}
    with pytest.raises(ValueError, match="sum must be approximately 100.0%"):
        validate_probability_distribution(sum_too_high)

    # Sum below tolerance (99.90% < 99.95%)
    sum_too_low = {"ACK": 9.9, "BCC": 20.0, "MEL": 30.0, "NEV": 15.0, "SCC": 15.0, "SEK": 10.0}
    with pytest.raises(ValueError, match="sum must be approximately 100.0%"):
        validate_probability_distribution(sum_too_low)


# =============================================================================
# 4. Risk Stratification & Confidence vs. Risk Distinction Tests (Issues I-1 & I-2)
# =============================================================================

def test_risk_stratification_mixed_subthreshold_issue_i1():
    """
    Issue I-1: Mixed sub-threshold distribution with combined non-benign >= 25%
    must yield 'moderate' risk rather than 'low'.
    Example: Malignant 14%, Pre-Malignant 39%, Benign 47% => moderate.
    """
    mock_probs = {
        "ACK": 39.0,  # Pre-Malignant = 39.0%
        "BCC": 5.0,   # Malignant part
        "MEL": 5.0,   # Malignant part
        "SCC": 4.0,   # Malignant part (total malignant = 14.0%)
        "NEV": 25.0,  # Benign part
        "SEK": 22.0,  # Benign part (total benign = 47.0%)
    }
    risk = calculate_risk_stratification(mock_probs)
    assert risk["risk_distribution"]["malignant"] == 14.0
    assert risk["risk_distribution"]["pre_malignant"] == 39.0
    assert risk["risk_distribution"]["benign"] == 47.0
    assert risk["overall_risk_level"] == "moderate"


def test_risk_stratification_low_risk_below_combined_threshold():
    """
    Malignant 10%, Pre-malignant 10%, Benign 80% (combined non-benign = 20% < 25%)
    correctly yields 'low' risk.
    """
    mock_probs = {
        "ACK": 10.0,  # Pre-Malignant = 10.0%
        "BCC": 3.0,
        "MEL": 4.0,
        "SCC": 3.0,   # Total malignant = 10.0%
        "NEV": 40.0,
        "SEK": 40.0,  # Total benign = 80.0%
    }
    risk = calculate_risk_stratification(mock_probs)
    assert risk["overall_risk_level"] == "low"
    assert risk["risk_distribution"]["malignant"] == 10.0
    assert risk["risk_distribution"]["pre_malignant"] == 10.0
    assert risk["risk_distribution"]["benign"] == 80.0


def test_risk_stratification_boundary_values():
    """Verify exact boundary values at 40% malignant, 15% malignant, 40% pre-malignant, and 25% combined."""
    # Malignant exactly 40.0% => high
    high_boundary = {"ACK": 10.0, "BCC": 20.0, "MEL": 15.0, "SCC": 5.0, "NEV": 25.0, "SEK": 25.0}
    assert calculate_risk_stratification(high_boundary)["overall_risk_level"] == "high"

    # Malignant exactly 15.0%, pre-malignant 5.0% => moderate
    mal_15 = {"ACK": 5.0, "BCC": 5.0, "MEL": 5.0, "SCC": 5.0, "NEV": 40.0, "SEK": 40.0}
    assert calculate_risk_stratification(mal_15)["overall_risk_level"] == "moderate"

    # Pre-malignant exactly 40.0%, malignant 5.0% => moderate
    prem_40 = {"ACK": 40.0, "BCC": 2.0, "MEL": 2.0, "SCC": 1.0, "NEV": 30.0, "SEK": 25.0}
    assert calculate_risk_stratification(prem_40)["overall_risk_level"] == "moderate"

    # Combined exactly 25.0% (Malignant 12.0%, Pre-malignant 13.0%) => moderate
    comb_25 = {"ACK": 13.0, "BCC": 4.0, "MEL": 4.0, "SCC": 4.0, "NEV": 40.0, "SEK": 35.0}
    assert calculate_risk_stratification(comb_25)["overall_risk_level"] == "moderate"

    # Combined 24.9% (Malignant 12.0%, Pre-malignant 12.9%) => low
    comb_24_9 = {"ACK": 12.9, "BCC": 4.0, "MEL": 4.0, "SCC": 4.0, "NEV": 40.0, "SEK": 35.1}
    assert calculate_risk_stratification(comb_24_9)["overall_risk_level"] == "low"


# =============================================================================
# 3. Risk Stratification & Confidence vs. Risk Distinction Tests
# =============================================================================

def test_risk_stratification_high_malignant():
    """Malignant probability >= 40% triggers 'high' overall risk."""
    mock_probs = {
        "ACK": 5.0,
        "BCC": 25.0,
        "MEL": 20.0,
        "NEV": 30.0,
        "SCC": 10.0,
        "SEK": 10.0,
    }
    risk = calculate_risk_stratification(mock_probs)
    # MEL (20) + BCC (25) + SCC (10) = 55.0%
    assert risk["risk_distribution"]["malignant"] == 55.0
    assert risk["risk_distribution"]["pre_malignant"] == 5.0
    assert risk["risk_distribution"]["benign"] == 40.0
    assert risk["overall_risk_level"] == "high"


def test_risk_stratification_moderate_premalignant():
    """Pre-malignant probability >= 40% triggers 'moderate' overall risk."""
    mock_probs = {
        "ACK": 45.0,
        "BCC": 5.0,
        "MEL": 2.0,
        "NEV": 28.0,
        "SCC": 2.0,
        "SEK": 18.0,
    }
    risk = calculate_risk_stratification(mock_probs)
    assert risk["overall_risk_level"] == "moderate"
    assert risk["risk_distribution"]["pre_malignant"] == 45.0


def test_risk_stratification_low_benign():
    """Predominantly benign with malignant < 15% triggers 'low' overall risk."""
    mock_probs = {
        "ACK": 2.0,
        "BCC": 3.0,
        "MEL": 2.0,
        "NEV": 75.0,
        "SCC": 1.0,
        "SEK": 17.0,
    }
    risk = calculate_risk_stratification(mock_probs)
    assert risk["overall_risk_level"] == "low"
    assert risk["risk_distribution"]["benign"] == 92.0


def test_confidence_vs_clinical_risk_distinction():
    """
    Verify high classifier confidence on a benign lesion still yields low clinical risk,
    and moderate classifier confidence on a melanoma yields high clinical risk.
    """
    # High confidence (92%), but benign pathology (NEV)
    benign_case = {
        "ACK": 1.0, "BCC": 1.0, "MEL": 1.0, "NEV": 92.0, "SCC": 1.0, "SEK": 4.0
    }
    risk_benign = calculate_risk_stratification(benign_case)
    assert risk_benign["overall_risk_level"] == "low"
    assert "clinical_risk_note" in risk_benign
    assert "Model confidence reflects statistical classifier certainty" in risk_benign["clinical_risk_note"]

    # Lower confidence (45%), but malignant pathology (MEL)
    malignant_case = {
        "ACK": 10.0, "BCC": 5.0, "MEL": 45.0, "NEV": 20.0, "SCC": 5.0, "SEK": 15.0
    }
    risk_malignant = calculate_risk_stratification(malignant_case)
    assert risk_malignant["overall_risk_level"] == "high"


# =============================================================================
# 4. predict_uploaded_image Integration & Backward Compatibility Tests
# =============================================================================

def test_predict_uploaded_image_returns_phase6_1_fields():
    """Verify predict_uploaded_image returns new Phase 6.1 fields alongside legacy fields."""
    img = Image.new("RGB", (224, 224), color=(180, 120, 100))
    result = predict_uploaded_image(img, top_n=3)

    # Legacy fields preserved
    assert "predicted_class" in result
    assert result["predicted_class"] in {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    assert "confidence" in result
    assert isinstance(result["confidence"], (int, float))
    assert "probabilities" in result
    assert len(result["probabilities"]) == 6
    assert "message" in result

    # Phase 6.1 fields added
    assert "disease_name" in result
    assert result["disease_name"] == DISEASE_METADATA[result["predicted_class"]]["name"]
    assert "disease_category" in result
    assert "risk_level" in result
    assert "top_predictions" in result
    assert len(result["top_predictions"]) == 3
    assert "risk_stratification" in result
    assert "overall_risk_level" in result["risk_stratification"]


# =============================================================================
# 5. Pydantic Schemas Phase 6.1 Validation Tests
# =============================================================================

def test_pydantic_schemas_serialization():
    """Verify TopPredictionItem, RiskStratification, and PredictionResponse parse cleanly."""
    top_item = TopPredictionItem(
        rank=1,
        class_code="MEL",
        disease_name="Melanoma",
        probability=78.5,
        category="Malignant Neoplasm",
        risk_level="high",
    )
    assert top_item.rank == 1

    strat = RiskStratification(
        overall_risk_level="high",
        risk_distribution={"malignant": 80.0, "pre_malignant": 5.0, "benign": 15.0},
        clinical_risk_note="Test note",
    )
    assert strat.overall_risk_level == "high"

    # PredictionResponse with Phase 6.1 fields
    resp = PredictionResponse(
        id=1,
        predicted_class="MEL",
        confidence="78.5",
        probabilities={"MEL": 78.5, "BCC": 10.0, "SCC": 5.0, "ACK": 2.0, "NEV": 2.5, "SEK": 2.0},
        disease_name="Melanoma",
        disease_category="Malignant Neoplasm",
        risk_level="high",
        top_predictions=[top_item],
        risk_stratification=strat,
        created_at="2026-11-10T10:00:00Z",
    )
    assert resp.disease_name == "Melanoma"
    assert resp.top_predictions[0].class_code == "MEL"


# =============================================================================
# 6. FastAPI Prediction Endpoint Integration Tests
# =============================================================================

def test_predict_endpoint_default_top_n(client, auth_user):
    """POST /api/v1/images/predict defaults to top_n=3 with Phase 6.1 enrichment."""
    img_buf = make_test_image(format="JPEG")
    files = {"file": ("skin.jpg", img_buf, "image/jpeg")}

    response = client.post(
        "/api/v1/images/predict",
        files=files,
        headers=auth_user["headers"],
    )
    assert response.status_code == 200
    data = response.json()

    assert "predicted_class" in data
    assert "disease_name" in data
    assert "disease_category" in data
    assert "risk_level" in data
    assert "top_predictions" in data
    assert len(data["top_predictions"]) == 3
    assert "risk_stratification" in data
    assert "overall_risk_level" in data["risk_stratification"]


def test_predict_endpoint_custom_top_n(client, auth_user):
    """POST /api/v1/images/predict?top_n=5 returns exactly 5 top predictions."""
    img_buf = make_test_image(format="JPEG")
    files = {"file": ("skin.jpg", img_buf, "image/jpeg")}

    response = client.post(
        "/api/v1/images/predict?top_n=5",
        files=files,
        headers=auth_user["headers"],
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["top_predictions"]) == 5


def test_predict_endpoint_invalid_top_n_422(client, auth_user):
    """POST /api/v1/images/predict with top_n out of bounds (0 or 7) returns 422."""
    img_buf = make_test_image(format="JPEG")
    files = {"file": ("skin.jpg", img_buf, "image/jpeg")}

    # top_n=0
    resp_0 = client.post(
        "/api/v1/images/predict?top_n=0",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp_0.status_code == 422

    # top_n=7
    img_buf.seek(0)
    files = {"file": ("skin.jpg", img_buf, "image/jpeg")}
    resp_7 = client.post(
        "/api/v1/images/predict?top_n=7",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp_7.status_code == 422


def test_case_prediction_enriches_disease_metadata(client, auth_user):
    """Case-associated prediction returns enriched disease metadata and populates case listing."""
    # 1. Create a consultation case
    case_payload = {"title": "Phase 6.1 Clinical Test Case"}
    case_resp = client.post("/api/v1/cases", json=case_payload, headers=auth_user["headers"])
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # 2. Upload prediction for case
    img_buf = make_test_image(format="JPEG")
    files = {"file": ("case_lesion.jpg", img_buf, "image/jpeg")}

    pred_resp = client.post(
        f"/api/v1/images/predict?case_id={case_id}&top_n=4",
        files=files,
        headers=auth_user["headers"],
    )
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert pred_data["case_id"] == case_id
    assert "disease_name" in pred_data
    assert "disease_category" in pred_data
    assert "risk_level" in pred_data
    assert len(pred_data["top_predictions"]) == 4

    # 3. Retrieve predictions list for case
    list_resp = client.get(
        f"/api/v1/cases/{case_id}/predictions",
        headers=auth_user["headers"],
    )
    assert list_resp.status_code == 200
    preds = list_resp.json()
    assert len(preds) >= 1
    assert preds[0]["disease_name"] is not None
    assert preds[0]["disease_category"] is not None
    assert preds[0]["risk_level"] is not None

