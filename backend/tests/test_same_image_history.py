"""
DermAI Module 8 – Phase 8.3E.4 Verification Test Suite
Same-Image Historical Comparison Engine Integration & Isolation Tests
=====================================================================
Verifies:
1. First prediction on an image produces status 'baseline_only'.
2. Second prediction on the same image compares against the first ('same_image_compared').
3. A new image in the same case produces 'baseline_only' (cross-image isolation).
4. Previous records with NULL probabilities produce 'historical_record_limited' (zero-substitution prohibition).
5. Invalid previous probability distributions do not produce deltas.
6. Historical tier changes do not alter current clinical risk or review fields (clinical isolation).
7. The selected preceding record is the latest one for the exact image (created_at DESC, id DESC).
8. Existing historical NULL records remain compatible.
9. Persisted JSONB data contains JSON-compatible historical comparison fields.
"""

import io
import json
import datetime
from unittest.mock import patch
import pytest

from models import Prediction, Case, UploadedImage
from predict import (
    calculate_risk_stratification,
    get_top_n_predictions,
    DISEASE_METADATA,
    PREDICTION_DISCLAIMER,
)
from schemas import HistoricalEvaluationComparison, RiskStratification
from tests.test_prediction_quality_gate import make_sharp_lesion_image_bytes


# Test probability distributions
HIGH_RISK_PROBS = {
    "ACK": 2.0,
    "BCC": 10.0,
    "MEL": 60.0,
    "NEV": 15.0,
    "SCC": 8.0,
    "SEK": 5.0,
}

MODERATE_RISK_PROBS = {
    "ACK": 45.0,
    "BCC": 5.0,
    "MEL": 10.0,
    "NEV": 25.0,
    "SCC": 5.0,
    "SEK": 10.0,
}

LOW_RISK_PROBS = {
    "ACK": 1.0,
    "BCC": 2.0,
    "MEL": 2.0,
    "NEV": 85.0,
    "SCC": 1.0,
    "SEK": 9.0,
}


def make_mock_prediction_func(mock_probs, mock_class="MEL"):
    """
    Creates a mock predict_uploaded_image function that forwards prior_prediction
    to calculate_risk_stratification, mirroring real production behavior.
    """
    def mock_predict(image_rgb, **kwargs):
        prior = kwargs.get("prior_prediction")
        quality_tier = kwargs.get("quality_tier", "Good Quality")
        top_n = kwargs.get("top_n", 3)
        prediction_scope = kwargs.get("prediction_scope", "localized_candidate")

        risk_strat = calculate_risk_stratification(
            mock_probs,
            quality_tier=quality_tier,
            quality_assessed=True,
            prediction_scope=prediction_scope,
            prior_prediction=prior,
        )
        top_preds = get_top_n_predictions(mock_probs, top_n=top_n)

        return {
            "predicted_class": mock_class,
            "confidence": mock_probs[mock_class],
            "disease_name": DISEASE_METADATA[mock_class]["name"],
            "disease_category": DISEASE_METADATA[mock_class]["category"],
            "risk_level": DISEASE_METADATA[mock_class]["risk_level"],
            "probabilities": mock_probs,
            "top_predictions": top_preds,
            "risk_stratification": risk_strat,
            "message": PREDICTION_DISCLAIMER,
        }
    return mock_predict


def test_first_prediction_produces_baseline_only(client, auth_user, db_session):
    """
    Test 1: The first prediction on a newly uploaded case image must produce
    comparison status 'baseline_only'.
    """
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Historical Test Case 1"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    img_buf = make_sharp_lesion_image_bytes()
    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion1.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert up_resp.status_code == 201
    image_id = up_resp.json()["id"]

    mock_func = make_mock_prediction_func(HIGH_RISK_PROBS, "MEL")
    predict_buf = make_sharp_lesion_image_bytes()

    with patch("main.predict_uploaded_image", side_effect=mock_func):
        pred_resp = client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_id}",
            files={"file": ("lesion1.jpg", predict_buf, "image/jpeg")},
            headers=auth_user["headers"],
        )

    assert pred_resp.status_code == 200
    pdata = pred_resp.json()
    strat = pdata["risk_stratification"]
    assert strat is not None
    hist = strat["historical_analysis"]
    assert hist is not None

    # Validate State 1: baseline_only
    assert hist["status"] == "baseline_only"
    assert hist["prior_prediction_id"] is None
    assert hist["prior_created_at"] is None
    assert hist["tier_changed"] is False
    assert hist["class_probability_deltas"] is None
    assert hist["evaluation_scope"] == "same_photograph_re_evaluation"
    assert "Initial model evaluation" in hist["summary"]
    assert "Model output comparison" in hist["disclaimer"]


def test_second_prediction_same_image_compares_against_first(client, auth_user, db_session):
    """
    Test 2: A second prediction on the exact same image must compare against the
    first prediction, returning 'same_image_compared' and accurate 6-class deltas.
    """
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Historical Test Case 2"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    img_buf = make_sharp_lesion_image_bytes()
    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion2.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert up_resp.status_code == 201
    image_id = up_resp.json()["id"]

    # First evaluation: High Risk
    mock_func_1 = make_mock_prediction_func(HIGH_RISK_PROBS, "MEL")
    with patch("main.predict_uploaded_image", side_effect=mock_func_1):
        pred1_resp = client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_id}",
            files={"file": ("lesion2.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
            headers=auth_user["headers"],
        )
    assert pred1_resp.status_code == 200
    pred1_id = pred1_resp.json()["id"]

    # Second evaluation: Moderate Risk
    mock_func_2 = make_mock_prediction_func(MODERATE_RISK_PROBS, "ACK")
    with patch("main.predict_uploaded_image", side_effect=mock_func_2):
        pred2_resp = client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_id}",
            files={"file": ("lesion2.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
            headers=auth_user["headers"],
        )
    assert pred2_resp.status_code == 200
    pdata2 = pred2_resp.json()
    hist2 = pdata2["risk_stratification"]["historical_analysis"]

    # Validate State 3: same_image_compared
    assert hist2["status"] == "same_image_compared"
    assert hist2["prior_prediction_id"] == pred1_id
    assert hist2["prior_predicted_class"] == "MEL"
    assert hist2["prior_risk_level"] == "high"
    assert hist2["tier_changed"] is True  # high -> moderate

    # Validate 6-class deltas (current - prior)
    deltas = hist2["class_probability_deltas"]
    assert deltas is not None
    assert len(deltas) == 6
    # MEL: 10.0 - 60.0 = -50.0
    assert deltas["MEL"] == -50.0
    # ACK: 45.0 - 2.0 = 43.0
    assert deltas["ACK"] == 43.0
    # NEV: 25.0 - 15.0 = 10.0
    assert deltas["NEV"] == 10.0
    # BCC: 5.0 - 10.0 = -5.0
    assert deltas["BCC"] == -5.0


def test_new_image_in_same_case_produces_baseline_only(client, auth_user, db_session):
    """
    Test 3: A new image uploaded to the same case must NOT compare against predictions
    from another image. It must strictly produce 'baseline_only' (cross-image isolation).
    """
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Historical Isolation Test Case"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # Upload Image A and predict on it
    up_resp_a = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion_a.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert up_resp_a.status_code == 201
    image_a_id = up_resp_a.json()["id"]

    mock_func = make_mock_prediction_func(HIGH_RISK_PROBS, "MEL")
    with patch("main.predict_uploaded_image", side_effect=mock_func):
        pred_a_resp = client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_a_id}",
            files={"file": ("lesion_a.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
            headers=auth_user["headers"],
        )
    assert pred_a_resp.status_code == 200

    # Upload Image B to the exact same case
    up_resp_b = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion_b.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert up_resp_b.status_code == 201
    image_b_id = up_resp_b.json()["id"]

    # Predict on Image B
    with patch("main.predict_uploaded_image", side_effect=mock_func):
        pred_b_resp = client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_b_id}",
            files={"file": ("lesion_b.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
            headers=auth_user["headers"],
        )
    assert pred_b_resp.status_code == 200
    hist_b = pred_b_resp.json()["risk_stratification"]["historical_analysis"]

    # Must be baseline_only - NEVER compared against Image A!
    assert hist_b["status"] == "baseline_only"
    assert hist_b["prior_prediction_id"] is None


def test_previous_record_with_null_probabilities_produces_historical_record_limited(client, auth_user, db_session):
    """
    Test 4: If the preceding prediction record has NULL probabilities (legacy record),
    the comparison must transition to 'historical_record_limited' and NEVER substitute
    missing values with zero.
    """
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Historical Legacy Null Case"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion_null.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert up_resp.status_code == 201
    image_id = up_resp.json()["id"]

    # Directly insert a legacy prediction with NULL probabilities
    legacy_pred = Prediction(
        predicted_class="MEL",
        confidence="91.20",
        model_version="ResNet18",
        image_id=image_id,
        case_id=case_id,
        user_id=auth_user["id"],
        risk_stratification={"overall_risk_level": "high"},
        probabilities=None,
        top_predictions=None,
    )
    db_session.add(legacy_pred)
    db_session.commit()
    db_session.refresh(legacy_pred)

    # Run new prediction on this image
    mock_func = make_mock_prediction_func(HIGH_RISK_PROBS, "MEL")
    with patch("main.predict_uploaded_image", side_effect=mock_func):
        pred_resp = client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_id}",
            files={"file": ("lesion_null.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
            headers=auth_user["headers"],
        )
    assert pred_resp.status_code == 200
    hist = pred_resp.json()["risk_stratification"]["historical_analysis"]

    # Validate State 2: historical_record_limited
    assert hist["status"] == "historical_record_limited"
    assert hist["prior_prediction_id"] == legacy_pred.id
    assert hist["prior_risk_level"] == "high"
    assert hist["prior_confidence"] == 91.2
    assert hist["class_probability_deltas"] is None  # Never substituted with zero!
    assert "full probability distribution is unavailable" in hist["summary"]


def test_invalid_previous_probabilities_do_not_produce_deltas(client, auth_user, db_session):
    """
    Test 5: If the preceding prediction has invalid probabilities (e.g. incomplete classes),
    it must be marked 'historical_record_limited' and not produce deltas.
    """
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Historical Corrupt Probs Case"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion_corrupt.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert up_resp.status_code == 201
    image_id = up_resp.json()["id"]

    # Insert prediction with incomplete probabilities (missing classes)
    corrupt_pred = Prediction(
        predicted_class="MEL",
        confidence="90.00",
        model_version="ResNet18",
        image_id=image_id,
        case_id=case_id,
        user_id=auth_user["id"],
        risk_stratification={"overall_risk_level": "high"},
        probabilities={"MEL": 90.0},  # Invalid: missing other 5 classes
        top_predictions=None,
    )
    db_session.add(corrupt_pred)
    db_session.commit()
    db_session.refresh(corrupt_pred)

    mock_func = make_mock_prediction_func(HIGH_RISK_PROBS, "MEL")
    with patch("main.predict_uploaded_image", side_effect=mock_func):
        pred_resp = client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_id}",
            files={"file": ("lesion_corrupt.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
            headers=auth_user["headers"],
        )
    assert pred_resp.status_code == 200
    hist = pred_resp.json()["risk_stratification"]["historical_analysis"]

    assert hist["status"] == "historical_record_limited"
    assert hist["class_probability_deltas"] is None


def test_historical_tier_changes_do_not_alter_current_clinical_risk(client, auth_user, db_session):
    """
    Test 6: Clinical Isolation. Even if the preceding evaluation was High Risk,
    a current Low Risk evaluation must strictly retain overall_risk_level='low',
    review_required=False, and review_status='not_required'.
    """
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Clinical Isolation Case"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion_iso.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert up_resp.status_code == 201
    image_id = up_resp.json()["id"]

    # First evaluation: High Risk
    mock_func_high = make_mock_prediction_func(HIGH_RISK_PROBS, "MEL")
    with patch("main.predict_uploaded_image", side_effect=mock_func_high):
        client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_id}",
            files={"file": ("lesion_iso.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
            headers=auth_user["headers"],
        )

    # Second evaluation: Low Risk
    mock_func_low = make_mock_prediction_func(LOW_RISK_PROBS, "NEV")
    with patch("main.predict_uploaded_image", side_effect=mock_func_low):
        pred2_resp = client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_id}",
            files={"file": ("lesion_iso.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
            headers=auth_user["headers"],
        )
    assert pred2_resp.status_code == 200
    strat2 = pred2_resp.json()["risk_stratification"]

    # Clinical risk isolation checks
    assert strat2["overall_risk_level"] == "low"
    assert strat2["review_required"] is False
    assert strat2["review_status"] == "not_required"
    assert strat2["risk_distribution"]["benign"] == 94.0

    # Historical comparison tracks the transition informatively
    hist = strat2["historical_analysis"]
    assert hist["status"] == "same_image_compared"
    assert hist["tier_changed"] is True
    assert hist["prior_risk_level"] == "high"


def test_selected_preceding_record_is_latest_for_exact_image(client, auth_user, db_session):
    """
    Test 7: Preceding prediction query ordering. When multiple predictions exist,
    the lookup must select the most recent one ordered by created_at DESC, id DESC.
    """
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Latest Preceding Selection Case"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion_latest.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert up_resp.status_code == 201
    image_id = up_resp.json()["id"]

    # Insert older prediction (Pred 1)
    t1 = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=2)
    pred_1 = Prediction(
        predicted_class="ACK",
        confidence="50.00",
        model_version="ResNet18",
        image_id=image_id,
        case_id=case_id,
        user_id=auth_user["id"],
        created_at=t1,
        risk_stratification={"overall_risk_level": "moderate"},
        probabilities=MODERATE_RISK_PROBS,
        top_predictions=None,
    )
    db_session.add(pred_1)
    db_session.commit()
    db_session.refresh(pred_1)

    # Insert newer prediction (Pred 2)
    t2 = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=1)
    pred_2 = Prediction(
        predicted_class="MEL",
        confidence="80.00",
        model_version="ResNet18",
        image_id=image_id,
        case_id=case_id,
        user_id=auth_user["id"],
        created_at=t2,
        risk_stratification={"overall_risk_level": "high"},
        probabilities=HIGH_RISK_PROBS,
        top_predictions=None,
    )
    db_session.add(pred_2)
    db_session.commit()
    db_session.refresh(pred_2)

    # Run third prediction on image
    mock_func = make_mock_prediction_func(LOW_RISK_PROBS, "NEV")
    with patch("main.predict_uploaded_image", side_effect=mock_func):
        pred3_resp = client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_id}",
            files={"file": ("lesion_latest.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
            headers=auth_user["headers"],
        )
    assert pred3_resp.status_code == 200
    hist = pred3_resp.json()["risk_stratification"]["historical_analysis"]

    # Must select pred_2 (the latest one)
    assert hist["prior_prediction_id"] == pred_2.id
    assert hist["prior_predicted_class"] == "MEL"
    assert hist["prior_risk_level"] == "high"


def test_historical_null_records_remain_compatible(client, auth_user, db_session):
    """
    Test 8: Serialization backwards compatibility. Records with NULL risk_stratification
    or NULL historical_analysis must serialize cleanly across all GET endpoints without 500s.
    """
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Null Serialization Test Case"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion_null_ser.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert up_resp.status_code == 201
    image_id = up_resp.json()["id"]

    # Insert record with NULL risk_stratification
    null_pred = Prediction(
        predicted_class="MEL",
        confidence="75.00",
        model_version="ResNet18",
        image_id=image_id,
        case_id=case_id,
        user_id=auth_user["id"],
        risk_stratification=None,
        probabilities=None,
        top_predictions=None,
    )
    db_session.add(null_pred)
    db_session.commit()

    # Verify GET /api/v1/cases/{case_id}
    case_get = client.get(f"/api/v1/cases/{case_id}", headers=auth_user["headers"])
    assert case_get.status_code == 200
    assert case_get.json()["latest_prediction"]["risk_stratification"] is None

    # Verify GET /api/v1/cases/{case_id}/images
    images_get = client.get(f"/api/v1/cases/{case_id}/images", headers=auth_user["headers"])
    assert images_get.status_code == 200
    assert images_get.json()[0]["latest_prediction"]["risk_stratification"] is None

    # Verify GET /api/v1/cases/{case_id}/predictions
    preds_get = client.get(f"/api/v1/cases/{case_id}/predictions", headers=auth_user["headers"])
    assert preds_get.status_code == 200
    assert preds_get.json()[0]["risk_stratification"] is None


def test_persisted_jsonb_contains_json_compatible_comparison_fields(client, auth_user, db_session):
    """
    Test 9: JSONB serialization roundtrip. Direct database inspection confirms
    all historical_analysis fields are stored as JSON-compatible primitives
    and can be serialized via json.dumps and Pydantic models.
    """
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "JSONB Persistence Test Case"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion_jsonb.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert up_resp.status_code == 201
    image_id = up_resp.json()["id"]

    mock_func = make_mock_prediction_func(HIGH_RISK_PROBS, "MEL")
    with patch("main.predict_uploaded_image", side_effect=mock_func):
        pred_resp = client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_id}",
            files={"file": ("lesion_jsonb.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
            headers=auth_user["headers"],
        )
    assert pred_resp.status_code == 200
    pred_id = pred_resp.json()["id"]

    # Direct ORM inspection
    db_pred = db_session.query(Prediction).filter(Prediction.id == pred_id).first()
    assert db_pred is not None
    assert db_pred.risk_stratification is not None
    hist = db_pred.risk_stratification.get("historical_analysis")
    assert hist is not None

    # Test JSON serialization roundtrip
    dumped = json.dumps(db_pred.risk_stratification)
    loaded = json.loads(dumped)
    assert loaded["historical_analysis"]["status"] == "baseline_only"

    # Validate Pydantic schema validation roundtrip
    parsed_comparison = HistoricalEvaluationComparison(**hist)
    assert parsed_comparison.status == "baseline_only"
    parsed_strat = RiskStratification(**db_pred.risk_stratification)
    assert parsed_strat.historical_analysis is not None

