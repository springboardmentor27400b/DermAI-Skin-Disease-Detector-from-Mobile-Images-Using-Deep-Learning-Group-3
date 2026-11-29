"""
DermAI Module 8 – Phase 8.3D.3 Verification Test Suite
Permanent Prediction Persistence & API Serialization Tests
===========================================================
Verifies:
1. POST /api/v1/images/predict permanently persists risk_stratification, probabilities,
   and top_predictions into the database.
2. GET /api/v1/cases/{case_id} serializes persisted risk_stratification on latest_prediction.
3. GET /api/v1/cases/{case_id}/images serializes persisted fields on latest_prediction.
4. GET /api/v1/cases/{case_id}/predictions serializes persisted fields on every prediction.
5. Historical records with NULL risk fields serialize cleanly as None without 500 errors.
6. Clinical override review reasons and triage flags remain persisted across re-fetch.
7. Existing prediction IDs, foreign keys, timestamps, and model metadata remain intact.
"""

from unittest.mock import patch
from models import Prediction, Case, UploadedImage
from tests.test_prediction_quality_gate import (
    make_sharp_lesion_image_bytes,
    make_blurry_image_bytes,
    create_authenticated_user,
)


def test_prediction_persistence_and_retrieval_round_trip(client, auth_user, db_session):
    """
    Verifies that calling POST /api/v1/images/predict writes risk_stratification,
    probabilities, and top_predictions to the database, and that subsequent GET
    endpoints return the exact persisted data.
    """
    # 1. Create a consultation case
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "High Risk Lesion Consultation"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # 2. Upload a sharp skin image to the case
    img_buf = make_sharp_lesion_image_bytes()
    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert up_resp.status_code == 201
    image_id = up_resp.json()["id"]

    # 3. Mock prediction result with full Module 8 risk stratification
    mock_risk = {
        "overall_risk_level": "high",
        "risk_distribution": {"malignant": 94.5, "pre_malignant": 3.0, "benign": 2.5},
        "clinical_risk_note": "Malignant lesion pattern detected. Urgent clinical review recommended.",
        "review_required": True,
        "review_status": "required",
        "review_reasons": ["High malignant risk exceeds clinical threshold"],
        "morphometrics_summary": {"status": "not_evaluated"},
        "clinical_decision_support": {
            "display_tier": "Requires Clinical Review",
            "baseline_tier_label": "High Risk",
            "summary_statement": "Requires Clinical Review (Baseline: High Risk)",
            "guidance_statement": "Secondary clinical review indicated by dermatologist.",
            "disclaimer": "DermAI is an investigational decision-support tool, not a certified medical diagnostic device.",
        },
    }
    mock_probs = {"MEL": 94.5, "BCC": 2.5, "SCC": 1.0, "ACK": 1.0, "NEV": 0.5, "SEK": 0.5}
    mock_top = [
        {
            "rank": 1,
            "class_code": "MEL",
            "disease_name": "Melanoma",
            "probability": 94.5,
            "category": "Malignant",
            "risk_level": "high",
        },
        {
            "rank": 2,
            "class_code": "BCC",
            "disease_name": "Basal Cell Carcinoma",
            "probability": 2.5,
            "category": "Malignant",
            "risk_level": "high",
        },
    ]

    mock_result = {
        "predicted_class": "MEL",
        "confidence": 94.5,
        "disease_name": "Melanoma",
        "disease_category": "Malignant",
        "risk_level": "high",
        "probabilities": mock_probs,
        "top_predictions": mock_top,
        "risk_stratification": mock_risk,
        "message": "Experimental AI prediction only. Not a medical diagnosis.",
    }

    predict_buf = make_sharp_lesion_image_bytes()
    files = {"file": ("lesion.jpg", predict_buf, "image/jpeg")}

    with patch("main.predict_uploaded_image", return_value=mock_result):
        pred_resp = client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_id}",
            files=files,
            headers=auth_user["headers"],
        )

    assert pred_resp.status_code == 200, f"Predict failed: {pred_resp.text}"
    pdata = pred_resp.json()
    assert pdata["predicted_class"] == "MEL"
    assert pdata["confidence"] == 94.5
    assert pdata["risk_stratification"]["overall_risk_level"] == "high"
    pred_id = pdata["id"]

    # 4. Verify in database directly via ORM query
    db_pred = db_session.query(Prediction).filter(Prediction.id == pred_id).first()
    assert db_pred is not None
    assert db_pred.risk_stratification is not None
    assert db_pred.risk_stratification["overall_risk_level"] == "high"
    assert db_pred.risk_stratification["review_required"] is True
    assert db_pred.probabilities == mock_probs
    assert db_pred.top_predictions == mock_top
    assert db_pred.case_id == case_id
    assert db_pred.image_id == image_id

    # 5. Verify Case retrieval (GET /api/v1/cases/{case_id}) serializes persisted fields
    case_get_resp = client.get(f"/api/v1/cases/{case_id}", headers=auth_user["headers"])
    assert case_get_resp.status_code == 200
    case_json = case_get_resp.json()
    assert case_json["latest_prediction"] is not None
    assert case_json["latest_prediction"]["id"] == pred_id
    assert case_json["latest_prediction"]["risk_stratification"] is not None
    assert case_json["latest_prediction"]["risk_stratification"]["overall_risk_level"] == "high"
    assert case_json["latest_prediction"]["probabilities"]["MEL"] == 94.5

    # 6. Verify Image retrieval (GET /api/v1/cases/{case_id}/images) serializes persisted fields
    images_resp = client.get(f"/api/v1/cases/{case_id}/images", headers=auth_user["headers"])
    assert images_resp.status_code == 200
    img_list = images_resp.json()
    assert len(img_list) == 1
    assert img_list[0]["latest_prediction"] is not None
    assert img_list[0]["latest_prediction"]["id"] == pred_id
    assert img_list[0]["latest_prediction"]["risk_stratification"] is not None
    assert img_list[0]["latest_prediction"]["risk_stratification"]["review_required"] is True
    assert img_list[0]["latest_prediction"]["probabilities"]["MEL"] == 94.5
    assert img_list[0]["latest_prediction"]["top_predictions"][0]["class_code"] == "MEL"

    # 7. Verify Case predictions listing (GET /api/v1/cases/{case_id}/predictions)
    preds_resp = client.get(f"/api/v1/cases/{case_id}/predictions", headers=auth_user["headers"])
    assert preds_resp.status_code == 200
    preds_list = preds_resp.json()
    assert len(preds_list) == 1
    assert preds_list[0]["id"] == pred_id
    assert preds_list[0]["risk_stratification"] is not None
    assert preds_list[0]["risk_stratification"]["overall_risk_level"] == "high"
    assert preds_list[0]["probabilities"]["MEL"] == 94.5


def test_historical_null_predictions_compatibility(client, auth_user, db_session):
    """
    Verifies that historical predictions with NULL risk_stratification, probabilities,
    and top_predictions serialize cleanly without throwing 500 errors.
    """
    # 1. Create case and image
    case = Case(title="Historical Record Case", owner_id=auth_user["id"])
    db_session.add(case)
    db_session.commit()
    db_session.refresh(case)

    img = UploadedImage(
        filename="historical.jpg",
        case_id=case.id,
        user_id=auth_user["id"],
    )
    db_session.add(img)
    db_session.commit()
    db_session.refresh(img)

    # 2. Insert historical prediction with all 3 fields as NULL
    historical_pred = Prediction(
        predicted_class="ACK",
        confidence="81.2",
        model_version="ResNet18",
        case_id=case.id,
        image_id=img.id,
        user_id=auth_user["id"],
        risk_stratification=None,
        probabilities=None,
        top_predictions=None,
    )
    db_session.add(historical_pred)
    db_session.commit()
    db_session.refresh(historical_pred)

    # 3. Retrieve via GET /api/v1/cases/{case_id}
    case_resp = client.get(f"/api/v1/cases/{case.id}", headers=auth_user["headers"])
    assert case_resp.status_code == 200
    case_data = case_resp.json()
    assert case_data["latest_prediction"] is not None
    assert case_data["latest_prediction"]["id"] == historical_pred.id
    assert case_data["latest_prediction"]["risk_stratification"] is None
    assert case_data["latest_prediction"]["probabilities"] is None
    assert case_data["latest_prediction"]["top_predictions"] is None

    # 4. Retrieve via GET /api/v1/cases/{case_id}/images
    images_resp = client.get(f"/api/v1/cases/{case.id}/images", headers=auth_user["headers"])
    assert images_resp.status_code == 200
    img_data = images_resp.json()[0]
    assert img_data["latest_prediction"]["risk_stratification"] is None
    assert img_data["latest_prediction"]["probabilities"] is None

    # 5. Retrieve via GET /api/v1/cases/{case_id}/predictions
    preds_resp = client.get(f"/api/v1/cases/{case.id}/predictions", headers=auth_user["headers"])
    assert preds_resp.status_code == 200
    pred_item = preds_resp.json()[0]
    assert pred_item["risk_stratification"] is None
    assert pred_item["probabilities"] is None


def test_clinical_override_persistence(client, db_session):
    """
    Verifies that clinical override justifications and required-review reasons
    are persisted and returned upon re-fetch even with a poor-quality image.
    """
    patient = create_authenticated_user(
        client, db_session, "patient_persist@dermai.org", "patient"
    )
    clinician = create_authenticated_user(
        client, db_session, "clinician_persist@dermai.org", "clinician", "verified"
    )

    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Override Quality Case"},
        headers=patient["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # Assign clinician to case
    case_obj = db_session.query(Case).filter(Case.id == case_id).first()
    case_obj.assigned_clinician_id = clinician["id"]
    db_session.commit()

    # Upload blurry image that requires clinical override
    img_buf = make_blurry_image_bytes()
    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("override_lesion.jpg", img_buf, "image/jpeg")},
        headers=clinician["headers"],
    )
    assert up_resp.status_code == 201
    image_id = up_resp.json()["id"]

    mock_override_risk = {
        "overall_risk_level": "moderate",
        "risk_distribution": {"malignant": 12.0, "pre_malignant": 81.2, "benign": 6.8},
        "clinical_risk_note": "Clinical quality override applied by verified clinician.",
        "review_required": True,
        "review_status": "required",
        "review_reasons": ["Clinical quality override requires dermatologist verification"],
        "morphometrics_summary": {"status": "not_evaluated"},
        "clinical_decision_support": {
            "display_tier": "Requires Clinical Review",
            "baseline_tier_label": "Moderate Risk",
            "summary_statement": "Requires Clinical Review (Baseline: Moderate Risk)",
            "guidance_statement": "Secondary clinical review indicated due to quality override.",
            "disclaimer": "DermAI is an investigational decision-support tool, not a certified medical diagnostic device.",
        },
    }

    mock_top = [
        {
            "rank": 1,
            "class_code": "ACK",
            "disease_name": "Actinic Keratosis",
            "probability": 81.2,
            "category": "Pre-malignant",
            "risk_level": "moderate",
        }
    ]

    mock_result = {
        "predicted_class": "ACK",
        "confidence": 81.2,
        "disease_name": "Actinic Keratosis",
        "disease_category": "Pre-malignant",
        "risk_level": "moderate",
        "probabilities": {"ACK": 81.2, "BCC": 8.1, "MEL": 3.9, "NEV": 2.8, "SCC": 2.5, "SEK": 1.5},
        "top_predictions": mock_top,
        "risk_stratification": mock_override_risk,
        "message": "Experimental AI prediction only. Not a medical diagnosis.",
    }

    files = {"file": ("override_lesion.jpg", make_blurry_image_bytes(), "image/jpeg")}
    with patch("main.predict_uploaded_image", return_value=mock_result):
        pred_resp = client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_id}&override_quality_gate=true&override_reason=Severe+ulcerated+plaque+requiring+clinical+decision+support",
            files=files,
            headers=clinician["headers"],
        )
    assert pred_resp.status_code == 200, f"Override predict failed: {pred_resp.text}"

    # Retrieve case images and assert override review reasons are preserved
    images_resp = client.get(f"/api/v1/cases/{case_id}/images", headers=clinician["headers"])
    assert images_resp.status_code == 200
    latest_p = images_resp.json()[0]["latest_prediction"]
    assert latest_p["risk_stratification"]["review_required"] is True
    assert "Clinical quality override requires dermatologist verification" in latest_p["risk_stratification"]["review_reasons"]


def test_prediction_relationships_and_identifiers_preserved(client, auth_user, db_session):
    """
    Verifies that foreign keys, user associations, and timestamps are unchanged
    by the addition of the new JSON columns.
    """
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Identity Preservation Case"},
        headers=auth_user["headers"],
    )
    case_id = case_resp.json()["id"]

    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion_id.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
        headers=auth_user["headers"],
    )
    image_id = up_resp.json()["id"]

    mock_top = [
        {
            "rank": 1,
            "class_code": "BCC",
            "disease_name": "Basal Cell Carcinoma",
            "probability": 88.0,
            "category": "Malignant",
            "risk_level": "high",
        }
    ]

    mock_result = {
        "predicted_class": "BCC",
        "confidence": 88.0,
        "probabilities": {"BCC": 88.0},
        "top_predictions": mock_top,
        "risk_stratification": {"overall_risk_level": "moderate", "review_required": False},
        "message": "AI prediction.",
    }

    with patch("main.predict_uploaded_image", return_value=mock_result):
        pred_resp = client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_id}",
            files={"file": ("lesion_id.jpg", make_sharp_lesion_image_bytes(), "image/jpeg")},
            headers=auth_user["headers"],
        )
    assert pred_resp.status_code == 200, f"Predict failed: {pred_resp.text}"
    pdata = pred_resp.json()

    db_pred = db_session.query(Prediction).filter_by(id=pdata["id"]).first()
    assert db_pred.id == pdata["id"]
    assert db_pred.case_id == case_id
    assert db_pred.image_id == image_id
    assert db_pred.user_id == auth_user["id"]
    assert db_pred.model_version == "ResNet18"
    assert db_pred.created_at is not None
