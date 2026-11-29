"""
Tests for Case Skin Disease Prediction Integration
===================================================
Verifies:
  - POST /api/v1/images/predict with case_id & image_id
  - Association in PostgreSQL with case_id and image_id
  - GET /api/v1/cases/{case_id}/predictions
  - Pre-populated latest_prediction in GET /api/v1/cases/{case_id}/images
  - Multi-tenant case isolation and RBAC checks
"""

from unittest.mock import patch
from tests.conftest import make_test_image


def test_predict_skin_image_for_case(client, auth_user, db_session):
    """
    Verifies that calling POST /api/v1/images/predict?case_id={id}&image_id={img_id}
    returns prediction, associates with case_id and image_id in PostgreSQL,
    and returns previous predictions when listing case images.
    """
    from models import Prediction

    # 1. Create a consultation case
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Suspicious Pigmented Lesion"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # 2. Upload a skin image to the case
    img_buf = make_test_image(format="JPEG", size=(300, 300), color=(140, 90, 70))
    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("lesion.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert up_resp.status_code == 201
    image_id = up_resp.json()["id"]

    # 3. Call predict with that specific image file and case_id + image_id
    predict_buf = make_test_image(format="JPEG", size=(300, 300), color=(140, 90, 70))
    files = {"file": ("lesion.jpg", predict_buf, "image/jpeg")}

    mock_pred = {
        "predicted_class": "BCC",
        "confidence": 91.45,
        "message": "Experimental AI prediction only. This result is not a medical diagnosis."
    }

    with patch("main.predict_uploaded_image", return_value=mock_pred):
        pred_resp = client.post(
            f"/api/v1/images/predict?case_id={case_id}&image_id={image_id}",
            files=files,
            headers=auth_user["headers"],
        )

    assert pred_resp.status_code == 200
    pdata = pred_resp.json()
    assert pdata["predicted_class"] == "BCC"
    assert pdata["confidence"] == 91.45
    assert pdata["case_id"] == case_id
    assert pdata["image_id"] == image_id
    assert "id" in pdata
    assert "created_at" in pdata

    # 4. Verify in database
    db_pred = db_session.query(Prediction).filter(Prediction.id == pdata["id"]).first()
    assert db_pred is not None
    assert db_pred.case_id == case_id
    assert db_pred.image_id == image_id
    assert db_pred.predicted_class == "BCC"

    # 5. Verify GET /api/v1/cases/{case_id}/images returns the latest prediction for the image
    images_resp = client.get(f"/api/v1/cases/{case_id}/images", headers=auth_user["headers"])
    assert images_resp.status_code == 200
    img_list = images_resp.json()
    assert len(img_list) == 1
    assert img_list[0]["latest_prediction"] is not None
    assert img_list[0]["latest_prediction"]["predicted_class"] == "BCC"
    assert float(img_list[0]["latest_prediction"]["confidence"]) == 91.45

    # 6. Verify GET /api/v1/cases/{case_id}/predictions returns the case predictions
    case_preds = client.get(f"/api/v1/cases/{case_id}/predictions", headers=auth_user["headers"])
    assert case_preds.status_code == 200
    assert len(case_preds.json()) == 1
    assert case_preds.json()[0]["predicted_class"] == "BCC"


def test_predict_case_image_rbac_isolation(client, auth_user):
    """
    Verifies that User 2 cannot trigger predictions on User 1's case or images.
    """
    # User 1 creates case and image
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Private Case"},
        headers=auth_user["headers"],
    )
    case_id = case_resp.json()["id"]

    img_buf = make_test_image(format="JPEG", size=(250, 250))
    up_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("img.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    image_id = up_resp.json()["id"]

    # Register and login User 2
    client.post("/api/v1/auth/register", json={"email": "intruder@dermai.org", "password": "Password123!"})
    login_resp = client.post("/api/v1/auth/login", json={"email": "intruder@dermai.org", "password": "Password123!"})
    user2_headers = {"Authorization": f"Bearer {login_resp.json()['access_token']}"}

    # User 2 attempts to run prediction on User 1's case -> 403
    pred_buf = make_test_image(format="JPEG", size=(250, 250))
    attack_resp = client.post(
        f"/api/v1/images/predict?case_id={case_id}&image_id={image_id}",
        files={"file": ("img.jpg", pred_buf, "image/jpeg")},
        headers=user2_headers,
    )
    assert attack_resp.status_code == 403

    # User 2 attempts to get predictions for User 1's case -> 403
    get_attack = client.get(f"/api/v1/cases/{case_id}/predictions", headers=user2_headers)
    assert get_attack.status_code == 403

