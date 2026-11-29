"""
Tests for DermAI Skin Image Prediction API.
"""

import io
from unittest.mock import patch
from PIL import Image

from tests.conftest import make_test_image
from predict import predict_uploaded_image


def test_prediction_anonymous_rejected(client):
    """Anonymous users cannot access prediction."""
    img = make_test_image(format="JPEG")
    files = {"file": ("skin.jpg", img, "image/jpeg")}

    response = client.post("/api/v1/images/predict", files=files)

    assert response.status_code == 401


def test_prediction_invalid_file_type(client, auth_user):
    """Only JPEG and PNG files are accepted."""
    files = {"file": ("document.txt", io.BytesIO(b"hello"), "text/plain")}

    response = client.post(
        "/api/v1/images/predict",
        files=files,
        headers=auth_user["headers"]
    )

    assert response.status_code == 400


def test_prediction_oversized_file(client, auth_user):
    """Files larger than 5 MB are rejected."""
    data = b"X" * (5 * 1024 * 1024 + 10)
    files = {"file": ("large.jpg", io.BytesIO(data), "image/jpeg")}

    response = client.post(
        "/api/v1/images/predict",
        files=files,
        headers=auth_user["headers"]
    )

    assert response.status_code == 413


def test_prediction_corrupted_image(client, auth_user):
    """Corrupted images are rejected."""
    files = {
        "file": (
            "corrupt.jpg",
            io.BytesIO(b"Not a real image"),
            "image/jpeg"
        )
    }

    response = client.post(
        "/api/v1/images/predict",
        files=files,
        headers=auth_user["headers"]
    )

    assert response.status_code == 400


def test_prediction_valid_image(client, auth_user):
    """Valid images return a prediction."""
    img = make_test_image(format="JPEG", size=(320, 240))

    expected_result = {
        "predicted_class": "NEV",
        "confidence": 95.5,
        "message": (
            "Experimental AI prediction only. "
            "This result is not a medical diagnosis."
        )
    }

    files = {"file": ("skin.jpg", img, "image/jpeg")}

    with patch("main.predict_uploaded_image", return_value=expected_result):
        response = client.post(
            "/api/v1/images/predict",
            files=files,
            headers=auth_user["headers"]
        )

    assert response.status_code == 200
    assert response.json() == expected_result


def test_prediction_is_saved_in_database(client, auth_user, db_session):
    """Valid predictions are saved in the database."""
    from models import UploadedImage, Prediction

    img = make_test_image(format="JPEG", size=(320, 240))

    expected_result = {
        "predicted_class": "NEV",
        "confidence": 95.5,
        "message": (
            "Experimental AI prediction only. "
            "This result is not a medical diagnosis."
        )
    }

    files = {"file": ("skin.jpg", img, "image/jpeg")}

    with patch("main.predict_uploaded_image", return_value=expected_result):
        response = client.post(
            "/api/v1/images/predict",
            files=files,
            headers=auth_user["headers"]
        )

    assert response.status_code == 200

    saved_image = db_session.query(UploadedImage).first()
    saved_prediction = db_session.query(Prediction).first()

    assert saved_image is not None
    assert saved_image.filename == "skin.jpg"
    assert saved_image.width == 320
    assert saved_image.height == 240

    assert saved_prediction is not None
    assert saved_prediction.predicted_class == "NEV"
    assert float(saved_prediction.confidence) == 95.5
    assert saved_prediction.image_id == saved_image.id


def test_predict_uploaded_image_all_six_class_probabilities():
    """Verify predict_uploaded_image returns probabilities for all 6 classes."""
    img_buf = make_test_image(format="JPEG", size=(224, 224), color=(120, 80, 60))
    pil_image = Image.open(img_buf)

    result = predict_uploaded_image(pil_image)

    # Required classes in PAD-UFES-20
    expected_classes = {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}

    assert "predicted_class" in result
    assert result["predicted_class"] in expected_classes

    assert "confidence" in result
    assert isinstance(result["confidence"], (int, float))
    assert 0.0 <= result["confidence"] <= 100.0

    assert "probabilities" in result
    assert isinstance(result["probabilities"], dict)
    assert set(result["probabilities"].keys()) == expected_classes

    # Check probability ranges and sum
    total_prob = sum(result["probabilities"].values())
    assert 99.0 <= total_prob <= 101.0, f"Probabilities should sum to ~100%, got {total_prob}"

    # Top class confidence must match its entry in probabilities
    top_class = result["predicted_class"]
    assert result["confidence"] == result["probabilities"][top_class]

    # Verify that the predicted class has the highest probability
    for cls, prob in result["probabilities"].items():
        assert prob <= result["confidence"]

    # Medical disclaimer is preserved
    assert "message" in result
    assert "not a medical diagnosis" in result["message"].lower()


def test_predict_endpoint_returns_six_class_probabilities(client, auth_user):
    """Verify POST /api/v1/images/predict returns probabilities when available."""
    img = make_test_image(format="JPEG", size=(250, 250))

    mock_result = {
        "predicted_class": "BCC",
        "confidence": 78.45,
        "probabilities": {
            "ACK": 5.20,
            "BCC": 78.45,
            "MEL": 2.10,
            "NEV": 8.35,
            "SCC": 3.40,
            "SEK": 2.50,
        },
        "message": "Experimental AI prediction only. This result is not a medical diagnosis."
    }

    files = {"file": ("skin.jpg", img, "image/jpeg")}

    with patch("main.predict_uploaded_image", return_value=mock_result):
        response = client.post(
            "/api/v1/images/predict",
            files=files,
            headers=auth_user["headers"]
        )

    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class"] == "BCC"
    assert data["confidence"] == 78.45
    assert "probabilities" in data
    assert data["probabilities"]["BCC"] == 78.45
    assert set(data["probabilities"].keys()) == {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    assert "message" in data
