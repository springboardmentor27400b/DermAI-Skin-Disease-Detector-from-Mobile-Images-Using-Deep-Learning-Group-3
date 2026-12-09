"""
DermAI - Automated API Tests for Stateless Single-Image Prediction
Tests the POST /api/models/predict endpoint:
1. MobileNetV3-Small prediction on valid image
2. ResNet18 prediction on valid image
3. Invalid image payload (corruption handling -> 422)
4. Unsupported model architecture (validation -> 400)
5. Missing image payload -> 422
6. Full required response schema verification
7. Strict assertion of zero MongoDB writes (stateless guarantee)
"""

import io
from pathlib import Path
import unittest
import uuid

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app
from backend.app.ml.inference import CLASS_ORDER, DISEASE_TAXONOMY
from backend.app.mongo_db import get_mongo_db

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class TestApiPrediction(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.db = get_mongo_db()
        reg = cls.client.post("/api/auth/register", json={
            "email": f"pred_pat_{uuid.uuid4().hex[:8]}@test.dermai",
            "password": "TestPassword123!",
            "full_name": "Pred Test Patient",
        })
        assert reg.status_code == 201, reg.text
        cls.headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        # Create a valid synthetic dermatological test image (JPEG in-memory)
        img = Image.new("RGB", (224, 224), color=(210, 175, 145))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        cls.valid_image_bytes = buf.getvalue()

        # Also locate an authentic non-test image from data/raw/images
        raw_images_dir = PROJECT_ROOT / "data" / "raw" / "images"
        cls.authentic_image_path = raw_images_dir / "ISIC_0025843.jpg"

    def test_01_mobilenet_v3_small_prediction(self):
        """Verify successful prediction using MobileNetV3-Small architecture."""
        files = {"file": ("test_lesion.jpg", self.valid_image_bytes, "image/jpeg")}
        data = {"model_architecture": "mobilenet_v3_small"}

        self.assertEqual(self.client.post("/api/models/predict", files=files, data=data).status_code, 401)
        response = self.client.post("/api/models/predict", files=files, data=data, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)

        payload = response.json()
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["model_architecture"], "mobilenet_v3_small")
        self.assertIn(payload["predicted_class"], CLASS_ORDER)
        self.assertIn("predicted_name", payload)
        self.assertGreaterEqual(payload["confidence_score"], 0.0)
        self.assertLessEqual(payload["confidence_score"], 1.0)
        self.assertGreater(payload["confidence_percentage"], 0.0)
        self.assertEqual(len(payload["top_3_predictions"]), 3)
        self.assertEqual(len(payload["class_probabilities"]), 7)
        self.assertTrue(payload["probabilities_valid"])
        self.assertGreater(payload["inference_time_ms"], 0.0)
        self.assertIn("medical_disclaimer", payload)

    def test_02_resnet18_prediction(self):
        """Verify successful prediction using ResNet18 architecture."""
        files = {"file": ("test_lesion.jpg", self.valid_image_bytes, "image/jpeg")}
        data = {"model_architecture": "resnet18"}

        self.assertEqual(self.client.post("/api/models/predict", files=files, data=data).status_code, 401)
        response = self.client.post("/api/models/predict", files=files, data=data, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)

        payload = response.json()
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["model_architecture"], "resnet18")
        self.assertIn(payload["predicted_class"], CLASS_ORDER)
        self.assertIn("predicted_name", payload)
        self.assertGreaterEqual(payload["confidence_score"], 0.0)
        self.assertLessEqual(payload["confidence_score"], 1.0)
        self.assertEqual(len(payload["top_3_predictions"]), 3)
        self.assertTrue(payload["probabilities_valid"])
        self.assertGreater(payload["inference_time_ms"], 0.0)
        self.assertIn("medical_disclaimer", payload)

    def test_03_authentic_image_prediction(self):
        """Verify inference on an authentic non-test raw image."""
        if self.authentic_image_path.exists():
            with open(self.authentic_image_path, "rb") as f:
                img_bytes = f.read()
            files = {"file": ("ISIC_0025843.jpg", img_bytes, "image/jpeg")}
            response = self.client.post("/api/models/predict", files=files, headers=self.headers)
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["status"], "completed")
            self.assertEqual(payload["model_architecture"], "mobilenet_v3_small")  # default

    def test_04_invalid_image_payload(self):
        """Verify 422 Unprocessable Entity when uploading corrupt non-image bytes."""
        corrupted_bytes = b"CORRUPTED_NON_IMAGE_DATA_BYTES_XYZ"
        files = {"file": ("bad_image.jpg", corrupted_bytes, "image/jpeg")}

        response = self.client.post("/api/models/predict", files=files, headers=self.headers)
        self.assertEqual(response.status_code, 422)
        err = response.json()
        self.assertIn("detail", err)

    def test_05_unsupported_model_architecture(self):
        """Verify 400 Bad Request when specifying an unsupported architecture."""
        files = {"file": ("test_lesion.jpg", self.valid_image_bytes, "image/jpeg")}
        data = {"model_architecture": "vgg16_unsupported"}

        self.assertEqual(self.client.post("/api/models/predict", files=files, data=data).status_code, 401)
        response = self.client.post("/api/models/predict", files=files, data=data, headers=self.headers)
        self.assertEqual(response.status_code, 400)
        err = response.json()
        self.assertIn("detail", err)
        self.assertIn("Unsupported architecture", err["detail"])

    def test_06_missing_file_payload(self):
        """Verify 422 when posting without a file payload."""
        response = self.client.post("/api/models/predict", data={"model_architecture": "resnet18"}, headers=self.headers)
        self.assertEqual(response.status_code, 422)

    def test_07_required_response_fields(self):
        """Verify that every single required field is present in the response payload."""
        required_fields = [
            "status",
            "model_architecture",
            "predicted_class",
            "predicted_name",
            "confidence_score",
            "confidence_percentage",
            "top_3_predictions",
            "inference_time_ms",
            "probabilities_valid",
            "class_probabilities",
            "medical_disclaimer",
        ]
        files = {"file": ("test_lesion.jpg", self.valid_image_bytes, "image/jpeg")}
        response = self.client.post("/api/models/predict", files=files, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        for field in required_fields:
            self.assertIn(field, payload, f"Missing required response field: '{field}'")

    def test_08_no_mongodb_writes(self):
        """Verify that the prediction endpoint is completely stateless and writes 0 records to MongoDB."""
        collections_to_check = ["cases", "images", "predictions", "image_quality", "preprocessing"]
        counts_before = {col: self.db[col].count_documents({}) for col in collections_to_check}

        # Execute 3 separate predictions
        for arch in ["mobilenet_v3_small", "resnet18", "mobilenet_v3_small"]:
            files = {"file": ("test.jpg", self.valid_image_bytes, "image/jpeg")}
            res = self.client.post("/api/models/predict", files=files, data={"model_architecture": arch}, headers=self.headers)
            self.assertEqual(res.status_code, 200)

        counts_after = {col: self.db[col].count_documents({}) for col in collections_to_check}

        for col in collections_to_check:
            self.assertEqual(
                counts_before[col],
                counts_after[col],
                f"Stateless violation: Collection '{col}' document count changed from {counts_before[col]} to {counts_after[col]}",
            )


if __name__ == "__main__":
    unittest.main()

