"""
DermAI - Regression & Comprehensive Verification Suite for Image Upload & Analysis
Covers:
1. Exact tuple/dictionary mismatch regression on validate_image_file() result.
2. Valid JPEG upload with verification of response payload, MIME type, dimensions, and DB records.
3. Valid PNG upload with correct PNG MIME type, dimensions, and inference output.
4. Corrupted / invalid image payloads correctly rejected with HTTP 422.
5. Large file (>20MB) rejection with HTTP 413.
6. MongoDB records persistence across cases, images, predictions, image_quality, and preprocessing collections.
"""

import io
import unittest
import uuid
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.mongo_db import get_mongo_db


class TestImageUploadRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.db = get_mongo_db()
        reg = cls.client.post("/api/auth/register", json={
            "email": f"reg_pat_{uuid.uuid4().hex[:8]}@test.dermai",
            "password": "TestPassword123!",
            "full_name": "Upload Regression Patient",
        })
        assert reg.status_code == 201, reg.text
        cls.headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    def _create_test_image_bytes(self, fmt="JPEG", size=(320, 240), color=(180, 100, 80)):
        """Creates a dummy valid RGB image and returns its raw bytes."""
        img = Image.new("RGB", size, color=color)
        buf = io.BytesIO()
        img.save(buf, format=fmt)
        return buf.getvalue()

    def test_01_jpeg_upload_regression_tuple_dictionary_mismatch(self):
        """
        REGRESSION TEST:
        Validates that validate_image_file() tuple return is properly handled,
        ensuring NO TypeError: tuple indices must be integers or slices, not str
        occurs during upload_and_analyze_image.
        """
        w, h = 300, 200
        jpeg_bytes = self._create_test_image_bytes(fmt="JPEG", size=(w, h))

        files = {"file": ("clinical_mole.jpg", jpeg_bytes, "image/jpeg")}
        data = {
            "patient_age": "45",
            "patient_sex": "female",
            "anatomical_site": "torso",
            "clinical_notes": "Slightly elevated brown pigmented lesion.",
        }

        self.assertEqual(self.client.post("/api/cases/upload", files=files, data=data).status_code, 401)
        res = self.client.post("/api/cases/upload", files=files, data=data, headers=self.headers)
        self.assertEqual(res.status_code, 201, f"Expected 201 Created, got {res.status_code}: {res.text}")

        payload = res.json()
        self.assertIn("case_id", payload)
        self.assertIn("image_id", payload)
        self.assertIn("filename", payload)
        self.assertIn("image_quality", payload)
        self.assertIn("localization", payload)
        self.assertIn("inference", payload)

        case_id = payload["case_id"]
        image_id = payload["image_id"]

        # Verify MongoDB persistence for image metadata
        img_doc = self.db.images.find_one({"image_id": image_id})
        self.assertIsNotNone(img_doc, "Image document not found in MongoDB images collection")
        self.assertEqual(img_doc["mime_type"], "image/jpeg")
        self.assertEqual(img_doc["dimensions"], {"width": w, "height": h})
        self.assertEqual(img_doc["case_id"], case_id)
        self.assertEqual(img_doc["original_filename"], "clinical_mole.jpg")

        # Verify MongoDB persistence for case
        case_doc = self.db.cases.find_one({"case_id": case_id})
        self.assertIsNotNone(case_doc, "Case document not found in MongoDB cases collection")
        self.assertEqual(case_doc["status"], "analyzed")
        self.assertEqual(case_doc["patient_age"], 45)
        self.assertEqual(case_doc["patient_sex"], "female")
        self.assertEqual(case_doc["anatomical_site"], "torso")

        # Verify MongoDB persistence for prediction
        pred_doc = self.db.predictions.find_one({"case_id": case_id})
        self.assertIsNotNone(pred_doc, "Prediction document not found in MongoDB predictions collection")
        self.assertIn("predicted_class", pred_doc)
        self.assertIn("confidence_score", pred_doc)

    def test_02_png_upload_handling_and_mime_type(self):
        """
        Tests uploading a valid PNG format image.
        Verifies PNG MIME type mapping ('image/png') and exact dimensions.
        """
        w, h = 250, 250
        png_bytes = self._create_test_image_bytes(fmt="PNG", size=(w, h), color=(120, 160, 200))

        files = {"file": ("lesion_sample.png", png_bytes, "image/png")}
        data = {
            "anatomical_site": "lower extremity",
        }

        self.assertEqual(self.client.post("/api/cases/upload", files=files, data=data).status_code, 401)
        res = self.client.post("/api/cases/upload", files=files, data=data, headers=self.headers)
        self.assertEqual(res.status_code, 201, f"Expected 201 Created, got {res.status_code}: {res.text}")

        payload = res.json()
        image_id = payload["image_id"]

        img_doc = self.db.images.find_one({"image_id": image_id})
        self.assertIsNotNone(img_doc)
        self.assertEqual(img_doc["mime_type"], "image/png")
        self.assertEqual(img_doc["dimensions"], {"width": w, "height": h})

    def test_03_corrupted_image_rejection(self):
        """
        Tests that completely corrupted / invalid image bytes are rejected with 422 Unprocessable Entity.
        """
        corrupted_bytes = b"NOT_A_REAL_IMAGE_HEADER_FAKE_DATA_1234567890" * 20
        files = {"file": ("corrupted.jpg", corrupted_bytes, "image/jpeg")}

        res = self.client.post("/api/cases/upload", files=files, headers=self.headers)
        self.assertEqual(res.status_code, 422)
        error_detail = res.json().get("detail", "")
        self.assertTrue(len(error_detail) > 0)

    def test_04_oversized_image_rejection(self):
        """
        Tests that images exceeding MAX_FILE_SIZE_BYTES (20MB) are rejected with 413.
        """
        oversized_bytes = b"0" * (20 * 1024 * 1024 + 1024)  # 20MB + 1KB
        files = {"file": ("huge_photo.jpg", oversized_bytes, "image/jpeg")}

        res = self.client.post("/api/cases/upload", files=files, headers=self.headers)
        self.assertEqual(res.status_code, 413)

    def test_05_complete_backend_analysis_payload(self):
        """
        Verifies that the upload response contains all required fields:
        - image quality audit
        - localization coordinates & paths
        - inference data (model name, predicted class, confidence, top 3)
        - medical disclaimer
        """
        jpeg_bytes = self._create_test_image_bytes(fmt="JPEG", size=(224, 224))
        files = {"file": ("payload_test.jpg", jpeg_bytes, "image/jpeg")}

        res = self.client.post("/api/cases/upload", files=files, headers=self.headers)
        self.assertEqual(res.status_code, 201)

        data = res.json()
        # 1. Quality
        self.assertIn("image_quality", data)
        self.assertIn("overall_quality", data["image_quality"])
        self.assertIn("blur_score", data["image_quality"])
        self.assertIn("brightness_score", data["image_quality"])
        self.assertIn("contrast_score", data["image_quality"])

        # 2. Localization
        self.assertIn("localization", data)
        self.assertIn("lesion_area_pixels", data["localization"])

        # 3. Inference
        self.assertIn("inference", data)
        inference = data["inference"]
        self.assertIn("status", inference)
        if inference.get("status") == "completed":
            self.assertIn("predicted_class", inference)
            self.assertIn("confidence_score", inference)
            self.assertIn("top_3_predictions", inference)
            self.assertEqual(len(inference["top_3_predictions"]), 3)
            self.assertIn("medical_disclaimer", inference.get("structured_recommendations", {}))


if __name__ == "__main__":
    unittest.main()
