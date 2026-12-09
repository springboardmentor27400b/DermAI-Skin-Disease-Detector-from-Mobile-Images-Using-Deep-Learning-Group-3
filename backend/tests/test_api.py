"""
DermAI - API & Integration Test Suite
Validates health checks, database integration, dataset endpoints, and secure image upload.
"""

import io
import unittest
import uuid
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app


class TestDermAIAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        email = f"api_patient_{uuid.uuid4().hex[:8]}@test.dermai"
        res = cls.client.post("/api/auth/register", json={
            "email": email,
            "password": "TestPassword123!",
            "full_name": "API Test Patient",
        })
        assert res.status_code == 201, res.text
        cls.headers = {"Authorization": f"Bearer {res.json()['access_token']}"}

    def test_root_endpoint(self):
        """Tests the root welcome endpoint."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "running")
        self.assertIn("DermAI", data["message"])
        self.assertIn("disclaimer", data)

    def test_health_endpoint(self):
        """Tests the liveness probe."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "healthy"})

    def test_db_health_endpoint(self):
        """Tests database connection endpoint against real PostgreSQL/MongoDB."""
        response = self.client.get("/db-health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json().get("database"), "connected")

    def test_dataset_status_endpoint(self):
        """Tests the dataset status telemetry endpoint."""
        response = self.client.get("/api/dataset/status")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["dataset_name"], "HAM10000 (Human Against Machine)")
        self.assertEqual(data["total_metadata_records"], 10015)
        self.assertGreaterEqual(data["available_raw_images"], 70)
        self.assertGreaterEqual(data["processed_images_count"], 70)
        self.assertEqual(data["train_split_count"], 6981)
        self.assertEqual(data["val_split_count"], 1532)
        self.assertEqual(data["test_split_count"], 1502)
        self.assertTrue(data["eda_summary_available"])

    def test_dataset_eda_summary(self):
        """Tests fetching generated EDA summary."""
        response = self.client.get("/api/dataset/eda-summary")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["total_records"], 10015)
        self.assertEqual(len(data["class_breakdown"]), 7)

    def test_sample_gallery(self):
        """Tests fetching sample image gallery records."""
        response = self.client.get("/api/dataset/sample-gallery")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIsInstance(data, list)
        self.assertGreaterEqual(len(data), 70)
        # Check first entry attributes
        sample = data[0]
        self.assertIn("image_id", sample)
        self.assertIn("dx", sample)
        self.assertIn("raw_url", sample)

    def test_case_creation_and_listing(self):
        """Tests unauthenticated 401 lockout and authenticated clinical case creation/listing."""
        payload = {
            "patient_age": 45.0,
            "patient_sex": "female",
            "anatomical_site": "upper extremity",
            "clinical_notes": "Automated unit test screening case.",
        }
        self.assertEqual(self.client.post("/api/cases", json=payload).status_code, 401)
        self.assertEqual(self.client.get("/api/cases").status_code, 401)

        create_res = self.client.post("/api/cases", json=payload, headers=self.headers)
        self.assertEqual(create_res.status_code, 201)
        case_data = create_res.json()
        self.assertTrue(case_data["case_code"].startswith("CAS-") or case_data["case_code"].startswith("DERM-"))
        self.assertEqual(case_data["patient_sex"], "female")

        # List cases
        list_res = self.client.get("/api/cases", headers=self.headers)
        self.assertEqual(list_res.status_code, 200)
        cases = list_res.json()
        self.assertGreater(len(cases), 0)

    def test_image_upload_success(self):
        """Tests uploading an authentic synthetic image payload to the upload endpoint."""
        # Create a synthetic 150x120 JPEG in memory
        img = Image.new("RGB", (150, 120), color=(80, 120, 160))
        img_io = io.BytesIO()
        img.save(img_io, format="JPEG")
        img_bytes = img_io.getvalue()

        files = {"file": ("test_lesion.jpg", img_bytes, "image/jpeg")}
        data = {
            "patient_age": "52",
            "patient_sex": "male",
            "anatomical_site": "back",
            "clinical_notes": "Test upload case.",
        }
        self.assertEqual(self.client.post("/api/cases/upload", files=files, data=data).status_code, 401)
        res = self.client.post("/api/cases/upload", files=files, data=data, headers=self.headers)
        self.assertEqual(res.status_code, 201)
        body = res.json()
        self.assertTrue("case_id" in body or "case" in body)

    def test_image_upload_invalid_file(self):
        """Tests that corrupt/invalid image payloads are rejected with 400 or 422."""
        files = {"file": ("corrupt.jpg", b"NOT_A_REAL_IMAGE_BYTES" * 10, "image/jpeg")}
        res = self.client.post("/api/cases/upload", files=files, headers=self.headers)
        self.assertIn(res.status_code, (400, 422))

    def test_model_status_endpoint(self):
        """Tests that the model status endpoint returns authentic engine telemetry."""
        res = self.client.get("/api/cases/model-status")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("status", data)
        self.assertIn("classes_supported", data)
        self.assertEqual(data["classes_count"], 7)

    def test_analyze_case_endpoint(self):
        """Tests triggering analyze endpoint on an existing case with an uploaded image."""
        img = Image.new("RGB", (100, 100), color=(100, 150, 200))
        img_io = io.BytesIO()
        img.save(img_io, format="JPEG")
        files = {"file": ("reanalyze_test.jpg", img_io.getvalue(), "image/jpeg")}
        up_res = self.client.post("/api/cases/upload", files=files, data={"anatomical_site": "arm"}, headers=self.headers)
        self.assertEqual(up_res.status_code, 201)
        case_id = up_res.json()["case_id"]

        an_res = self.client.post(f"/api/cases/{case_id}/analyze", headers=self.headers)
        self.assertEqual(an_res.status_code, 200)
        pred_data = an_res.json()
        self.assertEqual(pred_data["case_id"], case_id)
        self.assertIn("predicted_class", pred_data)


if __name__ == "__main__":
    unittest.main()

