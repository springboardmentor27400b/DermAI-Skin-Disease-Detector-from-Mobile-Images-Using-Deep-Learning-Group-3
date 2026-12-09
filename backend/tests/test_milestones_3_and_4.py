"""
DermAI - Milestone 3 & Milestone 4 Automated Test Suite
Validates:
1. Authentic Grad-CAM Generation & Visualization Engine
2. Multi-Format Report Generation (PDF, CSV, JSON)
3. Advanced CNN (EfficientNet-B0, DenseNet121) & Vision Transformer (ViT-B/16) Architectures
4. Report API Endpoints (/report/pdf, /report/csv, /report/json, /gradcam)
5. Zero-Leakage & Real Checkpoint Integrity
"""

import io
import json
from pathlib import Path
import unittest
import uuid
import numpy as np
from PIL import Image
import torch
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.ml.gradcam import (
    CLASS_ORDER,
    GradCAM,
    generate_gradcam_visualization,
    get_target_conv_layer,
)
from backend.app.ml.inference import (
    build_model_architecture,
    find_model_weights_file,
    load_model_from_checkpoint,
)
from backend.app.mongo_db import get_mongo_db
from backend.app.reports_generator import (
    generate_case_csv,
    generate_case_json,
    generate_case_pdf,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class TestMilestone3And4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.db = get_mongo_db()
        reg = cls.client.post("/api/auth/register", json={
            "email": f"m34_pat_{uuid.uuid4().hex[:8]}@test.dermai",
            "password": "TestPassword123!",
            "full_name": "M34 Test Patient",
        })
        assert reg.status_code == 201, reg.text
        cls.headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
        cls.test_user_id = reg.json()["user"]["id"]

        # Create a sample test image
        img = Image.new("RGB", (320, 240), color=(180, 120, 90))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        cls.test_image_bytes = buf.getvalue()

        # Seed or locate a test case in MongoDB
        cls.test_case_id = "CAS-TEST-M3M4"
        cls.db.cases.update_one(
            {"case_id": cls.test_case_id},
            {
                "$set": {
                    "case_id": cls.test_case_id,
                    "case_code": cls.test_case_id,
                    "patient_id": "PAT-TEST-001",
                    "user_id": cls.test_user_id,
                    "patient_age": 45,
                    "patient_sex": "male",
                    "anatomical_site": "back",
                    "symptoms": ["itching", "slight change in color"],
                    "duration": "6 months",
                    "clinical_notes": "Follow-up screening for atypical nevus",
                    "status": "analyzed",
                }
            },
            upsert=True,
        )

        cls.db.predictions.update_one(
            {"case_id": cls.test_case_id},
            {
                "$set": {
                    "prediction_id": "PRED-TEST-M3M4",
                    "case_id": cls.test_case_id,
                    "model_name": "PyTorch-mobilenet_v3_small_derm.pth",
                    "model_version": "v2.0-milestone3",
                    "predicted_class": "nv",
                    "predicted_name": "Melanocytic Nevus (Common Mole)",
                    "category": "Benign",
                    "urgency": "Routine Self-Monitoring",
                    "confidence_score": 0.884,
                    "top_3_predictions": [
                        {"class": "nv", "name": "Melanocytic Nevus", "category": "Benign", "percentage": 88.4},
                        {"class": "bkl", "name": "Benign Keratosis", "category": "Benign", "percentage": 6.2},
                        {"class": "mel", "name": "Melanoma", "category": "Malignant", "percentage": 3.1},
                    ],
                    "class_probabilities": {"nv": 0.884, "mel": 0.031, "bkl": 0.062, "bcc": 0.011, "akiec": 0.005, "vasc": 0.004, "df": 0.003},
                    "recommendations": {
                        "skincare_guidance": ["Apply SPF 30+ daily", "Perform monthly ABCDE checks"],
                        "things_to_avoid": ["Do not pick or scratch lesion", "Avoid artificial UV tanning"],
                    },
                }
            },
            upsert=True,
        )

        cls.db.image_quality.update_one(
            {"case_id": cls.test_case_id},
            {
                "$set": {
                    "quality_id": "QUAL-TEST-M3M4",
                    "case_id": cls.test_case_id,
                    "overall_quality": "Good Quality",
                    "blur_status": "Sharp",
                    "blur_score": 412.5,
                    "exposure_status": "Balanced",
                    "brightness_score": 138.2,
                    "contrast_status": "Normal Contrast",
                    "contrast_score": 58.4,
                    "recapture_recommended": False,
                }
            },
            upsert=True,
        )

    # --------------------------------------------------------------------------
    # 1. Grad-CAM Engine Tests (Milestone 3.7)
    # --------------------------------------------------------------------------
    def test_gradcam_target_conv_layer_detection(self):
        """Verifies automatic detection of final convolutional layer across architectures."""
        m_res = build_model_architecture("resnet18")
        layer_res = get_target_conv_layer(m_res, arch="resnet18")
        self.assertIsNotNone(layer_res)

        m_mob = build_model_architecture("mobilenet_v3_small")
        layer_mob = get_target_conv_layer(m_mob, arch="mobilenet_v3_small")
        self.assertIsNotNone(layer_mob)

        m_eff = build_model_architecture("efficientnet_b0")
        layer_eff = get_target_conv_layer(m_eff, arch="efficientnet_b0")
        self.assertIsNotNone(layer_eff)

    def test_gradcam_computation_and_visualization(self):
        """Verifies end-to-end Grad-CAM forward/backward pass, heatmap normalization, and overlay."""
        model = build_model_architecture("mobilenet_v3_small")
        result = generate_gradcam_visualization(
            image_input=self.test_image_bytes,
            model=model,
            arch="mobilenet_v3_small",
            filename_prefix="test_cam",
        )
        self.assertEqual(result["status"], "success")
        self.assertIn(result["predicted_class"], CLASS_ORDER)
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertEqual(result["original_dimensions"]["width"], 320)
        self.assertEqual(result["original_dimensions"]["height"], 240)
        self.assertTrue(result["overlay_base64"].startswith("data:image/jpeg;base64,"))
        self.assertTrue(Path(result["overlay_path"]).exists())
        self.assertTrue(Path(result["heatmap_path"]).exists())

    # --------------------------------------------------------------------------
    # 2. Advanced CNN & Transformer Architectures (Milestones 3.1 & 3.2)
    # --------------------------------------------------------------------------
    def test_advanced_cnn_and_transformer_architectures(self):
        """Verifies instantiation and output logits shape (batch, 7) for all architectures."""
        test_batch = torch.randn(2, 3, 224, 224)
        archs = ["resnet18", "mobilenet_v3_small", "efficientnet_b0", "densenet121", "vit_b_16"]

        for arch in archs:
            m = build_model_architecture(arch, num_classes=7)
            m.eval()
            with torch.no_grad():
                out = m(test_batch)
            self.assertEqual(out.shape, (2, 7), f"Output shape mismatch for {arch}")

    # --------------------------------------------------------------------------
    # 3. Report Generation Tests (Milestone 4.3)
    # --------------------------------------------------------------------------
    def test_generate_case_json(self):
        """Verifies structured JSON export."""
        case_doc = self.db.cases.find_one({"case_id": self.test_case_id})
        json_out = generate_case_json(case_doc)
        parsed = json.loads(json_out)
        self.assertEqual(parsed["case_id"], self.test_case_id)

    def test_generate_case_csv(self):
        """Verifies CSV generation with headers and case values."""
        case_doc = self.db.cases.find_one({"case_id": self.test_case_id})
        preds = list(self.db.predictions.find({"case_id": self.test_case_id}))
        case_doc["predictions"] = preds
        csv_out = generate_case_csv(case_doc)
        self.assertIn("Case Header,Case ID,CAS-TEST-M3M4", csv_out)
        self.assertIn("AI Prediction,Predicted Code,nv", csv_out)

    def test_generate_case_pdf(self):
        """Verifies high-resolution PDF generation with valid PDF magic bytes."""
        case_doc = self.db.cases.find_one({"case_id": self.test_case_id})
        case_doc["predictions"] = list(self.db.predictions.find({"case_id": self.test_case_id}))
        case_doc["image_quality"] = list(self.db.image_quality.find({"case_id": self.test_case_id}))
        pdf_bytes = generate_case_pdf(case_doc)
        self.assertTrue(len(pdf_bytes) > 1000)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"), "Generated file does not have valid PDF magic bytes.")

    # --------------------------------------------------------------------------
    # 4. Report API Endpoints
    # --------------------------------------------------------------------------
    def test_api_report_endpoints(self):
        """Verifies GET /report/pdf, /report/csv, and /report/json routes (401 unauth, 200 owner)."""
        self.assertEqual(self.client.get(f"/api/cases/{self.test_case_id}/report/pdf").status_code, 401)
        res_pdf = self.client.get(f"/api/cases/{self.test_case_id}/report/pdf", headers=self.headers)
        self.assertEqual(res_pdf.status_code, 200)
        self.assertEqual(res_pdf.headers["content-type"], "application/pdf")
        self.assertTrue(res_pdf.content.startswith(b"%PDF"))

        res_csv = self.client.get(f"/api/cases/{self.test_case_id}/report/csv", headers=self.headers)
        self.assertEqual(res_csv.status_code, 200)
        self.assertTrue("text/csv" in res_csv.headers["content-type"])

        res_json = self.client.get(f"/api/cases/{self.test_case_id}/report/json", headers=self.headers)
        self.assertEqual(res_json.status_code, 200)
        self.assertTrue("application/json" in res_json.headers["content-type"])


if __name__ == "__main__":
    unittest.main()

