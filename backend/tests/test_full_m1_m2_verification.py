"""
DermAI - Milestone 1 & Milestone 2 Comprehensive Verification Suite
Tests all requirements across Authentication, Role-Based Access, Patient/Case Management,
Image Quality Assessment, Standardized Preprocessing, Lesion Localization,
PyTorch Deep Learning Inference, and MongoDB Collections/Admin Explorer.
"""

import os
import io
import unittest
from datetime import datetime, timezone
from PIL import Image, ImageDraw
import numpy as np

# Set environment
os.environ["MONGO_URI"] = os.getenv("MONGO_URI", "mongodb://localhost:27017")
os.environ["MONGO_DB_NAME"] = "dermai_db"

from backend.app.mongo_db import (
    get_mongo_db,
    generate_custom_id,
    log_audit_event,
    COLLECTIONS,
)
from backend.app.auth import (
    hash_password,
    verify_password,
    create_access_token,
    decode_access_token,
    VALID_ROLES,
)
from backend.app.ml.image_quality import evaluate_image_quality
from backend.app.ml.localization import localize_lesion_cv
from backend.app.ml.preprocessing import process_single_image
from backend.app.ml.inference import run_inference_on_image, get_inference_engine_status


class TestDermAIMilestones(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Initialize MongoDB connections."""
        cls.db = get_mongo_db()
        
        # Create a synthetic skin lesion sample image (simulate a dark spot on skin tone)
        img = Image.new("RGB", (300, 300), color=(220, 180, 150))
        draw = ImageDraw.Draw(img)
        # Draw a darker pigmented lesion in the center
        draw.ellipse([90, 80, 210, 220], fill=(80, 40, 30), outline=(50, 25, 20))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        cls.test_image_bytes = buf.getvalue()

    # -------------------------------------------------------------------------
    # PART C: MongoDB Collections & Verification
    # -------------------------------------------------------------------------
    def test_01_mongodb_collections_initialized(self):
        """Verify that all 9 required MongoDB collections exist in dermai_db."""
        existing_collections = set(self.db.list_collection_names())
        for col in COLLECTIONS:
            self.assertIn(col, existing_collections, f"Missing required MongoDB collection: {col}")

    # -------------------------------------------------------------------------
    # PART B.1: Authentication, Password Hashing & JWT
    # -------------------------------------------------------------------------
    def test_02_password_hashing_and_verification(self):
        """Verify PBKDF2-HMAC-SHA256 password hashing security."""
        raw_pw = "MedicalPass2026!"
        hashed = hash_password(raw_pw)
        self.assertTrue(hashed.startswith("pbkdf2_sha256$"), "Hash format invalid")
        self.assertTrue(verify_password(raw_pw, hashed), "Password verification failed")
        self.assertFalse(verify_password("WrongPassword!", hashed), "Incorrect password erroneously accepted")

    def test_03_jwt_token_flow(self):
        """Verify JWT token creation, claims encoding, and decoding."""
        user_data = {
            "sub": "test_clinician_id",
            "email": "doctor_test@dermai.org",
            "role": "dermatologist",
            "full_name": "Dr. Sarah Chen, MD"
        }
        token = create_access_token(user_data)
        self.assertIsInstance(token, str)
        self.assertTrue(len(token) > 20)

        decoded = decode_access_token(token)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.get("sub"), "test_clinician_id")
        self.assertEqual(decoded.get("email"), "doctor_test@dermai.org")
        self.assertEqual(decoded.get("role"), "dermatologist")

    # -------------------------------------------------------------------------
    # PART B.2: Role-Based Access Control (5 Roles)
    # -------------------------------------------------------------------------
    def test_04_five_user_roles_defined(self):
        """Verify all 5 user roles are defined and supported."""
        expected_roles = {"patient", "dermatologist", "researcher", "ml_engineer", "admin"}
        self.assertEqual(set(VALID_ROLES), expected_roles)

    def test_05_seed_demo_accounts_exist(self):
        """Verify that the 5 demonstration role accounts exist in MongoDB."""
        users_col = self.db["users"]
        for role in VALID_ROLES:
            user = users_col.find_one({"role": role})
            self.assertIsNotNone(user, f"No demo user found for role: {role}")
            has_pw = "hashed_password" in user or "password_hash" in user
            self.assertTrue(has_pw, f"No password hash found for role: {role}")
            self.assertIn("email", user)

    # -------------------------------------------------------------------------
    # PART B.3: Patient & Case ID Generation
    # -------------------------------------------------------------------------
    def test_06_patient_and_case_id_generation(self):
        """Verify standard formatted ID generation."""
        pat_id = generate_custom_id("patients", "PAT")
        case_id = generate_custom_id("cases", "CAS")
        self.assertTrue(pat_id.startswith("PAT-2026-"), f"Unexpected patient ID format: {pat_id}")
        self.assertTrue(case_id.startswith("CAS-2026-"), f"Unexpected case ID format: {case_id}")

    # -------------------------------------------------------------------------
    # PART E: MODULE 11 — Automated Image Quality Evaluation
    # -------------------------------------------------------------------------
    def test_07_image_quality_evaluation(self):
        """Verify Laplacian blur variance, brightness, contrast, and rating."""
        res = evaluate_image_quality(self.test_image_bytes)
        self.assertIn("overall_quality", res)
        self.assertIn("blur_score", res)
        self.assertIn("brightness_score", res)
        self.assertIn("contrast_score", res)
        self.assertIn("resolution", res)
        self.assertTrue(res["resolution_valid"])
        self.assertIn("recapture_message", res)

    # -------------------------------------------------------------------------
    # PART E: MODULE 4 — Image Preprocessing Pipeline
    # -------------------------------------------------------------------------
    def test_08_standardized_preprocessing_pipeline(self):
        """Verify CLAHE, noise reduction, aspect-ratio preserving resize to 224x224."""
        res = process_single_image(self.test_image_bytes, target_size=(224, 224))
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["target_dimensions"], (224, 224))
        self.assertEqual(res["tensor_shape"], (3, 224, 224))
        self.assertIn("normalized_tensor", res)
        self.assertIn("processed_pil_image", res)

    # -------------------------------------------------------------------------
    # PART E: MODULE 5 — Lesion Localization & Boundary Detection
    # -------------------------------------------------------------------------
    def test_09_lesion_localization(self):
        """Verify contour detection, bounding box extraction, and boundary overlay."""
        res = localize_lesion_cv(self.test_image_bytes)
        self.assertTrue(res["lesion_detected"])
        self.assertIn("bounding_box", res)
        self.assertGreater(res["lesion_area_pixels"], 0)
        self.assertIn("clinical_disclosure", res)
        self.assertFalse(res["ground_truth_segmentation_available"])

    # -------------------------------------------------------------------------
    # PART E: MODULES 6 & 7 — Real PyTorch Deep Learning Inference
    # -------------------------------------------------------------------------
    def test_10_inference_engine_and_weights(self):
        """Verify PyTorch model weights status."""
        status = get_inference_engine_status()
        self.assertTrue(status["pytorch_installed"])
        self.assertTrue(status["weights_file_found"])
        self.assertEqual(status["status"], "ready")

    def test_11_real_inference_prediction(self):
        """Verify forward pass returns top-3 predictions, confidence, and class probabilities."""
        pred = run_inference_on_image(self.test_image_bytes)
        self.assertEqual(pred["status"], "completed")
        self.assertIn("predicted_class", pred)
        self.assertIn("confidence_score", pred)
        self.assertGreaterEqual(pred["confidence_score"], 0.0)
        self.assertLessEqual(pred["confidence_score"], 1.0)
        self.assertEqual(len(pred["top_3_predictions"]), 3)
        self.assertEqual(len(pred["class_probabilities"]), 7)
        # Sum of probabilities across the 7 HAM10000 classes must equal ~1.0
        prob_sum = sum(pred["class_probabilities"].values())
        self.assertAlmostEqual(prob_sum, 1.0, places=2)

    # -------------------------------------------------------------------------
    # Full Integration: End-to-End Case Lifecycle in MongoDB
    # -------------------------------------------------------------------------
    def test_12_end_to_end_case_mongo_persistence(self):
        """Simulate creating a case and persisting all 5 inspection stages in MongoDB."""
        test_case_id = generate_custom_id("cases", "CAS")
        test_pat_id = generate_custom_id("patients", "PAT")
        
        # 1. Insert patient
        self.db["patients"].insert_one({
            "patient_id": test_pat_id,
            "full_name": "Test Synthetic Patient",
            "age": 45,
            "sex": "male",
            "created_at": datetime.now(timezone.utc)
        })
        
        # 2. Insert case
        self.db["cases"].insert_one({
            "case_id": test_case_id,
            "patient_id": test_pat_id,
            "anatomical_site": "back",
            "clinical_notes": "Automated verification test case",
            "status": "completed",
            "created_at": datetime.now(timezone.utc)
        })
        
        # 3. Assess quality and persist
        q_audit = evaluate_image_quality(self.test_image_bytes)
        self.db["image_quality"].insert_one({
            "case_id": test_case_id,
            "overall_quality": q_audit["overall_quality"],
            "blur_score": q_audit["blur_score"],
            "brightness_score": q_audit["brightness_score"],
            "contrast_score": q_audit["contrast_score"],
            "created_at": datetime.now(timezone.utc)
        })
        
        # 4. Run preprocessing and persist
        proc_res = process_single_image(self.test_image_bytes)
        self.db["preprocessing"].insert_one({
            "case_id": test_case_id,
            "target_dimensions": proc_res["target_dimensions"],
            "status": proc_res["status"],
            "created_at": datetime.now(timezone.utc)
        })
        
        # 5. Run inference and persist
        inf_res = run_inference_on_image(self.test_image_bytes)
        self.db["predictions"].insert_one({
            "prediction_id": generate_custom_id("predictions", "PRED"),
            "case_id": test_case_id,
            "predicted_class": inf_res["predicted_class"],
            "confidence_score": inf_res["confidence_score"],
            "model_version": inf_res.get("model_version", "MobileNetV3-HAM10000-v2"),
            "created_at": datetime.now(timezone.utc)
        })
        
        # 6. Audit log
        log_audit_event("TEST_CASE_VERIFICATION", "automated_suite", "admin", f"Verified case {test_case_id}")
        
        # Verify records exist in MongoDB
        self.assertIsNotNone(self.db["cases"].find_one({"case_id": test_case_id}))
        self.assertIsNotNone(self.db["image_quality"].find_one({"case_id": test_case_id}))
        self.assertIsNotNone(self.db["preprocessing"].find_one({"case_id": test_case_id}))
        self.assertIsNotNone(self.db["predictions"].find_one({"case_id": test_case_id}))
        self.assertIsNotNone(self.db["audit_logs"].find_one({"action": "TEST_CASE_VERIFICATION"}))


if __name__ == "__main__":
    unittest.main()
