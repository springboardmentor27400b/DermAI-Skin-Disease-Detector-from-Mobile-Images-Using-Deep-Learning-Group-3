"""
DermAI - Automated Test Suite for Experimental Single-Image Inference
Validates:
1. Safe checkpoint loading for MobileNetV3-Small and ResNet18
2. Zero held-out test set leakage
3. 7-class probability validation (all in [0, 1], sum == 1.0)
4. Top-3 predictions formatting and latency measurement
5. Error handling on invalid/corrupted image inputs and missing checkpoints
6. Baseline production checkpoint SHA-256 integrity
"""

import io
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn

from backend.app.ml.inference import (
    CLASS_ORDER,
    DISEASE_TAXONOMY,
    load_model_from_checkpoint,
    run_single_image_inference,
)
from backend.app.ml.preprocessing import PreprocessingError
from backend.app.ml.verify_experimental_inference import (
    BASELINE_CHECKPOINTS,
    DEFAULT_VERIFICATION_IMAGES,
    EXPERIMENTAL_MODELS,
    PROJECT_ROOT,
    check_zero_test_leakage,
    compute_file_sha256,
    verify_production_checkpoints,
)


class TestExperimentalInference(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.mobilenet_ckpt = EXPERIMENTAL_MODELS["mobilenet_v3_small"]
        cls.resnet_ckpt = EXPERIMENTAL_MODELS["resnet18"]
        cls.raw_images_dir = PROJECT_ROOT / "data" / "raw" / "images"

        # Synthetic valid test image (in memory)
        img = Image.new("RGB", (256, 256), color=(200, 160, 130))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        cls.synthetic_bytes = buf.getvalue()

    def test_01_load_mobilenet_checkpoint(self):
        """Verify loading of MobileNetV3-Small experimental checkpoint into eval mode."""
        self.assertTrue(self.mobilenet_ckpt.exists(), f"Checkpoint missing: {self.mobilenet_ckpt}")
        model, arch = load_model_from_checkpoint(self.mobilenet_ckpt, arch="mobilenet_v3_small")
        self.assertIsInstance(model, nn.Module)
        self.assertEqual(arch, "mobilenet_v3_small")
        self.assertFalse(model.training, "Loaded model should be in eval() mode")

    def test_02_load_resnet18_checkpoint(self):
        """Verify loading of ResNet18 experimental checkpoint into eval mode."""
        self.assertTrue(self.resnet_ckpt.exists(), f"Checkpoint missing: {self.resnet_ckpt}")
        model, arch = load_model_from_checkpoint(self.resnet_ckpt, arch="resnet18")
        self.assertIsInstance(model, nn.Module)
        self.assertEqual(arch, "resnet18")
        self.assertFalse(model.training, "Loaded model should be in eval() mode")

    def test_03_checkpoint_not_found_raises_error(self):
        """Verify clean FileNotFoundError when loading non-existent checkpoint path."""
        non_existent = PROJECT_ROOT / "models" / "experiments" / "non_existent_ckpt.pth"
        with self.assertRaises(FileNotFoundError):
            load_model_from_checkpoint(non_existent)

    def test_04_zero_test_set_leakage_assertion(self):
        """Verify candidate verification images are strictly absent from test_manifest.csv."""
        res = check_zero_test_leakage(DEFAULT_VERIFICATION_IMAGES)
        self.assertTrue(res["zero_leakage_verified"])
        self.assertEqual(res["verified_non_test_count"], len(DEFAULT_VERIFICATION_IMAGES))

        # Test leakage detection safety guard
        test_df = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "test_manifest.csv")
        sample_test_id = str(test_df["image_id"].iloc[0])
        with self.assertRaises(ValueError):
            check_zero_test_leakage([sample_test_id])

    def test_05_mobilenet_single_image_inference(self):
        """Verify MobileNetV3 single-image inference outputs and 7-class probability sum."""
        test_img_p = self.raw_images_dir / f"{DEFAULT_VERIFICATION_IMAGES[0]}.jpg"
        self.assertTrue(test_img_p.exists())

        res = run_single_image_inference(
            image_input=test_img_p,
            checkpoint_path=self.mobilenet_ckpt,
            arch="mobilenet_v3_small",
        )

        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["architecture"], "mobilenet_v3_small")
        self.assertIn(res["predicted_class"], CLASS_ORDER)
        self.assertIn("predicted_name", res)
        self.assertGreaterEqual(res["confidence_score"], 0.0)
        self.assertLessEqual(res["confidence_score"], 1.0)
        self.assertEqual(len(res["top_3_predictions"]), 3)
        self.assertEqual(len(res["class_probabilities"]), 7)
        self.assertTrue(res["probabilities_valid"])
        self.assertAlmostEqual(res["probability_sum"], 1.0, places=3)
        self.assertGreater(res["inference_time_ms"], 0.0)

        # Check descending order of top-3 probabilities
        top_probs = [p["probability"] for p in res["top_3_predictions"]]
        self.assertEqual(top_probs, sorted(top_probs, reverse=True))

    def test_06_resnet18_single_image_inference(self):
        """Verify ResNet18 single-image inference outputs and 7-class probability sum."""
        test_img_p = self.raw_images_dir / f"{DEFAULT_VERIFICATION_IMAGES[0]}.jpg"
        self.assertTrue(test_img_p.exists())

        res = run_single_image_inference(
            image_input=test_img_p,
            checkpoint_path=self.resnet_ckpt,
            arch="resnet18",
        )

        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["architecture"], "resnet18")
        self.assertIn(res["predicted_class"], CLASS_ORDER)
        self.assertIn("predicted_name", res)
        self.assertGreaterEqual(res["confidence_score"], 0.0)
        self.assertLessEqual(res["confidence_score"], 1.0)
        self.assertEqual(len(res["top_3_predictions"]), 3)
        self.assertEqual(len(res["class_probabilities"]), 7)
        self.assertTrue(res["probabilities_valid"])
        self.assertAlmostEqual(res["probability_sum"], 1.0, places=3)
        self.assertGreater(res["inference_time_ms"], 0.0)

    def test_07_invalid_image_handling(self):
        """Verify clean error handling on invalid image input bytes."""
        corrupted_bytes = b"NOT_A_VALID_JPEG_IMAGE_CONTENT_HERE"
        with self.assertRaises(PreprocessingError):
            run_single_image_inference(
                image_input=corrupted_bytes,
                checkpoint_path=self.mobilenet_ckpt,
            )

    def test_08_production_checkpoints_integrity(self):
        """Verify baseline checkpoints in models/ remain identical to models/baseline_backup/."""
        report = verify_production_checkpoints()
        self.assertTrue(report["all_valid"], "Production baseline checkpoint hash mismatch!")
        for name in BASELINE_CHECKPOINTS:
            self.assertTrue(report["checkpoints"][name]["valid"])


if __name__ == "__main__":
    unittest.main()

