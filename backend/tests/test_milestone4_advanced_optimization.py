"""
DermAI - Automated Unit & Integration Tests for Milestone 4
Validates:
1. Advanced Loss Functions: Focal Loss, Class-Balanced Loss, Label Smoothing
2. Augmentation regularizers: MixUp, CutMix, Advanced Transforms
3. Calibration: Temperature Scaling, Comprehensive Metrics calculation
4. Ensemble Optimization: Validation-based weighting and Calibrated Ensemble Inference
5. API Integration: /api/models/predict with ensemble architecture
"""

import unittest
import uuid
import numpy as np
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.ml.augmentations import (
    get_advanced_train_transforms,
    get_eval_transforms,
    mixup_data,
    cutmix_data,
)
from backend.app.ml.calibration import (
    TemperatureScaler,
    compute_comprehensive_metrics,
    optimize_ensemble_weights,
)
from backend.app.ml.inference import (
    CLASS_ORDER,
    run_calibrated_ensemble_inference,
    run_single_image_inference,
)
from backend.app.ml.losses import (
    ClassBalancedLoss,
    FocalLoss,
    LabelSmoothingCrossEntropy,
)


class TestMilestone4AdvancedOptimization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        reg = cls.client.post("/api/auth/register", json={
            "email": f"m4_pat_{uuid.uuid4().hex[:8]}@test.dermai",
            "password": "TestPassword123!",
            "full_name": "M4 Test Patient",
        })
        assert reg.status_code == 201, reg.text
        cls.headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    def test_focal_loss_forward_and_backward(self):
        """Verifies multi-class Focal Loss computation and gradient flow."""
        fl = FocalLoss(gamma=2.0)
        logits = torch.randn(4, 7, requires_grad=True)
        targets = torch.tensor([0, 1, 3, 6], dtype=torch.long)

        loss = fl(logits, targets)
        self.assertIsInstance(loss, torch.Tensor)
        self.assertGreater(loss.item(), 0.0)

        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertEqual(logits.grad.shape, (4, 7))

    def test_focal_loss_with_alpha_weights(self):
        """Verifies class-weighted Focal Loss."""
        alpha = [0.2, 1.3, 1.3, 2.7, 4.5, 10.0, 12.5]
        fl = FocalLoss(alpha=alpha, gamma=2.0)
        logits = torch.randn(7, 7)
        targets = torch.arange(7)
        loss = fl(logits, targets)
        self.assertGreater(loss.item(), 0.0)

    def test_class_balanced_loss(self):
        """Verifies Class-Balanced Loss using effective number of samples."""
        counts = [4683, 773, 772, 361, 222, 99, 71]
        cb_loss = ClassBalancedLoss(counts, beta=0.999, loss_type="focal", gamma=2.0)
        logits = torch.randn(5, 7)
        targets = torch.tensor([0, 1, 2, 4, 6])
        loss = cb_loss(logits, targets)
        self.assertGreater(loss.item(), 0.0)

    def test_label_smoothing_cross_entropy(self):
        """Verifies label-smoothed Cross Entropy regularization."""
        ls_ce = LabelSmoothingCrossEntropy(smoothing=0.1)
        logits = torch.randn(4, 7)
        targets = torch.tensor([0, 2, 3, 5])
        loss = ls_ce(logits, targets)
        self.assertGreater(loss.item(), 0.0)

    def test_mixup_regularization(self):
        """Verifies MixUp batch convex interpolation."""
        x = torch.randn(8, 3, 224, 224)
        y = torch.randint(0, 7, (8,))
        mixed_x, y_a, y_b, lam = mixup_data(x, y, alpha=0.2)

        self.assertEqual(mixed_x.shape, (8, 3, 224, 224))
        self.assertEqual(y_a.shape, (8,))
        self.assertEqual(y_b.shape, (8,))
        self.assertTrue(0.0 <= lam <= 1.0)

    def test_cutmix_regularization(self):
        """Verifies CutMix rectangular patch replacement."""
        x = torch.randn(4, 3, 224, 224)
        y = torch.randint(0, 7, (4,))
        cut_x, y_a, y_b, lam = cutmix_data(x, y, alpha=1.0)

        self.assertEqual(cut_x.shape, (4, 3, 224, 224))
        self.assertTrue(0.0 <= lam <= 1.0)

    def test_temperature_scaler(self):
        """Verifies post-hoc temperature scaling calibration."""
        scaler = TemperatureScaler(init_temperature=1.0)
        logits = torch.randn(20, 7)
        labels = torch.randint(0, 7, (20,))

        t_fitted = scaler.fit(logits, labels, max_iter=10)
        self.assertGreater(t_fitted, 0.05)
        self.assertLess(t_fitted, 10.0)

        scaled = scaler(logits)
        self.assertEqual(scaled.shape, (20, 7))

    def test_optimize_ensemble_weights(self):
        """Verifies grid search ensemble optimization strictly on validation split."""
        val_p1 = np.array([[0.8, 0.2], [0.1, 0.9], [0.7, 0.3]])
        val_p2 = np.array([[0.6, 0.4], [0.3, 0.7], [0.9, 0.1]])
        val_y = np.array([0, 1, 0])

        w1, w2, metrics = optimize_ensemble_weights(val_p1, val_p2, val_y, search_steps=11)
        self.assertAlmostEqual(w1 + w2, 1.0, places=4)
        self.assertIn("val_balanced_accuracy", metrics)

    def test_compute_comprehensive_metrics(self):
        """Verifies calculation of clinical metrics (sensitivity, specificity, balanced accuracy, MCC)."""
        y_true = np.array([0, 1, 2, 3, 4, 5, 6])
        y_pred = np.array([0, 1, 2, 3, 4, 5, 6])

        metrics = compute_comprehensive_metrics(y_true, y_pred, CLASS_ORDER)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["balanced_accuracy"], 1.0)
        self.assertEqual(metrics["mcc"], 1.0)
        self.assertEqual(metrics["per_class"]["mel"]["sensitivity"], 1.0)
        self.assertEqual(metrics["per_class"]["mel"]["specificity"], 1.0)

    def test_temperature_parameter_in_inference(self):
        """Verifies run_single_image_inference respects temperature scaling."""
        from PIL import Image
        import io
        im = Image.new("RGB", (250, 250), color=(180, 120, 100))
        buf = io.BytesIO()
        im.save(buf, format="JPEG")
        synthetic_img = buf.getvalue()

        res_t1 = run_single_image_inference(synthetic_img, temperature=1.0)
        res_t2 = run_single_image_inference(synthetic_img, temperature=2.0)

        self.assertEqual(res_t1["status"], "completed")
        self.assertEqual(res_t2["status"], "completed")
        # Softmax with higher temperature flattens confidence
        self.assertLessEqual(res_t2["confidence_score"], res_t1["confidence_score"] + 0.05)

    def test_calibrated_ensemble_inference_execution(self):
        """Verifies run_calibrated_ensemble_inference end-to-end execution."""
        from PIL import Image
        import io
        im = Image.new("RGB", (250, 250), color=(180, 120, 100))
        buf = io.BytesIO()
        im.save(buf, format="JPEG")
        synthetic_img = buf.getvalue()

        result = run_calibrated_ensemble_inference(synthetic_img, w_resnet=0.29, w_mobilenet=0.71)

        self.assertEqual(result["status"], "completed")
        self.assertIn("Calibrated-Ensemble", result["model_name"])
        self.assertIn(result["predicted_class"], CLASS_ORDER)
        self.assertEqual(len(result["top_3_predictions"]), 3)
        self.assertTrue(result["probabilities_valid"])
        self.assertIn("calibration", result)
        self.assertEqual(result["calibration"]["weight_resnet18"], 0.29)

    def test_api_predict_ensemble_architecture(self):
        """Verifies /api/models/predict endpoint with ensemble architecture."""
        from PIL import Image
        import io

        im = Image.new("RGB", (300, 300), color=(180, 120, 100))
        buf = io.BytesIO()
        im.save(buf, format="JPEG")
        buf.seek(0)

        response = self.client.post(
            "/api/models/predict",
            files={"file": ("test_mole.jpg", buf, "image/jpeg")},
            data={"model_architecture": "ensemble"},
            headers=self.headers,
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "completed")
        self.assertEqual(data["model_architecture"], "ensemble")
        self.assertIn("predicted_class", data)


if __name__ == "__main__":
    unittest.main()
