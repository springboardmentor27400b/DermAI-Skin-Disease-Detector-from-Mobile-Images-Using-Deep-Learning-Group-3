import unittest
from unittest.mock import Mock, patch

import torch

import main


class ImageRelevanceTests(unittest.TestCase):
    def test_classifier_maps_threshold_regions_to_three_outcomes(self):
        test_cases = (
            (0.1, "unrelated"),
            (0.5, "uncertain"),
            (0.9, "suitable"),
        )
        for probability, expected_status in test_cases:
            with self.subTest(probability=probability):
                logits = torch.log(
                    torch.tensor([[1 - probability, probability]], dtype=torch.float32)
                )
                classifier = Mock(return_value=logits)
                with (
                    patch.object(main, "image_relevance_model", classifier),
                    patch.object(main, "image_relevance_accept_threshold", 0.8),
                    patch.object(main, "image_relevance_reject_threshold", 0.2),
                ):
                    result = main.classify_image_relevance(torch.zeros((1, 3, 224, 224)))

                self.assertEqual(result["status"], expected_status)
                classifier.assert_called_once()

    def test_missing_classifier_fails_closed_without_a_disease_decision(self):
        with (
            patch.object(main, "image_relevance_model", None),
            patch.object(main, "image_relevance_accept_threshold", None),
            patch.object(main, "image_relevance_reject_threshold", None),
        ):
            result = main.classify_image_relevance(torch.zeros((1, 3, 224, 224)))

        self.assertEqual(result["status"], "unavailable")
        self.assertIn("No disease prediction was made", result["message"])

    def test_prediction_failure_fails_closed_without_a_disease_decision(self):
        classifier = Mock(side_effect=RuntimeError("inference failed"))
        with (
            patch.object(main, "image_relevance_model", classifier),
            patch.object(main, "image_relevance_accept_threshold", 0.8),
            patch.object(main, "image_relevance_reject_threshold", 0.2),
        ):
            result = main.classify_image_relevance(torch.zeros((1, 3, 224, 224)))

        self.assertEqual(result["status"], "unavailable")
        self.assertIn("No disease prediction was made", result["message"])
        classifier.assert_called_once()


if __name__ == "__main__":
    unittest.main()

class ImageRelevanceCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.valid_checkpoint = {
            "architecture": "resnet18",
            "classes": ["unrelated", "suitable"],
            "image_size": 224,
            "thresholds": {"accept": 0.9, "reject": 0.1},
            "model_state_dict": {},
        }

    def test_valid_checkpoint_loads_successfully(self):
        network = Mock()
        network.fc = Mock(in_features=512)
        network.to.return_value = network
        network.eval.return_value = network

        with (
            patch.object(main, "RELEVANCE_MODEL_PATH", Mock(is_file=Mock(return_value=True))),
            patch.object(main.torch, "load", return_value=self.valid_checkpoint),
            patch.object(main.models, "resnet18", return_value=network),
        ):
            main.load_image_relevance_model()

        self.assertIs(main.image_relevance_model, network)
        self.assertEqual(main.image_relevance_accept_threshold, 0.9)
        self.assertEqual(main.image_relevance_reject_threshold, 0.1)
        network.load_state_dict.assert_called_once()
        network.to.assert_called_once()
        network.eval.assert_called_once()

    def test_missing_checkpoint_fails_closed(self):
        with patch.object(
            main,
            "RELEVANCE_MODEL_PATH",
            Mock(is_file=Mock(return_value=False)),
        ):
            main.load_image_relevance_model()

        self.assertIsNone(main.image_relevance_model)
        self.assertIsNone(main.image_relevance_accept_threshold)
        self.assertIsNone(main.image_relevance_reject_threshold)

    def test_invalid_checkpoint_metadata_fails_closed(self):
        invalid_checkpoints = []

        wrong_architecture = dict(self.valid_checkpoint)
        wrong_architecture["architecture"] = "resnet50"
        invalid_checkpoints.append(wrong_architecture)

        wrong_classes = dict(self.valid_checkpoint)
        wrong_classes["classes"] = ["suitable", "unrelated"]
        invalid_checkpoints.append(wrong_classes)

        wrong_image_size = dict(self.valid_checkpoint)
        wrong_image_size["image_size"] = 256
        invalid_checkpoints.append(wrong_image_size)

        wrong_thresholds = dict(self.valid_checkpoint)
        wrong_thresholds["thresholds"] = {"accept": 0.1, "reject": 0.9}
        invalid_checkpoints.append(wrong_thresholds)

        missing_state = dict(self.valid_checkpoint)
        missing_state["model_state_dict"] = None
        invalid_checkpoints.append(missing_state)

        for checkpoint in invalid_checkpoints:
            with self.subTest(checkpoint=checkpoint):
                with (
                    patch.object(main, "RELEVANCE_MODEL_PATH", Mock(is_file=Mock(return_value=True))),
                    patch.object(main.torch, "load", return_value=checkpoint),
                ):
                    main.load_image_relevance_model()

                self.assertIsNone(main.image_relevance_model)
                self.assertIsNone(main.image_relevance_accept_threshold)
                self.assertIsNone(main.image_relevance_reject_threshold)

    def test_invalid_model_weights_fail_closed(self):
        network = Mock()
        network.fc = Mock(in_features=512)
        network.load_state_dict.side_effect = RuntimeError("invalid weights")

        with (
            patch.object(main, "RELEVANCE_MODEL_PATH", Mock(is_file=Mock(return_value=True))),
            patch.object(main.torch, "load", return_value=self.valid_checkpoint),
            patch.object(main.models, "resnet18", return_value=network),
        ):
            main.load_image_relevance_model()

        self.assertIsNone(main.image_relevance_model)
        self.assertIsNone(main.image_relevance_accept_threshold)
        self.assertIsNone(main.image_relevance_reject_threshold)


