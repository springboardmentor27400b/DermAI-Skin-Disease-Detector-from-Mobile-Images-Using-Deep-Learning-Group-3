import unittest
from io import BytesIO
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient
from PIL import Image

import main


class FakeCursor:
    def __init__(self):
        self.ids = iter([(700,), (701,), (702,)])

    def execute(self, query, parameters=None):
        pass

    def fetchone(self):
        return next(self.ids)

    def close(self):
        pass


class FakeConnection:
    def __init__(self):
        self.fake_cursor = FakeCursor()
        self.committed = False

    def cursor(self):
        return self.fake_cursor

    def commit(self):
        self.committed = True

    def rollback(self):
        pass

    def close(self):
        pass


class FakeModel:
    def __call__(self, input_tensor):
        return torch.tensor([[0.1, 2.0, 1.5, 0.2, 0.0, -1.0]])


class TopPredictionsTests(unittest.TestCase):
    def test_analyze_returns_top_three_predictions_in_order(self):
        image_bytes = BytesIO()
        Image.new("RGB", (512, 512)).save(image_bytes, format="PNG")
        image_bytes.seek(0)

        connection = FakeConnection()

        with (
            patch.object(main, "model", FakeModel()),
            patch.object(
                main,
                "class_names",
                ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"],
            ),
            patch.object(
                main,
                "image_transform",
                return_value=torch.zeros((3, 224, 224)),
            ),
            patch.object(
                main,
                "classify_image_relevance",
                return_value={
                    "status": "suitable",
                    "message": "Image passed relevance check.",
                },
            ),
            patch.object(main, "get_db_connection", return_value=connection),
            patch.object(main, "write_audit_event"),
        ):
            response = TestClient(main.app).post(
                "/analyze",
                files={
                    "file": ("lesion.png", image_bytes.getvalue(), "image/png")
                },
            )

        self.assertEqual(response.status_code, 200)

        result = response.json()
        predictions = result["top_predictions"]

        self.assertEqual(
            [item["class_name"] for item in predictions],
            ["BCC", "MEL", "NEV"],
        )
        self.assertEqual(result["prediction"], "BCC")
        self.assertEqual(len(predictions), 3)

        scores = [item["confidence"] for item in predictions]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(connection.committed)


if __name__ == "__main__":
    unittest.main()
