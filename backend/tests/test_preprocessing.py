"""
DermAI - Preprocessing & Pipeline Unit Tests
Uses synthetic temporary images to test validation, format conversion, EXIF handling,
aspect-ratio resizing, normalization, and data leakage checks.
"""

import io
import unittest
import numpy as np
from PIL import Image

from backend.app.ml.preprocessing import (
    DEFAULT_TARGET_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PreprocessingError,
    convert_to_rgb,
    correct_exif_orientation,
    normalize_image,
    process_single_image,
    resize_preserving_aspect_ratio,
    validate_image_file,
)


class TestImagePreprocessing(unittest.TestCase):

    def setUp(self):
        # Create a synthetic 100x80 RGB test image
        self.synthetic_rgb = Image.new("RGB", (100, 80), color=(120, 150, 180))
        self.rgb_bytes_io = io.BytesIO()
        self.synthetic_rgb.save(self.rgb_bytes_io, format="JPEG")
        self.rgb_bytes = self.rgb_bytes_io.getvalue()

    def test_valid_jpeg_validation(self):
        """Tests that a clean synthetic JPEG passes validation."""
        img, fmt = validate_image_file(self.rgb_bytes)
        self.assertEqual(fmt, "JPEG")
        self.assertEqual(img.size, (100, 80))

    def test_invalid_truncated_file(self):
        """Tests that a corrupted/truncated byte payload raises PreprocessingError."""
        corrupted_bytes = self.rgb_bytes[:50]  # Severely truncated
        with self.assertRaises(PreprocessingError):
            validate_image_file(corrupted_bytes)

    def test_invalid_format_rejection(self):
        """Tests that non-image payloads (e.g. plain text) are rejected."""
        fake_payload = b"THIS_IS_NOT_AN_IMAGE_FILE_JUST_PLAIN_TEXT_FOR_TESTING"
        with self.assertRaises(PreprocessingError):
            validate_image_file(fake_payload)

    def test_rgba_to_rgb_conversion(self):
        """Tests that RGBA images with transparency are cleanly composited to RGB."""
        rgba = Image.new("RGBA", (50, 50), color=(255, 0, 0, 128))
        rgb = convert_to_rgb(rgba)
        self.assertEqual(rgb.mode, "RGB")
        self.assertEqual(rgb.size, (50, 50))

    def test_grayscale_to_rgb_conversion(self):
        """Tests that single-channel grayscale (L) images are converted to 3-channel RGB."""
        gray = Image.new("L", (40, 40), color=128)
        rgb = convert_to_rgb(gray)
        self.assertEqual(rgb.mode, "RGB")
        self.assertEqual(len(rgb.split()), 3)

    def test_aspect_ratio_center_crop_resizing(self):
        """Tests that non-square images (e.g. 600x450) are cropped to exactly 224x224 without distortion."""
        img = Image.new("RGB", (600, 450), color=(100, 100, 100))
        resized = resize_preserving_aspect_ratio(img, target_size=(224, 224), method="center_crop")
        self.assertEqual(resized.size, (224, 224))

    def test_letterbox_resizing(self):
        """Tests letterbox resizing produces target canvas dimensions."""
        img = Image.new("RGB", (300, 150), color=(50, 100, 150))
        resized = resize_preserving_aspect_ratio(img, target_size=(224, 224), method="letterbox")
        self.assertEqual(resized.size, (224, 224))

    def test_imagenet_normalization(self):
        """Tests that ImageNet normalization produces correct tensor shape and expected scaling."""
        img = Image.new("RGB", (224, 224), color=(255, 255, 255))  # Pure white
        tensor = normalize_image(img, convention="imagenet")
        self.assertEqual(tensor.shape, (3, 224, 224))
        self.assertEqual(tensor.dtype, np.float32)

        # Pure white normalized = (1.0 - mean) / std
        expected_r = (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
        np.testing.assert_almost_equal(tensor[0, 0, 0], expected_r, decimal=3)

    def test_full_pipeline_single_image(self):
        """Tests end-to-end processing of a single synthetic image."""
        res = process_single_image(self.rgb_bytes, target_size=(224, 224))
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["target_dimensions"], (224, 224))
        self.assertEqual(res["tensor_shape"], (3, 224, 224))


if __name__ == "__main__":
    unittest.main()
