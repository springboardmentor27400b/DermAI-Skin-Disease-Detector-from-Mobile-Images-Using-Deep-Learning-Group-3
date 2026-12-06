from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi import UploadFile
from PIL import Image, ImageDraw

from app.core import image_processing
from app.core.image_enhancement import apply_optional_enhancements


def test_optional_operations_are_off_by_default_and_keep_rgb_geometry():
    source = Image.new("RGB", (64, 48), (120, 90, 80))
    result, metadata = apply_optional_enhancements(source)

    assert result.mode == "RGB"
    assert result.size == source.size
    assert np.array_equal(np.asarray(result), np.asarray(source))
    assert metadata["enabled"] is False
    assert metadata["methods"] == []


@pytest.mark.parametrize("operation", [
    "noise_reduction", "contrast", "color_normalization", "sharpening",
])
def test_configured_optional_operation_returns_rgb_output(operation):
    source = Image.new("RGB", (80, 60), (95, 120, 150))
    ImageDraw.Draw(source).rectangle((20, 15, 50, 45), fill=(180, 70, 50))
    source.putpixel((10, 10), (255, 255, 255))
    source_pixels = np.asarray(source).copy()

    result, metadata = apply_optional_enhancements(source, {operation: 0.5})

    assert result.mode == "RGB"
    assert result.size == source.size
    assert metadata["enabled"] is True
    assert metadata["options"][operation] == 0.5
    assert metadata["methods"]
    assert not np.array_equal(np.asarray(result), np.asarray(source))
    assert np.array_equal(np.asarray(source), source_pixels)


def test_bad_options_are_rejected():
    image = Image.new("RGB", (32, 32), "gray")
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        apply_optional_enhancements(image, {"sharpening": 1.1})
    with pytest.raises(ValueError, match="Unknown"):
        apply_optional_enhancements(image, {"denoise_all": 1})


def test_contrast_curve_preserves_endpoints_and_monotonicity():
    gradient = Image.new("RGB", (256, 8))
    gradient.putdata([(value, value, value) for _ in range(8) for value in range(256)])

    enhanced, _ = apply_optional_enhancements(gradient, {"contrast": 1.0})
    values = [enhanced.getpixel((x, 0))[0] for x in range(256)]

    assert values[0] == 0
    assert values[-1] == 255
    assert all(left <= right for left, right in zip(values, values[1:]))
    assert values[32] < 32 < values[224]


def test_upload_keeps_original_and_records_processing_metadata(monkeypatch, tmp_path):
    original_dir = tmp_path / "original"
    processed_dir = tmp_path / "processed"
    original_dir.mkdir()
    processed_dir.mkdir()
    monkeypatch.setattr(image_processing, "ORIGINAL_DIR", original_dir)
    monkeypatch.setattr(image_processing, "PROCESSED_DIR", processed_dir)

    source = Image.new("RGB", (80, 60), (110, 90, 80))
    source.putpixel((20, 20), (255, 255, 255))
    encoded = BytesIO()
    source.save(encoded, format="PNG")
    source_pixels = np.asarray(source).copy()
    upload = UploadFile(filename="original.png", file=BytesIO(encoded.getvalue()), headers={"content-type": "image/png"})

    result = image_processing.preprocess_upload(
        upload, encoded.getvalue(), {"contrast": 0.5, "noise_reduction": 0.0}
    )

    saved_original = next(original_dir.iterdir())
    with Image.open(saved_original) as stored:
        assert stored.mode == "RGB"
        assert np.array_equal(np.asarray(stored), source_pixels)
    with Image.open(processed_dir / result["processed_filename"]) as processed:
        assert processed.mode == "RGB"
        assert processed.size == (512, 512)
    assert result["original_retained"] is True
    assert result["preprocessing"]["image_processing"]["options"]["contrast"] == 0.5
    assert "monotone_per_channel_s_curve_max_amount_0.20" in result["preprocessing"]["enhancements_applied"]
    assert result["retention"]["workbench_upload_retained"] is True
    assert result["retention"]["retained_workbench_filename"] == saved_original.name
    assert result["retention"]["selected_source_file_retained_byte_for_byte"] is False


def test_optional_enhancement_is_separate_from_canonical_standardized_image(monkeypatch, tmp_path):
    original_dir = tmp_path / "original"
    processed_dir = tmp_path / "processed"
    original_dir.mkdir()
    processed_dir.mkdir()
    monkeypatch.setattr(image_processing, "ORIGINAL_DIR", original_dir)
    monkeypatch.setattr(image_processing, "PROCESSED_DIR", processed_dir)

    source = Image.new("RGB", (40, 40), (80, 110, 140))
    ImageDraw.Draw(source).rectangle((10, 10, 30, 30), fill=(190, 70, 50))
    encoded = BytesIO()
    source.save(encoded, format="PNG")
    payload = encoded.getvalue()

    canonical_upload = UploadFile(filename="same.png", file=BytesIO(payload), headers={"content-type": "image/png"})
    enhanced_upload = UploadFile(filename="same.png", file=BytesIO(payload), headers={"content-type": "image/png"})
    canonical_result = image_processing.preprocess_upload(canonical_upload, payload)
    enhanced_result = image_processing.preprocess_upload(
        enhanced_upload, payload, {"contrast": 1.0, "sharpening": 0.5}
    )

    assert canonical_result["enhanced_image_url"] is None
    assert enhanced_result["enhanced_image_url"]
    assert enhanced_result["processed_image_url"] != enhanced_result["enhanced_image_url"]
    assert enhanced_result["canonical_processed_image_url"] == enhanced_result["processed_image_url"]
    with Image.open(processed_dir / canonical_result["processed_filename"]) as expected:
        expected_pixels = np.asarray(expected).copy()
    with Image.open(processed_dir / enhanced_result["processed_filename"]) as model_image:
        assert np.array_equal(np.asarray(model_image), expected_pixels)
    with Image.open(processed_dir / Path(enhanced_result["enhanced_image_url"]).name) as display_image:
        assert display_image.size == (512, 512)
        assert not np.array_equal(np.asarray(display_image), expected_pixels)


def test_cropped_upload_retains_the_unchanged_source_file_byte_for_byte(monkeypatch, tmp_path):
    original_dir = tmp_path / "original"
    processed_dir = tmp_path / "processed"
    original_dir.mkdir()
    processed_dir.mkdir()
    monkeypatch.setattr(image_processing, "ORIGINAL_DIR", original_dir)
    monkeypatch.setattr(image_processing, "PROCESSED_DIR", processed_dir)

    source = Image.new("RGB", (96, 72), (70, 120, 160))
    source.putpixel((5, 6), (255, 20, 10))
    original_buffer = BytesIO()
    source.save(original_buffer, format="PNG")
    source_payload = original_buffer.getvalue()

    derivative_buffer = BytesIO()
    source.crop((16, 12, 80, 60)).save(derivative_buffer, format="PNG")
    derivative_payload = derivative_buffer.getvalue()
    upload = UploadFile(
        filename="source-crop.png",
        file=BytesIO(derivative_payload),
        headers={"content-type": "image/png"},
    )

    result = image_processing.preprocess_upload(
        upload,
        derivative_payload,
        source_file_contents=source_payload,
        source_filename="source.png",
        source_content_type="image/png",
    )

    assert result["original_filename"] == "source.png"
    assert result["original_dimensions"] == {"width": 96, "height": 72}
    assert result["uploaded_dimensions"] == {"width": 64, "height": 48}
    assert result["retention"]["selected_source_file_retained_byte_for_byte"] is True
    assert result["retention"]["workbench_upload_retained"] is True
    retained_source = original_dir / result["retention"]["retained_source_filename"]
    retained_crop = original_dir / result["retention"]["retained_workbench_filename"]
    assert retained_source.read_bytes() == source_payload
    assert retained_crop.read_bytes() != source_payload
