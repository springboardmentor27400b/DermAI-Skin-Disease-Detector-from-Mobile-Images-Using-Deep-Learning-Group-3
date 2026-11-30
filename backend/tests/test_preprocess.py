import numpy as np
import pytest
from PIL import Image

from app.services.preprocess import MEAN, SIZE, crop_roi, preprocess


@pytest.mark.parametrize("mode,color", [
    ("RGB", (120, 80, 40)),
    ("L", 110),
    ("RGBA", (120, 80, 40, 90)),
])
def test_preprocess_returns_model_contract_for_supported_pil_modes(mode, color):
    source = Image.new(mode, (400, 260), color)
    preview, tensor = preprocess(source, size=SIZE)

    assert preview.mode == "RGB"
    assert preview.size == (SIZE, SIZE)
    assert tensor.shape == (3, SIZE, SIZE)
    assert tensor.dtype == np.float32
    assert tensor.flags.c_contiguous
    assert np.isfinite(tensor).all()
    # Constant input should normalize from its RGB value through the configured mean/std.
    expected = (np.asarray(preview, dtype=np.float32)[0, 0] / 255.0 - MEAN) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    np.testing.assert_allclose(tensor[:, 0, 0], expected, rtol=0, atol=1e-6)


def test_preprocess_composites_alpha_onto_white():
    source = Image.new("RGBA", (240, 240), (0, 0, 0, 0))
    preview, _ = preprocess(source, size=16)
    assert preview.getpixel((8, 8)) == (255, 255, 255)


def test_preprocess_uses_training_bilinear_resize():
    pattern = ((np.indices((53, 71)).sum(axis=0) % 2) * 255).astype(np.uint8)
    source = Image.fromarray(pattern, mode="L")

    preview, _ = preprocess(source, size=32)

    expected = source.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
    assert preview.tobytes() == expected.tobytes()


def test_preprocess_keeps_bbox_out_of_classifier_transform():
    source = Image.new("RGB", (300, 420), (32, 125, 205))
    preview_a, tensor_a = preprocess(source, bbox=(0.1, 0.1, 0.5, 0.5))
    preview_b, tensor_b = preprocess(source, bbox=(0.4, 0.4, 0.9, 0.9))
    assert preview_a.tobytes() == preview_b.tobytes()
    np.testing.assert_array_equal(tensor_a, tensor_b)


def test_roi_checkpoint_contract_crops_to_selected_region():
    source = Image.new("RGB", (400, 300), "black")
    for y in range(100, 201):
        for x in range(150, 251):
            source.putpixel((x, y), (240, 20, 20))

    full_preview, _ = preprocess(source, input_mode="full_frame")
    roi_preview, _ = preprocess(source, bbox=(0.35, 0.25, 0.65, 0.75), input_mode="roi")

    assert roi_preview.size == full_preview.size
    assert np.asarray(roi_preview, dtype=np.float32)[:, :, 0].mean() > np.asarray(
        full_preview, dtype=np.float32
    )[:, :, 0].mean()


def test_roi_mode_requires_a_valid_box():
    source = Image.new("RGB", (300, 300), "white")
    with pytest.raises(ValueError, match="requires a lesion bounding box"):
        preprocess(source, input_mode="roi")
    with pytest.raises(ValueError, match="non-empty normalized box"):
        crop_roi(source, (0.8, 0.1, 0.2, 0.9))
    with pytest.raises(ValueError, match="non-empty normalized box"):
        crop_roi(source, (0, 0, float("nan"), 1))


@pytest.mark.parametrize("bad_size", [0, -1, 1.5, True, "160"])
def test_preprocess_rejects_invalid_size(bad_size):
    with pytest.raises(ValueError, match="size must be a positive integer"):
        preprocess(Image.new("RGB", (224, 224)), size=bad_size)


def test_preprocess_rejects_undecoded_or_empty_inputs_clearly():
    with pytest.raises(TypeError, match="decoded PIL Image"):
        preprocess(b"not an image")
    with pytest.raises(ValueError, match="non-zero width and height"):
        preprocess(Image.new("RGB", (0, 20)))
