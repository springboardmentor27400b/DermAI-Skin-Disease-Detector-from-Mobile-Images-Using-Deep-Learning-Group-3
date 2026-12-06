
from io import BytesIO

import numpy as np
from PIL import Image

from app.core.lesion_localization import localize_possible_lesion


def _create_test_image() -> bytes:
    """Create a synthetic image with a contrasting central region."""
    image = np.full((240, 320, 3), 180, dtype=np.uint8)
    image[80:160, 110:210] = [70, 45, 35]

    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def test_localization_returns_image_and_region_metadata():
    result = localize_possible_lesion(_create_test_image())

    assert isinstance(result["image_bytes"], bytes)
    assert result["image_bytes"].startswith(b"\x89PNG\r\n\x1a\n")

    with Image.open(BytesIO(result["image_bytes"])) as output:
        assert output.format == "PNG"
        assert output.size == (320, 240)

    assert result["image_dimensions"] == {
        "width": 320,
        "height": 240,
    }

    region = result["proposed_region"]
    assert region["x"] >= 0
    assert region["y"] >= 0
    assert region["width"] > 0
    assert region["height"] > 0
    assert region["x"] + region["width"] <= 320
    assert region["y"] + region["height"] <= 240


def test_localization_includes_experimental_disclaimer():
    result = localize_possible_lesion(_create_test_image())

    assert result["status"] == "experimental_not_medically_validated"
    assert "experimental" in result["warning"].lower()
    assert "diagnosis" in result["warning"].lower()
    assert result["method"] == "experimental_color-contrast heuristic"


def test_localization_handles_uniform_image():
    """A uniform image should still produce a valid output."""
    buffer = BytesIO()
    Image.new("RGB", (100, 80), color=(128, 128, 128)).save(
        buffer, format="PNG"
    )

    result = localize_possible_lesion(buffer.getvalue())

    assert isinstance(result["image_bytes"], bytes)
    assert result["image_dimensions"] == {
        "width": 100,
        "height": 80,
    }
    assert result["proposed_region"]["width"] > 0
    assert result["proposed_region"]["height"] > 0
def test_create_roi_crop_and_mask_returns_valid_png_images():
    from io import BytesIO

    from PIL import Image

    from app.core.lesion_localization import create_roi_crop_and_mask

    source_bytes = _create_test_image()
    result = create_roi_crop_and_mask(source_bytes)

    assert result["roi_crop_bytes"]
    assert result["mask_bytes"]
    assert result["status"] == "experimental_not_medically_validated"

    with Image.open(BytesIO(result["roi_crop_bytes"])) as roi:
        assert roi.format == "PNG"
        assert roi.mode == "RGB"
        assert roi.width > 0
        assert roi.height > 0

    with Image.open(BytesIO(result["mask_bytes"])) as mask:
        assert mask.format == "PNG"
        assert mask.mode == "L"
        assert mask.size == (
            result["mask_dimensions"]["width"],
            result["mask_dimensions"]["height"],
        )

    assert result["roi_dimensions"] == result["mask_dimensions"]

    # The injected high-contrast target occupies the image center. This only
    # checks the heuristic on synthetic input, not lesion-detection accuracy.
    with Image.open(BytesIO(result["roi_crop_bytes"])) as roi:
        assert roi.size == (156, 130)
        assert roi.getpixel((roi.width // 2, roi.height // 2)) == (70, 45, 35)
    assert result["context_padding_ratio"] == 0.15
    assert result["background_reduction"] == "preview_crop_only"
