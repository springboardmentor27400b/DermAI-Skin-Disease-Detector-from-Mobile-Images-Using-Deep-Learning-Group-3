from io import BytesIO

import pytest
from PIL import Image

from app.core.image_processing import create_contrast_enhancement


def make_test_image():
    image = Image.new("RGB", (120, 80), (120, 100, 90))
    image.putpixel((60, 40), (220, 200, 190))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_contrast_enhancement_returns_valid_png():
    result = create_contrast_enhancement(make_test_image())

    assert result["status"] == "experimental_not_medically_validated"
    assert result["factor"] == 1.15

    with Image.open(BytesIO(result["image_bytes"])) as enhanced:
        assert enhanced.format == "PNG"
        assert enhanced.mode == "RGB"
        assert enhanced.size == (120, 80)


def test_invalid_contrast_factor_is_rejected():
    with pytest.raises(ValueError):
        create_contrast_enhancement(make_test_image(), factor=2.0)


def test_invalid_image_is_rejected():
    with pytest.raises(ValueError):
        create_contrast_enhancement(b"not an image")