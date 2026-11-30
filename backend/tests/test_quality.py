import io

import pytest
from PIL import Image

from app.services.quality import (
    UploadTooLargeError,
    add_lesion_check,
    load_image,
    read_upload_bounded,
)


def test_unusable_lesion_candidate_does_not_pass_completeness_check():
    quality = {"checks": {}, "severe": False}

    result = add_lesion_check(
        quality, area_fraction=0.0, border=0.0, usable=False,
        method="border-color-distance-otsu",
    )

    assert result["checks"]["lesion_visible"] is None
    assert result["checks"]["lesion_complete"] is None
    assert result["lesion_visibility"]["validated"] is False


def test_excessive_background_flags_a_small_candidate_region():
    result = add_lesion_check(
        {"checks": {}, "severe": False}, area_fraction=0.02, usable=True,
        method="trained-unet",
    )

    assert result["checks"]["excessive_background"] is False
    assert "excessive_background" in result["failed"]


def test_excessive_background_passes_when_candidate_uses_enough_of_the_frame():
    result = add_lesion_check(
        {"checks": {}, "severe": False}, area_fraction=0.08, usable=True,
        method="trained-unet",
    )

    assert result["checks"]["excessive_background"] is True
    assert "excessive_background" not in result["failed"]


def test_untrained_candidate_geometry_does_not_gate_image_quality():
    result = add_lesion_check(
        {"checks": {}, "severe": False}, area_fraction=0.01, border=0.2,
        usable=True, method="border-color-distance-otsu",
    )

    assert result["checks"]["lesion_visible"] is None
    assert result["checks"]["excessive_background"] is None
    assert result["checks"]["lesion_complete"] is None
    assert result["lesion_visibility"]["candidate_signals"]["excessive_background"] is False


class ChunkedUpload:
    def __init__(self, content):
        self.content = content
        self.bytes_read = 0

    async def read(self, size):
        chunk = self.content[:size]
        self.content = self.content[len(chunk):]
        self.bytes_read += len(chunk)
        return chunk


def run_immediate(coroutine):
    """Drive the read-only fake-upload coroutine without creating a Windows event loop."""
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("fake upload unexpectedly required asynchronous scheduling")


def test_bounded_upload_reader_accepts_exact_limit():
    upload = ChunkedUpload(b"12345")

    result = run_immediate(read_upload_bounded(upload, limit_bytes=5, chunk_size=2))

    assert result == b"12345"
    assert upload.bytes_read == 5


def test_bounded_upload_reader_stops_at_limit_plus_one_byte():
    upload = ChunkedUpload(b"123456789")

    with pytest.raises(UploadTooLargeError):
        run_immediate(read_upload_bounded(upload, limit_bytes=5, chunk_size=2))

    assert upload.bytes_read == 6


def test_load_image_applies_exif_orientation_once_and_preserves_displayed_pixels():
    source = Image.new("RGB", (400, 300), "blue")
    for y in range(300):
        for x in range(80):
            source.putpixel((x, y), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # rotate 90 degrees clockwise for display
    raw = io.BytesIO()
    source.save(raw, format="JPEG", exif=exif, quality=100)

    decoded = load_image(raw.getvalue())
    assert decoded.size == (300, 400)
    assert decoded.getpixel((250, 40))[0] > decoded.getpixel((250, 40))[2]
    # The returned image no longer carries an orientation instruction to apply again.
    assert decoded.getexif().get(274) is None
