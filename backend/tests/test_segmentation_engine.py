from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from app.core.lesion_localization import segment_canonical_image


def _skin_image(lesions=()):
    pixels = np.full((256, 256, 3), 255, dtype=np.uint8)
    pixels[30:226, 30:226] = (180, 130, 110)
    for x, y, width, height, color in lesions:
        pixels[y:y + height, x:x + width] = color
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def test_skin_region_excludes_white_background_and_returns_binary_mask():
    result = segment_canonical_image(_skin_image())
    mask = Image.open(BytesIO(result["skin_region"]["mask_png"]))
    mask_values = set(np.unique(np.asarray(mask)).tolist())

    assert result["skin_region"]["status"] == "heuristic_skin_color_proposal"
    assert 0 < result["skin_region"]["coverage_ratio"] < 0.9
    assert mask.mode == "L"
    assert mask.size == (256, 256)
    assert mask_values <= {0, 255}
    assert np.asarray(mask)[0, 0] == 0
    assert np.asarray(mask)[100, 100] == 255


def test_multiple_candidates_have_separate_binary_masks_and_bounded_rois():
    source = _skin_image([
        (75, 75, 30, 30, (90, 50, 35)),
        (155, 150, 30, 30, (100, 55, 40)),
    ])
    original_bytes = source
    result = segment_canonical_image(source)

    assert source == original_bytes
    assert result["candidate_count"] == 2
    assert result["status"] == "candidates_found"
    expected_centers = [(90, 90), (170, 165)]
    actual_boxes = [candidate["bounding_box"] for candidate in result["candidates"]]
    for center_x, center_y in expected_centers:
        assert any(
            box["x"] <= center_x < box["x"] + box["width"]
            and box["y"] <= center_y < box["y"] + box["height"]
            for box in actual_boxes
        )

    for candidate in result["candidates"]:
        mask = Image.open(BytesIO(candidate["mask_png"]))
        assert mask.mode == "L"
        assert mask.size == (256, 256)
        assert set(np.unique(np.asarray(mask)).tolist()) <= {0, 255}
        box = candidate["bounding_box"]
        roi = candidate["roi_coordinates"]
        assert 0 <= box["x"] < 256 and 0 <= box["y"] < 256
        assert box["x"] + box["width"] <= 256
        assert box["y"] + box["height"] <= 256
        assert 0 <= roi["x"] <= box["x"]
        assert 0 <= roi["y"] <= box["y"]
        assert roi["x"] + roi["width"] >= box["x"] + box["width"]
        assert roi["y"] + roi["height"] >= box["y"] + box["height"]
        assert roi["x"] + roi["width"] <= 256
        assert roi["y"] + roi["height"] <= 256
        with Image.open(BytesIO(candidate["roi_png"])) as roi_image:
            assert roi_image.size == (roi["width"], roi["height"])


def test_uniform_skin_image_returns_no_lesion_candidates():
    result = segment_canonical_image(_skin_image())
    assert result["candidate_count"] == 0
    assert result["status"] == "no_candidates"


def test_non_skin_empty_scene_returns_no_candidates():
    image = Image.new("RGB", (80, 64), (35, 35, 35))
    buffer = BytesIO()
    image.save(buffer, format="PNG")

    result = segment_canonical_image(buffer.getvalue())
    assert result["skin_region"]["status"] == "no_skin_region_found_by_heuristic"
    assert result["candidate_count"] == 0


def test_near_full_frame_skin_color_is_flagged_as_ambiguous_not_full_skin():
    image = Image.new("RGB", (96, 80), (180, 130, 110))
    buffer = BytesIO()
    image.save(buffer, format="PNG")

    result = segment_canonical_image(buffer.getvalue())
    mask = np.asarray(Image.open(BytesIO(result["skin_region"]["mask_png"])))

    assert result["skin_region"]["status"] == "ambiguous_near_full_frame_color"
    assert not mask.any()
    assert result["candidate_count"] == 0


def test_external_binary_mask_supports_multiple_regions_without_heuristic_confidence():
    source = _skin_image()
    model_mask = np.zeros((256, 256), dtype=bool)
    model_mask[50:80, 55:85] = True
    model_mask[180:210, 170:205] = True

    result = segment_canonical_image(source, model_mask=model_mask)

    assert result["method"] == "external_unet_binary_mask"
    assert result["candidate_count"] == 2
    assert all(candidate["mask_quality"]["calibrated_confidence"] is None for candidate in result["candidates"])


def test_corrupt_image_is_rejected():
    with pytest.raises(ValueError, match="Invalid or unreadable image"):
        segment_canonical_image(b"not-an-image")
