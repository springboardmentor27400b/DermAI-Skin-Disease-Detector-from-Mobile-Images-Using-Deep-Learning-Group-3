import cv2
import numpy as np
import pytest

from image_preprocessing import (
    extract_lesion_roi,
    remove_hair_artifacts,
)


def make_test_image():
    image = np.full((200, 200, 3), 220, dtype=np.uint8)
    cv2.circle(image, (100, 100), 35, (100, 65, 55), -1)
    return image


def test_hair_reduction_preserves_shape_and_type():
    image = make_test_image()
    original = image.copy()

    result = remove_hair_artifacts(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.array_equal(image, original)


def test_hair_reduction_handles_uniform_image():
    image = np.full((100, 100, 3), 180, dtype=np.uint8)

    result = remove_hair_artifacts(image)

    assert np.array_equal(result, image)


def test_hair_reduction_rejects_invalid_image():
    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        remove_hair_artifacts(image)


def test_roi_detects_central_candidate_region():
    image = make_test_image()
    original = image.copy()

    result = extract_lesion_roi(image)

    assert result["detected"] is True
    assert result["image"].ndim == 3
    assert result["image"].shape[2] == 3
    assert result["mask"].shape == image.shape[:2]

    x1, y1, x2, y2 = result["bbox"]
    assert 0 <= x1 < x2 <= image.shape[1]
    assert 0 <= y1 < y2 <= image.shape[0]
    assert result["image"].shape[0] == y2 - y1
    assert result["image"].shape[1] == x2 - x1

    assert np.array_equal(image, original)


def test_roi_falls_back_for_uniform_image():
    image = np.full((100, 100, 3), 180, dtype=np.uint8)

    result = extract_lesion_roi(image)

    assert result["detected"] is False
    assert result["bbox"] == (0, 0, 100, 100)
    assert result["image"].shape == image.shape
    assert np.count_nonzero(result["mask"]) == 0


def test_roi_rejects_invalid_padding():
    image = make_test_image()

    with pytest.raises(ValueError):
        extract_lesion_roi(image, padding=0.8)
