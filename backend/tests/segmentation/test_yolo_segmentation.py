from unittest.mock import Mock, patch

import pytest

from segmentation.architectures.yolo_segmentation import (
    build_yolo_segmentation,
    predict_lesion_segmentation,
)


def test_yolo_model_creation():
    with patch(
        "segmentation.architectures.yolo_segmentation.YOLO"
    ) as mock_yolo:
        build_yolo_segmentation("yolo11n-seg.yaml")

        mock_yolo.assert_called_once_with("yolo11n-seg.yaml")


def test_yolo_uses_cpu_by_default():
    with patch(
        "segmentation.architectures.yolo_segmentation.YOLO"
    ) as mock_yolo:
        build_yolo_segmentation("yolo11n-seg.yaml")

        mock_yolo.assert_called_once_with("yolo11n-seg.yaml")


def test_yolo_rejects_empty_model_path():
    with pytest.raises(ValueError):
        build_yolo_segmentation("")


def test_yolo_rejects_invalid_device():
    with pytest.raises(ValueError):
        build_yolo_segmentation("yolo11n-seg.yaml", device="tpu")


def test_yolo_prediction_calls_model():
    mock_model = Mock()
    expected_results = [Mock()]
    mock_model.predict.return_value = expected_results

    results = predict_lesion_segmentation(
        model=mock_model,
        image="sample_skin_image.jpg",
        confidence=0.5,
        device="cpu",
    )

    assert results == expected_results
    mock_model.predict.assert_called_once_with(
        source="sample_skin_image.jpg",
        conf=0.5,
        device="cpu",
        verbose=False,
    )


def test_yolo_prediction_rejects_missing_model():
    with pytest.raises(ValueError):
        predict_lesion_segmentation(
            model=None,
            image="sample_skin_image.jpg",
        )


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_yolo_prediction_rejects_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        predict_lesion_segmentation(
            model=Mock(),
            image="sample_skin_image.jpg",
            confidence=confidence,
        )
