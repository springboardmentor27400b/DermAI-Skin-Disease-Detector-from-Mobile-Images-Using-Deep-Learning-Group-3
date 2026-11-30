import pytest

from segmentation.architectures.mask_rcnn import build_mask_rcnn


def test_model_creation():
    model = build_mask_rcnn()
    assert model is not None


def test_detection_class_count():
    model = build_mask_rcnn()
    assert model.roi_heads.box_predictor.cls_score.out_features == 2


def test_mask_class_count():
    model = build_mask_rcnn()
    assert model.roi_heads.mask_predictor.mask_fcn_logits.out_channels == 2


def test_rejects_invalid_class_count():
    with pytest.raises(ValueError):
        build_mask_rcnn(num_classes=1)


def test_rejects_invalid_image_sizes():
    with pytest.raises(ValueError):
        build_mask_rcnn(min_size=512, max_size=256)
