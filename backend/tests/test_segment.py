import numpy as np
import pytest

from app.services.segment import _candidate_instances, describe, mask_metrics


def test_connected_candidate_regions_are_reported_without_validation_claim():
    mask = np.zeros((32, 32), dtype=bool)
    mask[3:9, 4:10] = True
    mask[18:26, 20:29] = True
    mask[14, 14] = True  # isolated speck is below the component size threshold

    components = _candidate_instances(mask, min_pixels=8)
    result = {
        "mask": mask, "bbox": (0.1, 0.1, 0.9, 0.9), "area": float(mask.mean()),
        "border": 0.0, "usable": True, "method": "border-color-distance-otsu",
    }
    details = describe(result)

    assert len(components) == 2
    assert details["candidate_region_count"] == 2
    assert details["multiple_lesion_detection"] is True
    assert details["multiple_lesion_detection_validated"] is False
    assert details["use_for_classification"] is False


def test_mask_metrics_report_perfect_overlap():
    truth = np.zeros((20, 20), dtype=bool)
    truth[5:15, 5:15] = True

    metrics = mask_metrics(truth, truth)

    for name in ("pixel_accuracy", "pixel_precision", "pixel_recall", "pixel_specificity",
                 "dice", "iou", "boundary_precision", "boundary_recall", "boundary_f1"):
        assert metrics[name] == pytest.approx(1.0)
    assert metrics["true_positive_pixels"] == 100
    assert metrics["false_positive_pixels"] == 0
    assert metrics["false_negative_pixels"] == 0


def test_mask_metrics_reject_mismatched_shapes_and_tolerance():
    mask = np.zeros((8, 8), dtype=bool)
    with pytest.raises(ValueError, match="same shape"):
        mask_metrics(mask, np.zeros((7, 8), dtype=bool))
    with pytest.raises(ValueError, match="non-negative integer"):
        mask_metrics(mask, mask, boundary_tolerance=-1)


def test_roi_classifier_requires_matching_trained_segmentation_input():
    from fastapi import HTTPException
    from app.routers.analysis import require_matching_roi_model_input

    require_matching_roi_model_input("full_frame", {"method": "border-color-distance-otsu"})
    require_matching_roi_model_input("roi", {"method": "trained-unet"})
    with pytest.raises(HTTPException) as error:
        require_matching_roi_model_input("roi", {"method": "user-drawn-rectangle"})
    assert error.value.status_code == 503
