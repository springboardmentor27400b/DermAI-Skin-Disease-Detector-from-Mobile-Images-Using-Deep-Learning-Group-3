"""
Tests for DermAI Module 6 Phase 6.2.1:
Per-ROI Classification Engine and Helper Functions.
"""

from unittest.mock import MagicMock, patch
import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from predict import (
    DISEASE_METADATA,
    PREDICTION_DISCLAIMER,
    predict_roi_crop,
    classify_multiple_rois,
    load_model,
)


# =============================================================================
# Fixtures & Mock Utilities
# =============================================================================

@pytest.fixture(scope="module")
def shared_model_and_mapping():
    """Load the trained ResNet-18 model once for read-only test verification."""
    return load_model()


def make_synthetic_roi_crop(width: int = 64, height: int = 64, color=(160, 110, 90)) -> np.ndarray:
    """Create a synthetic 3-channel RGB uint8 ROI patch."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :] = color
    return arr


# =============================================================================
# 1. Individual ROI Crop Classification Tests (predict_roi_crop)
# =============================================================================

def test_predict_roi_crop_valid_numpy_rgb(shared_model_and_mapping):
    """Verify predict_roi_crop succeeds with a valid NumPy RGB array."""
    model, idx_to_class = shared_model_and_mapping
    crop_arr = make_synthetic_roi_crop(64, 64)

    result = predict_roi_crop(
        crop_arr,
        top_n=3,
        model=model,
        idx_to_class=idx_to_class,
    )

    assert result["classification_status"] == "success"
    assert result["predicted_class"] in {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    assert result["disease_name"] == DISEASE_METADATA[result["predicted_class"]]["name"]
    assert result["disease_category"] in {
        "Pre-Malignant",
        "Malignant Neoplasm",
        "Benign Melanocytic",
        "Benign Keratinocytic",
    }
    assert result["risk_level"] in {"high", "moderate", "low"}
    assert isinstance(result["confidence"], (int, float))
    assert 0.0 <= result["confidence"] <= 100.0
    assert result["error_message"] is None
    assert result["message"] == PREDICTION_DISCLAIMER


def test_predict_roi_crop_valid_pil_image(shared_model_and_mapping):
    """Verify predict_roi_crop succeeds with a valid PIL Image."""
    model, idx_to_class = shared_model_and_mapping
    pil_crop = Image.new("RGB", (72, 72), color=(180, 120, 100))

    result = predict_roi_crop(
        pil_crop,
        top_n=3,
        model=model,
        idx_to_class=idx_to_class,
    )

    assert result["classification_status"] == "success"
    assert "predicted_class" in result
    assert "probabilities" in result
    assert len(result["probabilities"]) == 6


def test_predict_roi_crop_six_class_output_validation(shared_model_and_mapping):
    """Verify six-class probabilities are finite, positive, and sum to approximately 100%."""
    model, idx_to_class = shared_model_and_mapping
    crop_arr = make_synthetic_roi_crop(50, 50)

    result = predict_roi_crop(
        crop_arr,
        top_n=3,
        model=model,
        idx_to_class=idx_to_class,
    )

    probs = result["probabilities"]
    assert set(probs.keys()) == {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    for code, val in probs.items():
        assert isinstance(val, (int, float))
        assert 0.0 <= val <= 100.0

    total_sum = sum(probs.values())
    assert abs(total_sum - 100.0) <= 0.05


def test_predict_roi_crop_top_n_values(shared_model_and_mapping):
    """Verify Top-N ranking handles bounds N=1, N=3, and N=6."""
    model, idx_to_class = shared_model_and_mapping
    crop_arr = make_synthetic_roi_crop(60, 60)

    # N = 1
    res_1 = predict_roi_crop(crop_arr, top_n=1, model=model, idx_to_class=idx_to_class)
    assert len(res_1["top_predictions"]) == 1
    assert res_1["top_predictions"][0]["rank"] == 1
    assert res_1["top_predictions"][0]["class_code"] == res_1["predicted_class"]

    # N = 3
    res_3 = predict_roi_crop(crop_arr, top_n=3, model=model, idx_to_class=idx_to_class)
    assert len(res_3["top_predictions"]) == 3
    assert [p["rank"] for p in res_3["top_predictions"]] == [1, 2, 3]

    # N = 6
    res_6 = predict_roi_crop(crop_arr, top_n=6, model=model, idx_to_class=idx_to_class)
    assert len(res_6["top_predictions"]) == 6
    probs = [p["probability"] for p in res_6["top_predictions"]]
    assert probs == sorted(probs, reverse=True)


def test_predict_roi_crop_risk_stratification_output(shared_model_and_mapping):
    """Verify risk stratification schema and categories on an individual ROI crop."""
    model, idx_to_class = shared_model_and_mapping
    crop_arr = make_synthetic_roi_crop(60, 60)

    result = predict_roi_crop(crop_arr, top_n=3, model=model, idx_to_class=idx_to_class)
    strat = result["risk_stratification"]

    assert strat["overall_risk_level"] in {"high", "moderate", "low"}
    assert "malignant" in strat["risk_distribution"]
    assert "pre_malignant" in strat["risk_distribution"]
    assert "benign" in strat["risk_distribution"]
    assert "clinical_risk_note" in strat
    assert "experimental engineering thresholds" in strat["clinical_risk_note"]


@pytest.mark.parametrize("invalid_crop", [
    None,
    np.array([], dtype=np.uint8),  # Empty array
    np.zeros((2,), dtype=np.uint8),  # 1D array
    np.zeros((2, 2, 3), dtype=np.uint8),  # Under 4x4 px
    Image.new("RGB", (2, 2)),  # Under 4x4 px PIL
    "not_an_image",
    12345,
])
def test_predict_roi_crop_invalid_inputs(invalid_crop, shared_model_and_mapping):
    """Verify invalid, empty, or degenerate crop inputs raise ValueError or TypeError."""
    model, idx_to_class = shared_model_and_mapping
    with pytest.raises((ValueError, TypeError)):
        predict_roi_crop(invalid_crop, top_n=3, model=model, idx_to_class=idx_to_class)


# =============================================================================
# 2. Multi-ROI Classification Orchestration Tests (classify_multiple_rois)
# =============================================================================

def test_classify_multiple_rois_multiple_successful(shared_model_and_mapping):
    """Verify classify_multiple_rois classifies multiple candidates independently."""
    model, idx_to_class = shared_model_and_mapping

    crop1 = make_synthetic_roi_crop(50, 50, color=(170, 110, 80))
    crop2 = make_synthetic_roi_crop(60, 60, color=(140, 90, 70))

    multi_input = {
        "status": "success",
        "total_lesions": 2,
        "successful_extractions": 2,
        "failed_extractions": 0,
        "original_dimensions": {"width": 800, "height": 600},
        "rois": [
            {
                "lesion_id": "candidate_1",
                "index": 1,
                "is_primary": True,
                "status": "success",
                "lesion_bounding_box": {"x": 100, "y": 100, "width": 50, "height": 50},
                "roi_bounding_box": {"x": 95, "y": 95, "width": 60, "height": 60},
                "roi_dimensions": {"width": 60, "height": 60},
                "padding": {"padding_ratio": 0.10},
                "roi_crop_array": crop1,
                "roi_mask_array": np.ones((60, 60), dtype=np.uint8) * 255,
                "roi_image_base64": "dummy_b64_1",
                "roi_mask_base64": "dummy_b64_mask_1",
                "morphometrics": {"status": "success"},
                "error_message": None,
            },
            {
                "lesion_id": "candidate_2",
                "index": 2,
                "is_primary": False,
                "status": "success",
                "lesion_bounding_box": {"x": 300, "y": 200, "width": 60, "height": 60},
                "roi_bounding_box": {"x": 290, "y": 190, "width": 70, "height": 70},
                "roi_dimensions": {"width": 70, "height": 70},
                "padding": {"padding_ratio": 0.10},
                "roi_crop_array": crop2,
                "roi_mask_array": np.ones((70, 70), dtype=np.uint8) * 255,
                "roi_image_base64": "dummy_b64_2",
                "roi_mask_base64": "dummy_b64_mask_2",
                "morphometrics": {"status": "success"},
                "error_message": None,
            },
        ],
    }

    result = classify_multiple_rois(
        multi_input,
        top_n=3,
        model=model,
        idx_to_class=idx_to_class,
    )

    assert result["status"] == "success"
    assert result["total_detected"] == 2
    assert result["successful_classifications"] == 2
    assert result["failed_classifications"] == 0
    assert result["skipped_classifications"] == 0
    assert len(result["rois"]) == 2

    # Candidate 1 checks
    c1 = result["rois"][0]
    assert c1["lesion_id"] == "candidate_1"
    assert c1["index"] == 1
    assert c1["is_primary"] is True
    assert c1["extraction_status"] == "success"
    assert c1["classification_status"] == "success"
    assert c1["predicted_class"] in {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    assert c1["prediction"] is not None
    assert len(c1["top_predictions"]) == 3

    # Candidate 2 checks
    c2 = result["rois"][1]
    assert c2["lesion_id"] == "candidate_2"
    assert c2["index"] == 2
    assert c2["is_primary"] is False
    assert c2["extraction_status"] == "success"
    assert c2["classification_status"] == "success"
    assert c2["predicted_class"] in {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    assert c2["prediction"] is not None


def test_classify_multiple_rois_failed_extraction_is_skipped(shared_model_and_mapping):
    """Verify failed extractions are strictly skipped without calling the classifier."""
    model, idx_to_class = shared_model_and_mapping
    crop1 = make_synthetic_roi_crop(50, 50)

    multi_input = {
        "status": "partial_success",
        "total_lesions": 2,
        "successful_extractions": 1,
        "failed_extractions": 1,
        "rois": [
            {
                "lesion_id": "candidate_1",
                "index": 1,
                "is_primary": True,
                "status": "success",
                "roi_crop_array": crop1,
                "error_message": None,
            },
            {
                "lesion_id": "candidate_2",
                "index": 2,
                "is_primary": False,
                "status": "failed",
                "roi_crop_array": None,
                "error_message": "Candidate bounding box is out of bounds.",
            },
        ],
    }

    result = classify_multiple_rois(
        multi_input,
        top_n=3,
        model=model,
        idx_to_class=idx_to_class,
    )

    assert result["status"] == "partial_success"
    assert result["total_detected"] == 2
    assert result["successful_classifications"] == 1
    assert result["skipped_classifications"] == 1
    assert result["failed_classifications"] == 0

    c1 = result["rois"][0]
    assert c1["lesion_id"] == "candidate_1"
    assert c1["classification_status"] == "success"
    assert c1["predicted_class"] is not None

    c2 = result["rois"][1]
    assert c2["lesion_id"] == "candidate_2"
    assert c2["extraction_status"] == "failed"
    assert c2["classification_status"] == "skipped"
    assert c2["prediction"] is None
    assert c2["predicted_class"] is None
    assert c2["classification_error"] == "Extraction failed; classification skipped."


def test_classify_multiple_rois_error_isolation(shared_model_and_mapping):
    """Verify an error in one ROI's classification does not abort other valid candidates."""
    model, idx_to_class = shared_model_and_mapping

    crop1 = make_synthetic_roi_crop(50, 50)
    crop3 = make_synthetic_roi_crop(55, 55)

    multi_input = [
        {"lesion_id": "c1", "index": 1, "status": "success", "roi_crop_array": crop1},
        # c2 has status success but an invalid degenerate crop that will fail validation
        {"lesion_id": "c2", "index": 2, "status": "success", "roi_crop_array": np.zeros((2, 2, 3), dtype=np.uint8)},
        {"lesion_id": "c3", "index": 3, "status": "success", "roi_crop_array": crop3},
    ]

    result = classify_multiple_rois(
        multi_input,
        top_n=3,
        model=model,
        idx_to_class=idx_to_class,
    )

    assert result["status"] == "partial_success"
    assert result["successful_classifications"] == 2
    assert result["failed_classifications"] == 1

    # c1 succeeded
    assert result["rois"][0]["lesion_id"] == "c1"
    assert result["rois"][0]["classification_status"] == "success"

    # c2 failed safely
    assert result["rois"][1]["lesion_id"] == "c2"
    assert result["rois"][1]["classification_status"] == "failed"
    assert result["rois"][1]["prediction"] is None
    assert "Classification inference failed" in result["rois"][1]["classification_error"]

    # c3 succeeded
    assert result["rois"][2]["lesion_id"] == "c3"
    assert result["rois"][2]["classification_status"] == "success"


def test_classify_multiple_rois_zero_candidates_zero_forward_passes():
    """Verify zero candidates cause zero model forward passes and zero model reloads."""
    with patch("predict.load_model") as mock_load:
        result = classify_multiple_rois({"status": "no_candidates", "rois": []})

        assert result["status"] == "no_candidates"
        assert result["total_detected"] == 0
        assert result["rois"] == []
        mock_load.assert_not_called()


def test_classify_multiple_rois_all_failed_zero_forward_passes():
    """Verify that when all extractions failed, zero model forward passes are executed."""
    all_failed_input = {
        "status": "failed",
        "total_lesions": 2,
        "rois": [
            {"lesion_id": "c1", "status": "failed", "roi_crop_array": None},
            {"lesion_id": "c2", "status": "failed", "roi_crop_array": None},
        ],
    }

    with patch("predict.load_model") as mock_load:
        result = classify_multiple_rois(all_failed_input)

        assert result["status"] == "failed"
        assert result["successful_classifications"] == 0
        assert result["skipped_classifications"] == 2
        mock_load.assert_not_called()


def test_classify_multiple_rois_model_reuse_single_load():
    """Verify that model is loaded exactly once when multiple eligible candidates are processed."""
    crop1 = make_synthetic_roi_crop(50, 50)
    crop2 = make_synthetic_roi_crop(50, 50)
    crop3 = make_synthetic_roi_crop(50, 50)

    multi_input = [
        {"lesion_id": "c1", "status": "success", "roi_crop_array": crop1},
        {"lesion_id": "c2", "status": "success", "roi_crop_array": crop2},
        {"lesion_id": "c3", "status": "success", "roi_crop_array": crop3},
    ]

    # Spy on load_model to count invocations when model=None is passed
    with patch("predict.load_model", wraps=load_model) as spy_load:
        result = classify_multiple_rois(multi_input)
        assert result["status"] == "success"
        assert result["successful_classifications"] == 3
        assert spy_load.call_count == 1  # Exactly 1 load for 3 candidates!


def test_classify_multiple_rois_composite_mask_preserved_not_classified(shared_model_and_mapping):
    """Verify composite mask is preserved in the response and not sent to the classifier."""
    model, idx_to_class = shared_model_and_mapping
    crop1 = make_synthetic_roi_crop(50, 50)
    mock_composite = np.ones((100, 100), dtype=np.uint8) * 255

    multi_input = {
        "status": "success",
        "composite_mask": mock_composite,
        "composite_mask_base64": "data:image/png;base64,mock_comp",
        "rois": [
            {"lesion_id": "c1", "status": "success", "roi_crop_array": crop1},
        ],
    }

    result = classify_multiple_rois(multi_input, model=model, idx_to_class=idx_to_class)
    assert result["composite_mask"] is mock_composite
    assert result["composite_mask_base64"] == "data:image/png;base64,mock_comp"
    assert result["rois"][0]["lesion_id"] == "c1"

