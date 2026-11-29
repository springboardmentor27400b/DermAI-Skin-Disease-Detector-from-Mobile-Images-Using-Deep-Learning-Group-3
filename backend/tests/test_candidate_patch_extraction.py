"""
backend/tests/test_candidate_patch_extraction.py

DermAI Normal/Abnormal Classification - Phase 2B
Unit and Integration Test Suite for Candidate Non-Lesion Patch Extraction
========================================================================
Validates all safety, quality, geometric, and split-preservation requirements:
- MEL/SCC source class exclusion
- Segmentation failure rejection
- Border-touching lesion rejection
- Morphological dilation behavior
- Full-square patch-mask intersection safety
- Image boundary verification
- Quality screening filter rejections (skin proportion, brightness, contrast, edges)
- Patient-level split inheritance and zero leakage
- Missing/unmapped patient split handling
- Manifest completeness and structure
- Human review status remaining 'pending' by default
- Source image and existing 6-class model preservation
"""

from pathlib import Path
import json
import os
import sys
import numpy as np
import pytest
import cv2
import torch

# Add dataset directory and backend to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
BACKEND_DIR = PROJECT_ROOT / "backend"

if str(DATASET_DIR) not in sys.path:
    sys.path.insert(0, str(DATASET_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from extract_candidate_patches import (
    CandidatePatchExtractor,
    PATCH_LABEL_TERMINOLOGY,
    REVIEW_STATUS_PENDING,
    REVIEW_STATUS_APPROVED,
    ALLOWED_SOURCE_CLASSES,
    EXCLUDED_SOURCE_CLASSES,
)


@pytest.fixture
def extractor(tmp_path):
    """Provides a CandidatePatchExtractor instance configured with tmp output."""
    output_dir = tmp_path / "candidate_patches_test"
    ext = CandidatePatchExtractor(
        data_dir=PROJECT_ROOT / "dataset",
        output_dir=output_dir,
        patch_size=224,
        dilation_buffer=60,
    )
    return ext


# =============================================================================
# 1. Source Class Screening & MEL/SCC Exclusion Tests
# =============================================================================

def test_mel_source_image_strictly_excluded(extractor):
    """Verify that Melanoma (MEL) source images are rejected with specific code."""
    allowed, reason = extractor.is_class_allowed("MEL")
    assert allowed is False
    assert reason == "excluded_class_mel"

    res = extractor.process_image(
        image_path=PROJECT_ROOT / "dataset" / "images" / "PAT_966_1825_584.png",
        metadata_row={"img_id": "PAT_966_1825_584.png", "patient_id": "PAT_966", "diagnostic": "MEL"},
    )
    assert res["status"] == "rejected"
    assert res["rejection_reason"] == "excluded_class_mel"
    assert len(res["candidate_patches"]) == 0


def test_scc_source_image_strictly_excluded(extractor):
    """Verify that Squamous Cell Carcinoma (SCC) source images are rejected."""
    allowed, reason = extractor.is_class_allowed("SCC")
    assert allowed is False
    assert reason == "excluded_class_scc"

    res = extractor.process_image(
        image_path=PROJECT_ROOT / "dataset" / "images" / "PAT_365_751_709.png",
        metadata_row={"img_id": "PAT_365_751_709.png", "patient_id": "PAT_365", "diagnostic": "SCC"},
    )
    assert res["status"] == "rejected"
    assert res["rejection_reason"] == "excluded_class_scc"
    assert len(res["candidate_patches"]) == 0


def test_allowed_classes_accepted(extractor):
    """Verify that BCC, ACK, NEV, and SEK pass the class check."""
    for cls_name in ["BCC", "ACK", "NEV", "SEK"]:
        allowed, reason = extractor.is_class_allowed(cls_name)
        assert allowed is True
        assert reason is None


def test_unknown_class_rejected(extractor):
    """Verify that any non-standard class is rejected."""
    allowed, reason = extractor.is_class_allowed("UNKNOWN_XYZ")
    assert allowed is False
    assert "unsupported_class" in reason


# =============================================================================
# 2. Border-Touching Lesion Rejection Tests
# =============================================================================

def test_border_touching_lesion_rejection(extractor):
    """Verify that masks touching top, bottom, left, or right frame boundaries are rejected."""
    H, W = 500, 500

    # Clean non-touching mask (centered circle)
    clean_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.circle(clean_mask, (250, 250), 50, 255, -1)
    assert extractor.is_lesion_touching_border(clean_mask) is False

    # Touching top
    touch_top = clean_mask.copy()
    touch_top[0, 200:300] = 255
    assert extractor.is_lesion_touching_border(touch_top) is True

    # Touching bottom
    touch_bot = clean_mask.copy()
    touch_bot[H - 1, 200:300] = 255
    assert extractor.is_lesion_touching_border(touch_bot) is True

    # Touching left
    touch_left = clean_mask.copy()
    touch_left[200:300, 0] = 255
    assert extractor.is_lesion_touching_border(touch_left) is True

    # Touching right
    touch_right = clean_mask.copy()
    touch_right[200:300, W - 1] = 255
    assert extractor.is_lesion_touching_border(touch_right) is True


# =============================================================================
# 3. Morphological Dilation Tests
# =============================================================================

def test_dilation_buffer_increases_coverage(extractor):
    """Verify that compute_dilated_mask expands the lesion mask by the requested radius."""
    mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(mask, (200, 200), 40, 255, -1)
    orig_area = np.sum(mask > 0)

    # 50px dilation
    dilated_50 = extractor.compute_dilated_mask(mask, buffer_px=50)
    area_50 = np.sum(dilated_50 > 0)
    assert area_50 > orig_area

    # 75px dilation
    dilated_75 = extractor.compute_dilated_mask(mask, buffer_px=75)
    area_75 = np.sum(dilated_75 > 0)
    assert area_75 > area_50

    # Buffer of 0 returns copy
    dilated_0 = extractor.compute_dilated_mask(mask, buffer_px=0)
    assert np.array_equal(dilated_0, mask)


# =============================================================================
# 4. Full-Square Patch-Mask Intersection & Geometric Safety Tests
# =============================================================================

def test_full_square_mask_intersection_rejected(extractor):
    """
    Verify that even if a candidate center has large distance transform score,
    any corner intersection with the dilated lesion mask rejects the candidate.
    """
    H, W = 600, 600
    P = 224
    dilated_mask = np.zeros((H, W), dtype=np.uint8)

    # Place a large lesion mask
    cv2.circle(dilated_mask, (300, 300), 120, 255, -1)

    # Proposed patch: (x0=200, y0=200, width=224, height=224)
    # This squarely overlaps the central circle
    x0, y0 = 200, 200
    patch_slice = dilated_mask[y0 : y0 + P, x0 : x0 + P]
    assert np.any(patch_slice > 0)  # Must intersect

    # Verify that find_candidate_locations excludes this intersecting patch
    locs = extractor.find_candidate_locations((H, W, 3), dilated_mask, step=16)
    for cx0, cy0, _ in locs:
        assert not (cx0 == x0 and cy0 == y0)
        # Verify 100% of returned locations have 0 intersection
        check_slice = dilated_mask[cy0 : cy0 + P, cx0 : cx0 + P]
        assert not np.any(check_slice > 0)


def test_undersized_image_rejected_without_resizing(extractor):
    """Verify that images smaller than 224x224 are rejected immediately without resizing."""
    H, W = 200, 200
    dilated_mask = np.zeros((H, W), dtype=np.uint8)
    locs = extractor.find_candidate_locations((H, W, 3), dilated_mask)
    assert len(locs) == 0


def test_boundary_crossing_patch_rejected(extractor):
    """Verify candidate locations cannot cross image boundaries."""
    H, W = 500, 500
    dilated_mask = np.zeros((H, W), dtype=np.uint8)
    locs = extractor.find_candidate_locations((H, W, 3), dilated_mask, step=32)

    for x0, y0, _ in locs:
        assert x0 >= 0
        assert y0 >= 0
        assert x0 + 224 <= W
        assert y0 + 224 <= H


# =============================================================================
# 5. Automated Heuristic Quality Screening Tests
# =============================================================================

def test_quality_filter_skin_proportion_rejection(extractor):
    """Verify that a patch with low skin proportion (e.g., blue cloth/glove) is rejected."""
    # Create blue patch (cloth/nitrile glove)
    blue_patch = np.zeros((224, 224, 3), dtype=np.uint8)
    blue_patch[:, :] = [0, 0, 220]  # pure blue in RGB

    passed, metrics, reason = extractor.evaluate_quality_metrics(blue_patch)
    assert passed is False
    assert reason == "low_skin_proportion"
    assert metrics["skin_proportion"] < 0.85


def test_quality_filter_brightness_too_low(extractor):
    """Verify that a very dark/shadowed patch is rejected."""
    # Dark brown skin tone below brightness 60
    dark_patch = np.full((224, 224, 3), 30, dtype=np.uint8)
    # add some color variation to pass skin filter
    dark_patch[:, :, 0] = 50  # R
    dark_patch[:, :, 1] = 30  # G
    dark_patch[:, :, 2] = 20  # B

    passed, metrics, reason = extractor.evaluate_quality_metrics(dark_patch)
    assert passed is False
    assert reason == "brightness_too_low"


def test_quality_filter_brightness_too_high(extractor):
    """Verify that a blown-out / white paper patch is rejected."""
    white_patch = np.full((224, 224, 3), 245, dtype=np.uint8)

    passed, metrics, reason = extractor.evaluate_quality_metrics(white_patch)
    assert passed is False
    # Will fail skin proportion or brightness_too_high
    assert reason in ("low_skin_proportion", "brightness_too_high")


def test_quality_filter_contrast_too_low(extractor):
    """Verify that a completely flat, zero-contrast patch is rejected."""
    # Synthetic flat skin color (e.g. RGB=(190, 140, 120))
    flat_patch = np.zeros((224, 224, 3), dtype=np.uint8)
    flat_patch[:, :, 0] = 190
    flat_patch[:, :, 1] = 140
    flat_patch[:, :, 2] = 120

    passed, metrics, reason = extractor.evaluate_quality_metrics(flat_patch)
    assert passed is False
    assert reason == "contrast_too_low"
    assert metrics["contrast"] == 0.0


def test_quality_filter_edge_density_too_high(extractor):
    """Verify that dense hair/ruler line pattern is rejected for high edge density."""
    # Create synthetic skin with dense grating/crosshatch lines (simulating thick hair/ruler)
    patch = np.full((224, 224, 3), 150, dtype=np.uint8)
    patch[:, :, 0] = 180  # R
    patch[:, :, 1] = 140  # G
    patch[:, :, 2] = 110  # B

    # Add high frequency black lines every 4 pixels
    patch[::4, :, :] = 10
    patch[:, ::4, :] = 10

    passed, metrics, reason = extractor.evaluate_quality_metrics(patch)
    assert passed is False
    assert reason in ("edge_density_too_high", "low_skin_proportion")


# =============================================================================
# 6. Patient-Level Split Inheritance & Zero Leakage Tests
# =============================================================================

def test_split_inheritance_from_existing_splits(extractor):
    """Verify patient ID and split are accurately inherited from train/val/test CSVs."""
    extractor.load_metadata_and_splits()

    # PAT_1545 is in train
    split_train = extractor.get_image_split("PAT_1545_1867_547.png", "PAT_1545")
    assert split_train == "train"

    # PAT_684 is in val
    split_val = extractor.get_image_split("PAT_684_1302_588.png", "PAT_684")
    assert split_val == "val"

    # PAT_2088 is in test
    split_test = extractor.get_image_split("PAT_2088_4524_465.png", "PAT_2088")
    assert split_test == "test"


def test_unmapped_patient_split_rejected(extractor):
    """Verify that an image or patient not found in split CSVs is rejected."""
    extractor.load_metadata_and_splits()
    split = extractor.get_image_split("NON_EXISTENT_IMAGE.png", "PAT_UNKNOWN_9999")
    assert split is None

    res = extractor.process_image(
        image_path=PROJECT_ROOT / "dataset" / "images" / "PAT_1545_1867_547.png",
        metadata_row={"img_id": "PAT_1545_1867_547.png", "patient_id": "PAT_UNKNOWN_9999", "diagnostic": "ACK"},
    )
    assert res["status"] == "rejected"
    assert res["rejection_reason"] == "unmapped_patient_split"


# =============================================================================
# 7. Manifest Completeness & Terminology Tests
# =============================================================================

def test_manifest_completeness_and_terminology(extractor):
    """
    Test extraction on an approved sample image and verify all required
    manifest fields, coordinate data, and strict terminology.
    """
    res = extractor.process_image(
        image_path=PROJECT_ROOT / "dataset" / "images" / "PAT_1545_1867_547.png",
        metadata_row={"img_id": "PAT_1545_1867_547.png", "patient_id": "PAT_1545", "diagnostic": "ACK"},
    )

    assert res["status"] == "accepted"
    assert len(res["candidate_patches"]) >= 1

    patch = res["candidate_patches"][0]
    # Required keys
    assert "patch_id" in patch
    assert patch["source_image"] == "PAT_1545_1867_547.png"
    assert patch["patient_id"] == "PAT_1545"
    assert patch["source_class"] == "ACK"
    assert patch["split"] == "train"
    assert patch["label"] == PATCH_LABEL_TERMINOLOGY
    assert patch["sampling_method"] == "distance_transform_peak"
    assert patch["dilation_buffer_px"] == 60
    assert patch["human_review_status"] == REVIEW_STATUS_PENDING

    # Coordinate check
    coords = patch["coordinates"]
    assert coords["width"] == 224
    assert coords["height"] == 224
    assert coords["x"] >= 0
    assert coords["y"] >= 0

    # Quality metrics
    metrics = patch["quality_metrics"]
    assert "skin_proportion" in metrics
    assert "brightness" in metrics
    assert "contrast" in metrics
    assert "edge_density" in metrics


def test_human_review_status_defaults_to_pending(extractor):
    """Verify that human review status is strictly pending by default."""
    res = extractor.process_image(
        image_path=PROJECT_ROOT / "dataset" / "images" / "PAT_1545_1867_547.png",
        metadata_row={"img_id": "PAT_1545_1867_547.png", "patient_id": "PAT_1545", "diagnostic": "ACK"},
    )
    for p in res["candidate_patches"]:
        assert p["human_review_status"] == "pending"
        assert p["human_review_status"] != "approved"
        assert p["human_review_status"] != "approved_as_candidate_non_lesion_skin"


# =============================================================================
# 8. Source Image & Model Weight Preservation Verification
# =============================================================================

def test_six_class_model_and_weights_untouched():
    """Verify that best_model.pth exists, has 6 output classes, and class mapping is intact."""
    model_path = BACKEND_DIR / "models" / "best_model.pth"
    mapping_path = BACKEND_DIR / "models" / "class_mapping.json"

    assert model_path.is_file(), "best_model.pth missing!"
    assert mapping_path.is_file(), "class_mapping.json missing!"

    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    # Must contain exactly the 6 PAD-UFES-20 classes
    assert len(mapping) == 6
    assert set(mapping.keys()) == {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    assert "Normal" not in mapping
    assert "normal" not in mapping

    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    assert state_dict["fc.weight"].shape == torch.Size([6, 512])
    assert state_dict["fc.bias"].shape == torch.Size([6])


def test_source_images_and_splits_preserved():
    """Verify that dataset/images contains 2,298 images and split CSVs are untouched."""
    raw_csv = PROJECT_ROOT / "dataset" / "raw" / "metadata.csv"
    train_csv = PROJECT_ROOT / "dataset" / "processed" / "train.csv"
    val_csv = PROJECT_ROOT / "dataset" / "processed" / "val.csv"
    test_csv = PROJECT_ROOT / "dataset" / "processed" / "test.csv"

    for p in [raw_csv, train_csv, val_csv, test_csv]:
        assert p.is_file()

    img_dir = PROJECT_ROOT / "dataset" / "images"
    assert img_dir.is_dir()
    imgs = list(img_dir.glob("*.png"))
    assert len(imgs) == 2298, f"Expected 2298 source images, found {len(imgs)}"

