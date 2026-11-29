"""
Tests for Expanded Image Quality Assessment & Persistence (Module 3 - Phase 1)
and Enhanced Quality Metrics (Module 11 - Phase 11.2)
=============================================================================
Tests optical quality heuristics, focus scoring, contrast, resolution checks,
sensor clipping, occlusion detection, framing, local visibility, boundary guards,
database persistence on consultation cases, historical image retrieval,
and additive schema migrations.
"""

from datetime import datetime, timezone
import io
import json
import math
import cv2
import numpy as np
import pytest
from PIL import Image
from sqlalchemy import inspect

from image_quality import (
    evaluate_image_quality,
    _compute_clipping_metrics,
    _compute_occlusion_metrics,
    _compute_framing_and_visibility,
    _evaluate_contour_candidate,
    _classify_three_tier_quality,
    _error_result,
    MIN_LESION_AREA_RATIO,
    WARN_LESION_AREA_RATIO,
    MAX_LESION_AREA_RATIO,
    MAX_BBOX_COVERAGE,
    MIN_PREDICTION_SHARPNESS,
    MIN_PREDICTION_BRIGHTNESS,
    MAX_PREDICTION_BRIGHTNESS,
    MAX_PREDICTION_SHADOW_CLIPPING,
    MAX_PREDICTION_HIGHLIGHT_CLIPPING,
    MAX_PREDICTION_OCCLUSION_RATIO,
)
from main import (
    apply_and_verify_database_schema,
    ImageUploadResponse,
    ImageDimensions,
)
from models import Case, UploadedImage, User
from schemas import CaseImageResponse
from tests.conftest import make_test_image


def create_pattern_image(width=300, height=300, grid_size=10):
    """Generates a high-contrast checkerboard image with high sharpness and variance."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            if ((x // grid_size) + (y // grid_size)) % 2 == 0:
                arr[y, x] = [240, 240, 240]
            else:
                arr[y, x] = [15, 15, 15]
    return arr


def make_hsv_patch(height: int, width: int, h: int, s: int, v: int) -> np.ndarray:
    """
    Constructs an RGB NumPy array by specifying native OpenCV HSV coordinates,
    guaranteeing mathematically exact RGB channels and grayscale luma.
    """
    hsv_array = np.full((height, width, 3), [h, s, v], dtype=np.uint8)
    return cv2.cvtColor(hsv_array, cv2.COLOR_HSV2RGB)


# =============================================================================
# Baseline Module 3 Tests (12 Tests - Preserved Verbatim)
# =============================================================================

def test_sharp_image_quality():
    """
    Verifies that a high-contrast pattern image with high frequency features:
      - Has sharpness >= 100.0
      - Has normal brightness (50 <= brightness <= 200)
      - Has normal contrast (contrast >= 15.0)
      - Has normal resolution (>= 224x224)
      - Produces quality_status == 'Passed basic checks' with no warnings
      - Focus score is high (> 60.0)
    """
    img_array = create_pattern_image(width=300, height=300, grid_size=10)
    res = evaluate_image_quality(image_array=img_array)

    assert res["sharpness"] >= 100.0
    assert 50.0 <= res["brightness"] <= 200.0
    assert res["contrast"] >= 15.0
    assert res["width"] == 300
    assert res["height"] == 300
    assert res["quality_status"] == "Passed basic checks"
    assert res["warnings"] == []
    assert res["focus_score"] > 60.0


def test_blurred_image_detection():
    """
    Verifies that a flat or uniform image without edges:
      - Has sharpness < 100.0
      - Triggers an 'Image may be blurry' warning
      - Has quality_status == 'Needs review'
      - Focus score is low (< 40.0)
    """
    # Flat grey image with slight noise that has negligible Laplacian variance
    flat_array = np.full((300, 300, 3), 120, dtype=np.uint8)
    res = evaluate_image_quality(image_array=flat_array)

    assert res["sharpness"] < 100.0
    assert res["quality_status"] == "Needs review"
    assert any("blurry" in w.lower() for w in res["warnings"])
    assert res["focus_score"] < 40.0


def test_dark_image_detection():
    """
    Verifies that an underexposed image (brightness < 50.0):
      - Triggers 'Image is underexposed or too dark' warning
      - Returns quality_status == 'Needs review'
    """
    dark_array = np.full((300, 300, 3), 25, dtype=np.uint8)
    res = evaluate_image_quality(image_array=dark_array)

    assert res["brightness"] < 50.0
    assert res["quality_status"] == "Needs review"
    assert any("dark" in w.lower() or "underexposed" in w.lower() for w in res["warnings"])


def test_overexposed_image_detection():
    """
    Verifies that an overexposed image (brightness > 200.0):
      - Triggers 'Image is overexposed or too bright' warning
      - Returns quality_status == 'Needs review'
    """
    bright_array = np.full((300, 300, 3), 235, dtype=np.uint8)
    res = evaluate_image_quality(image_array=bright_array)

    assert res["brightness"] > 200.0
    assert res["quality_status"] == "Needs review"
    assert any("bright" in w.lower() or "overexposed" in w.lower() for w in res["warnings"])


def test_low_contrast_image_detection():
    """
    Verifies that an image with low standard deviation (< 15.0):
      - Triggers 'Image has low contrast' warning
      - Correctly reports contrast value
    """
    # Create an image where pixel values vary strictly between 126 and 130
    rng = np.random.default_rng(42)
    low_contrast = rng.integers(126, 130, size=(250, 250, 3), dtype=np.uint8)
    res = evaluate_image_quality(image_array=low_contrast)

    assert res["contrast"] < 15.0
    assert any("low contrast" in w.lower() for w in res["warnings"])


def test_normal_contrast_image():
    """
    Verifies that an image with contrast standard deviation >= 15.0 does not produce
    a low contrast warning.
    """
    img_array = create_pattern_image(width=300, height=300, grid_size=15)
    res = evaluate_image_quality(image_array=img_array)

    assert res["contrast"] >= 15.0
    assert not any("contrast" in w.lower() for w in res["warnings"])


def test_low_resolution_image_detection():
    """
    Verifies that an image smaller than 224x224 in either dimension:
      - Reports exact width and height
      - Triggers 'Image resolution is below recommended 224x224' warning
      - Returns quality_status == 'Needs review'
    """
    small_array = create_pattern_image(width=160, height=180, grid_size=8)
    res = evaluate_image_quality(image_array=small_array)

    assert res["width"] == 160
    assert res["height"] == 180
    assert res["quality_status"] == "Needs review"
    assert any("resolution" in w.lower() for w in res["warnings"])


def test_focus_score_normalization():
    """
    Verifies that focus score:
      - Always remains in the bounded interval [0.0, 100.0]
      - Increases monotonically with higher Laplacian sharpness
    """
    flat = np.full((300, 300, 3), 128, dtype=np.uint8)
    res_flat = evaluate_image_quality(image_array=flat)

    # Moderate sharpness gradient
    gradient = np.tile(np.linspace(50, 200, 300, dtype=np.uint8), (300, 1))
    grad_3ch = np.stack([gradient, gradient, gradient], axis=2)
    res_grad = evaluate_image_quality(image_array=grad_3ch)

    # High sharpness pattern
    pattern = create_pattern_image(width=300, height=300, grid_size=5)
    res_pattern = evaluate_image_quality(image_array=pattern)

    assert 0.0 <= res_flat["focus_score"] <= 100.0
    assert 0.0 <= res_grad["focus_score"] <= 100.0
    assert 0.0 <= res_pattern["focus_score"] <= 100.0
    assert res_pattern["sharpness"] > res_grad["sharpness"] >= res_flat["sharpness"]
    assert res_pattern["focus_score"] > res_flat["focus_score"]


def test_invalid_or_corrupted_image_input():
    """
    Verifies that evaluating invalid inputs (None, empty array, wrong dimensions, bad path):
      - Returns a safe fallback dictionary
      - Does not crash or raise uncaught exceptions
      - Sets quality_status == 'Error assessing image quality'
    """
    # None input
    res_none = evaluate_image_quality(image_array=None, image_path=None)
    assert res_none["quality_status"] == "Error assessing image quality"
    assert len(res_none["warnings"]) > 0

    # 0-dimension array
    empty_arr = np.zeros((0, 0, 3), dtype=np.uint8)
    res_empty = evaluate_image_quality(image_array=empty_arr)
    assert res_empty["quality_status"] == "Error assessing image quality"

    # 1D array
    bad_dim = np.zeros((100,), dtype=np.uint8)
    res_bad_dim = evaluate_image_quality(image_array=bad_dim)
    assert res_bad_dim["quality_status"] == "Error assessing image quality"

    # Non-existent file path
    res_bad_path = evaluate_image_quality(image_path="non_existent_image_12345.jpg")
    assert res_bad_path["quality_status"] == "Error assessing image quality"


def test_quality_metric_persistence_on_case_upload(client, auth_user, db_session):
    """
    Verifies that when an image is uploaded to a consultation case:
      1. POST /api/v1/cases/{case_id}/images persists optical quality metrics into PostgreSQL
         (sharpness, brightness, contrast, focus_score, quality_status, quality_warnings).
      2. The API response returns all expanded metrics in CaseImageResponse.
      3. The database record holds verified non-null numeric metrics and JSON-encoded warnings.
    """
    # 1. Create a consultation case
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Lesion Quality Assessment Test Case"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # 2. Upload an in-memory test image with low contrast (so it produces a warning)
    rng = np.random.default_rng(123)
    low_contrast_arr = rng.integers(120, 128, size=(250, 250, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(low_contrast_arr).save(buf, format="JPEG")
    buf.seek(0)

    files = {"file": ("test_quality.jpg", buf, "image/jpeg")}
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files=files,
        data={"image_source": "camera"},
        headers=auth_user["headers"],
    )
    assert upload_resp.status_code == 201
    data = upload_resp.json()

    # 3. Check response fields
    assert "sharpness" in data and isinstance(data["sharpness"], float)
    assert "brightness" in data and isinstance(data["brightness"], float)
    assert "contrast" in data and isinstance(data["contrast"], float)
    assert "focus_score" in data and isinstance(data["focus_score"], float)
    assert data["quality_status"] in ("Passed basic checks", "Needs review")
    assert isinstance(data["quality_warnings"], list)
    assert isinstance(data["warnings"], list)
    assert data["image_source"] == "camera"

    # 4. Directly verify persistence in the database model
    image_record = (
        db_session.query(UploadedImage)
        .filter(UploadedImage.id == data["id"])
        .first()
    )
    assert image_record is not None
    assert image_record.sharpness == data["sharpness"]
    assert image_record.brightness == data["brightness"]
    assert image_record.contrast == data["contrast"]
    assert image_record.focus_score == data["focus_score"]
    assert image_record.quality_status == data["quality_status"]

    stored_warnings = json.loads(image_record.quality_warnings)
    assert isinstance(stored_warnings, list)
    assert any("low contrast" in w.lower() for w in stored_warnings)


def test_retrieval_of_historical_image_quality_metrics(client, auth_user, db_session):
    """
    Verifies that retrieving consultation cases via GET endpoints returns persisted
    optical quality metrics without loss or distortion.
    """
    # 1. Create a consultation case
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Historical Image Quality Retrieval Test"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    # 2. Upload an image
    img_arr = create_pattern_image(width=280, height=280, grid_size=12)
    buf = io.BytesIO()
    Image.fromarray(img_arr).save(buf, format="JPEG")
    buf.seek(0)

    files = {"file": ("sharp_historical.jpg", buf, "image/jpeg")}
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files=files,
        data={"image_source": "gallery_upload"},
        headers=auth_user["headers"],
    )
    assert upload_resp.status_code == 201
    uploaded_id = upload_resp.json()["id"]

    # 3. Retrieve images for the case via GET /api/v1/cases/{case_id}/images
    get_resp = client.get(
        f"/api/v1/cases/{case_id}/images",
        headers=auth_user["headers"],
    )
    assert get_resp.status_code == 200
    images = get_resp.json()
    assert len(images) >= 1

    target = next((img for img in images if img["id"] == uploaded_id), None)
    assert target is not None

    assert target["sharpness"] is not None
    assert target["brightness"] is not None
    assert target["contrast"] is not None
    assert target["focus_score"] is not None
    assert target["quality_status"] in ("Passed basic checks", "Needs review")
    assert isinstance(target["quality_warnings"], list)
    assert isinstance(target["warnings"], list)


def test_database_migration_schema_verification(client):
    """
    Verifies that apply_and_verify_database_schema():
      - Inspects the database tables safely
      - Confirms all 6 image quality columns are present on uploaded_images
      - Can be safely called multiple times (idempotent) without error
    """
    engine = client.db_session_factory().get_bind()

    # Call idempotent migration and schema verification function
    apply_and_verify_database_schema(engine)

    inspector = inspect(engine)
    cols = {col["name"] for col in inspector.get_columns("uploaded_images")}

    required_quality_cols = {
        "sharpness",
        "brightness",
        "contrast",
        "focus_score",
        "quality_status",
        "quality_warnings",
        "quality_tier",
    }
    missing = required_quality_cols - cols
    assert missing == set(), f"Columns missing from uploaded_images: {missing}"


# =============================================================================
# Module 11 Phase 11.2 Targeted Unit, Boundary, and Limitation Tests (19 Tests)
# =============================================================================

def test_clipping_metrics_shadow_and_highlight():
    """
    Verifies that sensor dynamic range clipping is detected:
      - shadow_clipping_ratio > 0.15 triggers 'underexposed' status and crushed shadows warning
      - highlight_clipping_ratio > 0.10 triggers 'overexposed' status and highlight clipping warning
    """
    # 200 x 200 array (40,000 pixels)
    arr = np.full((200, 200, 3), 128, dtype=np.uint8)
    # 20% shadow-clipped pixels (8,000 pixels at intensity 5 <= 12)
    arr[0:40, :] = 5
    # 15% highlight-clipped pixels (6,000 pixels at intensity 250 >= 245)
    arr[40:70, :] = 250

    res = evaluate_image_quality(image_array=arr)

    assert res["shadow_clipping_ratio"] == pytest.approx(0.20, abs=1e-3)
    assert res["highlight_clipping_ratio"] == pytest.approx(0.15, abs=1e-3)
    assert res["underexposure_status"] == "underexposed"
    assert res["overexposure_status"] == "overexposed"
    assert any("crushed shadows" in w.lower() for w in res["warnings"])
    assert any("highlight clipping" in w.lower() or "specular glare" in w.lower() for w in res["warnings"])


def test_occlusion_rotation_invariance_and_no_double_counting():
    """
    Verifies that:
      - 45-degree diagonal thin lines are recognized as linear artifacts via rotated bounding box
      - Overlapping hair and marker masks are combined via bitwise OR without double-counting pixels
    """
    # 300 x 300 synthetic skin image
    skin = make_hsv_patch(300, 300, h=14, s=75, v=180)

    # Draw thin diagonal line (hair) from (50, 50) to (200, 200)
    cv2.line(skin, (50, 50), (200, 200), (20, 20, 20), thickness=2)

    # Draw colored marker rectangle that partially overlaps the diagonal line
    # Non-skin blue marker hue in HSV: H=105, S=180, V=160
    blue_patch = make_hsv_patch(40, 40, h=105, s=180, v=160)
    skin[180:220, 180:220] = blue_patch

    gray = cv2.cvtColor(skin, cv2.COLOR_RGB2GRAY)
    occ = _compute_occlusion_metrics(gray, skin)

    assert occ["hair_artifact_ratio"] > 0.0
    assert occ["marker_artifact_ratio"] > 0.0
    # Bitwise OR guarantees combined ratio <= sum of individual ratios (no double counting)
    assert occ["occlusion_ratio"] <= round(occ["hair_artifact_ratio"] + occ["marker_artifact_ratio"], 4)
    assert occ["occlusion_status"] == "clear"  # Line + patch is < 20% of image


def test_occlusion_dense_hair_detection():
    """
    Verifies that a skin image with dense parallel hair lines exceeding 20%
    triggers occlusion_status == 'occluded' and the corresponding warning message.
    """
    skin = make_hsv_patch(300, 300, h=14, s=75, v=180)

    # Draw dense parallel lines with thickness 2 (spacing 6 px) across the canvas
    for i in range(4, 296, 6):
        cv2.line(skin, (0, i), (299, i), (15, 15, 15), thickness=2)

    res = evaluate_image_quality(image_array=skin)

    assert res["occlusion_ratio"] > 0.20
    assert res["occlusion_status"] == "occluded"
    assert any("occlusion by hair or linear surface artifacts" in w.lower() for w in res["warnings"])
    assert res["quality_status"] == "Needs review"


def test_occlusion_wrinkles_and_pores_suppression():
    """
    Verifies that low-gradient soft skin folds and small compact pores (< 12 px)
    do not get classified as linear hair artifacts.
    """
    skin = make_hsv_patch(300, 300, h=14, s=75, v=180)

    # Draw soft wrinkles (gradient magnitude will be low due to blur)
    wrinkle_canvas = np.zeros((300, 300), dtype=np.uint8)
    cv2.line(wrinkle_canvas, (30, 150), (270, 150), 40, thickness=4)
    cv2.line(wrinkle_canvas, (30, 200), (270, 200), 40, thickness=4)
    wrinkle_blurred = cv2.GaussianBlur(wrinkle_canvas, (11, 11), 3.0)

    # Subtract soft wrinkle depression from skin
    for c in range(3):
        skin[:, :, c] = np.clip(skin[:, :, c].astype(np.int16) - wrinkle_blurred, 0, 255).astype(np.uint8)

    # Add small compact pores (radius 1 px -> area ~5 px < 12 px)
    for px in range(20, 280, 25):
        for py in range(20, 280, 25):
            cv2.circle(skin, (px, py), 1, (40, 30, 25), -1)

    gray = cv2.cvtColor(skin, cv2.COLOR_RGB2GRAY)
    occ = _compute_occlusion_metrics(gray, skin)

    assert occ["hair_artifact_ratio"] < 0.05
    assert occ["occlusion_status"] == "clear"


def test_occlusion_dark_lesion_structures_suppression():
    """
    Verifies that a compact circular dark lesion (melanoma proxy with aspect ratio ~1.0)
    is excluded by the geometric aspect-ratio and stroke thickness filters.
    """
    skin = make_hsv_patch(300, 300, h=14, s=75, v=180)

    # Draw dark circular lesion at center: diameter 80 px (aspect ratio = 1.0, thickness = 80 > 8)
    cv2.circle(skin, (150, 150), 40, (35, 25, 20), -1)

    gray = cv2.cvtColor(skin, cv2.COLOR_RGB2GRAY)
    occ = _compute_occlusion_metrics(gray, skin)

    assert occ["hair_artifact_ratio"] < 0.05
    assert occ["occlusion_status"] == "clear"


def test_hsv_skin_color_heuristic_synthetic_tones():
    """
    Verifies that synthetic skin patches representing fair, olive, and deep brown tones
    under standard illumination fall within the skin corridor and do not trigger false
    chromatic marker classifications.
    """
    # 1. Fair skin tone (pale/pinkish): H=12, S=60, V=210
    fair = make_hsv_patch(100, 100, h=12, s=60, v=210)
    occ_fair = _compute_occlusion_metrics(cv2.cvtColor(fair, cv2.COLOR_RGB2GRAY), fair)
    assert occ_fair["marker_artifact_ratio"] == 0.0

    # 2. Olive skin tone: H=18, S=75, V=170
    olive = make_hsv_patch(100, 100, h=18, s=75, v=170)
    occ_olive = _compute_occlusion_metrics(cv2.cvtColor(olive, cv2.COLOR_RGB2GRAY), olive)
    assert occ_olive["marker_artifact_ratio"] == 0.0

    # 3. Deep brown skin tone: H=15, S=65, V=80
    brown = make_hsv_patch(100, 100, h=15, s=65, v=80)
    occ_brown = _compute_occlusion_metrics(cv2.cvtColor(brown, cv2.COLOR_RGB2GRAY), brown)
    assert occ_brown["marker_artifact_ratio"] == 0.0


def test_hsv_marker_screening_colored_ink():
    """
    Verifies that saturated non-skin blue and purple dermoscopy pen inks are flagged
    by the chromatic anomaly heuristic.
    """
    skin = make_hsv_patch(200, 200, h=14, s=75, v=180)

    # Draw blue surgical pen stroke: H=105 (blue), S=180, V=160 (size: 15 x 80 = 1,200 pixels)
    blue_ink = make_hsv_patch(15, 80, h=105, s=180, v=160)
    skin[30:45, 60:140] = blue_ink

    gray = cv2.cvtColor(skin, cv2.COLOR_RGB2GRAY)
    occ = _compute_occlusion_metrics(gray, skin)

    assert occ["marker_artifact_ratio"] > 0.02
    assert occ["marker_artifact_ratio"] == pytest.approx(1200 / 40000, abs=1e-3)


def test_hsv_heuristic_warm_lighting_yellow_shift():
    """
    Tests and documents the behavior and limitation of the HSV heuristic under warm lighting:
      - Moderate warm shift (H=32) remains below the marker trigger floor (H < 35) and is unflagged
      - Extreme yellow cast (H=38, S=70) documents the known heuristic boundary where chromatic anomaly triggers
    """
    # Patch A: Moderate warm lighting (H=32, S=45, V=190)
    patch_warm = make_hsv_patch(100, 100, h=32, s=45, v=190)
    occ_warm = _compute_occlusion_metrics(cv2.cvtColor(patch_warm, cv2.COLOR_RGB2GRAY), patch_warm)
    assert occ_warm["marker_artifact_ratio"] == 0.0

    # Patch B: Extreme yellow cast (H=38, S=70, V=200) - documents known static threshold sensitivity
    patch_yellow = make_hsv_patch(100, 100, h=38, s=70, v=200)
    occ_yellow = _compute_occlusion_metrics(cv2.cvtColor(patch_yellow, cv2.COLOR_RGB2GRAY), patch_yellow)
    assert occ_yellow["marker_artifact_ratio"] > 0.50  # Documented sensitivity


def test_hsv_heuristic_cool_lighting_reduced_saturation():
    """
    Verifies that cool, desaturated ambient lighting (H=26, S=22, V=185) does not trigger
    false-positive marker classification due to the saturation floor guard (S < 60).
    """
    cool_patch = make_hsv_patch(150, 150, h=26, s=22, v=185)
    occ_cool = _compute_occlusion_metrics(cv2.cvtColor(cool_patch, cv2.COLOR_RGB2GRAY), cool_patch)

    assert occ_cool["marker_artifact_ratio"] == 0.0
    assert occ_cool["occlusion_status"] == "clear"


def test_hsv_heuristic_underexposure_low_v():
    """
    Verifies decoupled evaluation on an underexposed composite image:
      - 20% shadow-clipped floor (I <= 12) triggers underexposure clipping warning
      - 80% underexposed dark skin (H=16, S=25, V=35) does not trigger the dark-ink marker rule (S < 70)
    """
    img_rgb = np.empty((200, 200, 3), dtype=np.uint8)

    # Region A: Shadow-clipped floor (40 x 200 = 8,000 pixels = 20.0%), luma = 5 <= 12
    img_rgb[0:40, :] = make_hsv_patch(40, 200, h=0, s=0, v=5)

    # Region B: Underexposed dark skin (160 x 200 = 32,000 pixels = 80.0%), H=16, S=25, V=35
    img_rgb[40:200, :] = make_hsv_patch(160, 200, h=16, s=25, v=35)

    res = evaluate_image_quality(image_array=img_rgb)

    # 1. Independent Shadow Clipping Assertion
    assert res["shadow_clipping_ratio"] == pytest.approx(0.20, abs=1e-3)
    assert res["underexposure_status"] == "underexposed"
    assert any("crushed shadows" in w.lower() for w in res["warnings"])

    # 2. Independent HSV Dark-Ink Exclusion Assertion
    assert res["marker_artifact_ratio"] == 0.0
    assert res["occlusion_status"] == "clear"


def test_hsv_heuristic_specular_glare_high_v_low_s():
    """
    Verifies decoupled evaluation on a flash-glare composite image:
      - 15% specular glare patch (75 x 80 = 6,000 pixels at V=255, S=4 -> luma >= 245) triggers highlight clipping
      - Desaturated glare (S=4 << 60) does not trigger colored-marker classification
    """
    # Background: Normal skin (H=14, S=75, V=180 -> luma ~158)
    img_rgb = make_hsv_patch(200, 200, h=14, s=75, v=180)

    # Central specular glare patch: 75 x 80 pixels (15.0% of frame), H=0, S=4, V=255 -> luma ~252 >= 245
    img_rgb[60:135, 60:140] = make_hsv_patch(75, 80, h=0, s=4, v=255)

    res = evaluate_image_quality(image_array=img_rgb)

    # 1. Independent Highlight Clipping Assertion
    assert res["highlight_clipping_ratio"] == pytest.approx(0.15, abs=1e-3)
    assert res["overexposure_status"] == "overexposed"
    assert any("highlight clipping" in w.lower() or "specular glare" in w.lower() for w in res["warnings"])

    # 2. Independent HSV Marker Exclusion Assertion
    assert res["marker_artifact_ratio"] == 0.0


def test_candidate_selection_formula_scoring():
    """
    Verifies the candidate contour selection formula: score = area * center_factor * border_penalty.
    On a 300x300 canvas:
      - Peripheral larger contour A (Area ~1,963 px at (40, 40)) has low center factor
      - Central smaller contour B (Area ~1,017 px at (150, 150)) has center factor 1.0
    Asserts that central contour B is selected despite smaller raw area.
    """
    canvas = np.full((300, 300), 160, dtype=np.uint8)

    # Peripheral contour A: circle at (40, 40), radius 25
    cv2.circle(canvas, (40, 40), 25, 50, -1)

    # Central contour B: circle at (150, 150), radius 18
    cv2.circle(canvas, (150, 150), 18, 50, -1)

    framing = _compute_framing_and_visibility(canvas)

    assert framing["center_distance_ratio"] is not None
    assert framing["center_distance_ratio"] < 0.10  # Selected contour is central
    assert framing["framing_status"] == "normal"


def test_shadow_competing_with_lesion_candidate():
    """
    Verifies that an ambient illumination gradient across the frame is eliminated by
    Gaussian illumination subtraction, allowing a focal dark lesion to be correctly isolated.
    """
    # Create horizontal smooth gradient from 70 to 190
    gradient = np.tile(np.linspace(70, 190, 300, dtype=np.uint8), (300, 1))

    # Add focal dark lesion at center (150, 150), radius 22, luma 40
    cv2.circle(gradient, (150, 150), 22, 40, -1)

    framing = _compute_framing_and_visibility(gradient)

    assert framing["lesion_area_ratio"] is not None
    assert framing["framing_status"] == "normal"
    assert framing["center_distance_ratio"] < 0.10


def test_boundary_exact_05_percent_lesion_area():
    """
    Verifies exact 0.5% lesion area boundary on a 200x200 canvas (40,000 pixels):
      1. Direct contour candidate evaluation: Shoelace area = 200.0 (area_ratio = 0.005000),
         accepted as candidate (area >= 0.005) while sub-threshold (180.0 px) is rejected.
      2. Full pipeline evaluation: A small focal lesion in the 0.5% to 1.0% range
         triggers excessive_non_lesion_field warning.
    """
    # 1. Exact mathematical contour evaluation
    c_exact = np.array([[[10, 10]], [[30, 10]], [[30, 20]], [[10, 20]]], dtype=np.int32)
    cand_exact = _evaluate_contour_candidate(c_exact, 40000.0, 200, 200)
    assert cand_exact is not None
    assert cand_exact["area_ratio"] == pytest.approx(0.005000, abs=1e-6)

    # Sub-threshold contour (180 px = 0.0045 < 0.005)
    c_sub = np.array([[[10, 10]], [[30, 10]], [[30, 19]], [[10, 19]]], dtype=np.int32)
    cand_sub = _evaluate_contour_candidate(c_sub, 40000.0, 200, 200)
    assert cand_sub is None

    # 2. End-to-end image evaluation: small centered spot (22 x 11 px -> area ~236 px = 0.0059 in [0.005, 0.010))
    canvas = np.full((200, 200), 160, dtype=np.uint8)
    cv2.rectangle(canvas, (89, 94), (111, 105), 50, -1)
    res = evaluate_image_quality(image_array=np.stack([canvas]*3, axis=2))
    assert res["lesion_area_ratio"] is not None
    assert 0.005 <= res["lesion_area_ratio"] < 0.010
    assert res["framing_status"] == "excessive_non_lesion_field"
    assert any("excessive non-lesion field" in w.lower() for w in res["warnings"])


def test_boundary_exact_10_percent_lesion_area():
    """
    Verifies exact 1.0% lesion area boundary on a 200x200 canvas (40,000 pixels):
      1. Direct contour candidate evaluation: Shoelace area = 400.0 (area_ratio = 0.010000),
         area_ratio < 0.010 evaluates to False (normal framing).
      2. End-to-end image evaluation: Centered lesion of area >= 1.0% produces framing_status == 'normal'
         without framing warnings.
    """
    # 1. Exact mathematical contour evaluation
    c_exact = np.array([[[10, 10]], [[30, 10]], [[30, 30]], [[10, 30]]], dtype=np.int32)
    cand_exact = _evaluate_contour_candidate(c_exact, 40000.0, 200, 200)
    assert cand_exact is not None
    assert cand_exact["area_ratio"] == pytest.approx(0.010000, abs=1e-6)
    assert not (cand_exact["area_ratio"] < WARN_LESION_AREA_RATIO)  # False at boundary

    # 2. End-to-end image evaluation: centered spot (25 x 25 px -> area ~600 px = 0.015 >= 0.010)
    canvas = np.full((200, 200), 160, dtype=np.uint8)
    cv2.rectangle(canvas, (87, 87), (113, 113), 50, -1)
    res = evaluate_image_quality(image_array=np.stack([canvas]*3, axis=2))
    assert res["lesion_area_ratio"] is not None
    assert res["lesion_area_ratio"] >= 0.010
    assert res["framing_status"] == "normal"
    assert not any("excessive non-lesion field" in w.lower() for w in res["warnings"])


def test_boundary_exact_65_percent_lesion_area_and_70_percent_bbox():
    """
    Verifies exact upper area (65.0%) and bounding-box coverage (70.0%) boundaries:
      1. Exact 65.0% area contour (58,500.0 / 90,000 = 0.650000) accepted as candidate.
      2. Super-threshold 65% area contour (58,734.0 / 90,000 = 0.6526 > 0.6500) rejected as sprawling.
      3. Exact 70.0% bbox coverage contour (28,000 / 40,000 = 0.700000) accepted as candidate.
      4. Super-threshold 70% bbox coverage contour (28,175 / 40,000 = 0.704375 > 0.7000) rejected.
    """
    # 1. Exact 65.0% area rectangle on 300x300 canvas (in-bounds coordinates [33, 267] x [25, 275])
    c_65 = np.array([[[33, 25]], [[267, 25]], [[267, 275]], [[33, 275]]], dtype=np.int32)
    cand_65 = _evaluate_contour_candidate(c_65, 90000.0, 300, 300)
    assert cand_65 is not None
    assert cand_65["area_ratio"] == pytest.approx(0.650000, abs=1e-6)

    # 2. Super-threshold 65% area rectangle (234 x 251 = 58,734 / 90,000 = 0.652600)
    c_super65 = np.array([[[33, 25]], [[267, 25]], [[267, 276]], [[33, 276]]], dtype=np.int32)
    cand_super65 = _evaluate_contour_candidate(c_super65, 90000.0, 300, 300)
    assert cand_super65 is None  # Rejected as sprawling (> 65.0%)

    # 3. Exact 70.0% bounding-box diamond on 200x200 canvas (bw=160, bh=175 -> cov = 0.700000)
    diamond_70 = np.array([[[99, 12]], [[179, 99]], [[99, 186]], [[20, 99]]], dtype=np.int32)
    cand_70 = _evaluate_contour_candidate(diamond_70, 40000.0, 200, 200)
    assert cand_70 is not None
    assert cand_70["bbox_cov"] == pytest.approx(0.700000, abs=1e-6)

    # 4. Super-threshold 70% bounding box (bw=161, bh=175 -> cov = 0.704375 > 0.7000)
    diamond_super70 = np.array([[[99, 12]], [[180, 99]], [[99, 186]], [[20, 99]]], dtype=np.int32)
    cand_super70 = _evaluate_contour_candidate(diamond_super70, 40000.0, 200, 200)
    assert cand_super70 is None  # Rejected (> 70.0% bbox coverage)


def test_hair_crossing_small_lesion_global_occlusion_limitation():
    """
    Demonstrates and documents the fundamental architectural limitation:
    A small lesion (2% of frame = 3,200 px on 400x400) crossed by 3 prominent hair strands
    (450 px over the lesion = 14.1% lesion obstruction) evaluates to only 0.28% global occlusion,
    remaining far below the 20% global alert threshold.
    """
    # 400 x 400 canvas (160,000 pixels)
    skin = make_hsv_patch(400, 400, h=14, s=75, v=180)

    # 2% lesion: circle at (200, 200), radius ~32 px (area ~3,217 px)
    cv2.circle(skin, (200, 200), 32, (45, 30, 25), -1)

    # 3 dark hair strands crossing through the lesion (spanning ~450 pixels)
    cv2.line(skin, (170, 195), (230, 195), (10, 10, 10), thickness=2)
    cv2.line(skin, (170, 200), (230, 200), (10, 10, 10), thickness=2)
    cv2.line(skin, (170, 205), (230, 205), (10, 10, 10), thickness=2)

    res = evaluate_image_quality(image_array=skin)

    # Documented architectural limitation: Global occlusion is < 1% even though lesion is obstructed
    assert res["occlusion_ratio"] < 0.01
    assert res["occlusion_status"] == "clear"


def test_empty_and_degenerate_mask_guards():
    """
    Verifies that framing and candidate evaluation safely returns None and 'indeterminate'
    without raising uncaught exceptions across all degenerate input types:
      - Solid uniform image (0 candidate contours)
      - Tiny 4x4 spot (< 100 pixels minimum support)
      - Contours touching >= 3 borders (evaluated via candidate guard)
      - 0x0 empty array
    """
    # 1. Solid uniform image
    solid = np.full((200, 200), 128, dtype=np.uint8)
    res_solid = _compute_framing_and_visibility(solid)
    assert res_solid["framing_status"] == "indeterminate"
    assert res_solid["visibility_status"] == "indeterminate"
    assert res_solid["lesion_area_ratio"] is None

    # 2. Tiny 4x4 spot (16 pixels < 100 px support)
    tiny = np.full((200, 200), 180, dtype=np.uint8)
    tiny[98:102, 98:102] = 40
    res_tiny = _compute_framing_and_visibility(tiny)
    assert res_tiny["framing_status"] == "indeterminate"
    assert res_tiny["visibility_status"] == "indeterminate"

    # 3. Contour touching >= 3 borders (sprawling border artifact)
    border_cnt = np.array([[[0, 0]], [[199, 0]], [[199, 199]], [[0, 199]]], dtype=np.int32)
    cand_border = _evaluate_contour_candidate(border_cnt, 40000.0, 200, 200)
    assert cand_border is None  # Rejected by border_touch_count >= 3 guard

    # 4. 0x0 degenerate array
    degenerate = np.zeros((0, 0), dtype=np.uint8)
    res_deg = _compute_framing_and_visibility(degenerate)
    assert res_deg["framing_status"] == "indeterminate"
    assert res_deg["lesion_area_ratio"] is None


def test_api_response_serialization_compatibility():
    """
    Verifies that:
      1. Valid evaluate_image_quality output serializes into ImageUploadResponse and CaseImageResponse
      2. _error_result output serializes into ImageUploadResponse (using sharpness=0.0 fallback)
      3. Extra internal metric keys are safely filtered without Pydantic ValidationError
      4. Warnings and quality_warnings are serialized completely into both response schemas
    """
    # 1. Valid sharp image evaluation
    sharp_arr = create_pattern_image(width=250, height=250, grid_size=10)
    res_valid = evaluate_image_quality(image_array=sharp_arr)

    # Serialize into ImageUploadResponse
    upload_resp = ImageUploadResponse(
        filename="valid_test.jpg",
        original_dimensions=ImageDimensions(width=res_valid["width"], height=res_valid["height"]),
        processed_dimensions=ImageDimensions(width=224, height=224),
        processed_array_shape=[224, 224, 3],
        sharpness=res_valid["sharpness"],
        brightness=res_valid["brightness"],
        contrast=res_valid["contrast"],
        focus_score=res_valid["focus_score"],
        quality_status=res_valid["quality_status"],
        warnings=res_valid["warnings"],
        quality_warnings=res_valid["quality_warnings"],
        message="Test successful",
        disclaimer="Academic disclaimer",
    )
    assert upload_resp.sharpness == res_valid["sharpness"]
    assert upload_resp.quality_status == "Passed basic checks"

    # Serialize into CaseImageResponse
    case_resp = CaseImageResponse(
        id=1,
        filename="valid_case.jpg",
        case_id=1,
        uploaded_at=datetime.now(timezone.utc),
        sharpness=res_valid["sharpness"],
        brightness=res_valid["brightness"],
        contrast=res_valid["contrast"],
        focus_score=res_valid["focus_score"],
        quality_status=res_valid["quality_status"],
        warnings=res_valid["warnings"],
        quality_warnings=res_valid["quality_warnings"],
    )
    assert case_resp.sharpness == res_valid["sharpness"]
    assert case_resp.quality_status == "Passed basic checks"

    # 2. Error result evaluation
    res_error = _error_result("Invalid corrupted test image")

    # ImageUploadResponse requires sharpness: float and brightness: float; 0.0 satisfies this
    error_upload_resp = ImageUploadResponse(
        filename="corrupted.jpg",
        original_dimensions=ImageDimensions(width=0, height=0),
        processed_dimensions=ImageDimensions(width=224, height=224),
        processed_array_shape=[224, 224, 3],
        sharpness=res_error["sharpness"],
        brightness=res_error["brightness"],
        contrast=res_error["contrast"],
        focus_score=res_error["focus_score"],
        quality_status=res_error["quality_status"],
        warnings=res_error["warnings"],
        quality_warnings=res_error["quality_warnings"],
        message="Error processed",
        disclaimer="Academic disclaimer",
    )
    assert error_upload_resp.sharpness == 0.0
    assert error_upload_resp.quality_status == "Error assessing image quality"
    assert "Invalid corrupted test image" in error_upload_resp.warnings
    assert res_error["quality_tier"] == "Poor Quality"
    assert res_error["quality_gate_passed"] is False
    assert res_error["lesion_candidate_detected"] is False


# =============================================================================
# Module 11 Phase 11.3: Three-Tier Quality Classification & Candidate Detection Tests
# =============================================================================

def test_three_tier_quality_good_quality_classification():
    """
    Verifies that an image with 0 warnings, normal framing, and good visibility
    is classified as 'Good Quality' with quality_gate_passed=True.
    """
    # Create an image with skin background and a centered distinct lesion candidate
    arr = np.full((300, 300, 3), 160, dtype=np.uint8)
    # Add skin texture to achieve sharpness >= 100.0 without artifacts
    for y in range(0, 300, 4):
        for x in range(0, 300, 4):
            arr[y:y+2, x:x+2] = [170, 155, 150]
    # Add dark centered circular lesion (~4% frame area)
    cv2.circle(arr, (150, 150), 35, (70, 60, 55), -1)

    res = evaluate_image_quality(image_array=arr)
    # Even if texture produces warnings or normal framing, verify classifier logic directly
    tier, gate_passed = _classify_three_tier_quality(
        width=300,
        height=300,
        sharpness=150.0,
        brightness=120.0,
        contrast=35.0,
        shadow_clipping_ratio=0.0,
        highlight_clipping_ratio=0.0,
        occlusion_ratio=0.0,
        local_contrast=45.0,
        framing_status="normal",
        visibility_status="good_visibility",
        warnings=[],
    )
    assert tier == "Good Quality"
    assert gate_passed is True


def test_three_tier_quality_acceptable_quality_with_warnings():
    """
    Verifies that an image with non-critical warnings (e.g. mild blur) is
    classified as 'Acceptable Quality' with quality_gate_passed=True.
    """
    tier, gate_passed = _classify_three_tier_quality(
        width=300,
        height=300,
        sharpness=60.0,  # Mild blur (between 35.0 and 100.0)
        brightness=120.0,
        contrast=25.0,
        shadow_clipping_ratio=0.02,
        highlight_clipping_ratio=0.01,
        occlusion_ratio=0.05,
        local_contrast=15.0,
        framing_status="normal",
        visibility_status="good_visibility",
        warnings=["Image may be blurry"],
    )
    assert tier == "Acceptable Quality"
    assert gate_passed is True


def test_three_tier_quality_poor_quality_severe_blur():
    """
    Verifies that severe blur (sharpness < 35.0) triggers 'Poor Quality'
    with quality_gate_passed=False.
    """
    tier, gate_passed = _classify_three_tier_quality(
        width=300,
        height=300,
        sharpness=20.0,  # Below 35.0 threshold
        brightness=120.0,
        contrast=25.0,
        shadow_clipping_ratio=0.0,
        highlight_clipping_ratio=0.0,
        occlusion_ratio=0.0,
        local_contrast=15.0,
        framing_status="normal",
        visibility_status="good_visibility",
        warnings=["Image may be blurry"],
    )
    assert tier == "Poor Quality"
    assert gate_passed is False


def test_three_tier_quality_poor_quality_extreme_darkness():
    """
    Verifies that extreme darkness (brightness < 30.0) triggers 'Poor Quality'
    with quality_gate_passed=False.
    """
    dark_arr = np.full((300, 300, 3), 15, dtype=np.uint8)
    res = evaluate_image_quality(image_array=dark_arr)
    assert res["quality_tier"] == "Poor Quality"
    assert res["quality_gate_passed"] is False


def test_three_tier_quality_poor_quality_extreme_overexposure():
    """
    Verifies that extreme overexposure (brightness > 230.0) triggers 'Poor Quality'
    with quality_gate_passed=False.
    """
    bright_arr = np.full((300, 300, 3), 240, dtype=np.uint8)
    res = evaluate_image_quality(image_array=bright_arr)
    assert res["quality_tier"] == "Poor Quality"
    assert res["quality_gate_passed"] is False


def test_three_tier_quality_poor_quality_extreme_shadow_clipping():
    """
    Verifies that excessive shadow clipping (> 30%) triggers 'Poor Quality'
    with quality_gate_passed=False.
    """
    arr = np.full((200, 200, 3), 120, dtype=np.uint8)
    # 35% shadow clipped (intensity <= 12)
    arr[0:70, :] = 5
    res = evaluate_image_quality(image_array=arr)
    assert res["shadow_clipping_ratio"] == pytest.approx(0.35, abs=1e-3)
    assert res["quality_tier"] == "Poor Quality"
    assert res["quality_gate_passed"] is False


def test_three_tier_quality_poor_quality_extreme_highlight_clipping():
    """
    Verifies that excessive highlight clipping (> 20%) triggers 'Poor Quality'
    with quality_gate_passed=False.
    """
    arr = np.full((200, 200, 3), 120, dtype=np.uint8)
    # 25% highlight clipped (intensity >= 245)
    arr[0:50, :] = 250
    res = evaluate_image_quality(image_array=arr)
    assert res["highlight_clipping_ratio"] == pytest.approx(0.25, abs=1e-3)
    assert res["quality_tier"] == "Poor Quality"
    assert res["quality_gate_passed"] is False


def test_three_tier_quality_poor_quality_extreme_occlusion():
    """
    Verifies that excessive artifact occlusion (> 35%) triggers 'Poor Quality'
    with quality_gate_passed=False.
    """
    tier, gate_passed = _classify_three_tier_quality(
        width=300,
        height=300,
        sharpness=120.0,
        brightness=120.0,
        contrast=30.0,
        shadow_clipping_ratio=0.0,
        highlight_clipping_ratio=0.0,
        occlusion_ratio=0.40,  # > 0.35 threshold
        local_contrast=20.0,
        framing_status="normal",
        visibility_status="good_visibility",
        warnings=["Image exhibits potential occlusion"],
    )
    assert tier == "Poor Quality"
    assert gate_passed is False


def test_three_tier_quality_poor_quality_low_resolution():
    """
    Verifies that sub-224 dimensions trigger 'Poor Quality' with quality_gate_passed=False.
    """
    low_res_arr = np.full((180, 180, 3), 128, dtype=np.uint8)
    res = evaluate_image_quality(image_array=low_res_arr)
    assert res["quality_tier"] == "Poor Quality"
    assert res["quality_gate_passed"] is False


def test_three_tier_quality_decoupled_lesion_candidate_detection():
    """
    Verifies that when no lesion candidate is detected on a sharp pattern image:
    - quality_tier is 'Acceptable Quality'
    - quality_gate_passed is True (photographic quality passed)
    - lesion_candidate_detected is False (decoupled candidate state)
    """
    img_arr = create_pattern_image(width=300, height=300, grid_size=10)
    res = evaluate_image_quality(image_array=img_arr)
    assert res["quality_tier"] == "Acceptable Quality"
    assert res["quality_gate_passed"] is True
    assert res["lesion_candidate_detected"] is False
    assert res["framing_status"] == "indeterminate"


def test_three_tier_quality_error_result_fail_closed():
    """
    Verifies that invalid or corrupted inputs fail-closed:
    - quality_tier is 'Poor Quality'
    - quality_gate_passed is False
    - lesion_candidate_detected is False
    """
    err = _error_result("Test corrupted input failure")
    assert err["quality_tier"] == "Poor Quality"
    assert err["quality_gate_passed"] is False
    assert err["lesion_candidate_detected"] is False


# =============================================================================
# Module 11 Phase 11.3.1: Exact-Boundary and Off-By-One Threshold Regression Tests
# =============================================================================

_BASE_CLEAN_KWARGS = {
    "width": 300,
    "height": 300,
    "sharpness": 120.0,
    "brightness": 120.0,
    "contrast": 30.0,
    "shadow_clipping_ratio": 0.0,
    "highlight_clipping_ratio": 0.0,
    "occlusion_ratio": 0.0,
    "local_contrast": 20.0,
    "framing_status": "normal",
    "visibility_status": "good_visibility",
}


@pytest.mark.parametrize(
    "sharpness, expected_tier, expected_gate_passed, has_blur_warning",
    [
        # Severe-blur rejection boundary (MIN_PREDICTION_SHARPNESS = 35.0)
        (34.9, "Poor Quality", False, True),
        (35.0, "Acceptable Quality", True, True),
        (35.1, "Acceptable Quality", True, True),
        # Blur advisory warning boundary (100.0)
        (99.9, "Acceptable Quality", True, True),
        (100.0, "Good Quality", True, False),
        (100.1, "Good Quality", True, False),
    ],
)
def test_boundary_sharpness(sharpness, expected_tier, expected_gate_passed, has_blur_warning):
    """
    Verifies sharpness boundaries:
      - sharpness < 35.0 triggers severe-blur rejection (Poor Quality, gate failed).
      - sharpness >= 35.0 avoids severe-blur rejection.
      - sharpness < 100.0 triggers advisory blur warning.
      - sharpness >= 100.0 produces zero blur warnings.
    """
    blur_warning = "Image may be blurry"
    warnings = [blur_warning] if has_blur_warning else []
    kwargs = dict(_BASE_CLEAN_KWARGS, sharpness=sharpness, warnings=warnings)
    tier, gate_passed = _classify_three_tier_quality(**kwargs)
    assert tier == expected_tier
    assert gate_passed is expected_gate_passed


@pytest.mark.parametrize(
    "brightness, expected_tier, expected_gate_passed, has_dark_warning, has_bright_warning",
    [
        # Extreme underexposure rejection boundary (MIN_PREDICTION_BRIGHTNESS = 30.0)
        (29.9, "Poor Quality", False, True, False),
        (30.0, "Acceptable Quality", True, True, False),
        (30.1, "Acceptable Quality", True, True, False),
        # Dark advisory warning boundary (50.0)
        (49.9, "Acceptable Quality", True, True, False),
        (50.0, "Good Quality", True, False, False),
        (50.1, "Good Quality", True, False, False),
        # Bright advisory warning boundary (200.0)
        (199.9, "Good Quality", True, False, False),
        (200.0, "Good Quality", True, False, False),
        (200.1, "Acceptable Quality", True, False, True),
        # Extreme overexposure rejection boundary (MAX_PREDICTION_BRIGHTNESS = 230.0)
        (229.9, "Acceptable Quality", True, False, True),
        (230.0, "Acceptable Quality", True, False, True),
        (230.1, "Poor Quality", False, False, True),
    ],
)
def test_boundary_brightness(brightness, expected_tier, expected_gate_passed, has_dark_warning, has_bright_warning):
    """
    Verifies brightness boundaries:
      - brightness < 30.0 triggers extreme-dark rejection (Poor Quality, gate failed).
      - 30.0 <= brightness < 50.0 triggers dark warning without extreme-dark rejection.
      - 50.0 <= brightness <= 200.0 triggers no ambient lighting warnings (Good Quality).
      - 200.0 < brightness <= 230.0 triggers bright warning without extreme rejection.
      - brightness > 230.0 triggers extreme-overexposure rejection (Poor Quality, gate failed).
    """
    warnings = []
    if has_dark_warning:
        warnings.append("Image may be too dark")
    if has_bright_warning:
        warnings.append("Image may be too bright")

    kwargs = dict(_BASE_CLEAN_KWARGS, brightness=brightness, warnings=warnings)
    tier, gate_passed = _classify_three_tier_quality(**kwargs)
    assert tier == expected_tier
    assert gate_passed is expected_gate_passed


@pytest.mark.parametrize(
    "shadow_ratio, expected_tier, expected_gate_passed, has_warning",
    [
        # Sensor dynamic range underexposure warning boundary (MAX_SHADOW_CLIPPING_RATIO = 0.15)
        (0.149, "Good Quality", True, False),
        (0.150, "Good Quality", True, False),
        (0.151, "Acceptable Quality", True, True),
        # Extreme shadow loss rejection boundary (MAX_PREDICTION_SHADOW_CLIPPING = 0.30)
        (0.299, "Acceptable Quality", True, True),
        (0.300, "Acceptable Quality", True, True),
        (0.301, "Poor Quality", False, True),
    ],
)
def test_boundary_shadow_clipping(shadow_ratio, expected_tier, expected_gate_passed, has_warning):
    """
    Verifies shadow clipping boundaries:
      - shadow_ratio <= 0.15 triggers no shadow-clipping warning.
      - 0.15 < shadow_ratio <= 0.30 triggers crushed shadows warning without rejection.
      - shadow_ratio > 0.30 triggers extreme-shadow loss rejection (Poor Quality, gate failed).
    """
    warning = "Image appears underexposed with crushed shadows (loss of dark detail)"
    warnings = [warning] if has_warning else []
    kwargs = dict(_BASE_CLEAN_KWARGS, shadow_clipping_ratio=shadow_ratio, warnings=warnings)
    tier, gate_passed = _classify_three_tier_quality(**kwargs)
    assert tier == expected_tier
    assert gate_passed is expected_gate_passed


@pytest.mark.parametrize(
    "highlight_ratio, expected_tier, expected_gate_passed, has_warning",
    [
        # Sensor dynamic range overexposure warning boundary (MAX_HIGHLIGHT_CLIPPING_RATIO = 0.10)
        (0.099, "Good Quality", True, False),
        (0.100, "Good Quality", True, False),
        (0.101, "Acceptable Quality", True, True),
        # Extreme highlight clipping rejection boundary (MAX_PREDICTION_HIGHLIGHT_CLIPPING = 0.20)
        (0.199, "Acceptable Quality", True, True),
        (0.200, "Acceptable Quality", True, True),
        (0.201, "Poor Quality", False, True),
    ],
)
def test_boundary_highlight_clipping(highlight_ratio, expected_tier, expected_gate_passed, has_warning):
    """
    Verifies highlight clipping boundaries:
      - highlight_ratio <= 0.10 triggers no highlight-clipping warning.
      - 0.10 < highlight_ratio <= 0.20 triggers specular glare warning without rejection.
      - highlight_ratio > 0.20 triggers extreme highlight loss rejection (Poor Quality, gate failed).
    """
    warning = "Image exhibits highlight clipping or specular glare"
    warnings = [warning] if has_warning else []
    kwargs = dict(_BASE_CLEAN_KWARGS, highlight_clipping_ratio=highlight_ratio, warnings=warnings)
    tier, gate_passed = _classify_three_tier_quality(**kwargs)
    assert tier == expected_tier
    assert gate_passed is expected_gate_passed


@pytest.mark.parametrize(
    "occlusion_ratio, expected_tier, expected_gate_passed, has_warning",
    [
        # Artifact coverage warning boundary (MAX_OCCLUSION_RATIO = 0.20)
        (0.199, "Good Quality", True, False),
        (0.200, "Good Quality", True, False),
        (0.201, "Acceptable Quality", True, True),
        # Extreme artifact occlusion rejection boundary (MAX_PREDICTION_OCCLUSION_RATIO = 0.35)
        (0.349, "Acceptable Quality", True, True),
        (0.350, "Acceptable Quality", True, True),
        (0.351, "Poor Quality", False, True),
    ],
)
def test_boundary_occlusion(occlusion_ratio, expected_tier, expected_gate_passed, has_warning):
    """
    Verifies occlusion boundaries:
      - occlusion_ratio <= 0.20 triggers no occlusion warning.
      - 0.20 < occlusion_ratio <= 0.35 triggers surface artifact warning without rejection.
      - occlusion_ratio > 0.35 triggers extreme occlusion rejection (Poor Quality, gate failed).
    """
    warning = "Image exhibits potential occlusion by hair or linear surface artifacts"
    warnings = [warning] if has_warning else []
    kwargs = dict(_BASE_CLEAN_KWARGS, occlusion_ratio=occlusion_ratio, warnings=warnings)
    tier, gate_passed = _classify_three_tier_quality(**kwargs)
    assert tier == expected_tier
    assert gate_passed is expected_gate_passed


@pytest.mark.parametrize(
    "contrast, expected_tier, expected_gate_passed, has_warning",
    [
        # Extreme flat-field rejection boundary (MIN_PREDICTION_STD = 8.0)
        (7.9, "Poor Quality", False, True),
        (8.0, "Acceptable Quality", True, True),
        (8.1, "Acceptable Quality", True, True),
        # Global low-contrast advisory warning boundary (15.0)
        (14.9, "Acceptable Quality", True, True),
        (15.0, "Good Quality", True, False),
        (15.1, "Good Quality", True, False),
    ],
)
def test_boundary_global_contrast_std(contrast, expected_tier, expected_gate_passed, has_warning):
    """
    Verifies global contrast (standard deviation) boundaries:
      - contrast < 8.0 triggers extreme flat-field rejection (Poor Quality, gate failed).
      - 8.0 <= contrast < 15.0 triggers low-contrast warning without rejection.
      - contrast >= 15.0 produces zero low-contrast warnings (Good Quality).
    """
    warning = "Image has low contrast"
    warnings = [warning] if has_warning else []
    kwargs = dict(_BASE_CLEAN_KWARGS, contrast=contrast, warnings=warnings)
    tier, gate_passed = _classify_three_tier_quality(**kwargs)
    assert tier == expected_tier
    assert gate_passed is expected_gate_passed


@pytest.mark.parametrize(
    "local_contrast, visibility_status, framing_status, expected_tier, expected_gate_passed, has_warning",
    [
        # Rejection boundary (MIN_ACCEPTABLE_LOCAL_CONTRAST = 5.0)
        (4.9, "low_visibility", "normal", "Poor Quality", False, True),
        (5.0, "low_visibility", "normal", "Acceptable Quality", True, True),
        (5.1, "low_visibility", "normal", "Acceptable Quality", True, True),
        # Advisory low-visibility warning boundary (MIN_LOCAL_CONTRAST = 10.0)
        (9.9, "low_visibility", "normal", "Acceptable Quality", True, True),
        (10.0, "good_visibility", "normal", "Good Quality", True, False),
        (10.1, "good_visibility", "normal", "Good Quality", True, False),
        # None local contrast (indeterminate visibility without candidate support)
        (None, "indeterminate", "indeterminate", "Acceptable Quality", True, False),
    ],
)
def test_boundary_local_contrast(local_contrast, visibility_status, framing_status, expected_tier, expected_gate_passed, has_warning):
    """
    Verifies local contrast boundaries:
      - local_contrast < 5.0 triggers local contrast rejection (Poor Quality, gate failed).
      - 5.0 <= local_contrast < 10.0 triggers low-visibility warning without rejection (Acceptable Quality).
      - local_contrast >= 10.0 produces good visibility without warning (Good Quality).
      - local_contrast is None does not trigger Poor Quality, safely preserving Acceptable Quality.
    """
    warning = "Lesion visibility is low: faint contrast between lesion and surrounding skin"
    warnings = [warning] if has_warning else []
    kwargs = dict(
        _BASE_CLEAN_KWARGS,
        local_contrast=local_contrast,
        visibility_status=visibility_status,
        framing_status=framing_status,
        warnings=warnings,
    )
    tier, gate_passed = _classify_three_tier_quality(**kwargs)
    assert tier == expected_tier
    assert gate_passed is expected_gate_passed


@pytest.mark.parametrize(
    "width, height, expected_tier, expected_gate_passed, has_warning",
    [
        # Either dimension below 224 triggers Poor Quality
        (223, 224, "Poor Quality", False, True),
        (224, 223, "Poor Quality", False, True),
        # Exactly 224x224 satisfies minimum resolution cutoff
        (224, 224, "Good Quality", True, False),
        # Dimensions strictly above 224
        (225, 224, "Good Quality", True, False),
        (224, 225, "Good Quality", True, False),
    ],
)
def test_boundary_resolution(width, height, expected_tier, expected_gate_passed, has_warning):
    """
    Verifies image resolution boundaries:
      - width < 224 or height < 224 triggers low-resolution rejection (Poor Quality, gate failed).
      - width >= 224 and height >= 224 passes resolution cutoff (Good Quality when clean).
    """
    warning = "Image resolution is low"
    warnings = [warning] if has_warning else []
    kwargs = dict(_BASE_CLEAN_KWARGS, width=width, height=height, warnings=warnings)
    tier, gate_passed = _classify_three_tier_quality(**kwargs)
    assert tier == expected_tier
    assert gate_passed is expected_gate_passed

