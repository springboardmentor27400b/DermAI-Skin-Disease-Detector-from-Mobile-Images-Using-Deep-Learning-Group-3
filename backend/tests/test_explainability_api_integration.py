"""
DermAI Module 9 – Phase 9.4: Explainability REST API Integration Tests
=====================================================================
Verifies:
1. GET /api/v1/cases/{case_id}/images/{image_id}/explanation default method ("gradcam") backward compatibility.
2. GET explanation with method="gradcam++" (Grad-CAM++ populated in explanation, gradcam=None).
3. GET explanation with method="saliency" (Vanilla Saliency populated, layer_name="input_image_pixels").
4. GET explanation with method="attention" (CBAM attention populated, attribution_type="class_agnostic", target_class=None).
5. GET explanation with invalid method rejected with HTTP 422.
6. Target class selection ("MEL") across supported methods.
7. POST /api/v1/images/explain across methods with synthetic image uploads.
8. POST explanation with invalid method rejected with HTTP 422.
9. Probability distribution and Top-N differential conformance (reused without duplicate inference).

Strictly uses in-memory synthetic images (zero access to dataset splits or test.csv).
"""

import io
from pathlib import Path
import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

import main
import predict
from predict import validate_probability_distribution, DISEASE_METADATA
from explainability import (
    GradCAMExplainer,
    GradCAMPlusPlusExplainer,
    SaliencyMapExplainer,
    CBAMAttentionExplainer,
)


def _make_synthetic_jpeg_bytes(width: int = 224, height: int = 224) -> io.BytesIO:
    """Generate in-memory synthetic skin-lesion-like JPEG bytes."""
    img_arr = np.full((height, width, 3), (210, 180, 160), dtype=np.uint8)
    cx, cy = width // 2, height // 2
    cv2.circle(img_arr, (cx, cy), 35, (60, 30, 20), -1)
    pil_img = Image.fromarray(img_arr)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=95)
    buf.seek(0)
    return buf


@pytest.fixture
def test_case_with_image(client, auth_user):
    """Creates a consultation case and uploads an in-memory synthetic image."""
    case_resp = client.post(
        "/api/v1/cases",
        json={"title": "Module 9 Explainability Case"},
        headers=auth_user["headers"],
    )
    assert case_resp.status_code == 201
    case_id = case_resp.json()["id"]

    img_buf = _make_synthetic_jpeg_bytes(224, 224)
    upload_resp = client.post(
        f"/api/v1/cases/{case_id}/images",
        files={"file": ("synthetic_lesion.jpg", img_buf, "image/jpeg")},
        headers=auth_user["headers"],
    )
    assert upload_resp.status_code == 201
    image_id = upload_resp.json()["id"]

    return {"case_id": case_id, "image_id": image_id, "headers": auth_user["headers"]}


# =============================================================================
# 1. Default Method Backward Compatibility (Grad-CAM)
# =============================================================================

def test_case_explanation_default_gradcam_backward_compatible(client, test_case_with_image):
    """
    Omitting 'method' parameter defaults cleanly to 'gradcam'.
    Preserves existing 'gradcam' field and populates 'explanation'.
    """
    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    headers = test_case_with_image["headers"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation",
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["case_id"] == case_id
    assert data["image_id"] == image_id
    assert data["method"] == "gradcam"
    assert data["predicted_class"] in {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
    assert 0.0 <= data["confidence"] <= 100.0

    # Localization
    assert data["localization"]["status"] in ("contour_detected", "no_reliable_contour_detected")

    # Backward-compatible 'gradcam' field
    assert data["gradcam"] is not None
    assert data["gradcam"]["method"] == "Gradient-weighted Class Activation Mapping (Grad-CAM)"
    assert data["gradcam"]["layer_name"] == "layer4"
    assert data["gradcam"]["overlay_image_base64"].startswith("data:image/jpeg;base64,")
    assert data["gradcam"]["raw_heatmap_base64"].startswith("data:image/jpeg;base64,")

    # Method-agnostic 'explanation' field
    assert data["explanation"] is not None
    assert data["explanation"]["method"] == data["gradcam"]["method"]
    assert data["explanation"]["attribution_type"] == "class_specific"

    # Forward-pass differential reuse
    assert data["probabilities"] is not None
    validate_probability_distribution(data["probabilities"])
    assert data["top_predictions"] is not None
    assert len(data["top_predictions"]) == 3
    assert data["top_predictions"][0]["rank"] == 1


# =============================================================================
# 2. Grad-CAM++ Integration
# =============================================================================

def test_case_explanation_gradcam_plus_plus(client, test_case_with_image):
    """
    Requesting method='gradcam++' populates 'explanation' with stabilized Grad-CAM++
    and leaves 'gradcam' None.
    """
    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    headers = test_case_with_image["headers"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation",
        params={"method": "gradcam++"},
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["method"] == "gradcam++"
    # Strict isolation: gradcam field is None
    assert data["gradcam"] is None

    # Explanation field holds Grad-CAM++
    expl = data["explanation"]
    assert expl is not None
    assert expl["method"] == "Grad-CAM++ (with non-negative curvature stabilization)"
    assert expl["layer_name"] == "layer4"
    assert expl["attribution_type"] == "class_specific"
    assert expl["overlay_image_base64"].startswith("data:image/jpeg;base64,")
    assert expl["raw_heatmap_base64"].startswith("data:image/jpeg;base64,")

    # Differential probabilities
    assert data["probabilities"] is not None
    validate_probability_distribution(data["probabilities"])


# =============================================================================
# 3. Vanilla Saliency Integration
# =============================================================================

def test_case_explanation_saliency(client, test_case_with_image):
    """
    Requesting method='saliency' populates 'explanation' with pixel attribution
    and leaves 'gradcam' None.
    """
    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    headers = test_case_with_image["headers"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation?method=saliency",
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["method"] == "saliency"
    assert data["gradcam"] is None

    expl = data["explanation"]
    assert expl is not None
    assert expl["method"] == "Vanilla Saliency (Input Gradient)"
    assert expl["layer_name"] == "input_image_pixels"
    assert expl["attribution_type"] == "class_specific"
    assert expl["overlay_image_base64"] is not None


# =============================================================================
# 4. CBAM Attention Map Semantics (Class-Agnostic)
# =============================================================================

def test_case_explanation_attention_semantics(client, test_case_with_image):
    """
    Requesting method='attention' verifies class-agnostic semantics:
    target_class is None, target_class_probability is None, attribution_type is 'class_agnostic'.
    """
    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    headers = test_case_with_image["headers"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation?method=attention",
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["method"] == "attention"
    assert data["gradcam"] is None

    expl = data["explanation"]
    assert expl is not None
    assert expl["method"] == "CBAM In-Network Spatial Attention Heatmap"
    assert expl["layer_name"] == "cbam_spatial_attention"
    # Class-agnostic guarantees
    assert expl["attribution_type"] == "class_agnostic"
    assert expl["target_class"] is None
    assert expl["target_class_probability"] is None
    assert "Experimental deep visual attention only" in expl["disclaimer"]


# =============================================================================
# 5. Invalid Method Rejection (HTTP 422)
# =============================================================================

def test_case_explanation_invalid_method_rejected(client, test_case_with_image):
    """Passing an unrecognized explainability method returns HTTP 422 Unprocessable Entity."""
    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    headers = test_case_with_image["headers"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation?method=invalid_algo",
        headers=headers,
    )
    assert resp.status_code == 422
    assert "Unsupported explainability method" in resp.json()["detail"]


# =============================================================================
# 6. Target Class Selection Across Methods
# =============================================================================

def test_case_explanation_specific_target_class(client, test_case_with_image):
    """Explaining a specific diagnosis code (e.g. MEL) correctly assigns target_class."""
    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    headers = test_case_with_image["headers"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation?method=gradcam&target_class=MEL",
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["gradcam"]["target_class"] == "MEL"
    assert data["explanation"]["target_class"] == "MEL"
    assert 0.0 <= data["explanation"]["target_class_probability"] <= 100.0


# =============================================================================
# 7. Standalone Image Explain Endpoint Across Methods
# =============================================================================

def test_standalone_image_explain_supports_methods(client, auth_user):
    """POST /api/v1/images/explain supports method selection on direct file upload."""
    img_buf = _make_synthetic_jpeg_bytes(224, 224)
    files = {"file": ("direct_lesion.jpg", img_buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/explain",
        params={"method": "gradcam++"},
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["case_id"] is None
    assert data["image_id"] is None
    assert data["method"] == "gradcam++"
    assert data["gradcam"] is None
    assert data["explanation"]["method"] == "Grad-CAM++ (with non-negative curvature stabilization)"
    assert data["probabilities"] is not None
    validate_probability_distribution(data["probabilities"])


def test_standalone_image_explain_invalid_method_rejected(client, auth_user):
    """POST /api/v1/images/explain with invalid method returns HTTP 422."""
    img_buf = _make_synthetic_jpeg_bytes(224, 224)
    files = {"file": ("direct_lesion.jpg", img_buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/explain?method=unsupported_method",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 422
    assert "Unsupported explainability method" in resp.json()["detail"]


# =============================================================================
# 8. Missing Synthetic Integration Tests (Phase 9.4.2)
# =============================================================================

def test_standalone_image_explain_saliency(client, auth_user):
    """1. POST /api/v1/images/explain with method=saliency."""
    img_buf = _make_synthetic_jpeg_bytes(224, 224)
    files = {"file": ("direct_saliency.jpg", img_buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/explain?method=saliency",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["case_id"] is None
    assert data["image_id"] is None
    assert data["method"] == "saliency"
    assert data["gradcam"] is None
    assert data["explanation"]["method"] == "Vanilla Saliency (Input Gradient)"
    assert data["explanation"]["layer_name"] == "input_image_pixels"
    assert data["explanation"]["attribution_type"] == "class_specific"
    assert data["explanation"]["overlay_image_base64"].startswith("data:image/jpeg;base64,")
    assert data["probabilities"] is not None
    validate_probability_distribution(data["probabilities"])
    assert data["top_predictions"] is not None
    assert len(data["top_predictions"]) == 3


def test_standalone_image_explain_attention(client, auth_user):
    """2. POST /api/v1/images/explain with method=attention."""
    img_buf = _make_synthetic_jpeg_bytes(224, 224)
    files = {"file": ("direct_attention.jpg", img_buf, "image/jpeg")}

    resp = client.post(
        "/api/v1/images/explain?method=attention",
        files=files,
        headers=auth_user["headers"],
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["case_id"] is None
    assert data["image_id"] is None
    assert data["method"] == "attention"
    assert data["gradcam"] is None
    assert data["explanation"]["method"] == "CBAM In-Network Spatial Attention Heatmap"
    assert data["explanation"]["layer_name"] == "cbam_spatial_attention"
    assert data["explanation"]["attribution_type"] == "class_agnostic"
    assert data["explanation"]["target_class"] is None
    assert data["explanation"]["target_class_probability"] is None
    assert data["probabilities"] is not None
    validate_probability_distribution(data["probabilities"])


def test_explainer_forward_pass_counts_via_test_doubles():
    """
    3. Forward-pass counting using synthetic test doubles:
       - Grad-CAM: exactly one forward pass
       - Grad-CAM++: exactly one forward pass
       - Saliency: exactly one forward pass
       - CBAM Attention: exactly two documented forward passes
    """
    class SyntheticTestCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(8, 6)
            self.forward_call_count = 0

        def forward(self, x):
            self.forward_call_count += 1
            h = torch.relu(self.conv(x))
            pooled = self.pool(h)
            flat = torch.flatten(pooled, 1)
            return self.fc(flat)

    class SyntheticTestCBAM(SyntheticTestCNN):
        def __init__(self):
            super().__init__()
            self.spatial_call_count = 0

        def get_spatial_attention_map(self, x):
            self.spatial_call_count += 1
            # Return spatial attention map (1, 1, H, W)
            return torch.sigmoid(torch.ones(1, 1, x.shape[2], x.shape[3]))

    # Deterministic synthetic image (64x64x3)
    synth_img = np.full((64, 64, 3), (200, 150, 120), dtype=np.uint8)
    cv2.circle(synth_img, (32, 32), 12, (50, 20, 10), -1)

    # 3.1 Grad-CAM: exactly 1 forward pass
    m_gc = SyntheticTestCNN().eval()
    exp_gc = GradCAMExplainer(model=m_gc, target_layer=m_gc.conv)
    res_gc = exp_gc.explain(synth_img)
    assert res_gc["status"] == "success"
    assert m_gc.forward_call_count == 1, f"Expected 1 forward pass for Grad-CAM, got {m_gc.forward_call_count}"

    # 3.2 Grad-CAM++: exactly 1 forward pass
    m_gcpp = SyntheticTestCNN().eval()
    exp_gcpp = GradCAMPlusPlusExplainer(model=m_gcpp, target_layer=m_gcpp.conv)
    res_gcpp = exp_gcpp.explain(synth_img)
    assert res_gcpp["status"] == "success"
    assert m_gcpp.forward_call_count == 1, f"Expected 1 forward pass for Grad-CAM++, got {m_gcpp.forward_call_count}"

    # 3.3 Vanilla Saliency: exactly 1 forward pass
    m_sal = SyntheticTestCNN().eval()
    exp_sal = SaliencyMapExplainer(model=m_sal)
    res_sal = exp_sal.explain(synth_img)
    assert res_sal["status"] == "success"
    assert m_sal.forward_call_count == 1, f"Expected 1 forward pass for Saliency, got {m_sal.forward_call_count}"

    # 3.4 CBAM Attention: exactly 2 documented forward passes (1 spatial attention + 1 classification logits)
    m_cbam = SyntheticTestCBAM().eval()
    exp_cbam = CBAMAttentionExplainer(model=m_cbam)
    res_cbam = exp_cbam.explain(synth_img)
    assert res_cbam["status"] == "success"
    assert m_cbam.spatial_call_count == 1, f"Expected 1 spatial extraction pass, got {m_cbam.spatial_call_count}"
    assert m_cbam.forward_call_count == 1, f"Expected 1 classification forward pass, got {m_cbam.forward_call_count}"
    total_cbam_passes = m_cbam.spatial_call_count + m_cbam.forward_call_count
    assert total_cbam_passes == 2, f"Expected exactly 2 forward passes for CBAM, got {total_cbam_passes}"


def test_explain_endpoints_no_redundant_inference_calls(client, test_case_with_image, auth_user, monkeypatch):
    """
    4. Confirm no redundant predict_image() or predict_uploaded_image() calls occur.
    """
    predict_image_calls = 0
    predict_uploaded_calls = 0

    def mock_predict_image(*args, **kwargs):
        nonlocal predict_image_calls
        predict_image_calls += 1
        raise AssertionError("predict_image should not be called by explanation endpoints!")

    def mock_predict_uploaded(*args, **kwargs):
        nonlocal predict_uploaded_calls
        predict_uploaded_calls += 1
        raise AssertionError("predict_uploaded_image should not be called by explanation endpoints!")

    monkeypatch.setattr(predict, "predict_image", mock_predict_image)
    monkeypatch.setattr(predict, "predict_uploaded_image", mock_predict_uploaded)

    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    headers = test_case_with_image["headers"]

    # GET case explanation
    get_resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation?method=gradcam",
        headers=headers,
    )
    assert get_resp.status_code == 200

    # POST uploaded image explanation
    img_buf = _make_synthetic_jpeg_bytes(224, 224)
    files = {"file": ("test_inference_check.jpg", img_buf, "image/jpeg")}
    post_resp = client.post(
        "/api/v1/images/explain?method=gradcam",
        files=files,
        headers=headers,
    )
    assert post_resp.status_code == 200

    # Assert zero redundant inference calls
    assert predict_image_calls == 0, f"predict_image called {predict_image_calls} times!"
    assert predict_uploaded_calls == 0, f"predict_uploaded_image called {predict_uploaded_calls} times!"


def test_case_explanation_unsupported_transformer_returns_422(client, test_case_with_image, monkeypatch):
    """
    5. Unsupported transformer architecture returns HTTP 422.
    """
    def mock_explain_transformer(*args, **kwargs):
        raise NotImplementedError("Grad-CAM is not supported for Swin Transformer ('swin_t').")

    monkeypatch.setattr(main, "explain_image_with_method", mock_explain_transformer)

    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    headers = test_case_with_image["headers"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation",
        headers=headers,
    )
    assert resp.status_code == 422
    assert "Grad-CAM is not supported for Swin Transformer" in resp.json()["detail"]


def test_top_predictions_sorting_and_metadata_integrity(client, test_case_with_image):
    """
    6. Top-N predictions are sorted correctly and preserve PAD-UFES-20 disease metadata.
    """
    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    headers = test_case_with_image["headers"]

    resp = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation?method=gradcam",
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()

    top_preds = data["top_predictions"]
    assert top_preds is not None
    assert len(top_preds) == 3

    # Strictly sorted in non-increasing probability order
    assert top_preds[0]["probability"] >= top_preds[1]["probability"] >= top_preds[2]["probability"]

    # Rank 1 matches predicted class
    assert top_preds[0]["class_code"] == data["predicted_class"]

    # Metadata integrity
    for i, item in enumerate(top_preds):
        assert item["rank"] == i + 1
        code = item["class_code"]
        assert code in {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
        expected_meta = DISEASE_METADATA[code]
        assert item["disease_name"] == expected_meta["name"]
        assert item["category"] == expected_meta["category"]
        assert item["risk_level"] == expected_meta["risk_level"]


def test_case_explanation_url_encoded_gradcam_plus_plus(client, test_case_with_image):
    """
    7. Valid URL-encoded Grad-CAM++ method ('%2B%2B') and 'gradcamplusplus' alias.
    """
    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    headers = test_case_with_image["headers"]

    # 7.1 Percent-encoded plus signs (?method=gradcam%2B%2B)
    resp1 = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation?method=gradcam%2B%2B",
        headers=headers,
    )
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["method"] == "gradcam++"
    assert data1["gradcam"] is None
    assert data1["explanation"]["method"] == "Grad-CAM++ (with non-negative curvature stabilization)"

    # 7.2 Explicit URL-safe alias (?method=gradcamplusplus)
    resp2 = client.get(
        f"/api/v1/cases/{case_id}/images/{image_id}/explanation?method=gradcamplusplus",
        headers=headers,
    )
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["method"] == "gradcam++"
    assert data2["gradcam"] is None
    assert data2["explanation"]["method"] == "Grad-CAM++ (with non-negative curvature stabilization)"


def test_case_explanation_whitespace_method_rejected_422(client, test_case_with_image):
    """
    8. Invalid whitespace-containing method returns HTTP 422.
    """
    case_id = test_case_with_image["case_id"]
    image_id = test_case_with_image["image_id"]
    headers = test_case_with_image["headers"]

    whitespace_test_cases = [
        ("gradcam++", "Unencoded plus signs decoded to spaces"),
        ("gradcam%20%20", "Double trailing spaces"),
        ("%20gradcam", "Leading space"),
        ("gradcam%20", "Trailing space"),
        ("grad%20cam", "Internal space"),
    ]

    for qs_val, label in whitespace_test_cases:
        resp = client.get(
            f"/api/v1/cases/{case_id}/images/{image_id}/explanation?method={qs_val}",
            headers=headers,
        )
        assert resp.status_code == 422, f"Expected 422 for {label} ('{qs_val}'), got {resp.status_code}"
        assert "Method name must not contain whitespace" in resp.json()["detail"], (
            f"Expected whitespace error detail for {label}, got: {resp.json().get('detail')}"
        )
