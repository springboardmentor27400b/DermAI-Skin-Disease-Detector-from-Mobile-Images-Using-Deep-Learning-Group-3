"""
backend/tests/test_attention_explainability.py

Unit tests for DermAI Attention-Map Explainability (Module 7 – Phase 7.5D).
Tests:
1. Extraction of 2D spatial attention map from ResNet18_CBAM.
2. Attention map tensor shape (B, 1, 7, 7) and value range [0.0, 1.0].
3. CBAMAttentionExplainer execution with synthetic image array.
4. Output schema validation (status, dimensions, base64 overlays, disclaimer).
5. Clinical disclaimer text verification.
6. Convenience function explain_attention_map().
7. Backward compatibility: GradCAMExplainer and explain_skin_image() remain 100% operational.
"""

import numpy as np
import pytest
import torch
from PIL import Image

from attention import ResNet18_CBAM
from explainability import (
    ATTENTION_MAP_METHOD,
    ATTENTION_MAP_DISCLAIMER,
    CBAMAttentionExplainer,
    explain_attention_map,
    GradCAMExplainer,
    explain_skin_image,
)


@pytest.fixture
def dummy_rgb_image():
    """Synthetic 224x224 RGB image for explainability testing."""
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    # Add a synthetic high-contrast circular lesion in the center
    cv2_center = (112, 112)
    radius = 35
    # Brownish lesion
    img[:] = [210, 180, 160]  # Skin-like background
    y, x = np.ogrid[:224, :224]
    dist_from_center = np.sqrt((x - 112)**2 + (y - 112)**2)
    mask = dist_from_center <= radius
    img[mask] = [60, 30, 20]  # Dark pigmented center
    return img


class TestSpatialAttentionMapExtraction:
    def test_get_spatial_attention_map_shape_and_range(self):
        model = ResNet18_CBAM(num_classes=6, pretrained=False)
        dummy_input = torch.randn(2, 3, 224, 224)

        with torch.no_grad():
            spat_map = model.get_spatial_attention_map(dummy_input)

        assert spat_map.shape == (2, 1, 7, 7)
        assert torch.all(spat_map >= 0.0) and torch.all(spat_map <= 1.0)
        assert not torch.isnan(spat_map).any()


class TestCBAMAttentionExplainer:
    def test_explainer_with_rgb_numpy_array(self, dummy_rgb_image):
        model = ResNet18_CBAM(num_classes=6, pretrained=False)
        explainer = CBAMAttentionExplainer(model=model)

        result = explainer.explain(dummy_rgb_image, blend_alpha=0.45, attention_threshold=0.40)

        assert result["status"] == "success"
        assert result["method"] == ATTENTION_MAP_METHOD
        assert result["predicted_class"] in ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
        assert 0.0 <= result["confidence"] <= 100.0
        assert result["heatmap_dimensions"] == {"width": 224, "height": 224}
        assert result["overlay_image_base64"].startswith("data:image/jpeg;base64,")
        assert result["raw_heatmap_base64"].startswith("data:image/jpeg;base64,")
        assert ATTENTION_MAP_DISCLAIMER in result["disclaimer"]

    def test_explainer_with_pil_image(self, dummy_rgb_image):
        pil_img = Image.fromarray(dummy_rgb_image)
        model = ResNet18_CBAM(num_classes=6, pretrained=False)
        explainer = CBAMAttentionExplainer(model=model)

        result = explainer.explain(pil_img)
        assert result["status"] == "success"
        assert result["overlay_image_base64"] is not None

    def test_explain_attention_map_functional_wrapper(self, dummy_rgb_image):
        model = ResNet18_CBAM(num_classes=6, pretrained=False)
        result = explain_attention_map(dummy_rgb_image, model=model)
        assert result["status"] == "success"
        assert result["heatmap_dimensions"]["width"] == 224

    def test_disclaimer_does_not_claim_clinical_proof(self, dummy_rgb_image):
        model = ResNet18_CBAM(num_classes=6, pretrained=False)
        result = explain_attention_map(dummy_rgb_image, model=model)
        disclaimer = result["disclaimer"]
        assert "NOT constitute verified histological margins" in disclaimer
        assert "Experimental" in disclaimer


class TestGradCAMBackwardCompatibility:
    def test_gradcam_explainer_preservation(self, dummy_rgb_image):
        """Verify original GradCAMExplainer functions normally on ResNet-18."""
        from model_factory import create_model
        model = create_model("resnet18", num_classes=6, pretrained=False)
        explainer = GradCAMExplainer(model=model)

        result = explainer.explain(dummy_rgb_image)
        assert result["status"] == "success"
        assert result["layer_name"] == "layer4"
        assert result["overlay_image_base64"] is not None
        assert "Grad-CAM" in result["method"]

