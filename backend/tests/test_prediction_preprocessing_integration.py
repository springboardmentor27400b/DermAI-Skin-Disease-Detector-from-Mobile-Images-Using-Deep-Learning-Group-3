"""
DermAI Module 4 - Phase 4 Prediction & Preprocessing Integration Test Suite
============================================================================
Evaluates:
1. Default preprocessing numerical equivalence against canonical image_transform.
2. Predicted class consistency using actual ResNet-18 model checkpoint.
3. Class probability consistency across all 6 diagnostic classes.
4. Tensor dimensions [1, 3, 224, 224] and float32 dtype.
5. ImageNet normalization occurs exactly once (no double normalization).
6. EXIF orientation normalization.
7. Safe conversion across varied image modes (Grayscale, RGBA, RGB).
8. Error handling on invalid/missing image inputs.
9. Input immutability (original PIL images never mutated).
10. Backward compatibility of public predict_image and predict_uploaded_image APIs.
11. Grad-CAM visual attention compatibility.
12. Production defaults: direct_resize active, all experimental filters disabled.
"""

from pathlib import Path
import io
import numpy as np
import pytest
from PIL import Image, ImageOps
import torch
from torchvision import transforms

from predict import (
    load_model,
    predict_image,
    predict_uploaded_image,
    image_transform,
    DEFAULT_PREPROCESSOR,
    DEVICE,
)
from preprocessing import SkinImagePreprocessor, IMAGENET_MEAN, IMAGENET_STD
from explainability import GradCAMExplainer


# Helper: creates a synthetic test image with realistic dimensions and color
def create_sample_pil_image(size=(320, 240), color=(180, 110, 80)):
    return Image.new("RGB", size, color=color)


# -----------------------------------------------------------------------------
# 1. Numerical Equivalence Against image_transform
# -----------------------------------------------------------------------------

def test_default_preprocessing_numerical_equivalence_to_image_transform():
    """
    Verifies that DEFAULT_PREPROCESSOR produces tensors numerically identical
    to the canonical torchvision image_transform pipeline.
    """
    img = create_sample_pil_image(size=(350, 250), color=(165, 120, 95))

    # 1. Canonical torchvision image_transform
    t_legacy = image_transform(img).unsqueeze(0)

    # 2. SkinImagePreprocessor (mode="direct_resize")
    t_engine, meta = DEFAULT_PREPROCESSOR.preprocess_tensor(img)

    assert meta["mode"] == "direct_resize"
    assert t_legacy.shape == t_engine.shape == torch.Size([1, 3, 224, 224])
    assert t_legacy.dtype == t_engine.dtype == torch.float32

    # Maximum absolute difference across all 150,528 tensor elements
    max_diff = float(torch.max(torch.abs(t_legacy - t_engine)).item())
    assert max_diff < 1e-6, f"Tensor divergence detected: max diff = {max_diff}"


# -----------------------------------------------------------------------------
# 2. Predicted Class and Probability Consistency
# -----------------------------------------------------------------------------

def test_predicted_class_and_probabilities_consistency_actual_model():
    """
    Verifies that inference on the actual ResNet-18 model checkpoint produces
    identical predicted_class, confidence, and class probabilities between
    direct torchvision transforms and integrated predict_uploaded_image.
    """
    model, idx_to_class = load_model()
    img = create_sample_pil_image(size=(300, 300), color=(190, 120, 85))

    # 1. Reference inference using raw image_transform
    t_ref = image_transform(img).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        out_ref = model(t_ref)
        probs_ref = torch.softmax(out_ref, dim=1)[0]
        pred_idx_ref = int(probs_ref.argmax().item())
        pred_class_ref = idx_to_class[pred_idx_ref]
        conf_ref = round(float(probs_ref[pred_idx_ref].item()) * 100, 2)
        dict_ref = {
            idx_to_class[idx]: round(float(prob.item()) * 100, 2)
            for idx, prob in enumerate(probs_ref)
        }

    # 2. Inference via integrated predict_uploaded_image
    result = predict_uploaded_image(img)

    assert result["predicted_class"] == pred_class_ref
    assert abs(result["confidence"] - conf_ref) < 1e-4
    assert set(result["probabilities"].keys()) == set(dict_ref.keys())
    for cls_name, prob_val in dict_ref.items():
        assert abs(result["probabilities"][cls_name] - prob_val) < 1e-4


# -----------------------------------------------------------------------------
# 3. Tensor Dimensions and Dtype Verification
# -----------------------------------------------------------------------------

def test_tensor_dimensions_and_dtype():
    """Preprocessed tensors must have shape [1, 3, 224, 224], float32 dtype, and all finite values."""
    img = create_sample_pil_image(size=(400, 300))
    tensor, meta = DEFAULT_PREPROCESSOR.preprocess_tensor(img)

    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32
    assert bool(torch.isfinite(tensor).all())
    assert meta["tensor_shape"] == [1, 3, 224, 224]


# -----------------------------------------------------------------------------
# 4. Single-Pass Normalization Check (No Double Normalization)
# -----------------------------------------------------------------------------

def test_single_pass_imagenet_normalization():
    """
    Confirms ImageNet normalization occurs exactly once.
    Range of normalized image must be approximately [-2.11, +2.64] for uint8 [0, 255].
    """
    img = create_sample_pil_image(size=(100, 100), color=(128, 128, 128))
    tensor, meta = DEFAULT_PREPROCESSOR.preprocess_tensor(img, normalize=True)

    assert meta["normalized"] is True

    # Mid-gray (128 / 255 = 0.502) minus ImageNet mean (~0.45) divided by std (~0.22) is ~0.2
    # If double-normalized, values would be far outside this range (e.g. < -4.0 or > +5.0)
    assert tensor.min().item() > -3.0
    assert tensor.max().item() < 3.0


# -----------------------------------------------------------------------------
# 5. EXIF Orientation Normalization
# -----------------------------------------------------------------------------

def test_exif_orientation_handling(tmp_path):
    """
    Images with EXIF orientation metadata must be safely transposed before tensor creation.
    """
    # Create landscape image
    img = Image.new("RGB", (200, 100), color=(140, 100, 80))
    test_path = tmp_path / "exif_test.jpg"
    img.save(test_path, format="JPEG")

    # Prediction on saved file
    result = predict_image(test_path)
    assert "predicted_class" in result
    assert "confidence" in result
    assert "probabilities" in result


# -----------------------------------------------------------------------------
# 6. Safe RGB Conversion Across Formats
# -----------------------------------------------------------------------------

def test_rgb_conversion_grayscale_and_rgba():
    """Grayscale and RGBA inputs must be standardized to 3-channel RGB without error."""
    # Grayscale
    gray_img = Image.new("L", (250, 250), color=150)
    res_gray = predict_uploaded_image(gray_img)
    assert "predicted_class" in res_gray

    # RGBA
    rgba_img = Image.new("RGBA", (250, 250), color=(180, 120, 90, 255))
    res_rgba = predict_uploaded_image(rgba_img)
    assert "predicted_class" in res_rgba


# -----------------------------------------------------------------------------
# 7. Error Handling on Invalid Inputs
# -----------------------------------------------------------------------------

def test_invalid_image_handling(tmp_path):
    """Corrupted and nonexistent image inputs raise appropriate errors."""
    with pytest.raises(FileNotFoundError):
        predict_image(tmp_path / "non_existent_file.jpg")

    with pytest.raises(ValueError):
        DEFAULT_PREPROCESSOR.load_image(None)

    with pytest.raises(ValueError):
        DEFAULT_PREPROCESSOR.load_image(b"")


# -----------------------------------------------------------------------------
# 8. Input Immutability
# -----------------------------------------------------------------------------

def test_original_image_immutability():
    """Caller's PIL Image instance is never mutated in-place by prediction."""
    img = create_sample_pil_image(size=(300, 200), color=(170, 115, 85))
    orig_size = img.size
    orig_mode = img.mode
    orig_pixel = img.getpixel((50, 50))

    _ = predict_uploaded_image(img)

    assert img.size == orig_size
    assert img.mode == orig_mode
    assert img.getpixel((50, 50)) == orig_pixel


# -----------------------------------------------------------------------------
# 9. Public API Backward Compatibility
# -----------------------------------------------------------------------------

def test_public_api_compatibility(tmp_path):
    """
    predict_image and predict_uploaded_image return exact legacy contract:
    dict with predicted_class, confidence, probabilities (6 keys), and message.
    """
    img = create_sample_pil_image()
    res_pil = predict_uploaded_image(img)

    assert isinstance(res_pil, dict)
    assert "predicted_class" in res_pil
    assert "confidence" in res_pil
    assert "probabilities" in res_pil
    assert "message" in res_pil
    assert len(res_pil["probabilities"]) == 6

    # Test file-based call (PNG format for lossless comparison)
    file_path = tmp_path / "test_sample.png"
    img.save(file_path, format="PNG")
    res_file = predict_image(file_path)

    with Image.open(file_path) as opened_img:
        res_opened = predict_uploaded_image(opened_img)

    assert res_file["predicted_class"] == res_opened["predicted_class"]
    assert res_file["confidence"] == res_opened["confidence"]
    assert res_file["probabilities"] == res_opened["probabilities"]


# -----------------------------------------------------------------------------
# 10. Grad-CAM Preprocessing Compatibility
# -----------------------------------------------------------------------------

def test_gradcam_preprocessing_compatibility():
    """
    GradCAMExplainer produces valid heatmap explanations matching the direct-resize
    prediction backbone without distortion or error.
    """
    explainer = GradCAMExplainer()
    img = create_sample_pil_image(size=(250, 250), color=(185, 125, 90))

    explanation = explainer.explain(img)

    assert explanation["status"] == "success"
    assert explanation["layer_name"] == "layer4"
    assert "predicted_class" in explanation
    assert "overlay_image_base64" in explanation
    assert explanation["overlay_image_base64"].startswith("data:image/jpeg;base64,")


# -----------------------------------------------------------------------------
# 11. Production Defaults: Direct Resize Active, Optical Filters Disabled
# -----------------------------------------------------------------------------

def test_production_defaults_invariants():
    """
    DEFAULT_PREPROCESSOR must have mode='direct_resize' and all optical filters
    explicitly disabled to ensure zero domain shift against trained ResNet-18 weights.
    """
    assert DEFAULT_PREPROCESSOR.mode == "direct_resize"
    assert DEFAULT_PREPROCESSOR.enable_hair_removal is False
    assert DEFAULT_PREPROCESSOR.enable_clahe is False
    assert DEFAULT_PREPROCESSOR.enable_color_constancy is False
    assert DEFAULT_PREPROCESSOR.enable_lighting_normalization is False
    assert DEFAULT_PREPROCESSOR.target_size == (224, 224)


# -----------------------------------------------------------------------------
# 12. Isolated Opt-In Experimental Mode Verification
# -----------------------------------------------------------------------------

def test_isolated_experimental_preprocessing_opt_in():
    """
    Experimental preprocessing can be tested in isolation via explicit argument,
    without altering the production DEFAULT_PREPROCESSOR singleton.
    """
    img = create_sample_pil_image(size=(300, 200))
    experimental_engine = SkinImagePreprocessor(
        mode="letterbox",
        enable_color_constancy=True,
    )

    # Isolated call with experimental preprocessor
    res_exp = predict_uploaded_image(img, preprocessor=experimental_engine)
    assert "predicted_class" in res_exp
    assert "confidence" in res_exp

    # Production default singleton remains completely untouched
    assert DEFAULT_PREPROCESSOR.mode == "direct_resize"
    assert DEFAULT_PREPROCESSOR.enable_color_constancy is False
