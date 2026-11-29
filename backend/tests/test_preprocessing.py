"""
DermAI Module 4 - Phase 1 Preprocessing Engine Test Suite
==========================================================
Verifies:
1. Aspect-ratio preserving letterbox resizing on landscape, portrait, and square images.
2. Exact 224x224 target output dimensions.
3. Padding behaviors (symmetric centering and configurable pad color).
4. Safe RGB conversion across varied image modes (Grayscale, RGBA, CMYK).
5. EXIF orientation normalization.
6. ImageNet channel normalization values, finite checks, and tensor shapes.
7. Separation of raw uint8 arrays vs normalized float32 tensors (no double normalization).
8. Legacy direct-resize mode compatibility with existing model weights.
9. Robust handling of diverse input types (PIL, Path, BytesIO, bytes, NumPy).
10. Explicit exception handling on invalid/corrupted inputs.
"""

import io
from pathlib import Path
import numpy as np
import pytest
from PIL import Image, ImageOps
import torch

from preprocessing import (
    SkinImagePreprocessor,
    DermAIPreprocessingEngine,
    get_default_preprocessor,
    IMAGENET_MEAN,
    IMAGENET_STD,
    DEFAULT_TARGET_SIZE,
)


# -----------------------------------------------------------------------------
# 1. Aspect-Ratio Preserving Letterbox Tests
# -----------------------------------------------------------------------------

def test_landscape_letterbox_preserves_aspect_ratio():
    """
    Landscape 1920x1080 (16:9) image should be scaled to fit width (224),
    yielding a scaled height of 126, padded top & bottom by 49 px to 224x224.
    """
    preprocessor = SkinImagePreprocessor(target_size=(224, 224), mode="letterbox")
    img = Image.new("RGB", (1920, 1080), color=(200, 100, 50))

    result_img, meta = preprocessor.preprocess_image(img)

    assert result_img.size == (224, 224)
    assert meta["processed_dimensions"] == {"width": 224, "height": 224}
    assert meta["original_dimensions"] == {"width": 1920, "height": 1080}
    assert meta["scaled_dimensions"] == {"width": 224, "height": 126}

    # Verify vertical padding
    padding = meta["padding"]
    assert padding["left"] == 0
    assert padding["right"] == 0
    assert padding["top"] == 49
    assert padding["bottom"] == 49
    assert padding["top"] + meta["scaled_dimensions"]["height"] + padding["bottom"] == 224

    # Aspect ratio check: 1920/1080 == 1.777..., 224/126 == 1.777...
    orig_ratio = 1920 / 1080
    scaled_ratio = meta["scaled_dimensions"]["width"] / meta["scaled_dimensions"]["height"]
    assert abs(orig_ratio - scaled_ratio) < 0.02


def test_portrait_letterbox_preserves_aspect_ratio():
    """
    Portrait 800x1200 image should be scaled to fit height (224),
    yielding a scaled width of 149, padded left & right by 37/38 px to 224x224.
    """
    preprocessor = SkinImagePreprocessor(target_size=(224, 224), mode="letterbox")
    img = Image.new("RGB", (800, 1200), color=(50, 150, 200))

    result_img, meta = preprocessor.preprocess_image(img)

    assert result_img.size == (224, 224)
    assert meta["processed_dimensions"] == {"width": 224, "height": 224}
    assert meta["scaled_dimensions"] == {"width": 149, "height": 224}

    padding = meta["padding"]
    assert padding["top"] == 0
    assert padding["bottom"] == 0
    assert padding["left"] == 37
    assert padding["right"] == 38
    assert padding["left"] + meta["scaled_dimensions"]["width"] + padding["right"] == 224

    orig_ratio = 800 / 1200
    scaled_ratio = meta["scaled_dimensions"]["width"] / meta["scaled_dimensions"]["height"]
    assert abs(orig_ratio - scaled_ratio) < 0.02


def test_square_image_letterbox():
    """Square images (e.g. 500x500 or 224x224) should scale evenly with zero padding."""
    preprocessor = SkinImagePreprocessor(target_size=(224, 224), mode="letterbox")
    img = Image.new("RGB", (500, 500), color=(100, 200, 100))

    result_img, meta = preprocessor.preprocess_image(img)

    assert result_img.size == (224, 224)
    assert meta["scaled_dimensions"] == {"width": 224, "height": 224}
    assert meta["padding"] == {"left": 0, "top": 0, "right": 0, "bottom": 0}


def test_very_small_image_upscaling():
    """Small thumbnails (e.g. 16x12) should scale up while strictly preserving aspect ratio."""
    preprocessor = SkinImagePreprocessor(target_size=(224, 224), mode="letterbox")
    img = Image.new("RGB", (16, 12), color=(80, 80, 80))

    result_img, meta = preprocessor.preprocess_image(img)

    assert result_img.size == (224, 224)
    assert meta["scaled_dimensions"] == {"width": 224, "height": 168}
    assert meta["padding"]["left"] == 0
    assert meta["padding"]["right"] == 0
    assert meta["padding"]["top"] == 28
    assert meta["padding"]["bottom"] == 28


def test_padding_color_configurable():
    """Neutral padding color should be configurable (e.g. neutral gray or black)."""
    # 1. Custom neutral gray padding (128, 128, 128)
    preprocessor_gray = SkinImagePreprocessor(
        target_size=(224, 224),
        mode="letterbox",
        pad_color=(128, 128, 128),
    )
    img_landscape = Image.new("RGB", (300, 100), color=(255, 0, 0))
    res_gray, _ = preprocessor_gray.preprocess_image(img_landscape)
    arr_gray = np.array(res_gray)
    # Top-left corner must be the padding color
    assert tuple(arr_gray[0, 0]) == (128, 128, 128)
    # Center must be the red image content
    assert tuple(arr_gray[112, 112]) == (255, 0, 0)

    # 2. Default black padding (0, 0, 0)
    preprocessor_black = SkinImagePreprocessor(target_size=(224, 224), mode="letterbox")
    res_black, _ = preprocessor_black.preprocess_image(img_landscape)
    arr_black = np.array(res_black)
    assert tuple(arr_black[0, 0]) == (0, 0, 0)


# -----------------------------------------------------------------------------
# 2. Color Conversion & EXIF Handling Tests
# -----------------------------------------------------------------------------

def test_rgb_conversion_from_grayscale_rgba_and_cmyk():
    """Non-RGB images must be consistently normalized to 3-channel RGB."""
    preprocessor = SkinImagePreprocessor()

    # Grayscale
    gray_img = Image.new("L", (100, 100), color=120)
    res_gray, _ = preprocessor.preprocess_image(gray_img)
    assert res_gray.mode == "RGB"
    assert np.array(res_gray).shape == (224, 224, 3)

    # RGBA
    rgba_img = Image.new("RGBA", (100, 100), color=(100, 150, 200, 255))
    res_rgba, _ = preprocessor.preprocess_image(rgba_img)
    assert res_rgba.mode == "RGB"
    assert np.array(res_rgba).shape == (224, 224, 3)

    # CMYK
    cmyk_img = Image.new("CMYK", (100, 100), color=(0, 100, 100, 0))
    res_cmyk, _ = preprocessor.preprocess_image(cmyk_img)
    assert res_cmyk.mode == "RGB"
    assert np.array(res_cmyk).shape == (224, 224, 3)


def test_exif_orientation_handling():
    """Images with EXIF rotation tags must be transposed without exception."""
    preprocessor = SkinImagePreprocessor()
    img = Image.new("RGB", (300, 200), color=(180, 70, 70))

    # Add mock EXIF with tag 6 (rotate 90 degrees CW)
    exif = img.getexif()
    exif[0x0112] = 6  # Orientation tag
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    buf.seek(0)

    res_img, meta = preprocessor.preprocess_image(buf)
    assert res_img.size == (224, 224)
    # With orientation 6, (300, 200) transposes to portrait (200, 300)
    assert meta["original_dimensions"] == {"width": 200, "height": 300}


# -----------------------------------------------------------------------------
# 3. Normalization, Tensor Shapes & Double-Normalization Guards
# -----------------------------------------------------------------------------

def test_imagenet_normalization_and_tensor_shape():
    """
    Tensors should have shape (1, 3, 224, 224), float32 dtype, all finite values,
    and correct ImageNet channel scaling.
    """
    preprocessor = SkinImagePreprocessor(target_size=(224, 224), mode="letterbox")

    # 1. Pure white image [255, 255, 255] (unnormalized float 1.0)
    white_img = Image.new("RGB", (224, 224), color=(255, 255, 255))
    tensor, meta = preprocessor.preprocess_tensor(white_img, normalize=True, add_batch_dim=True)

    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()
    assert meta["normalized"] is True
    assert meta["normalization_stats"]["mean"] == list(IMAGENET_MEAN)
    assert meta["normalization_stats"]["std"] == list(IMAGENET_STD)

    # Check normalized value for white: (1.0 - mean) / std
    expected_r = (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    expected_g = (1.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1]
    expected_b = (1.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2]

    assert abs(tensor[0, 0, 100, 100].item() - expected_r) < 1e-3
    assert abs(tensor[0, 1, 100, 100].item() - expected_g) < 1e-3
    assert abs(tensor[0, 2, 100, 100].item() - expected_b) < 1e-3

    # 2. Pure black image [0, 0, 0] (unnormalized float 0.0)
    black_img = Image.new("RGB", (224, 224), color=(0, 0, 0))
    tensor_black, _ = preprocessor.preprocess_tensor(black_img, normalize=True)
    expected_black_r = (0.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    assert abs(tensor_black[0, 0, 100, 100].item() - expected_black_r) < 1e-3


def test_separation_of_raw_array_and_normalized_tensor():
    """
    preprocess_array returns raw uint8 array in [0, 255].
    preprocess_tensor(normalize=False) returns float in [0.0, 1.0].
    preprocess_tensor(normalize=True) returns ImageNet normalized float.
    Ensures normalization cannot accidentally occur twice.
    """
    preprocessor = SkinImagePreprocessor()
    img = Image.new("RGB", (224, 224), color=(100, 150, 200))

    # Raw NumPy array
    arr, arr_meta = preprocessor.preprocess_array(img)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.uint8
    assert arr.shape == (224, 224, 3)
    assert arr[0, 0, 0] == 100

    # Tensor without normalization
    raw_tensor, raw_meta = preprocessor.preprocess_tensor(img, normalize=False, add_batch_dim=False)
    assert raw_meta["normalized"] is False
    assert raw_tensor.shape == (3, 224, 224)
    assert abs(raw_tensor[0, 0, 0].item() - (100.0 / 255.0)) < 1e-3

    # Tensor with normalization
    norm_tensor, norm_meta = preprocessor.preprocess_tensor(img, normalize=True, add_batch_dim=True)
    assert norm_meta["normalized"] is True
    expected_norm = (100.0 / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    assert abs(norm_tensor[0, 0, 0, 0].item() - expected_norm) < 1e-3


# -----------------------------------------------------------------------------
# 4. Legacy Preprocessing Compatibility Tests
# -----------------------------------------------------------------------------

def test_legacy_direct_resize_matches_training_and_inference():
    """
    mode='direct_resize' must perform non-padded bilinear scaling,
    matching existing ResNet-18 model expectations.
    """
    preprocessor = SkinImagePreprocessor(target_size=(224, 224), mode="direct_resize")
    img = Image.new("RGB", (640, 480), color=(120, 140, 160))

    res_img, meta = preprocessor.preprocess_image(img)

    assert res_img.size == (224, 224)
    assert meta["mode"] == "direct_resize"
    assert meta["padding"] == {"left": 0, "top": 0, "right": 0, "bottom": 0}
    assert meta["pad_color"] is None

    # Compare directly to PIL direct resize
    expected_direct = img.resize((224, 224), resample=Image.Resampling.BILINEAR)
    assert np.array_equal(np.array(res_img), np.array(expected_direct))


def test_runtime_mode_override():
    """Preprocessing mode can be overridden per invocation without changing instance state."""
    preprocessor = SkinImagePreprocessor(mode="letterbox")

    # Instance mode is letterbox
    assert preprocessor.mode == "letterbox"

    # Explicit override to direct_resize
    img = Image.new("RGB", (640, 480), color=(10, 20, 30))
    res_direct, meta_direct = preprocessor.preprocess_image(img, mode="direct_resize")
    assert meta_direct["mode"] == "direct_resize"
    assert meta_direct["padding"]["left"] == 0

    # Original instance still defaults to letterbox
    res_lb, meta_lb = preprocessor.preprocess_image(img)
    assert meta_lb["mode"] == "letterbox"
    assert meta_lb["padding"]["top"] > 0


# -----------------------------------------------------------------------------
# 5. Input Type Flexibility Tests
# -----------------------------------------------------------------------------

def test_diverse_input_types(tmp_path):
    """Engine must accept PIL, file Path, bytes, BytesIO, and NumPy arrays identically."""
    preprocessor = SkinImagePreprocessor()
    pil_source = Image.new("RGB", (320, 240), color=(150, 75, 220))

    # 1. PIL Image
    r_pil, _ = preprocessor.preprocess_image(pil_source)

    # 2. BytesIO buffer
    buf = io.BytesIO()
    pil_source.save(buf, format="PNG")
    buf.seek(0)
    r_buf, _ = preprocessor.preprocess_image(buf)
    assert np.array_equal(np.array(r_pil), np.array(r_buf))

    # 3. Raw bytes
    raw_bytes = buf.getvalue()
    r_bytes, _ = preprocessor.preprocess_image(raw_bytes)
    assert np.array_equal(np.array(r_pil), np.array(r_bytes))

    # 4. Filesystem path
    file_path = tmp_path / "lesion_sample.png"
    file_path.write_bytes(raw_bytes)
    r_path, _ = preprocessor.preprocess_image(file_path)
    assert np.array_equal(np.array(r_pil), np.array(r_path))

    # 5. NumPy array
    np_arr = np.array(pil_source)
    r_np, _ = preprocessor.preprocess_image(np_arr)
    assert np.array_equal(np.array(r_pil), np.array(r_np))


# -----------------------------------------------------------------------------
# 6. Error Handling & Guard Tests
# -----------------------------------------------------------------------------

def test_invalid_input_handling():
    """Engine must raise standard, descriptive exceptions on corrupted or invalid inputs."""
    preprocessor = SkinImagePreprocessor()

    # None input
    with pytest.raises(ValueError, match="Image input cannot be None"):
        preprocessor.load_image(None)

    # Empty bytes
    with pytest.raises(ValueError, match="empty"):
        preprocessor.load_image(b"")

    # Corrupted bytes
    with pytest.raises(ValueError, match="Failed to decode"):
        preprocessor.load_image(b"This is not a real image stream")

    # Non-existent file
    with pytest.raises(FileNotFoundError, match="not found"):
        preprocessor.load_image(Path("non_existent_image_12345.jpg"))

    # Unsupported type
    with pytest.raises(TypeError, match="Unsupported image input type"):
        preprocessor.load_image(123456)

    # Invalid target size
    with pytest.raises(ValueError, match="target_size dimensions must be positive"):
        SkinImagePreprocessor(target_size=(0, 224))

    # Invalid mode
    with pytest.raises(ValueError, match="Unsupported preprocessing mode"):
        SkinImagePreprocessor(mode="non_existent_mode")


def test_engine_alias_and_factory():
    """Verify alias and default factory helper."""
    assert DermAIPreprocessingEngine is SkinImagePreprocessor

    default_engine = get_default_preprocessor()
    assert default_engine.target_size == DEFAULT_TARGET_SIZE
    assert default_engine.mode == "letterbox"

