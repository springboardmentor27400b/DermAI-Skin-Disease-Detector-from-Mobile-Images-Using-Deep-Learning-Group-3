
import base64
import gc
import io
import logging
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from segmentation.architectures.yolo_segmentation import (
    build_yolo_segmentation,
    predict_lesion_segmentation,
)
from segmentation.architectures.unet_plus_plus import UNetPlusPlus
from segmentation.architectures.attention_unet import AttentionUNet
from segmentation.architectures.deeplabv3_plus import DeepLabV3Plus
from segmentation.architectures.segmentation_transformer import (
    SegmentationTransformer,
)
from segmentation.architectures.mask_rcnn import build_mask_rcnn


logger = logging.getLogger(__name__)

BACKEND_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = (
    BACKEND_ROOT / "segmentation" / "training" / "checkpoints"
)

DEVICE = torch.device("cpu")
IMAGE_SIZE = 256

CHECKPOINTS = {
    "U-Net": Path(r"C:\Users\srava\Downloads\unet_final.pth"),
    "U-Net++": CHECKPOINT_DIR / "unet_plus_plus_epoch_1.pth",
    "Attention U-Net": CHECKPOINT_DIR / "attention_unet_epoch_1.pth",
    "DeepLabV3+": CHECKPOINT_DIR / "deeplabv3_plus_epoch_1.pth",
    "Mask R-CNN": CHECKPOINT_DIR / "mask_rcnn_speed_test.pth",
    "Segmentation Transformer": (
        CHECKPOINT_DIR / "segmentation_transformer_best.pth"
    ),
    "YOLO11n-Seg": (
        BACKEND_ROOT
        / "segmentation"
        / "training"
        / "runs"
        / "yolo_extended_5epochs"
        / "weights"
        / "best.pt"
    ),
}


def prepare_image(image: Image.Image) -> torch.Tensor:
    """Prepare an RGB image for segmentation inference."""
    image = image.convert("RGB")
    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR,
    )

    image_array = np.asarray(image, dtype=np.float32) / 255.0

    image_tensor = torch.from_numpy(
        image_array.transpose(2, 0, 1).copy()
    )

    return image_tensor.unsqueeze(0).to(DEVICE)


# ---------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------

def load_checkpoint_state(checkpoint_path: Path):
    """Load a trusted local PyTorch checkpoint."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    if isinstance(checkpoint, dict):
        return checkpoint.get("model_state_dict", checkpoint)

    return checkpoint


def load_binary_model(model, checkpoint_path: Path):
    """Load model weights and prepare the model for inference."""
    state_dict = load_checkpoint_state(checkpoint_path)
    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE)
    model.eval()
    return model


def load_unet_plus_plus():
    model = UNetPlusPlus(
        in_channels=3,
        out_channels=1,
        base_channels=16,
    )
    return load_binary_model(
        model,
        CHECKPOINTS["U-Net++"],
    )


def load_attention_unet():
    model = AttentionUNet(
        in_channels=3,
        out_channels=1,
        base_channels=16,
    )
    return load_binary_model(
        model,
        CHECKPOINTS["Attention U-Net"],
    )


def load_deeplabv3_plus():
    model = DeepLabV3Plus(
        in_channels=3,
        out_channels=1,
        base_channels=32,
    )
    return load_binary_model(
        model,
        CHECKPOINTS["DeepLabV3+"],
    )


# ---------------------------------------------------------
# BINARY SEGMENTATION PREDICTION
# ---------------------------------------------------------

def predict_binary_mask(model, image: Image.Image):
    """Generate a binary lesion mask."""
    input_tensor = prepare_image(image)

    model.eval()

    with torch.inference_mode():
        logits = model(input_tensor)
        probabilities = torch.sigmoid(logits)
        predicted_mask = (probabilities >= 0.5).float()

    mask = predicted_mask[0, 0].cpu().numpy()
    return (mask * 255).astype(np.uint8)


def predict_unet_plus_plus(model, image):
    return predict_binary_mask(model, image)


def predict_attention_unet(model, image):
    return predict_binary_mask(model, image)


def predict_deeplabv3_plus(model, image):
    return predict_binary_mask(model, image)


# ---------------------------------------------------------
# MASK R-CNN
# ---------------------------------------------------------

def load_mask_rcnn_model():
    model = build_mask_rcnn(
        num_classes=2,
        min_size=256,
        max_size=256,
    )
    return load_binary_model(model, CHECKPOINTS["Mask R-CNN"])


def predict_mask_rcnn(model, image):
    input_tensor = prepare_image(image)[0]

    model.eval()

    with torch.inference_mode():
        prediction = model([input_tensor])[0]

    masks = prediction["masks"]
    labels = prediction["labels"]
    scores = prediction["scores"]

    selected = (labels == 1) & (scores >= 0.1)

    if not selected.any():
        return np.zeros((256, 256), dtype=np.uint8)

    selected_indices = torch.where(selected)[0]
    best_index = selected_indices[
        torch.argmax(scores[selected_indices])
    ]

    predicted_mask = masks[best_index, 0] >= 0.7

    return (
        predicted_mask.cpu().numpy().astype(np.uint8) * 255
    )


# ---------------------------------------------------------
# YOLO11n-SEG
# ---------------------------------------------------------

def load_yolo_model():
    model = build_yolo_segmentation(
        model_path=str(CHECKPOINTS["YOLO11n-Seg"]),
        device="cpu",
    )
    return model


def predict_yolo_mask(model, image):
    results = predict_lesion_segmentation(
        model,
        image,
        confidence=0.25,
        device="cpu",
    )

    if not results or results[0].masks is None:
        return np.zeros((256, 256), dtype=np.uint8)

    masks = results[0].masks.data
    scores = results[0].boxes.conf

    if len(masks) == 0 or len(scores) == 0:
        return np.zeros((256, 256), dtype=np.uint8)

    best_index = int(torch.argmax(scores).item())

    mask = masks[best_index].detach().cpu().numpy()
    mask = (mask >= 0.5).astype(np.uint8) * 255

    mask_image = Image.fromarray(mask)
    mask_image = mask_image.resize(
        (256, 256),
        Image.Resampling.NEAREST,
    )

    return np.asarray(mask_image, dtype=np.uint8)


# ---------------------------------------------------------
# LESION ROI EXTRACTION
# ---------------------------------------------------------

def extract_lesion_roi(image, mask, padding_ratio=0.10):
    """
    Extract the lesion region using the predicted segmentation mask.

    Returns:
        roi: Cropped PIL image, or None.
        bbox: (x_min, y_min, x_max, y_max), or None.
    """
    if image is None or mask is None:
        return None, None

    mask_image = Image.fromarray(
        np.asarray(mask, dtype=np.uint8)
    )

    mask_image = mask_image.resize(
        image.size,
        Image.Resampling.NEAREST,
    )

    mask_array = np.asarray(mask_image)

    lesion_pixels = np.where(mask_array > 0)

    if len(lesion_pixels[0]) == 0:
        return None, None

    y_min = int(lesion_pixels[0].min())
    y_max = int(lesion_pixels[0].max()) + 1
    x_min = int(lesion_pixels[1].min())
    x_max = int(lesion_pixels[1].max()) + 1

    width = x_max - x_min
    height = y_max - y_min

    if width <= 0 or height <= 0:
        return None, None

    pad_x = int(width * padding_ratio)
    pad_y = int(height * padding_ratio)

    x_min = max(0, x_min - pad_x)
    y_min = max(0, y_min - pad_y)
    x_max = min(image.width, x_max + pad_x)
    y_max = min(image.height, y_max + pad_y)

    if x_max <= x_min or y_max <= y_min:
        return None, None

    roi = image.convert("RGB").crop(
        (x_min, y_min, x_max, y_max)
    )

    bbox = (x_min, y_min, x_max, y_max)

    return roi, bbox


# ---------------------------------------------------------
# SEGMENTATION TRANSFORMER
# ---------------------------------------------------------

def load_segmentation_transformer():
    model = SegmentationTransformer(
        in_channels=3,
        out_channels=1,
        embed_dim=128,
        num_heads=4,
        depth=4,
        patch_size=16,
    )

    return load_binary_model(
        model,
        CHECKPOINTS["Segmentation Transformer"],
    )


def predict_segmentation_transformer(model, image):
    return predict_binary_mask(model, image)


# ---------------------------------------------------------
# MASK AND OVERLAY IMAGE CONVERSION
# ---------------------------------------------------------

def mask_to_data_uri(mask, original_size):
    """Convert a predicted mask into a PNG data URI."""
    mask_image = Image.fromarray(
        mask.astype(np.uint8)
    )

    mask_image = mask_image.resize(
        original_size,
        Image.Resampling.NEAREST,
    )

    buffer = io.BytesIO()
    mask_image.save(buffer, format="PNG")

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")

    return f"data:image/png;base64,{encoded}"


def create_overlay(image, mask):
    """Create a red overlay showing the predicted lesion region."""
    original = image.convert("RGBA")

    mask_image = Image.fromarray(
        mask.astype(np.uint8)
    ).resize(
        original.size,
        Image.Resampling.NEAREST,
    )

    overlay = Image.new(
        "RGBA",
        original.size,
        (255, 0, 0, 0),
    )

    overlay.putalpha(
        mask_image.point(lambda value: int(value * 0.45))
    )

    combined = Image.alpha_composite(original, overlay)

    buffer = io.BytesIO()
    combined.save(buffer, format="PNG")

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")

    return f"data:image/png;base64,{encoded}"


# ---------------------------------------------------------
# RUN ALL SIX SEGMENTATION MODELS
# ---------------------------------------------------------

def run_all_segmentations(image: Image.Image):
    """Run all six selected segmentation models independently."""

    models_to_run = [
        ("U-Net++", load_unet_plus_plus, predict_unet_plus_plus),
        ("Attention U-Net", load_attention_unet, predict_attention_unet),
        ("DeepLabV3+", load_deeplabv3_plus, predict_deeplabv3_plus),
        ("Mask R-CNN", load_mask_rcnn_model, predict_mask_rcnn),
        ("YOLO11n-Seg", load_yolo_model, predict_yolo_mask),
        (
            "Segmentation Transformer",
            load_segmentation_transformer,
            predict_segmentation_transformer,
        ),
    ]

    results = []

    for model_name, loader, predictor in models_to_run:
        model_instance = None
        started = time.perf_counter()

        try:
            model_instance = loader()
            mask = predictor(model_instance, image)

            if mask is None or mask.ndim != 2:
                raise ValueError(
                    "Model returned an invalid segmentation mask."
                )

            mask = np.asarray(mask, dtype=np.uint8)
            original_size = image.size

            # ROI is generated only for YOLO11n-Seg.
            roi_image_data = None
            roi_bbox = None

            if model_name == "YOLO11n-Seg":
                roi, roi_bbox = extract_lesion_roi(
                    image,
                    mask,
                )

                if roi is not None:
                    buffer = io.BytesIO()
                    roi.save(buffer, format="PNG")

                    encoded = base64.b64encode(
                        buffer.getvalue()
                    ).decode("ascii")

                    roi_image_data = (
                        f"data:image/png;base64,{encoded}"
                    )

            results.append({
                "model_name": model_name,
                "status": "success",
                "inference_time_seconds": round(
                    time.perf_counter() - started, 3
                ),
                "lesion_pixels": int(
                    np.count_nonzero(mask)
                ),
                "mask_image": mask_to_data_uri(
                    mask,
                    original_size,
                ),
                "overlay_image": create_overlay(
                    image,
                    mask,
                ),
                "roi_image": roi_image_data,
                "roi_bbox": roi_bbox,
                "error": None,
            })

        except Exception as exc:
            logger.exception(
                "Segmentation failed for %s",
                model_name,
            )

            results.append({
                "model_name": model_name,
                "status": "failed",
                "inference_time_seconds": round(
                    time.perf_counter() - started, 3
                ),
                "lesion_pixels": 0,
                "mask_image": None,
                "overlay_image": None,
                "roi_image": None,
                "roi_bbox": None,
                "error": str(exc)[:300],
            })

        finally:
            if model_instance is not None:
                del model_instance

            gc.collect()

    return results
