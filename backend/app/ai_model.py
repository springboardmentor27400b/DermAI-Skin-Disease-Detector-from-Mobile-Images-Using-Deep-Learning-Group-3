
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import threading
import time

import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms

MODEL_VERSION = "1.0.0-efficientnet_b0_best"
_TELEMETRY_LOCK = threading.Lock()
_INFERENCE_STATS = {
    "total_inferences": 0,
    "total_inference_ms": 0.0,
    "last_inference_ms": None,
}


def get_inference_telemetry() -> dict:
    with _TELEMETRY_LOCK:
        count = _INFERENCE_STATS["total_inferences"]
        avg_ms = round(_INFERENCE_STATS["total_inference_ms"] / count, 2) if count else None
        return {
            "model_loaded": load_model.cache_info().currsize > 0,
            "model_name": "EfficientNet-B0",
            "model_version": MODEL_VERSION,
            "checkpoint_exists": CHECKPOINT_PATH.is_file(),
            "total_inferences": count,
            "avg_inference_ms": avg_ms,
            "last_inference_ms": _INFERENCE_STATS["last_inference_ms"],
        }


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    PROJECT_DIR
    / "training"
    / "outputs"
    / "efficientnet_b0_best.pth"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# IMAGE PREPROCESSING
# Must match training/evaluation preprocessing
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_model():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    classes = checkpoint["classes"]
    class_to_idx = checkpoint["class_to_idx"]

    # Verify class mapping
    expected_classes = sorted(
        class_to_idx,
        key=class_to_idx.get,
    )

    if classes != expected_classes:
        raise ValueError("Checkpoint class mapping is inconsistent.")

    model = models.efficientnet_b0(weights=None)

    input_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(
        input_features,
        len(classes),
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    return model, classes


# --------------------------------------------------
# PREDICT SKIN IMAGE
# --------------------------------------------------

def predict_skin_image(image_bytes: bytes):
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            input_tensor = transform(image).unsqueeze(0)

    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid or unsupported image file.") from exc

    model, classes = load_model()
    input_tensor = input_tensor.to(DEVICE)

    t0 = time.perf_counter()
    with torch.inference_mode():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    with _TELEMETRY_LOCK:
        _INFERENCE_STATS["total_inferences"] += 1
        _INFERENCE_STATS["total_inference_ms"] += elapsed_ms
        _INFERENCE_STATS["last_inference_ms"] = elapsed_ms

    predicted_index = int(torch.argmax(probabilities).item())

    class_probabilities = {
        classes[i]: round(float(probabilities[i].item()), 6)
        for i in range(len(classes))
    }
    top_predictions = [
        {"class": cls_name, "probability": prob}
        for cls_name, prob in sorted(class_probabilities.items(), key=lambda kv: kv[1], reverse=True)[:3]
    ]

    return {
        "model": "EfficientNet-B0",
        "model_version": MODEL_VERSION,
        "predicted_class": classes[predicted_index],
        "confidence": round(
            float(probabilities[predicted_index].item()), 6
        ),
        "class_probabilities": class_probabilities,
        "top_predictions": top_predictions,
        "inference_ms": elapsed_ms,
        "device": str(DEVICE),
        "research_notice": (
            "Experimental research prediction only. "
            "Not intended for clinical diagnosis."
        ),
    }
