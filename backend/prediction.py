
import cv2
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent

MODEL_PATH = (
    PROJECT_DIR / "model_output" / "best_fine_tuned_model.keras"
)

CLASS_MAPPING_PATH = (
    PROJECT_DIR / "model_output" / "class_mapping.json"
)

IMAGE_SIZE = (224, 224)

_model = None
_index_to_class = None


# --------------------------------------------------
# LOAD MODEL ONCE
# --------------------------------------------------

def load_prediction_model():

    global _model, _index_to_class

    if _model is None:

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found: {MODEL_PATH}"
            )

        if not CLASS_MAPPING_PATH.exists():
            raise FileNotFoundError(
                f"Class mapping not found: {CLASS_MAPPING_PATH}"
            )

        with open(CLASS_MAPPING_PATH, "r", encoding="utf-8") as file:
            class_mapping = json.load(file)

        _index_to_class = {
            int(index): class_name
            for class_name, index in class_mapping.items()
        }

        if sorted(_index_to_class.keys()) != list(range(6)):
            raise ValueError(
                "Class mapping must contain output indices 0 to 5."
            )

        _model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        if _model.input_shape[1:] != (224, 224, 3):
            raise ValueError(
                f"Unexpected model input shape: {_model.input_shape}"
            )

        if _model.output_shape[-1] != 6:
            raise ValueError(
                f"Expected 6 output classes, got {_model.output_shape}"
            )

        print("DermAI prediction model loaded successfully.")

    return _model, _index_to_class


# --------------------------------------------------
# NOISE REDUCTION
# --------------------------------------------------

def reduce_image_noise(image):

    image = np.asarray(image, dtype=np.uint8)

    return cv2.bilateralFilter(
        image,
        d=5,
        sigmaColor=30,
        sigmaSpace=30
    )


# --------------------------------------------------
# CONTRAST ENHANCEMENT
# --------------------------------------------------

def enhance_image_contrast(image):

    image = np.asarray(image, dtype=np.uint8)

    lab_image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2LAB
    )

    l_channel, a_channel, b_channel = cv2.split(lab_image)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l_channel)

    enhanced_lab = cv2.merge(
        (enhanced_l, a_channel, b_channel)
    )

    return cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )


# --------------------------------------------------
# COLOR NORMALIZATION
# --------------------------------------------------

def normalize_image_color(image):

    image = np.asarray(image, dtype=np.uint8)

    lab_image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    reference_means = np.array(
        [128.0, 128.0, 128.0],
        dtype=np.float32
    )

    reference_stds = np.array(
        [50.0, 10.0, 10.0],
        dtype=np.float32
    )

    normalized = np.empty_like(lab_image)

    for channel in range(3):

        channel_data = lab_image[:, :, channel]

        current_mean = np.mean(channel_data)
        current_std = np.std(channel_data)

        if current_std < 1e-6:
            normalized[:, :, channel] = channel_data
        else:
            normalized[:, :, channel] = (
                (channel_data - current_mean)
                * (reference_stds[channel] / current_std)
                + reference_means[channel]
            )

    normalized = np.clip(
        normalized,
        0,
        255
    ).astype(np.uint8)

    return cv2.cvtColor(
        normalized,
        cv2.COLOR_LAB2RGB
    )


# --------------------------------------------------
# IMAGE SHARPENING
# --------------------------------------------------

def sharpen_image(image):

    image = np.asarray(image, dtype=np.uint8)

    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=1.0
    )

    sharpened = cv2.addWeighted(
        image,
        1.3,
        blurred,
        -0.3,
        0
    )

    return np.clip(
        sharpened,
        0,
        255
    ).astype(np.uint8)


# --------------------------------------------------
# BACKGROUND REDUCTION
# --------------------------------------------------

def reduce_image_background(image):

    image = np.asarray(image, dtype=np.uint8)

    background = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=25,
        sigmaY=25
    )

    reduced = cv2.addWeighted(
        image,
        1.2,
        background,
        -0.2,
        0
    )

    return np.clip(
        reduced,
        0,
        255
    ).astype(np.uint8)


# --------------------------------------------------
# COMPLETE IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image_bytes: bytes):

    if not image_bytes:
        raise ValueError("Image data is empty.")

    # 1. Decode RGB image
    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    # 2. Resize
    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = image.numpy().astype(np.uint8)

    # 3. Noise reduction
    image = reduce_image_noise(image)

    # 4. Contrast enhancement
    image = enhance_image_contrast(image)

    # 5. Color normalization
    image = normalize_image_color(image)

    # 6. Image sharpening
    image = sharpen_image(image)

    # 7. Background reduction
    image = reduce_image_background(image)

    # 8. Convert to float32
    # Keep 0-255 scaling here until training preprocessing
    # has been checked for compatibility.
    image = tf.convert_to_tensor(
        image,
        dtype=tf.float32
    )

    # 9. Add batch dimension
    image = tf.expand_dims(
        image,
        axis=0
    )

    # 10. Validate input
    tf.debugging.assert_equal(
        tf.shape(image)[1:],
        [224, 224, 3]
    )

    tf.debugging.assert_all_finite(
        image,
        "Image contains invalid numerical values."
    )

    return image


# --------------------------------------------------
# SKIN LESION PREDICTION
# --------------------------------------------------

def predict_skin_lesion(image_bytes: bytes):

    model, index_to_class = load_prediction_model()

    processed_image = preprocess_image(image_bytes)

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    predictions = np.asarray(predictions)[0]

    if predictions.shape != (6,):
        raise ValueError(
            f"Expected 6 prediction values, got {predictions.shape}"
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError(
            "Model returned invalid prediction values."
        )

    predicted_index = int(np.argmax(predictions))

    predicted_class = index_to_class[predicted_index]

    confidence = float(predictions[predicted_index]) * 100

    probabilities = {
        index_to_class[index]: round(
            float(predictions[index]) * 100,
            2
        )
        for index in range(6)
    }
        # --------------------------------------------------
    # TOP-3 DISEASE PREDICTIONS
    # --------------------------------------------------

    top_indices = np.argsort(predictions)[::-1][:3]

    top_predictions = [
        {
            "disease": index_to_class[int(index)],
            "probability": round(
                float(predictions[index]) * 100,
                2
            )
        }
        for index in top_indices
    ]

    return {
        "prediction": predicted_class,
        "confidence": round(confidence, 2),
        "probabilities": probabilities,
        "top_predictions": top_predictions
    }
