
import cv2
import numpy as np
import tensorflow as tf

from pathlib import Path
from PIL import Image
from io import BytesIO

from prediction import (
    load_prediction_model,
    preprocess_image
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BACKEND_DIR / "gradcam_output"

OUTPUT_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
LAST_CONV_LAYER = "Conv_1"


# --------------------------------------------------
# GENERATE GRAD-CAM
# --------------------------------------------------

def generate_gradcam(image_bytes: bytes, output_name="gradcam.jpg"):

    if not image_bytes:
        raise ValueError("Image data is empty.")

    model, index_to_class = load_prediction_model()

    # Use the same preprocessing as normal prediction
    processed_image = preprocess_image(image_bytes)

    # Get MobileNetV2 backbone
    backbone = model.get_layer("mobilenetv2_1.00_224")

    # Get last convolutional layer
    last_conv = backbone.get_layer(LAST_CONV_LAYER)

    # Create a feature extractor
    feature_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[
            last_conv.output,
            backbone.output
        ]
    )

    augmentation = model.get_layer("data_augmentation")

    pooling = model.get_layer("global_average_pooling2d")
    dropout = model.get_layer("dropout")
    classifier = model.get_layer("dense")

    # Generate gradients
    with tf.GradientTape() as tape:

        # Apply the same model preprocessing
        x = augmentation(
            processed_image,
            training=False
        )

        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

        conv_outputs, features = feature_model(
            x,
            training=False
        )

        pooled = pooling(features)

        dropped = dropout(
            pooled,
            training=False
        )

        predictions = classifier(dropped)

        predicted_index = tf.argmax(
            predictions[0]
        )

        class_score = predictions[:, predicted_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise ValueError("Unable to calculate Grad-CAM gradients.")

    # Calculate importance weights
    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    # Generate heatmap
    heatmap = tf.reduce_sum(
        conv_outputs[0] * weights[0],
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    heatmap = heatmap.numpy()

    # Resize heatmap
    heatmap = cv2.resize(
        heatmap,
        IMAGE_SIZE
    )

    # Decode original image for visualization
    original = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    ).numpy()

    original = cv2.resize(
        original,
        IMAGE_SIZE
    )

    # Create colored heatmap
    colored_heatmap = cv2.applyColorMap(
        np.uint8(255 * heatmap),
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    # Overlay heatmap on original image
    overlay = cv2.addWeighted(
        original,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    # Save result
    output_path = OUTPUT_DIR / output_name

    Image.fromarray(overlay).save(output_path)

    predicted_index = int(predicted_index.numpy())

    return {
        "prediction": index_to_class[predicted_index],
        "confidence": round(
            float(predictions[0, predicted_index].numpy()) * 100,
            2
        ),
        "heatmap_path": str(output_path)
    }
