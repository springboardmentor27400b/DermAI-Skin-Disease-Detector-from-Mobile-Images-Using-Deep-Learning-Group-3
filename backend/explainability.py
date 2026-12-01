import numpy as np
import tensorflow as tf
import cv2
import base64
from io import BytesIO
from PIL import Image

from backend.prediction import load_prediction_model
def encode_image_to_base64(image):
    success, buffer = cv2.imencode(".png", image)

    if not success:
        raise ValueError("Unable to encode Grad-CAM image.")

    encoded_image = base64.b64encode(buffer).decode("utf-8")

    return f"data:image/png;base64,{encoded_image}"
def generate_gradcam(processed_image, predicted_index):
    model, _ = load_prediction_model()

    base_model = model.get_layer("mobilenetv2_1.00_224")
    last_conv_layer = base_model.get_layer("out_relu")

    feature_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[
            last_conv_layer.output,
            base_model.output
        ]
    )
    model_input = model.inputs[0]

    augmented_image = model.get_layer("data_augmentation")(
        model_input,
        training=False
    )
    conv_outputs, base_features = feature_model(
        augmented_image,
        training=False
    )

    x = model.get_layer("global_average_pooling2d")(base_features)
    x = model.get_layer("dropout")(x, training=False)
    predictions = model.get_layer("dense")(x)

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[conv_outputs, predictions]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(
            processed_image,
            training=False
        )

        class_score = predictions[:, predicted_index]

    gradients = tape.gradient(class_score, conv_outputs)

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    conv_outputs = conv_outputs[0]
    pooled_gradients = pooled_gradients[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    max_value = tf.reduce_max(heatmap)

    heatmap = tf.where(
        max_value > 0,
        heatmap / max_value,
        tf.zeros_like(heatmap)
    )

    return heatmap.numpy()
def generate_gradcam_overlay(image_bytes, heatmap):
    # Read the original image
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    original = np.array(image)

    # Resize heatmap to original image dimensions
    heatmap_resized = cv2.resize(
        heatmap,
        (original.shape[1], original.shape[0])
    )

    # Convert heatmap into a color map
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    # Convert BGR to RGB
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

    return encode_image_to_base64(overlay)

def generate_saliency_map(processed_image, predicted_index):
    model, _ = load_prediction_model()

    input_tensor = tf.convert_to_tensor(processed_image)

    with tf.GradientTape() as tape:
        tape.watch(input_tensor)

        predictions = model(
            input_tensor,
            training=False
        )

        class_score = predictions[:, predicted_index]

    gradients = tape.gradient(
        class_score,
        input_tensor
    )

    if gradients is None:
        raise ValueError("Unable to generate saliency map.")

    # Calculate pixel importance
    saliency = tf.reduce_max(
        tf.abs(gradients),
        axis=-1
    )[0]

    # Normalize values between 0 and 1
    max_value = tf.reduce_max(saliency)

    saliency = tf.where(
        max_value > 0,
        saliency / max_value,
        tf.zeros_like(saliency)
    )

    return saliency.numpy()

def generate_saliency_overlay(image_bytes, saliency_map):
    # Read original uploaded image
    image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")

    original = np.array(image)

    # Resize saliency map to original image dimensions
    saliency_resized = cv2.resize(
        saliency_map,
        (original.shape[1], original.shape[0])
    )

    # Convert saliency map into a color heatmap
    saliency_uint8 = np.uint8(
        255 * saliency_resized
    )

    colored_saliency = cv2.applyColorMap(
        saliency_uint8,
        cv2.COLORMAP_JET
    )

    # Convert BGR to RGB
    colored_saliency = cv2.cvtColor(
        colored_saliency,
        cv2.COLOR_BGR2RGB
    )

    # Blend with original image
    overlay = cv2.addWeighted(
        original,
        0.6,
        colored_saliency,
        0.4,
        0
    )

    return encode_image_to_base64(overlay)

def generate_feature_activation_map(processed_image):
    model, _ = load_prediction_model()

    base_model = model.get_layer(
        "mobilenetv2_1.00_224"
    )

    activation_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=base_model.get_layer("out_relu").output
    )

    augmented_image = model.get_layer(
        "data_augmentation"
    )(
        processed_image,
        training=False
    )

    feature_maps = activation_model(
        augmented_image,
        training=False
    )

    # Average activation across feature channels
    activation_map = tf.reduce_mean(
        feature_maps,
        axis=-1
    )[0]

    # Keep positive activations
    activation_map = tf.maximum(
        activation_map,
        0
    )

    # Normalize between 0 and 1
    max_value = tf.reduce_max(activation_map)

    activation_map = tf.where(
        max_value > 0,
        activation_map / max_value,
        tf.zeros_like(activation_map)
    )

    return activation_map.numpy()

def generate_feature_activation_overlay(image_bytes, activation_map):
    # Read original uploaded image
    image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")

    original = np.array(image)

    # Resize activation map
    activation_resized = cv2.resize(
        activation_map,
        (original.shape[1], original.shape[0])
    )

    # Convert to heatmap
    activation_uint8 = np.uint8(
        255 * activation_resized
    )

    colored_activation = cv2.applyColorMap(
        activation_uint8,
        cv2.COLORMAP_JET
    )

    # Convert BGR to RGB
    colored_activation = cv2.cvtColor(
        colored_activation,
        cv2.COLOR_BGR2RGB
    )

    # Blend with original image
    overlay = cv2.addWeighted(
        original,
        0.6,
        colored_activation,
        0.4,
        0
    )

    return encode_image_to_base64(overlay)
