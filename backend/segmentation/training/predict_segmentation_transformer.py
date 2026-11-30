
from pathlib import Path
import sys

import torch
import cv2
import numpy as np

# Add backend directory to Python path
BACKEND_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_ROOT))

from segmentation.architectures.segmentation_transformer import (
    SegmentationTransformer,
)

# Paths
CHECKPOINT_PATH = (
    BACKEND_ROOT
    / "segmentation"
    / "training"
    / "checkpoints"
    / "segmentation_transformer_best.pth"
)

IMAGE_PATH = (
    Path(r"C:\DERMAI\ISIC2018")
    / "ISIC2018_Task1-2_Validation_Input"
    / "ISIC_0012255.jpg"
)

OUTPUT_DIR = (
    BACKEND_ROOT
    / "segmentation"
    / "training"
    / "predictions"
)

IMAGE_SIZE = 256
DEVICE = torch.device("cpu")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Input image not found: {IMAGE_PATH}"
        )

    # Initialize trained model architecture
    model = SegmentationTransformer().to(DEVICE)

    # Load checkpoint
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    # Load only the trained model weights
    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "model_state_dict not found in checkpoint."
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Read original image
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise ValueError("Could not read input image.")

    original_height, original_width = image.shape[:2]

    # Resize and convert BGR to RGB
    resized = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
    )

    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # Normalize image
    image_array = rgb.astype(np.float32) / 255.0

    # Convert image to PyTorch tensor
    input_tensor = torch.from_numpy(
        image_array.transpose(2, 0, 1)
    ).unsqueeze(0).to(DEVICE)

    # Generate segmentation prediction
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.sigmoid(logits)

    # Convert probability map to binary mask
    probability_map = probabilities[0, 0].cpu().numpy()

    binary_mask = (
        probability_map >= 0.5
    ).astype(np.uint8) * 255

    # Resize mask to original image dimensions
    binary_mask = cv2.resize(
        binary_mask,
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST,
    )

    # Save predicted mask
    output_path = OUTPUT_DIR / (
        IMAGE_PATH.stem + "_transformer_mask.png"
    )

    success = cv2.imwrite(str(output_path), binary_mask)

    if not success:
        raise RuntimeError("Could not save predicted mask.")

    print("Segmentation Transformer prediction successful!")
    print("Checkpoint validation Dice:", checkpoint.get("best_val_dice"))
    print("Input image:", IMAGE_PATH)
    print("Original image size:", original_width, "x", original_height)
    print("Output mask:", output_path)
    print("Mask dimensions:", binary_mask.shape)
    print("Predicted lesion pixels:", int(np.count_nonzero(binary_mask)))


if __name__ == "__main__":
    main()
