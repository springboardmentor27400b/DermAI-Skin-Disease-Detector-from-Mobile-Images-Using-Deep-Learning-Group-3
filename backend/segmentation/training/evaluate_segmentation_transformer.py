
from pathlib import Path
import sys
import csv

import cv2
import numpy as np
import torch

# Add backend directory to Python path
BACKEND_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_ROOT))

from segmentation.architectures.segmentation_transformer import (
    SegmentationTransformer,
)

# Dataset paths
ROOT = Path(r"C:\DERMAI\ISIC2018")

VAL_IMAGES = ROOT / "ISIC2018_Task1-2_Validation_Input"
VAL_MASKS = ROOT / "ISIC2018_Task1_Validation_GroundTruth"

CHECKPOINT_PATH = (
    BACKEND_ROOT
    / "segmentation"
    / "training"
    / "checkpoints"
    / "segmentation_transformer_best.pth"
)

REPORT_DIR = (
    BACKEND_ROOT
    / "segmentation"
    / "training"
    / "reports"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 256
DEVICE = torch.device("cpu")
THRESHOLD = 0.5


def calculate_metrics(prediction, ground_truth):
    intersection = np.logical_and(
        prediction, ground_truth
    ).sum()

    union = np.logical_or(
        prediction, ground_truth
    ).sum()

    prediction_pixels = prediction.sum()
    ground_truth_pixels = ground_truth.sum()

    dice = (
        2.0 * intersection
        / (prediction_pixels + ground_truth_pixels + 1e-7)
    )

    iou = intersection / (union + 1e-7)

    return float(dice), float(iou)


def main():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    image_paths = sorted(VAL_IMAGES.glob("*.jpg"))

    if not image_paths:
        raise RuntimeError("No validation images found.")

    # Load trained model
    model = SegmentationTransformer().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Segmentation Transformer evaluation")
    print("Device:", DEVICE)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Validation images:", len(image_paths))
    print("\nEvaluating images...")

    results = []

    with torch.no_grad():
        for index, image_path in enumerate(image_paths, start=1):
            mask_path = (
                VAL_MASKS
                / f"{image_path.stem}_segmentation.png"
            )

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

            # Read and preprocess image
            image = cv2.imread(str(image_path))

            if image is None:
                raise RuntimeError(
                    f"Could not read image: {image_path}"
                )

            image = cv2.cvtColor(
                image, cv2.COLOR_BGR2RGB
            )

            image = cv2.resize(
                image,
                (IMAGE_SIZE, IMAGE_SIZE),
            )

            image = image.astype(np.float32) / 255.0

            input_tensor = torch.from_numpy(
                image.transpose(2, 0, 1)
            ).unsqueeze(0).to(DEVICE)

            # Read and preprocess ground-truth mask
            mask = cv2.imread(
                str(mask_path),
                cv2.IMREAD_GRAYSCALE,
            )

            if mask is None:
                raise RuntimeError(
                    f"Could not read mask: {mask_path}"
                )

            mask = cv2.resize(
                mask,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_NEAREST,
            )

            ground_truth = mask > 127

            # Generate prediction
            logits = model(input_tensor)
            probabilities = torch.sigmoid(logits)

            prediction = (
                probabilities[0, 0].cpu().numpy()
                > THRESHOLD
            )

            # Calculate per-image metrics
            dice, iou = calculate_metrics(
                prediction,
                ground_truth,
            )

            results.append({
                "image": image_path.name,
                "dice": dice,
                "iou": iou,
            })

            if index % 10 == 0 or index == len(image_paths):
                print(
                    f"Processed {index}/{len(image_paths)} images"
                )

    # Calculate average metrics
    mean_dice = np.mean([
        item["dice"] for item in results
    ])

    mean_iou = np.mean([
        item["iou"] for item in results
    ])

    # Save per-image CSV report
    csv_path = (
        REPORT_DIR
        / "segmentation_transformer_validation_metrics.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image", "dice", "iou"],
        )
        writer.writeheader()
        writer.writerows(results)

    # Save summary report
    summary_path = (
        REPORT_DIR
        / "segmentation_transformer_evaluation_summary.txt"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        file.write("Segmentation Transformer Evaluation\n")
        file.write("-----------------------------------\n")
        file.write(f"Validation images: {len(results)}\n")
        file.write(f"Mean Dice: {mean_dice:.4f}\n")
        file.write(f"Mean IoU: {mean_iou:.4f}\n")
        file.write(f"Threshold: {THRESHOLD}\n")
        file.write(f"Image size: {IMAGE_SIZE}\n")

    print("\nEvaluation completed!")
    print("Images evaluated:", len(results))
    print(f"Mean Dice: {mean_dice:.4f} ({mean_dice * 100:.2f}%)")
    print(f"Mean IoU: {mean_iou:.4f} ({mean_iou * 100:.2f}%)")
    print("CSV report:", csv_path)
    print("Summary report:", summary_path)


if __name__ == "__main__":
    main()
