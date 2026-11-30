from pathlib import Path
import csv

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "segmentation" / "training" / "runs"
    / "yolo_extended_5epochs" / "weights" / "best.pt"
)

IMAGE_DIR = Path(
    r"C:\DERMAI\ISIC2018\ISIC2018_Task1-2_Validation_Input"
)
MASK_DIR = Path(
    r"C:\DERMAI\ISIC2018\ISIC2018_Task1_Validation_GroundTruth"
)

REPORT_DIR = ROOT / "segmentation" / "training" / "reports"
CSV_PATH = REPORT_DIR / "yolo_boundary_background_metrics.csv"
SUMMARY_PATH = REPORT_DIR / "yolo_boundary_background_summary.txt"

IMAGE_SIZE = 256
BOUNDARY_TOLERANCE = 2


def calculate_dice(pred, true):
    intersection = np.logical_and(pred, true).sum()
    return float(
        (2 * intersection + 1e-7)
        / (pred.sum() + true.sum() + 1e-7)
    )


def calculate_iou(pred, true):
    intersection = np.logical_and(pred, true).sum()
    union = np.logical_or(pred, true).sum()
    return float((intersection + 1e-7) / (union + 1e-7))


def extract_boundary(mask):
    binary = mask.astype(np.uint8)
    eroded = cv2.erode(
        binary,
        np.ones((3, 3), dtype=np.uint8),
        iterations=1,
    )
    return (binary > 0) & (eroded == 0)


def calculate_boundary_metrics(pred, true):
    pred_boundary = extract_boundary(pred)
    true_boundary = extract_boundary(true)

    kernel_size = 2 * BOUNDARY_TOLERANCE + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )

    pred_dilated = cv2.dilate(
        pred_boundary.astype(np.uint8), kernel
    ) > 0
    true_dilated = cv2.dilate(
        true_boundary.astype(np.uint8), kernel
    ) > 0

    matched_pred = np.logical_and(
        pred_boundary, true_dilated
    ).sum()

    matched_true = np.logical_and(
        true_boundary, pred_dilated
    ).sum()

    precision = float(
        (matched_pred + 1e-7)
        / (pred_boundary.sum() + 1e-7)
    )
    recall = float(
        (matched_true + 1e-7)
        / (true_boundary.sum() + 1e-7)
    )

    f1 = float(
        (2 * precision * recall)
        / (precision + recall + 1e-7)
    )

    return precision, recall, f1


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))
    rows = []

    image_paths = sorted(IMAGE_DIR.glob("*.jpg"))

    if not image_paths:
        raise RuntimeError(f"No validation images found: {IMAGE_DIR}")

    print(f"Found {len(image_paths)} validation images.")
    print("Starting boundary and background evaluation...")

    for index, image_path in enumerate(image_paths):
        mask_path = MASK_DIR / f"{image_path.stem}_segmentation.png"

        image = cv2.imread(str(image_path))
        gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or gt is None:
            print(f"Skipping unreadable pair: {image_path.name}")
            continue

        result = model.predict(
            source=image,
            imgsz=320,
            conf=0.25,
            device="cpu",
            verbose=False,
        )[0]

        predicted = np.zeros(gt.shape, dtype=np.uint8)

        if result.masks is not None:
            for polygon in result.masks.xy:
                points = np.round(polygon).astype(np.int32)
                cv2.fillPoly(predicted, [points], 1)

        gt = (gt > 127).astype(np.uint8)

        predicted = cv2.resize(
            predicted,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

        gt = cv2.resize(
            gt,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

        boundary_precision, boundary_recall, boundary_f1 = (
            calculate_boundary_metrics(predicted, gt)
        )

        foreground_dice = calculate_dice(predicted, gt)
        foreground_iou = calculate_iou(predicted, gt)

        background_predicted = ~predicted
        background_true = ~gt

        background_dice = calculate_dice(
            background_predicted, background_true
        )
        background_iou = calculate_iou(
            background_predicted, background_true
        )

        rows.append({
            "image": image_path.name,
            "boundary_precision": round(boundary_precision, 6),
            "boundary_recall": round(boundary_recall, 6),
            "boundary_f1": round(boundary_f1, 6),
            "foreground_dice": round(foreground_dice, 6),
            "foreground_iou": round(foreground_iou, 6),
            "background_dice": round(background_dice, 6),
            "background_iou": round(background_iou, 6),
        })

        if (index + 1) % 10 == 0:
            print(f"Processed {index + 1}/{len(image_paths)} images")

    if not rows:
        raise RuntimeError("No images were successfully evaluated.")

    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    metric_names = [
        "boundary_precision",
        "boundary_recall",
        "boundary_f1",
        "foreground_dice",
        "foreground_iou",
        "background_dice",
        "background_iou",
    ]

    summary_lines = [
        "YOLO11n-Seg Boundary and Background Evaluation",
        f"Images evaluated: {len(rows)}",
        f"Evaluation size: {IMAGE_SIZE}x{IMAGE_SIZE}",
        f"Boundary tolerance: {BOUNDARY_TOLERANCE} pixels",
        "",
    ]

    for metric in metric_names:
        average = np.mean([row[metric] for row in rows])
        summary_lines.append(
            f"Mean {metric}: {average:.4f} ({average * 100:.2f}%)"
        )

    summary_lines.extend([
        "",
        f"Checkpoint: {MODEL_PATH}",
    ])

    summary = "\n".join(summary_lines)
    SUMMARY_PATH.write_text(summary, encoding="utf-8")

    print("\nEvaluation completed!")
    print(summary)
    print(f"\nCSV report: {CSV_PATH}")
    print(f"Summary report: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()

