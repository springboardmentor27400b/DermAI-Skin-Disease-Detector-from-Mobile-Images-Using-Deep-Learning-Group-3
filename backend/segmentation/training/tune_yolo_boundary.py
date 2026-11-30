
from pathlib import Path
import csv
import cv2
import numpy as np
from ultralytics import YOLO

# Project paths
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
CSV_PATH = REPORT_DIR / "yolo_boundary_tuning_results.csv"
SUMMARY_PATH = REPORT_DIR / "yolo_boundary_tuning_summary.txt"

# Experiment configurations
IMAGE_SIZES = [320, 512, 640]
CONFIDENCE_LEVELS = [0.05, 0.10, 0.15, 0.25, 0.35]

OUTPUT_SIZE = 256
BOUNDARY_TOLERANCE = 2


def dice_score(pred, true):
    intersection = np.logical_and(pred, true).sum()
    return float(
        (2 * intersection + 1e-7)
        / (pred.sum() + true.sum() + 1e-7)
    )


def iou_score(pred, true):
    intersection = np.logical_and(pred, true).sum()
    union = np.logical_or(pred, true).sum()
    return float((intersection + 1e-7) / (union + 1e-7))


def extract_boundary(mask):
    binary = mask.astype(np.uint8)
    eroded = cv2.erode(
        binary,
        np.ones((3, 3), dtype=np.uint8),
        iterations=1
    )
    return (binary > 0) & (eroded == 0)


def boundary_metrics(pred, true):
    pred_boundary = extract_boundary(pred)
    true_boundary = extract_boundary(true)

    kernel_size = 2 * BOUNDARY_TOLERANCE + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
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
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    if not IMAGE_DIR.is_dir() or not MASK_DIR.is_dir():
        raise FileNotFoundError(
            "Validation image or ground-truth mask folder not found."
        )

    image_paths = sorted(IMAGE_DIR.glob("*.jpg"))

    if not image_paths:
        raise RuntimeError("No validation JPG images found.")

    print(f"Validation images found: {len(image_paths)}")
    print("Loading YOLO model...")

    model = YOLO(str(MODEL_PATH))
    all_rows = []

    total_configs = len(IMAGE_SIZES) * len(CONFIDENCE_LEVELS)
    config_number = 0

    for image_size in IMAGE_SIZES:
        for confidence in CONFIDENCE_LEVELS:
            config_number += 1

            print(
                f"\nConfiguration {config_number}/{total_configs}: "
                f"imgsz={image_size}, conf={confidence}"
            )

            config_rows = []

            for index, image_path in enumerate(image_paths, start=1):
                mask_path = (
                    MASK_DIR / f"{image_path.stem}_segmentation.png"
                )

                image = cv2.imread(str(image_path))
                gt_original = cv2.imread(
                    str(mask_path), cv2.IMREAD_GRAYSCALE
                )

                if image is None or gt_original is None:
                    continue

                result = model.predict(
                    source=image,
                    imgsz=image_size,
                    conf=confidence,
                    device="cpu",
                    verbose=False
                )[0]

                predicted_original = np.zeros(
                    gt_original.shape, dtype=np.uint8
                )

                if result.masks is not None:
                    for polygon in result.masks.xy:
                        points = np.round(polygon).astype(np.int32)
                        if len(points) >= 3:
                            cv2.fillPoly(
                                predicted_original, [points], 1
                            )

                gt = (gt_original > 127).astype(np.uint8)

                predicted = cv2.resize(
                    predicted_original,
                    (OUTPUT_SIZE, OUTPUT_SIZE),
                    interpolation=cv2.INTER_NEAREST
                ).astype(bool)

                gt = cv2.resize(
                    gt,
                    (OUTPUT_SIZE, OUTPUT_SIZE),
                    interpolation=cv2.INTER_NEAREST
                ).astype(bool)

                precision, recall, f1 = boundary_metrics(
                    predicted, gt
                )

                foreground_dice = dice_score(predicted, gt)
                foreground_iou = iou_score(predicted, gt)

                background_dice = dice_score(~predicted, ~gt)
                background_iou = iou_score(~predicted, ~gt)

                row = {
                    "image": image_path.name,
                    "image_size": image_size,
                    "confidence": confidence,
                    "detections": len(result.boxes),
                    "boundary_precision": precision,
                    "boundary_recall": recall,
                    "boundary_f1": f1,
                    "foreground_dice": foreground_dice,
                    "foreground_iou": foreground_iou,
                    "background_dice": background_dice,
                    "background_iou": background_iou
                }

                config_rows.append(row)
                all_rows.append(row)

                if index % 20 == 0:
                    print(
                        f"  Processed {index}/{len(image_paths)} images"
                    )

            if config_rows:
                print(
                    f"  Boundary F1: "
                    f"{np.mean([r['boundary_f1'] for r in config_rows]):.4f}"
                )
                print(
                    f"  Foreground Dice: "
                    f"{np.mean([r['foreground_dice'] for r in config_rows]):.4f}"
                )

    if not all_rows:
        raise RuntimeError("No validation images were evaluated.")

    fieldnames = list(all_rows[0].keys())

    with CSV_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    # Calculate average metrics for each configuration
    summaries = []

    for image_size in IMAGE_SIZES:
        for confidence in CONFIDENCE_LEVELS:
            rows = [
                r for r in all_rows
                if r["image_size"] == image_size
                and r["confidence"] == confidence
            ]

            if not rows:
                continue

            summaries.append({
                "image_size": image_size,
                "confidence": confidence,
                "images": len(rows),
                "boundary_precision": np.mean(
                    [r["boundary_precision"] for r in rows]
                ),
                "boundary_recall": np.mean(
                    [r["boundary_recall"] for r in rows]
                ),
                "boundary_f1": np.mean(
                    [r["boundary_f1"] for r in rows]
                ),
                "foreground_dice": np.mean(
                    [r["foreground_dice"] for r in rows]
                ),
                "foreground_iou": np.mean(
                    [r["foreground_iou"] for r in rows]
                ),
                "background_dice": np.mean(
                    [r["background_dice"] for r in rows]
                ),
                "background_iou": np.mean(
                    [r["background_iou"] for r in rows]
                )
            })

    summaries.sort(
        key=lambda item: item["boundary_f1"],
        reverse=True
    )

    lines = [
        "YOLO11n-Seg Boundary Tuning Experiment",
        f"Checkpoint: {MODEL_PATH}",
        f"Total evaluated image-configurations: {len(all_rows)}",
        f"Boundary tolerance: {BOUNDARY_TOLERANCE} pixels",
        "",
        "Results ranked by average boundary F1:",
        ""
    ]

    for rank, item in enumerate(summaries, start=1):
        lines.append(
            f"{rank}. Image size={item['image_size']}, "
            f"confidence={item['confidence']}, "
            f"images={item['images']}"
        )
        lines.append(
            f"   Boundary Precision={item['boundary_precision']:.4f}, "
            f"Recall={item['boundary_recall']:.4f}, "
            f"F1={item['boundary_f1']:.4f}"
        )
        lines.append(
            f"   Foreground Dice={item['foreground_dice']:.4f}, "
            f"IoU={item['foreground_iou']:.4f}"
        )
        lines.append(
            f"   Background Dice={item['background_dice']:.4f}, "
            f"IoU={item['background_iou']:.4f}"
        )
        lines.append("")

    lines.extend([
        "Note: These configurations were compared on the same",
        "validation images. The best result is experimental and",
        "requires independent validation before making performance claims."
    ])

    SUMMARY_PATH.write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("\n".join(lines))
    print("\nReports saved:")
    print(CSV_PATH.resolve())
    print(SUMMARY_PATH.resolve())


if __name__ == "__main__":
    main()

