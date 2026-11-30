
from pathlib import Path
import csv
import cv2
import numpy as np
from ultralytics import YOLO

model_path = Path(
    r"segmentation/training/runs/yolo_extended_5epochs/weights/best.pt"
)

image_dir = Path(r"C:\DERMAI\ISIC2018\ISIC2018_Task1-2_Validation_Input")
mask_dir = Path(r"C:\DERMAI\ISIC2018\ISIC2018_Task1_Validation_GroundTruth")

report_dir = Path("segmentation/training/reports")
report_dir.mkdir(parents=True, exist_ok=True)

model = YOLO(str(model_path))
rows = []

for image_path in sorted(image_dir.glob("*.jpg")):
    mask_path = mask_dir / f"{image_path.stem}_segmentation.png"

    image = cv2.imread(str(image_path))
    gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or gt is None:
        continue

    gt = (gt > 127).astype(np.uint8)
    predicted = np.zeros(gt.shape, dtype=np.uint8)

    result = model.predict(
        source=image,
        imgsz=320,
        conf=0.25,
        device="cpu",
        verbose=False
    )[0]

    if result.masks is not None:
        for polygon in result.masks.xy:
            points = np.round(polygon).astype(np.int32)
            cv2.fillPoly(predicted, [points], 1)

    intersection = np.logical_and(predicted, gt).sum()
    union = np.logical_or(predicted, gt).sum()

    dice = (2 * intersection) / (predicted.sum() + gt.sum() + 1e-7)
    iou = intersection / (union + 1e-7)

    rows.append({
        "image": image_path.name,
        "detections": len(result.boxes),
        "dice": round(float(dice), 6),
        "iou": round(float(iou), 6),
        "predicted_pixels": int(predicted.sum()),
        "ground_truth_pixels": int(gt.sum())
    })

if not rows:
    raise RuntimeError("No validation images were evaluated.")

csv_path = report_dir / "yolo11n_seg_validation_metrics.csv"

with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

dice_scores = [r["dice"] for r in rows]
iou_scores = [r["iou"] for r in rows]

summary = [
    "YOLO11n-Seg Validation Evaluation Report",
    "Model: YOLO11n-Seg",
    f"Evaluated images: {len(rows)}",
    f"Average Dice: {np.mean(dice_scores):.4f} ({np.mean(dice_scores)*100:.2f}%)",
    f"Average IoU: {np.mean(iou_scores):.4f} ({np.mean(iou_scores)*100:.2f}%)",
    f"Median Dice: {np.median(dice_scores):.4f}",
    f"Median IoU: {np.median(iou_scores):.4f}",
    f"Dice standard deviation: {np.std(dice_scores):.4f}",
    f"IoU standard deviation: {np.std(iou_scores):.4f}",
]

summary_path = report_dir / "yolo11n_seg_evaluation_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")

print("\n".join(summary))
print("\nReports saved:")
print(csv_path.resolve())
print(summary_path.resolve())
