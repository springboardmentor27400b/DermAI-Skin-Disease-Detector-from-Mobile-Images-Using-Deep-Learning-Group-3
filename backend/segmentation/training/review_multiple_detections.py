from pathlib import Path
from ultralytics import YOLO

model_path = Path(
    r"segmentation/training/runs/yolo_extended_5epochs/weights/best.pt"
)

image_dir = Path(r"C:\DERMAI\ISIC2018\ISIC2018_Task1-2_Validation_Input")

output_dir = Path(
    r"segmentation/training/reports/multiple_detection_review"
)
output_dir.mkdir(parents=True, exist_ok=True)

image_names = [
    "ISIC_0012623.jpg",
    "ISIC_0015480.jpg",
    "ISIC_0021504.jpg",
    "ISIC_0022221.jpg",
    "ISIC_0024135.jpg",
    "ISIC_0036098.jpg",
    "ISIC_0036306.jpg",
]

model = YOLO(str(model_path))

for name in image_names:
    image_path = image_dir / name

    result = model.predict(
        source=str(image_path),
        imgsz=320,
        conf=0.25,
        device="cpu",
        verbose=False,
    )[0]

    annotated = result.plot()
    output_path = output_dir / f"{image_path.stem}_review.jpg"

    import cv2
    cv2.imwrite(str(output_path), annotated)

    count = 0 if result.boxes is None else len(result.boxes)
    print(f"{name}: {count} detections -> {output_path}")

print("\nVisual review images created.")
