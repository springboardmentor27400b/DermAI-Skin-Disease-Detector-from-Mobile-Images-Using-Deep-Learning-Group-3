
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "segmentation" / "training" / "runs"
    / "yolo_extended_5epochs" / "weights" / "best.pt"
)

IMAGE_PATH = Path(
    r"C:\DERMAI\ISIC2018\ISIC2018_Task1-2_Validation_Input\ISIC_0012255.jpg"
)

MASK_PATH = Path(
    r"C:\DERMAI\ISIC2018\ISIC2018_Task1_Validation_GroundTruth\ISIC_0012255_segmentation.png"
)

OUTPUT_DIR = (
    ROOT / "segmentation" / "training" / "reports"
    / "imgsz_comparison"
)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(IMAGE_PATH))
    ground_truth = cv2.imread(
        str(MASK_PATH), cv2.IMREAD_GRAYSCALE
    )

    if image is None or ground_truth is None:
        raise FileNotFoundError(
            "Validation image or ground-truth mask not found."
        )

    model = YOLO(str(MODEL_PATH))

    original = cv2.resize(image, (800, 600))
    panels = [original.copy()]

    # Ground truth overlay
    gt = cv2.resize(
        ground_truth, (800, 600),
        interpolation=cv2.INTER_NEAREST
    )
    gt_overlay = original.copy()
    gt_overlay[gt > 127] = (
        0.5 * gt_overlay[gt > 127] +
        0.5 * np.array([0, 255, 0])
    ).astype(np.uint8)

    panels.append(gt_overlay)

    for size in [320, 512, 640]:
        result = model.predict(
            source=image,
            imgsz=size,
            conf=0.05,
            device="cpu",
            verbose=False
        )[0]

        predicted = np.zeros(
            image.shape[:2], dtype=np.uint8
        )

        if result.masks is not None:
            for polygon in result.masks.xy:
                points = np.round(polygon).astype(np.int32)

                if len(points) >= 3:
                    cv2.fillPoly(predicted, [points], 255)

        predicted_small = cv2.resize(
            predicted, (800, 600),
            interpolation=cv2.INTER_NEAREST
        )

        overlay = original.copy()
        overlay[predicted_small > 0] = (
            0.5 * overlay[predicted_small > 0] +
            0.5 * np.array([0, 0, 255])
        ).astype(np.uint8)

        count = len(result.boxes)

        cv2.putText(
            overlay,
            f"Image size: {size} | Detections: {count}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        panels.append(overlay)

    labels = [
        "Original",
        "Ground Truth (Green)",
        "YOLO 320 (Red)",
        "YOLO 512 (Red)",
        "YOLO 640 (Red)"
    ]

    labeled_panels = []

    for panel, label in zip(panels, labels):
        cv2.putText(
            panel,
            label,
            (15, 575),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
        labeled_panels.append(panel)

    top = np.hstack(labeled_panels[:3])
    bottom = np.hstack(labeled_panels[3:])

    canvas = np.zeros(
        (1200, 2400, 3), dtype=np.uint8
    )

    canvas[:600, :2400] = top
    canvas[600:, :1600] = bottom

    output_path = OUTPUT_DIR / "ISIC_0012255_imgsz_comparison.jpg"

    cv2.imwrite(str(output_path), canvas)

    print("Comparison image saved:")
    print(output_path.resolve())


if __name__ == "__main__":
    main()
