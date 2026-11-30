from pathlib import Path
import cv2
import os
import shutil

ROOT = Path(r"C:\DERMAI\ISIC2018")
OUTPUT = Path(__file__).resolve().parents[1] / "datasets" / "yolo_isic"

SPLITS = {
    "train": (
        ROOT / "ISIC2018_Task1-2_Training_Input",
        ROOT / "ISIC2018_Task1_Training_GroundTruth",
    ),
    "val": (
        ROOT / "ISIC2018_Task1-2_Validation_Input",
        ROOT / "ISIC2018_Task1_Validation_GroundTruth",
    ),
}

LIMIT_PER_SPLIT = None


def create_polygon(mask):
    binary = (mask > 127).astype("uint8")
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) <= 0:
        return None

    perimeter = cv2.arcLength(contour, True)
    polygon = cv2.approxPolyDP(contour, 0.001 * perimeter, True)

    epsilon = 0.002 * perimeter
    while len(polygon) > 300:
        epsilon *= 1.5
        polygon = cv2.approxPolyDP(contour, epsilon, True)

    if len(polygon) < 3:
        return None

    height, width = mask.shape
    points = []

    for point in polygon.reshape(-1, 2):
        x = min(max(float(point[0]) / width, 0.0), 1.0)
        y = min(max(float(point[1]) / height, 0.0), 1.0)
        points.extend([x, y])

    return "0 " + " ".join(f"{value:.6f}" for value in points)


def link_or_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        destination.unlink()

    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main():
    total = 0

    for split, (image_dir, mask_dir) in SPLITS.items():
        images_out = OUTPUT / "images" / split
        labels_out = OUTPUT / "labels" / split
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)

        all_images = sorted(image_dir.glob("*.jpg"))
        images = all_images if LIMIT_PER_SPLIT is None else all_images[:LIMIT_PER_SPLIT]
        converted = 0
        skipped = 0

        for image_path in images:
            mask_path = mask_dir / f"{image_path.stem}_segmentation.png"

            if not mask_path.exists():
                skipped += 1
                continue

            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            if mask is None:
                skipped += 1
                continue

            polygon = create_polygon(mask)

            if polygon is None:
                skipped += 1
                continue

            label_path = labels_out / f"{image_path.stem}.txt"
            label_path.write_text(polygon + "\n", encoding="utf-8")

            image_out = images_out / image_path.name
            link_or_copy(image_path, image_out)

            converted += 1

        print(
            f"{split}: converted={converted}, skipped={skipped}, "
            f"limit={LIMIT_PER_SPLIT}"
        )
        total += converted

    yaml_path = OUTPUT / "data.yaml"
    yaml_path.write_text(
        f"path: {OUTPUT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: lesion\n",
        encoding="utf-8",
    )

    print(f"Total converted: {total}")
    print(f"Dataset configuration: {yaml_path}")


if __name__ == "__main__":
    main()

