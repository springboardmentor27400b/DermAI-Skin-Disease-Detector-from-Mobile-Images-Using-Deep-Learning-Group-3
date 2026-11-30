import csv
from pathlib import Path

import torch
import sys
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from segmentation.architectures.mask_rcnn import build_mask_rcnn
from segmentation.data.mask_rcnn_dataset import ISICMaskRCNNDataset


DATASET = Path(r"C:\DERMAI\ISIC2018")

CHECKPOINT = (
    ROOT / "segmentation" / "training" / "checkpoints"
    / "mask_rcnn_speed_test.pth"
)

REPORT_DIR = ROOT / "segmentation" / "training" / "reports"
CSV_PATH = REPORT_DIR / "mask_rcnn_validation_metrics.csv"
SUMMARY_PATH = REPORT_DIR / "mask_rcnn_evaluation_summary.txt"

IMAGE_SIZE = 256
SCORE_THRESHOLD = 0.1
MASK_THRESHOLD = 0.7
DEVICE = torch.device("cpu")


def collate_fn(batch):
    return tuple(zip(*batch))


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    print("Loading validation dataset...")

    dataset = ISICMaskRCNNDataset(
        DATASET / "ISIC2018_Task1-2_Validation_Input",
        DATASET / "ISIC2018_Task1_Validation_GroundTruth",
        IMAGE_SIZE,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    print("Loading Mask R-CNN checkpoint...")

    model = build_mask_rcnn(
        num_classes=2,
        min_size=IMAGE_SIZE,
        max_size=IMAGE_SIZE,
    ).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    rows = []
    dice_total = 0.0
    iou_total = 0.0

    print(f"Evaluating {len(dataset)} validation images...")

    with torch.no_grad():
        for index, (images, targets) in enumerate(loader):
            prediction = model([images[0].to(DEVICE)])[0]

            predicted_masks = prediction["masks"]
            predicted_labels = prediction["labels"]
            predicted_scores = prediction["scores"]

            selected = (
                (predicted_labels == 1)
                & (predicted_scores >= SCORE_THRESHOLD)
            )

            if selected.any():
                selected_indices = torch.where(selected)[0]
                best_index = selected_indices[
                    torch.argmax(predicted_scores[selected_indices])
                ]

                predicted_mask = (
                    predicted_masks[best_index, 0] >= MASK_THRESHOLD
                )
                confidence = predicted_scores[best_index].item()
            else:
                predicted_mask = torch.zeros(
                    (IMAGE_SIZE, IMAGE_SIZE), dtype=torch.bool
                )
                confidence = 0.0

            if targets[0]["masks"].shape[0] > 0:
                true_mask = targets[0]["masks"][0].bool()
            else:
                true_mask = torch.zeros_like(predicted_mask)

            intersection = (predicted_mask & true_mask).sum().item()
            predicted_area = predicted_mask.sum().item()
            true_area = true_mask.sum().item()
            union = predicted_area + true_area - intersection

            dice = (
                2 * intersection + 1e-6
            ) / (predicted_area + true_area + 1e-6)

            iou = (
                intersection + 1e-6
            ) / (union + 1e-6)

            image_path = dataset.samples[index][0]

            rows.append({
                "image": image_path.name,
                "confidence": round(confidence, 4),
                "dice": round(dice, 6),
                "iou": round(iou, 6),
                "predicted_pixels": predicted_area,
                "ground_truth_pixels": true_area,
            })

            dice_total += dice
            iou_total += iou

            if (index + 1) % 10 == 0:
                print(f"Processed {index + 1}/{len(dataset)} images")

    count = len(rows)
    mean_dice = dice_total / count
    mean_iou = iou_total / count

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = (
        "Mask R-CNN Validation Evaluation\n"
        f"Images evaluated: {count}\n"
        f"Mean Dice: {mean_dice:.4f} ({mean_dice * 100:.2f}%)\n"
        f"Mean IoU: {mean_iou:.4f} ({mean_iou * 100:.2f}%)\n"
        f"Score threshold: {SCORE_THRESHOLD}\n"
        f"Mask threshold: {MASK_THRESHOLD}\n"
        f"Checkpoint: {CHECKPOINT}\n"
    )

    SUMMARY_PATH.write_text(summary, encoding="utf-8")

    print("\nEvaluation completed!")
    print(summary)
    print(f"CSV report: {CSV_PATH}")
    print(f"Summary report: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()

