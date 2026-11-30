import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from segmentation.architectures.mask_rcnn import build_mask_rcnn
from segmentation.data.mask_rcnn_dataset import ISICMaskRCNNDataset


ROOT = Path(__file__).resolve().parents[2]
DATASET = Path(r"C:\DERMAI\ISIC2018")
CHECKPOINT_DIR = ROOT / "segmentation" / "training" / "checkpoints"

IMAGE_SIZE = 256
BATCH_SIZE = 1
LEARNING_RATE = 0.0001
MAX_TRAIN_BATCHES = 50
MAX_VAL_BATCHES = 2

TRAIN_IMAGES = DATASET / "ISIC2018_Task1-2_Training_Input"
TRAIN_MASKS = DATASET / "ISIC2018_Task1_Training_GroundTruth"
VAL_IMAGES = DATASET / "ISIC2018_Task1-2_Validation_Input"
VAL_MASKS = DATASET / "ISIC2018_Task1_Validation_GroundTruth"

DEVICE = torch.device("cpu")


def collate_fn(batch):
    return tuple(zip(*batch))


def calculate_metrics(model, data_loader):
    model.eval()
    dice_total = 0.0
    iou_total = 0.0
    batches = 0

    with torch.no_grad():
        for batch_index, (images, targets) in enumerate(data_loader):
            if MAX_VAL_BATCHES is not None and batch_index >= MAX_VAL_BATCHES:
                break

            predictions = model([image.to(DEVICE) for image in images])

            for prediction, target in zip(predictions, targets):
                predicted_masks = prediction["masks"]
                predicted_labels = prediction["labels"]
                predicted_scores = prediction["scores"]

                selected = (
                    (predicted_labels == 1) &
                    (predicted_scores >= 0.1)
                )

                if selected.any():
                    selected_indices = torch.where(selected)[0]
                    best_index = selected_indices[
                        torch.argmax(predicted_scores[selected_indices])
                    ]
                    predicted_mask = (
                        predicted_masks[best_index, 0] >= 0.7
                    )
                else:
                    predicted_mask = torch.zeros_like(
                        target["masks"][0], dtype=torch.bool
                    )

                true_mask = target["masks"][0].to(DEVICE).bool()

                intersection = (predicted_mask & true_mask).sum().item()
                predicted_area = predicted_mask.sum().item()
                true_area = true_mask.sum().item()
                union = predicted_area + true_area - intersection

                dice_total += (2 * intersection + 1e-6) / (
                    predicted_area + true_area + 1e-6
                )
                iou_total += (intersection + 1e-6) / (union + 1e-6)
                batches += 1

    return dice_total / max(batches, 1), iou_total / max(batches, 1)


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Training device: {DEVICE}")
    print("Loading datasets...")

    train_dataset = ISICMaskRCNNDataset(
        TRAIN_IMAGES, TRAIN_MASKS, IMAGE_SIZE
    )
    val_dataset = ISICMaskRCNNDataset(
        VAL_IMAGES, VAL_MASKS, IMAGE_SIZE
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    model = build_mask_rcnn(
        num_classes=2,
        min_size=IMAGE_SIZE,
        max_size=IMAGE_SIZE,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
    )

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training batches available: {len(train_loader)}")
    print(f"Validation batches available: {len(val_loader)}")
    print(f"Speed test: maximum {MAX_TRAIN_BATCHES} training batches")

    model.train()
    train_loss_total = 0.0
    train_batches = 0

    for batch_index, (images, targets) in enumerate(train_loader):
        if batch_index >= MAX_TRAIN_BATCHES:
            break

        images = [image.to(DEVICE) for image in images]
        targets = [
            {key: value.to(DEVICE) for key, value in target.items()}
            for target in targets
        ]

        optimizer.zero_grad()
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        loss.backward()
        optimizer.step()

        train_loss_total += loss.item()
        train_batches += 1

        print(
            f"Speed test batch {batch_index + 1}/{MAX_TRAIN_BATCHES} "
            f"| Loss: {loss.item():.4f}"
        )

    avg_train_loss = train_loss_total / max(train_batches, 1)

    dice, iou = calculate_metrics(model, val_loader)

    checkpoint_path = CHECKPOINT_DIR / "mask_rcnn_speed_test.pth"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "training_loss": avg_train_loss,
            "validation_dice": dice,
            "validation_iou": iou,
            "image_size": IMAGE_SIZE,
            "num_classes": 2,
        },
        checkpoint_path,
    )

    print("\nMask R-CNN speed test results")
    print(f"Training loss: {avg_train_loss:.4f}")
    print(f"Validation Dice: {dice:.4f}")
    print(f"Validation IoU: {iou:.4f}")
    print(f"Checkpoint saved: {checkpoint_path}")
    print("Speed test completed.")


if __name__ == "__main__":
    main()







