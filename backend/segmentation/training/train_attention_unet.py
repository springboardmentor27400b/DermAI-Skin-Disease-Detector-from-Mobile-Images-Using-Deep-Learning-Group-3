import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from segmentation.architectures.attention_unet import AttentionUNet
from segmentation.data.isic_dataset import ISICSegmentationDataset


ROOT = Path(__file__).resolve().parents[2]
DATASET = Path(r"C:\DERMAI\ISIC2018")
CHECKPOINT_DIR = ROOT / "segmentation" / "training" / "checkpoints"

IMAGE_SIZE = 256
BATCH_SIZE = 2
EPOCHS = 1
LEARNING_RATE = 0.0001
NUM_WORKERS = 0
MAX_TRAIN_BATCHES = None
MAX_VAL_BATCHES = None

TRAIN_IMAGES = DATASET / "ISIC2018_Task1-2_Training_Input"
TRAIN_MASKS = DATASET / "ISIC2018_Task1_Training_GroundTruth"
VAL_IMAGES = DATASET / "ISIC2018_Task1-2_Validation_Input"
VAL_MASKS = DATASET / "ISIC2018_Task1_Validation_GroundTruth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dice_loss(logits, targets, smooth=1e-6):
    probabilities = torch.sigmoid(logits)
    probabilities = probabilities.reshape(probabilities.size(0), -1)
    targets = targets.reshape(targets.size(0), -1)

    intersection = (probabilities * targets).sum(dim=1)
    denominator = probabilities.sum(dim=1) + targets.sum(dim=1)

    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    return 1.0 - dice.mean()


def calculate_metrics(logits, targets, smooth=1e-6):
    predictions = (torch.sigmoid(logits) >= 0.5).float()

    predictions = predictions.reshape(predictions.size(0), -1)
    targets = targets.reshape(targets.size(0), -1)

    intersection = (predictions * targets).sum(dim=1)
    total = predictions.sum(dim=1) + targets.sum(dim=1)
    union = total - intersection

    dice = (2 * intersection + smooth) / (total + smooth)
    iou = (intersection + smooth) / (union + smooth)

    return dice.mean().item(), iou.mean().item()


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Training device: {DEVICE}")
    print("Loading datasets...")

    train_dataset = ISICSegmentationDataset(
        TRAIN_IMAGES, TRAIN_MASKS, IMAGE_SIZE
    )
    val_dataset = ISICSegmentationDataset(
        VAL_IMAGES, VAL_MASKS, IMAGE_SIZE
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    model = AttentionUNet(
        in_channels=3,
        out_channels=1,
        base_channels=16,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    bce_loss = nn.BCEWithLogitsLoss()
    best_dice = -1.0

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training batches available: {len(train_loader)}")
    print(f"Validation batches available: {len(val_loader)}")
    print(f"Full dataset mode: all batches will be processed")
    print("Starting full one-epoch Attention U-Net training...")

    for epoch in range(EPOCHS):
        model.train()
        train_loss_total = 0.0
        train_batches = 0

        for batch_index, (images, masks) in enumerate(train_loader):
            if MAX_TRAIN_BATCHES is not None and batch_index >= MAX_TRAIN_BATCHES:
                break

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()

            logits = model(images)
            loss = 0.5 * bce_loss(logits, masks) + 0.5 * dice_loss(logits, masks)

            loss.backward()
            optimizer.step()

            train_loss_total += loss.item()
            train_batches += 1

            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Train batch {batch_index + 1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}"
            )

        model.eval()
        val_loss_total = 0.0
        dice_total = 0.0
        iou_total = 0.0
        val_batches = 0

        with torch.no_grad():
            for batch_index, (images, masks) in enumerate(val_loader):
                if MAX_VAL_BATCHES is not None and batch_index >= MAX_VAL_BATCHES:
                    break

                images = images.to(DEVICE)
                masks = masks.to(DEVICE)

                logits = model(images)
                loss = 0.5 * bce_loss(logits, masks) + 0.5 * dice_loss(logits, masks)
                dice, iou = calculate_metrics(logits, masks)

                val_loss_total += loss.item()
                dice_total += dice
                iou_total += iou
                val_batches += 1

        avg_train_loss = train_loss_total / max(train_batches, 1)
        avg_val_loss = val_loss_total / max(val_batches, 1)
        avg_dice = dice_total / max(val_batches, 1)
        avg_iou = iou_total / max(val_batches, 1)

        print("\nFull epoch results")
        print(f"Training loss: {avg_train_loss:.4f}")
        print(f"Validation loss: {avg_val_loss:.4f}")
        print(f"Validation Dice: {avg_dice:.4f}")
        print(f"Validation IoU: {avg_iou:.4f}")

        checkpoint_path = CHECKPOINT_DIR / "attention_unet_epoch_1.pth"

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_dice": avg_dice,
                "validation_iou": avg_iou,
                "image_size": IMAGE_SIZE,
                "base_channels": 16,
            },
            checkpoint_path,
        )

        print(f"\nAttention U-Net checkpoint saved: {checkpoint_path}")
        print("Full one-epoch training completed. Further epochs may improve performance.")


if __name__ == "__main__":
    main()


