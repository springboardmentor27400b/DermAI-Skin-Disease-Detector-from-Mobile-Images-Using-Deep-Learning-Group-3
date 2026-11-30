
from pathlib import Path
import sys
import csv
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Fix Python import path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from segmentation.architectures.segmentation_transformer import SegmentationTransformer


# Configuration
ROOT = Path(r"C:\DERMAI\ISIC2018")
IMAGE_SIZE = 256
BATCH_SIZE = 2
EPOCHS = 1
LEARNING_RATE = 0.0001

TRAIN_IMAGES = ROOT / "ISIC2018_Task1-2_Training_Input"
TRAIN_MASKS = ROOT / "ISIC2018_Task1_Training_GroundTruth"
VAL_IMAGES = ROOT / "ISIC2018_Task1-2_Validation_Input"
VAL_MASKS = ROOT / "ISIC2018_Task1_Validation_GroundTruth"

CHECKPOINT_DIR = Path("segmentation/training/checkpoints")
REPORT_DIR = Path("segmentation/training/reports")

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


class ISICDataset(Dataset):
    def __init__(self, image_dir, mask_dir):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.images = sorted(image_dir.glob("*.jpg"))

        if not self.images:
            raise RuntimeError(f"No images found in {image_dir}")

        for image_path in self.images:
            mask_path = mask_dir / f"{image_path.stem}_segmentation.png"
            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        mask_path = self.mask_dir / f"{image_path.stem}_segmentation.png"

        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Could not read image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Could not read mask: {mask_path}")

        mask = cv2.resize(
            mask,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        image = image.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)

        image = torch.from_numpy(image).permute(2, 0, 1)
        mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask


def dice_loss(logits, targets):
    probabilities = torch.sigmoid(logits)
    intersection = (probabilities * targets).sum(dim=(1, 2, 3))
    denominator = (
        probabilities.sum(dim=(1, 2, 3))
        + targets.sum(dim=(1, 2, 3))
    )
    dice = (2 * intersection + 1e-7) / (denominator + 1e-7)
    return 1 - dice.mean()


def calculate_metrics(logits, targets):
    predictions = (torch.sigmoid(logits) > 0.5).float()

    intersection = (predictions * targets).sum(dim=(1, 2, 3))
    union = (
        predictions + targets - predictions * targets
    ).sum(dim=(1, 2, 3))

    dice = (
        (2 * intersection + 1e-7)
        / (
            predictions.sum(dim=(1, 2, 3))
            + targets.sum(dim=(1, 2, 3))
            + 1e-7
        )
    )

    iou = (intersection + 1e-7) / (union + 1e-7)

    return dice.mean().item(), iou.mean().item()


def run_epoch(model, loader, optimizer, criterion, device, training):
    model.train() if training else model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_samples = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, masks) + dice_loss(logits, masks)

            if training:
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        dice, iou = calculate_metrics(logits.detach(), masks)

        total_loss += loss.item() * batch_size
        total_dice += dice * batch_size
        total_iou += iou * batch_size
        total_samples += batch_size

    return (
        total_loss / total_samples,
        total_dice / total_samples,
        total_iou / total_samples
    )


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cpu")
    print("Device:", device)

    train_dataset = ISICDataset(TRAIN_IMAGES, TRAIN_MASKS)
    val_dataset = ISICDataset(VAL_IMAGES, VAL_MASKS)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))

    model = SegmentationTransformer().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.BCEWithLogitsLoss()

    best_dice = -1.0
    history = []

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss, train_dice, train_iou = run_epoch(
            model, train_loader, optimizer, criterion, device, True
        )

        val_loss, val_dice, val_iou = run_epoch(
            model, val_loader, optimizer, criterion, device, False
        )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Dice: {train_dice:.4f}")
        print(f"Train IoU: {train_iou:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Dice: {val_dice:.4f}")
        print(f"Validation IoU: {val_iou:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_dice": train_dice,
            "train_iou": train_iou,
            "val_loss": val_loss,
            "val_dice": val_dice,
            "val_iou": val_iou
        })

        if val_dice > best_dice:
            best_dice = val_dice

            checkpoint_path = (
                CHECKPOINT_DIR / "segmentation_transformer_best.pth"
            )

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_dice": best_dice,
                "image_size": IMAGE_SIZE
            }, checkpoint_path)

            print("Best checkpoint saved:", checkpoint_path)

    report_path = REPORT_DIR / "segmentation_transformer_training.csv"

    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    print("\nTraining completed.")
    print("Best validation Dice:", round(best_dice, 4))
    print("Training report:", report_path.resolve())


if __name__ == "__main__":
    main()
