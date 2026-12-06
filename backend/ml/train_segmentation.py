"""Audit, split, train, and evaluate a CPU U-Net on ISIC 2018 Task 1 pairs.

This script uses only the Task 1 image/mask filenames. It never reads Task 3
diagnosis labels. The resulting model is experimental and not for diagnosis.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    from backend.ml.segmentation import (
        BASE_CHANNELS,
        SEGMENTATION_INPUT_SIZE,
        UNet,
    )
except ModuleNotFoundError:
    from ml.segmentation import BASE_CHANNELS, SEGMENTATION_INPUT_SIZE, UNet


DATASET_NAME = "ISIC 2018 Task 1 Lesion Boundary Segmentation"
SEED = 42


@dataclass(frozen=True)
class ImageMaskPair:
    image: Path
    mask: Path
    image_sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_pairs(image_dir: Path, mask_dir: Path, *, inspect_pixels: bool = True) -> list[ImageMaskPair]:
    images = {path.stem: path for path in image_dir.glob("ISIC_*.jpg")}
    masks = {path.name.removesuffix("_segmentation.png"): path for path in mask_dir.glob("ISIC_*_segmentation.png")}
    missing_masks = sorted(set(images) - set(masks))
    orphan_masks = sorted(set(masks) - set(images))
    if missing_masks or orphan_masks:
        raise ValueError(
            f"Task 1 image/mask pairing failed: {len(missing_masks)} missing masks, "
            f"{len(orphan_masks)} masks without images."
        )
    pairs = []
    seen_hashes: dict[str, str] = {}
    for image_id in sorted(images):
        image_path, mask_path = images[image_id], masks[image_id]
        if inspect_pixels:
            with Image.open(image_path) as image, Image.open(mask_path) as mask:
                if image.format != "JPEG" or image.mode not in {"RGB", "L"}:
                    raise ValueError(f"Unexpected image format/mode for {image_path.name}.")
                if mask.format != "PNG" or mask.mode not in {"L", "1"}:
                    raise ValueError(f"Ground-truth mask must be single-channel PNG: {mask_path.name}.")
                if image.size != mask.size:
                    raise ValueError(f"Image/mask dimensions differ for {image_id}.")
                values = set(np.unique(np.asarray(mask)).tolist())
                if not values.issubset({0, 1, 255}) or not values:
                    raise ValueError(f"Ground-truth mask is not binary 0/255: {mask_path.name}.")
        image_hash = _sha256(image_path)
        previous = seen_hashes.get(image_hash)
        if previous is not None:
            raise ValueError(f"Duplicate image bytes detected across IDs {previous} and {image_id}.")
        seen_hashes[image_hash] = image_id
        pairs.append(ImageMaskPair(image_path, mask_path, image_hash))
    if not pairs:
        raise ValueError("No paired ISIC Task 1 images and masks were found.")
    return pairs


def split_pairs(pairs: list[ImageMaskPair], seed: int = SEED) -> dict[str, list[ImageMaskPair]]:
    if len(pairs) < 10:
        raise ValueError("At least 10 valid image/mask pairs are required for disjoint splits.")
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    train_end = int(len(shuffled) * 0.70)
    validation_end = int(len(shuffled) * 0.85)
    splits = {
        "train": shuffled[:train_end],
        "validation": shuffled[train_end:validation_end],
        "test": shuffled[validation_end:],
    }
    hashes = [{pair.image_sha256 for pair in splits[name]} for name in ("train", "validation", "test")]
    if any(hashes[left] & hashes[right] for left in range(3) for right in range(left + 1, 3)):
        raise RuntimeError("Exact-duplicate images leaked across segmentation splits.")
    return splits


def write_manifests(splits: dict[str, list[ImageMaskPair]], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for split_name, pairs in splits.items():
        path = output_dir / f"{split_name}.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("image_id", "image_path", "mask_path", "image_sha256"))
            writer.writeheader()
            for pair in pairs:
                writer.writerow({
                    "image_id": pair.image.stem,
                    "image_path": pair.image.resolve().as_posix(),
                    "mask_path": pair.mask.resolve().as_posix(),
                    "image_sha256": pair.image_sha256,
                })
        hashes[split_name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


class LesionMaskDataset(Dataset):
    def __init__(self, pairs: list[ImageMaskPair], *, training: bool):
        self.pairs = pairs
        self.training = training

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        with Image.open(pair.image) as source:
            image = ImageOps.fit(source.convert("RGB"), (SEGMENTATION_INPUT_SIZE,) * 2, method=Image.Resampling.LANCZOS)
        with Image.open(pair.mask) as source:
            mask = ImageOps.fit(source.convert("L"), (SEGMENTATION_INPUT_SIZE,) * 2, method=Image.Resampling.NEAREST)
        image_array = np.asarray(image, dtype=np.float32).copy() / 255.0
        mask_array = (np.asarray(mask, dtype=np.uint8).copy() >= 128).astype(np.float32)
        if self.training:
            if random.random() < 0.5:
                image_array, mask_array = image_array[:, ::-1, :], mask_array[:, ::-1]
            if random.random() < 0.5:
                image_array, mask_array = image_array[::-1, :, :], mask_array[::-1, :]
        image_tensor = torch.from_numpy(np.ascontiguousarray(image_array)).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask_array)).unsqueeze(0)
        return image_tensor, mask_tensor


def dice_iou_from_binary(prediction: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    prediction = prediction.bool()
    target = target.bool()
    intersection = torch.logical_and(prediction, target).sum(dtype=torch.float64).item()
    predicted = prediction.sum(dtype=torch.float64).item()
    actual = target.sum(dtype=torch.float64).item()
    union = torch.logical_or(prediction, target).sum(dtype=torch.float64).item()
    if predicted == 0 and actual == 0:
        return 1.0, 1.0
    return (2 * intersection) / (predicted + actual), intersection / union if union else 0.0


class DiceBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = self.bce(logits, target)
        probabilities = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = (probabilities * target).sum(dims)
        denominator = probabilities.sum(dims) + target.sum(dims)
        dice_loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()
        return bce + dice_loss


def evaluate(model: nn.Module, loader: DataLoader, threshold: float, device: torch.device) -> dict:
    model.eval()
    dice_values, iou_values, loss_values = [], [], []
    loss_fn = DiceBCELoss()
    with torch.inference_mode():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            loss_values.append(float(loss_fn(logits, masks).item()))
            probabilities = torch.sigmoid(logits)
            for probability, mask in zip(probabilities, masks):
                dice, iou = dice_iou_from_binary(probability >= threshold, mask >= 0.5)
                dice_values.append(dice)
                iou_values.append(iou)
    return {
        "images": len(dice_values),
        "threshold": threshold,
        "mean_dice": float(np.mean(dice_values)),
        "mean_iou": float(np.mean(iou_values)),
        "mean_loss": float(np.mean(loss_values)),
    }


def select_threshold(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, dict]:
    """Score thresholds while running the validation model only once per batch."""
    thresholds = (0.3, 0.4, 0.5, 0.6, 0.7)
    dice_by_threshold = {value: [] for value in thresholds}
    iou_by_threshold = {value: [] for value in thresholds}
    loss_values = []
    loss_fn = DiceBCELoss()
    model.eval()
    with torch.inference_mode():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            loss_values.append(float(loss_fn(logits, masks).item()))
            probabilities = torch.sigmoid(logits)
            for threshold in thresholds:
                for probability, mask in zip(probabilities, masks):
                    dice, iou = dice_iou_from_binary(probability >= threshold, mask >= 0.5)
                    dice_by_threshold[threshold].append(dice)
                    iou_by_threshold[threshold].append(iou)
    image_count = len(next(iter(dice_by_threshold.values())))
    mean_loss = float(np.mean(loss_values))
    results = [
        {
            "images": image_count,
            "threshold": threshold,
            "mean_dice": float(np.mean(dice_by_threshold[threshold])),
            "mean_iou": float(np.mean(iou_by_threshold[threshold])),
            "mean_loss": mean_loss,
        }
        for threshold in thresholds
    ]
    best = max(results, key=lambda item: (item["mean_dice"], item["mean_iou"], -abs(item["threshold"] - 0.5)))
    return best["threshold"], {"candidates": results, "selected": best}


def train(args) -> dict:
    # GPU use is deliberately prohibited in this script; CPU is deterministic
    # and consistent with the project requirement unless separately approved.
    device = torch.device("cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(args.cpu_threads, torch.get_num_threads())))

    pairs = discover_pairs(args.image_dir, args.mask_dir)
    splits = split_pairs(pairs, args.seed)
    manifest_hashes = write_manifests(splits, args.output_dir / "splits")
    loaders = {
        name: DataLoader(
            LesionMaskDataset(items, training=(name == "train")),
            batch_size=args.batch_size,
            shuffle=(name == "train"),
            num_workers=0,
            pin_memory=False,
        )
        for name, items in splits.items()
    }
    model = UNet(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_fn = DiceBCELoss()
    best_validation_dice = -1.0
    best_state = None
    best_validation_record = None
    history = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        training_losses = []
        for images, masks in loaders["train"]:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), masks)
            loss.backward()
            optimizer.step()
            training_losses.append(float(loss.item()))
        validation_threshold, threshold_search = select_threshold(model, loaders["validation"], device)
        validation = threshold_search["selected"]
        epoch_record = {
            "epoch": epoch,
            "training_loss": float(np.mean(training_losses)),
            "validation_loss": validation["mean_loss"],
            "validation_dice": validation["mean_dice"],
            "validation_iou": validation["mean_iou"],
            "threshold": validation_threshold,
        }
        history.append(epoch_record)
        print(json.dumps(epoch_record, sort_keys=True), flush=True)
        if validation["mean_dice"] > best_validation_dice:
            best_validation_dice = validation["mean_dice"]
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best_threshold = validation_threshold
            best_validation_record = epoch_record

    if best_state is None:
        raise RuntimeError("Training produced no valid checkpoint.")
    model.load_state_dict(best_state)
    test_metrics = evaluate(model, loaders["test"], best_threshold, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "best_model.pt"
    model_version = f"isic2018_task1_unet_cpu_seed{args.seed}_{int(time.time())}"
    training_config = {
        "dataset": DATASET_NAME,
        "dataset_license": "CC-0 (ISIC official 2018 data table)",
        "dataset_pairs": len(pairs),
        "split_counts": {name: len(items) for name, items in splits.items()},
        "split_sha256": manifest_hashes,
        "seed": args.seed,
        "device": "cpu",
        "architecture": "unet",
        "input_size": SEGMENTATION_INPUT_SIZE,
        "pixel_range": "float_0_1_rgb",
        "base_channels": args.base_channels,
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "selected_threshold": best_threshold,
        "model_version": model_version,
        "training_seconds": time.perf_counter() - started,
        "best_validation_metrics": best_validation_record,
        "test_metrics": test_metrics,
        "clinical_status": "research-only; not clinically validated",
    }
    torch.save({
        "architecture": "unet",
        "input_size": SEGMENTATION_INPUT_SIZE,
        "pixel_range": "float_0_1_rgb",
        "base_channels": args.base_channels,
        "threshold": best_threshold,
        "model_version": model_version,
        "model_state_dict": best_state,
        "training_config": training_config,
    }, checkpoint_path)
    (args.output_dir / "training_config.json").write_text(json.dumps(training_config, indent=2), encoding="utf-8")
    (args.output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (args.output_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    return {"checkpoint": str(checkpoint_path), "validation": history, "test": test_metrics, "config": training_config}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 4 <= args.base_channels <= 64:
        parser.error("epochs/batch-size must be positive and base-channels must be between 4 and 64.")
    return args


if __name__ == "__main__":
    print(json.dumps(train(parse_args()), sort_keys=True), flush=True)
