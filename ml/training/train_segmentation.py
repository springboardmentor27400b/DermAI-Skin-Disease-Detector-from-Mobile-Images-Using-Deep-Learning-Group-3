"""Train and evaluate a dermoscopy-only U-Net on official ISIC 2016 masks.

The challenge train partition is split into train/validation. The official test
partition is evaluated after model selection on validation Dice. This baseline
is not for mobile photos and is not connected to the production API.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from segmentation_model import UNet, segmentation_metrics, soft_dice_loss

EXTENSIONS = {".jpg", ".jpeg", ".png"}
SOURCE_URL = "https://challenge.isic-archive.com/data/"
CITATION = "Codella et al., Skin Lesion Analysis Toward Melanoma Detection: A Challenge at the 2017 ISBI, arXiv:1605.01397."


def canonical_stem(path):
    return re.sub(r"([_-](segmentation|segment|seg|mask|groundtruth|ground_truth|gt))+$", "", path.stem.lower())


def pair_files(images_dir, masks_dir):
    if not images_dir.is_dir() or not masks_dir.is_dir():
        raise FileNotFoundError(f"Expected image and mask directories: {images_dir} and {masks_dir}")

    def indexed(root):
        result = {}
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                key = canonical_stem(path)
                if key in result:
                    raise ValueError(f"Duplicate file key {key!r} under {root}")
                result[key] = path
        return result

    images, masks = indexed(images_dir), indexed(masks_dir)
    common = sorted(images.keys() & masks.keys())
    missing_masks, missing_images = sorted(images.keys() - masks.keys()), sorted(masks.keys() - images.keys())
    if not common:
        raise ValueError(f"No image/mask pairs found under {images_dir} and {masks_dir}")
    if missing_masks or missing_images:
        raise ValueError(f"Image/mask mismatch: {len(missing_masks)} image(s) and "
                         f"{len(missing_images)} mask(s) unmatched; examples: "
                         f"{(missing_masks + missing_images)[:5]}")
    return [(images[key], masks[key]) for key in common]


def split_pairs(pairs, seed=42, validation_fraction=0.2):
    if len(pairs) < 5 or not 0 < validation_fraction < 0.5:
        raise ValueError("Need at least 5 pairs and a validation fraction between 0 and 0.5")
    indices = list(range(len(pairs)))
    random.Random(seed).shuffle(indices)
    val_indices = set(indices[:max(1, round(len(indices) * validation_fraction))])
    return ([pair for i, pair in enumerate(pairs) if i not in val_indices],
            [pair for i, pair in enumerate(pairs) if i in val_indices])


class LesionDataset(Dataset):
    def __init__(self, pairs, size, augment=False):
        self.pairs, self.size, self.augment = pairs, size, augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB").resize(
                (self.size, self.size), Image.Resampling.BILINEAR)
        with Image.open(mask_path) as opened:
            mask = ImageOps.exif_transpose(opened).convert("L").resize(
                (self.size, self.size), Image.Resampling.NEAREST)
        if self.augment:
            if random.random() < 0.5:
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
            if random.random() < 0.5:
                image, mask = ImageOps.flip(image), ImageOps.flip(mask)
            angle = random.choice((0, 90, 180, 270))
            if angle:
                image = image.rotate(angle, resample=Image.Resampling.BILINEAR)
                mask = mask.rotate(angle, resample=Image.Resampling.NEAREST)
        x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        y = (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.float32)[None]
        return torch.from_numpy(x), torch.from_numpy(y)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def loss_fn(logits, masks):
    return nn.functional.binary_cross_entropy_with_logits(logits, masks) + soft_dice_loss(logits, masks)


def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for images, masks in loader:
            logits = model(images.to(device))
            predictions.append(torch.sigmoid(logits).cpu().numpy()[:, 0])
            targets.append(masks.numpy()[:, 0])
    if not predictions:
        raise ValueError("Cannot evaluate an empty dataset")
    return segmentation_metrics(np.concatenate(predictions), np.concatenate(targets), threshold)


def pair_manifest_hash(pairs):
    digest = hashlib.sha256()
    for image_path, mask_path in pairs:
        digest.update(image_path.name.encode("utf-8"))
        digest.update(mask_path.name.encode("utf-8"))
        digest.update(str(image_path.stat().st_size).encode("ascii"))
        digest.update(str(mask_path.stat().st_size).encode("ascii"))
    return digest.hexdigest()


def save_overlay(image_path, mask, output_path):
    with Image.open(image_path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB").resize(
            (mask.shape[1], mask.shape[0]), Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32).copy()
    binary = mask > 0.5
    boundary = binary & ~(np.roll(binary, 1, 0) & np.roll(binary, -1, 0)
                          & np.roll(binary, 1, 1) & np.roll(binary, -1, 1))
    arr[binary] = arr[binary] * 0.65 + np.array([0, 155, 235], dtype=np.float32) * 0.35
    arr[boundary] = (255, 245, 0)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(output_path)


def train(args):
    random.seed(args.seed)
    seed_everything(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(max(1, args.threads))
    data = Path(args.data_root)
    all_train_pairs = pair_files(data / "train" / "images", data / "train" / "masks")
    test_pairs = [] if args.defer_test else pair_files(data / "test" / "images", data / "test" / "masks")
    train_pairs, val_pairs = split_pairs(all_train_pairs, args.seed, args.validation_fraction)
    if args.size < 64 or args.size % 16:
        raise ValueError("Input size must be at least 64 and divisible by 16")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    generator = torch.Generator().manual_seed(args.seed)
    common = {"batch_size": args.batch_size, "num_workers": args.workers,
              "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(LesionDataset(train_pairs, args.size, True), shuffle=True,
                              generator=generator, **common)
    val_loader = DataLoader(LesionDataset(val_pairs, args.size), shuffle=False, **common)
    test_loader = DataLoader(LesionDataset(test_pairs, args.size), shuffle=False, **common) if test_pairs else None
    model = UNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                           factor=0.5, patience=2, min_lr=1e-5)
    best_dice, stale, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        model.train()
        loss_total, count = 0.0, 0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), masks)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss; stopping.")
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(images)
            count += len(images)
        train_loss = loss_total / max(1, count)
        val_metrics = evaluate(model, val_loader, device, args.threshold)
        val_dice = val_metrics["per_image"]["dice"]["mean"]
        scheduler.step(val_dice)
        row = {"epoch": epoch, "train_loss": train_loss, "val_dice": val_dice,
               "val_iou": val_metrics["per_image"]["iou"]["mean"],
               "learning_rate": optimizer.param_groups[0]["lr"],
               "seconds": time.perf_counter() - started}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val_dice > best_dice:
            best_dice, stale = val_dice, 0
            checkpoint = {
                "format_version": 1, "arch": "unet_lesion", "input_size": args.size,
                "model_config": {"features": [8, 16, 32, 64]},
                "threshold": args.threshold, "state_dict": model.state_dict(),
                "selection_metric": "validation_per_image_mean_dice",
                "selection_value": best_dice, "best_epoch": epoch, "seed": args.seed,
                "dataset": {
                    "name": "ISIC 2016 ISBI Challenge Part 1",
                    "source_url": SOURCE_URL, "license": "CC0 1.0", "modality": "dermoscopy",
                    "citation": CITATION, "training_pairs": len(train_pairs),
                    "validation_pairs": len(val_pairs), "official_test_pairs": len(test_pairs),
                    "pair_manifest_sha256": pair_manifest_hash(all_train_pairs + test_pairs),
                },
                "training": {
                    "loss": "binary cross entropy with logits + soft Dice",
                    "optimizer": "AdamW", "learning_rate": args.learning_rate, "weight_decay": 1e-4,
                    "augmentation": ["horizontal_flip", "vertical_flip", "90_degree_rotation"],
                    "validation_fraction": args.validation_fraction, "seed": args.seed,
                },
            }
            torch.save(checkpoint, out / "best.pt")
        else:
            stale += 1
        if stale >= args.patience:
            print(f"Early stopping at epoch {epoch}; best validation Dice={best_dice:.4f}", flush=True)
            break

    with (out / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    split_doc = {
        "seed": args.seed, "validation_fraction": args.validation_fraction,
        "train_ids": [image.name for image, _ in train_pairs],
        "validation_ids": [image.name for image, _ in val_pairs],
        "official_test_ids": [image.name for image, _ in test_pairs],
        "official_test_partition_used_for_selection": False,
    }
    (out / "split.json").write_text(json.dumps(split_doc, indent=2), encoding="utf-8")
    checkpoint = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    if not test_pairs:
        (out / "training_summary.json").write_text(json.dumps({
            "best_epoch": checkpoint["best_epoch"], "best_validation_dice": checkpoint["selection_value"],
            "epochs_completed": len(history), "device": str(device), "input_size": args.size,
            "batch_size": args.batch_size, "history": history,
            "test_metrics_file": None, "test_evaluation": "deferred until the official test archive is present",
        }, indent=2), encoding="utf-8")
        print(json.dumps({"output": str(out.resolve()), "best_validation_dice": best_dice,
                          "test_metrics": None, "test_evaluation": "deferred"}, indent=2), flush=True)
        return
    test_metrics = evaluate(model, test_loader, device, args.threshold)
    test_metrics.update({
        "dataset": checkpoint["dataset"], "checkpoint_selection": checkpoint["selection_metric"],
        "best_validation_dice": checkpoint["selection_value"], "best_epoch": checkpoint["best_epoch"],
        "test_partition": "official ISIC 2016 challenge test set",
        "warning": "Dermoscopy-only segmentation baseline; not validated for mobile photographs or clinical use.",
    })
    (out / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    (out / "training_summary.json").write_text(json.dumps({
        "best_epoch": checkpoint["best_epoch"], "best_validation_dice": checkpoint["selection_value"],
        "epochs_completed": len(history), "device": str(device), "input_size": args.size,
        "batch_size": args.batch_size, "history": history, "test_metrics_file": "test_metrics.json",
    }, indent=2), encoding="utf-8")
    overlay_dir = out / "test_overlays"
    overlay_dir.mkdir(exist_ok=True)
    model.eval()
    with torch.no_grad():
        for i, (image_path, _) in enumerate(test_pairs[:args.overlay_count]):
            image, _ = LesionDataset([(image_path, test_pairs[i][1])], args.size)[0]
            probs = torch.sigmoid(model(image[None].to(device)))[0, 0].cpu().numpy()
            save_overlay(image_path, (probs >= args.threshold).astype(np.uint8),
                         overlay_dir / f"{image_path.stem}_overlay.png")
    result = {"output": str(out.resolve()), "best_validation_dice": best_dice,
              "test_metrics": test_metrics}
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/segmentation/isic2016"))
    parser.add_argument("--out", type=Path, default=Path("deliverables/model_training/segmentation/isic2016_unet"))
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--overlay-count", type=int, default=12)
    parser.add_argument("--defer-test", action="store_true", help="train and select on validation while the official test archive is still being prepared")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
