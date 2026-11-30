"""Evaluate the selected U-Net once on the official ISIC 2016 test set."""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ML_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ML_DIR))
sys.path.insert(0, str(ML_DIR / "training"))
from segmentation_model import UNet
from train_segmentation import LesionDataset, choose_device, evaluate, pair_files, save_overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/segmentation/isic2016"))
    parser.add_argument("--checkpoint", type=Path, default=Path("deliverables/model_training/segmentation/isic2016_unet/best.pt"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--overlay-count", type=int, default=12)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(max(1, args.threads))
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    test_pairs = pair_files(args.data_root / "test" / "images", args.data_root / "test" / "masks")
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if checkpoint.get("arch") != "unet_lesion":
        parser.error("checkpoint is not the ISIC lesion U-Net")
    size, threshold = int(checkpoint["input_size"]), float(checkpoint.get("threshold", 0.5))
    loader = DataLoader(LesionDataset(test_pairs, size), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers,
                        pin_memory=device.type == "cuda")
    model = UNet().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    metrics = evaluate(model, loader, device, threshold)
    out = args.out or args.checkpoint.parent
    out.mkdir(parents=True, exist_ok=True)
    dataset = dict(checkpoint.get("dataset") or {})
    dataset["official_test_pairs"] = len(test_pairs)
    metrics.update({
        "dataset": dataset, "checkpoint_selection": checkpoint["selection_metric"],
        "best_validation_dice": checkpoint["selection_value"], "best_epoch": checkpoint["best_epoch"],
        "test_partition": "official ISIC 2016 challenge test set",
        "device": str(device),
        "warning": "Dermoscopy-only segmentation baseline; not validated for mobile photographs or clinical use.",
    })
    (out / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    split_file = out / "split.json"
    if split_file.is_file():
        split_doc = json.loads(split_file.read_text(encoding="utf-8"))
    else:
        split_doc = {}
    split_doc["official_test_ids"] = [image.name for image, _ in test_pairs]
    split_doc["official_test_partition_used_for_selection"] = False
    split_file.write_text(json.dumps(split_doc, indent=2), encoding="utf-8")
    summary_file = out / "training_summary.json"
    if summary_file.is_file():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        summary["test_metrics_file"] = "test_metrics.json"
        summary["official_test_count"] = len(test_pairs)
        summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    overlay_dir = out / "test_overlays"
    overlay_dir.mkdir(exist_ok=True)
    model.eval()
    with torch.no_grad():
        dataset_for_vis = LesionDataset(test_pairs, size)
        for i, (image_path, _) in enumerate(test_pairs[:args.overlay_count]):
            image, _ = dataset_for_vis[i]
            probability = torch.sigmoid(model(image[None].to(device)))[0, 0].cpu().numpy()
            save_overlay(image_path, (probability >= threshold).astype("uint8"),
                         overlay_dir / f"{image_path.stem}_overlay.png")
    print(json.dumps({"test_metrics": metrics, "output": str(out.resolve())}, indent=2))


if __name__ == "__main__":
    main()
