"""Evaluate an already selected checkpoint when a training run is interrupted after saving it."""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.ml.archs import build
import dataset as data_module
from dataset import SkinDataset, split, load_metadata
from evaluate import compute, plot_confusion
from train import MEAN, STD, logits_of, timed_logits_of, save_curve_plots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run = Path(args.run)
    checkpoint_path = run / f"{args.arch}.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    size = int(args.size or checkpoint.get("input_size", checkpoint.get("size", 224)))
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    metadata = load_metadata(args.data, validate_images=False)
    train_df, val_df, test_df = split(metadata, seed=42)
    evaluation_transform = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
                                      T.ToTensor(), T.Normalize(MEAN, STD)])
    workers = 0
    val_loader = DataLoader(SkinDataset(val_df, evaluation_transform), args.batch_size, num_workers=workers)
    test_loader = DataLoader(SkinDataset(test_df, evaluation_transform), args.batch_size, num_workers=workers)
    model, _ = build(args.arch, len(checkpoint["classes"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(dev).eval()
    logits, labels, latency = timed_logits_of(model, test_loader, dev)
    temperature = float(checkpoint.get("temperature", 1.0))
    val_logits, val_labels = logits_of(model, val_loader, dev)
    validation_probabilities = torch.softmax(val_logits / temperature, dim=1).numpy()
    validation = compute(val_labels.numpy(), validation_probabilities, checkpoint["classes"])
    probabilities = torch.softmax(logits / temperature, dim=1).numpy()
    classes = checkpoint["classes"]
    test = compute(labels.numpy(), probabilities, classes)
    per_dataset = {}
    dataset_names = test_df["dataset"].to_numpy()
    for name in sorted(test_df["dataset"].unique()):
        mask = dataset_names == name
        per_dataset[name] = compute(labels.numpy()[mask], probabilities[mask], classes)
    plot_confusion(test["confusion_matrix"], classes, run / f"{args.arch}.confusion.png")
    save_curve_plots(labels.numpy(), probabilities, classes, run)
    report_columns = ["class", "support", "precision", "recall_sensitivity", "f1", "specificity", "auc_ovr"]
    with (run / "classification_report.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=report_columns); writer.writeheader()
        for name, metrics in test["per_class"].items():
            writer.writerow({"class": name, **{key: metrics.get(key) for key in report_columns[1:]}})
    try:
        import importlib.metadata as package_meta
        software = {name: package_meta.version(name) for name in ("torch", "torchvision", "numpy", "pandas", "scikit-learn")}
    except Exception:
        software = {"python": platform.python_version(), "torch": torch.__version__}
    settings = {"data": str(args.data), "arch": args.arch, "epochs": 3, "bs": 32, "lr": 0.001,
                "finetune_lr": 0.0001, "freeze_epochs": 1, "min_lr": 0.000001, "size": size,
                "samples_per_epoch": 3000, "loss": "weighted_ce", "sampler": True, "patience": 3,
                "seed": 42, "out": str(run), "run_name": args.arch, "skip_image_validation": True}
    config = {"settings": settings, "device": dev, "python": platform.python_version(), "software": software,
              "dataset_metadata_sha256": __import__("train").metadata_fingerprint(metadata),
              "split_sha256": {"train": __import__("train").split_fingerprint(train_df),
                               "validation": __import__("train").split_fingerprint(val_df),
                               "test": __import__("train").split_fingerprint(test_df)},
              "split_rows": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)}}
    selection_value = float(checkpoint.get("selection_value", validation["macro_f1"]))
    training = {"best_epoch": checkpoint.get("best_epoch"), "best_val_macro_f1": selection_value,
                "selection_metric": checkpoint.get("selection_metric", "val_macro_f1"), "duration_seconds": None,
                "test_forward_seconds_per_image": latency, "test_forward_ms_per_image": latency * 1000,
                "inference_timing_scope": "model forward only; excludes decode, transforms, and transfer; device synchronized"}
    metrics = {"arch": args.arch, "run_name": args.arch, "config": config, "training": training,
               "classes": classes, "temperature": temperature, "best_validation": validation,
               "test": test, "test_by_dataset": per_dataset,
               "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)}}
    (run / f"{args.arch}.metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"arch": args.arch, "test_macro_f1": test["macro_f1"], "test_accuracy": test["accuracy"]}))


if __name__ == "__main__":
    main()
