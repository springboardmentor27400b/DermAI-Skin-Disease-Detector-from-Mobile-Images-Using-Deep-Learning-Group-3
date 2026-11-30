"""Compare MobileNetV3 Large and EfficientNet-B0 after independent validation selection."""
import argparse
import csv
import json
from pathlib import Path


DIFFERENT_BY_ARCH_ONLY = {"arch", "out", "run_name", "config"}


def load_run(path):
    path = Path(path)
    files = sorted(path.glob("*.metrics.json"))
    if len(files) != 1:
        raise ValueError(f"Expected one model metrics file in {path}, found {len(files)}")
    data = json.loads(files[0].read_text(encoding="utf-8-sig"))
    if not data.get("test") or not data.get("best_validation") or not data.get("config"):
        raise ValueError(f"Incomplete metrics/config in {files[0]}")
    if not (path / "classification_report.csv").is_file() or not (path / f"{data['arch']}.confusion.png").is_file():
        raise ValueError(f"Missing classification report or test confusion matrix in {path}")
    return path, data


def verify_comparable(a, b):
    ca, cb = a["config"], b["config"]
    for key in ("dataset_metadata_sha256", "split_sha256", "split_rows", "device", "python", "software"):
        if ca.get(key) != cb.get(key):
            raise ValueError(f"Model runs differ in {key}; they are not a controlled architecture comparison")
    sa, sb = ca["settings"], cb["settings"]
    keys = (set(sa) | set(sb)) - DIFFERENT_BY_ARCH_ONLY
    changed = {key: (sa.get(key), sb.get(key)) for key in sorted(keys) if sa.get(key) != sb.get(key)}
    if changed:
        raise ValueError(f"Runs differ in conditions besides architecture: {changed}")
    if a["classes"] != b["classes"]:
        raise ValueError("Model output class vocabularies or order differ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mobilenet", required=True)
    ap.add_argument("--efficientnet", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = [load_run(args.mobilenet), load_run(args.efficientnet)]
    verify_comparable(runs[0][1], runs[1][1])
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    rows = []
    per_class = []
    for _, data in runs:
        test = data["test"]
        val = data["best_validation"]
        rows.append({"architecture": data["arch"], "best_epoch": data["training"]["best_epoch"],
                     "val_macro_f1": val["macro_f1"], "test_accuracy": test["accuracy"],
                     "test_macro_precision": test["macro_precision"], "test_macro_recall": test["macro_recall"],
                     "test_macro_f1": test["macro_f1"], "test_balanced_accuracy": test["balanced_accuracy"],
                     "test_mcc": test["mcc"], "duration_seconds": data["training"]["duration_seconds"],
                     "test_forward_ms_per_image": data["training"]["test_forward_ms_per_image"],
                     "peak_gpu_memory_bytes": data["training"]["peak_gpu_memory_bytes"]})
        for name, stats in test["per_class"].items():
            per_class.append({"architecture": data["arch"], "class": name, "support": stats["support"],
                              "precision": stats["precision"], "recall_sensitivity": stats["recall_sensitivity"],
                              "f1": stats["f1"]})
    with (out / "model_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with (out / "per_class_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(per_class[0]))
        writer.writeheader(); writer.writerows(per_class)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, max(5, 0.30 * len(runs[0][1]["classes"]))))
    for i, (_, data) in enumerate(runs):
        cm = data["test"]["confusion_matrix"]
        ax = fig.add_subplot(1, 2, i + 1)
        ax.imshow(cm, cmap="Blues")
        ax.set_title(data["arch"])
        classes = data["classes"]
        step = max(1, len(classes) // 20)
        ticks = list(range(0, len(classes), step))
        ax.set_xticks(ticks, [classes[j] for j in ticks], rotation=90, fontsize=6)
        ax.set_yticks(ticks, [classes[j] for j in ticks], fontsize=6)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.set_size_inches(13, max(5, 0.30 * len(runs[0][1]["classes"])))
    fig.tight_layout(); fig.savefig(out / "test_confusion_comparison.png", dpi=180); plt.close(fig)

    by_f1 = sorted(rows, key=lambda row: row["val_macro_f1"], reverse=True)
    winner, runner_up = by_f1
    delta = winner["test_macro_f1"] - runner_up["test_macro_f1"]
    lines = ["# Controlled model comparison", "",
             "Both checkpoints were selected on validation macro-F1. The architecture comparison and provisional ranking use validation only; test metrics are reported descriptively after selection. "
             "The test set was shared, and model configuration checks passed; architecture was the only planned difference.", "",
             "| Model | Best epoch | Validation macro-F1 | Test accuracy | Test macro precision | Test macro recall | Test macro-F1 | Test balanced accuracy | Test MCC | Forward ms/image | Duration (s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['architecture']} | {row['best_epoch']} | {row['val_macro_f1']:.4f} | {row['test_accuracy']:.4f} | "
                     f"{row['test_macro_precision']:.4f} | {row['test_macro_recall']:.4f} | {row['test_macro_f1']:.4f} | "
                     f"{row['test_balanced_accuracy']:.4f} | {row['test_mcc']:.4f} | {row['test_forward_ms_per_image']:.3f} | {row['duration_seconds']:.1f} |")
    lines += ["", "## Interpretation", "",
              f"{winner['architecture']} has the higher validation macro-F1 by {delta:.4f} "
              f"({winner['val_macro_f1']:.4f} vs. {runner_up['val_macro_f1']:.4f}). "
              f"On the held-out test set, their macro-F1 values are {winner['test_macro_f1']:.4f} and {runner_up['test_macro_f1']:.4f}, respectively; these test values are descriptive and did not select the provisional winner. "
              "Review per-class precision/recall/F1 and the confusion matrices: rare subclasses have small support. "
              "This single split is preliminary and does not establish clinical reliability or broad generalization.", "",
              "See `per_class_comparison.csv` and `test_confusion_comparison.png` for class-level errors. Both individual run folders include their own history plots, reports and confusion matrices.", ""]
    (out / "model_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote held-out comparison to", out)


if __name__ == "__main__":
    main()
