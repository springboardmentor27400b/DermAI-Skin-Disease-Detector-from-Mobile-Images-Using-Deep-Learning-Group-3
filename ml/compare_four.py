"""Compare the saved 41-class candidate checkpoints using validation-only selection."""
import argparse
import csv
import json
from pathlib import Path

EXPECTED = ("resnet50", "efficientnet_b0", "densenet121", "mobilenet_v2", "convnext_tiny")


def validation_macro_f1(data):
    validation = data.get("best_validation") or data.get("validation") or {}
    value = validation.get("macro_f1")
    if value is None:
        value = (data.get("training") or {}).get("best_val_macro_f1")
    if value is None:
        value = (data.get("checkpoint_selection") or {}).get("value")
    if value is None:
        history = data.get("history") or []
        values = [row.get("val_macro_f1") for row in history if row.get("val_macro_f1") is not None]
        value = max(values) if values else None
    if value is None:
        raise ValueError(f"Missing validation macro-F1 for {data.get('arch')}; refusing to rank by test results")
    return float(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="deliverables/model_training/runs")
    parser.add_argument("--out", default="deliverables/model_training/comparison")
    args = parser.parse_args()
    root, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, runs = [], []
    for model in EXPECTED:
        path = root / model / f"{model}.metrics.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing actual training result: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        test = data["test"]
        rows.append({"Model": model, "Validation Macro-F1": validation_macro_f1(data),
                     "Accuracy": test["accuracy"], "Precision Macro": test["macro_precision"],
                     "Precision Weighted": test["weighted_precision"], "Recall Macro": test["macro_recall"],
                     "Recall Weighted": test["weighted_recall"], "F1 Macro": test["macro_f1"],
                     "F1 Weighted": test["weighted_f1"], "Specificity Macro": sum(v["specificity"] for v in test["per_class"].values()) / len(test["per_class"]),
                     "AUC OVR Macro": test.get("macro_auc_ovr"), "Training Seconds": data["training"]["duration_seconds"],
                     "Inference ms/image": data["training"]["test_forward_ms_per_image"]})
        runs.append(data)
    # Comparable results must share the exact dataset metadata, splits and software/device.
    ref = runs[0]["config"]
    for data in runs[1:]:
        cfg = data["config"]
        for key in ("dataset_metadata_sha256", "split_sha256", "split_rows", "device", "software"):
            if cfg.get(key) != ref.get(key):
                raise ValueError(f"Runs differ in {key}; refusing to compare them")
        if data.get("classes") != runs[0].get("classes"):
            raise ValueError("Runs use different output labels; refusing to rank them together")
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    try:
        import pandas as pd
        pd.DataFrame(rows).to_excel(out / "comparison.xlsx", index=False)
    except ImportError as exc:
        raise RuntimeError("Install openpyxl to write the requested Excel workbook") from exc
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = ["Validation Macro-F1", "Accuracy", "Precision Macro", "Recall Macro", "F1 Macro", "Training Seconds", "Inference ms/image"]
    frame = __import__("pandas").DataFrame(rows).set_index("Model")
    axes = frame[metrics].plot(kind="bar", subplots=True, layout=(2, 4), figsize=(16, 8), legend=False, rot=18)
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.2)
    plt.tight_layout(); plt.savefig(out / "comparison.png", dpi=160); plt.close("all")
    winner = max(rows, key=lambda row: row["Validation Macro-F1"])
    test_leader = max(rows, key=lambda row: row["F1 Macro"])
    report = [
        "# DermAI model comparison",
        "",
        f"Best available candidate by shared validation macro-F1: **{winner['Model']}** "
        f"(validation macro-F1 {winner['Validation Macro-F1']:.4f}; "
        f"held-out test macro-F1 {winner['F1 Macro']:.4f}).",
        f"The highest held-out test macro-F1 was {test_leader['Model']} ({test_leader['F1 Macro']:.4f}); "
        "test scores are descriptive and did not select the candidate.",
        "The saved runs share dataset, split, software, and class fingerprints, but some training settings differ. "
        "This ranks trained model configurations and does not isolate architecture effects.",
        "Review per-class support and metrics; these results are not clinical validation or a diagnosis.",
        "",
        "See comparison.csv, comparison.xlsx, comparison.png, and each run directory for reports, confusion matrices, ROC/PR plots, and learning curves.",
    ]
    (out / "final_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote actual five-model comparison to {out}")


if __name__ == "__main__":
    main()
