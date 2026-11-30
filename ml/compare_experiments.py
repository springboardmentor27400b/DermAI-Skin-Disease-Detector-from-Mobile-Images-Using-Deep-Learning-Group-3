"""Compare two controlled training runs using validation data only.

Usage:
  python ml/compare_experiments.py --run-a deliverables/model_training/runs/lr_3e-4 \
    --run-b deliverables/model_training/runs/lr_1e-4 --out deliverables/model_training/comparison
"""
import argparse
import csv
import json
from pathlib import Path


EXCLUDED_SETTINGS = {"lr", "out", "run_name", "config", "mlflow"}


def load_run(path):
    path = Path(path)
    candidates = sorted(path.glob("*.metrics.json"))
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one metrics JSON in {path}, found {len(candidates)}")
    metrics = json.loads(candidates[0].read_text(encoding="utf-8-sig"))
    config = metrics.get("config")
    if not config or not metrics.get("history") or "val_loss" not in metrics["history"][0]:
        raise ValueError(f"{path} is missing reproducibility config or per-epoch validation loss")
    if not (path / "training_history.png").is_file() or not (path / "history.csv").is_file():
        raise ValueError(f"{path} is missing the recorded training history outputs")
    return path, metrics


def assert_controlled(a, b):
    ca, cb = a["config"], b["config"]
    if ca.get("device") != cb.get("device") or ca.get("software") != cb.get("software"):
        raise ValueError("Runs used different devices or software versions")
    if ca["dataset_metadata_sha256"] != cb["dataset_metadata_sha256"]:
        raise ValueError("Runs used different dataset metadata; this is not a controlled comparison")
    if ca["split_sha256"] != cb["split_sha256"]:
        raise ValueError("Runs used different train/validation/test splits")
    sa, sb = ca["settings"], cb["settings"]
    keys = (set(sa) | set(sb)) - EXCLUDED_SETTINGS
    changed = {key: (sa.get(key), sb.get(key)) for key in sorted(keys) if sa.get(key) != sb.get(key)}
    if changed:
        raise ValueError(f"Runs differ in additional settings beyond learning rate: {changed}")
    if ca["settings"].get("lr") == cb["settings"].get("lr"):
        raise ValueError("Runs must use different learning rates")


def best_row(metrics):
    best_epoch = metrics["training"]["best_epoch"]
    return metrics["history"][best_epoch - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-a", required=True)
    ap.add_argument("--run-b", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_a, run_b = load_run(args.run_a), load_run(args.run_b)
    assert_controlled(run_a[1], run_b[1])
    runs = [run_a, run_b]
    summaries = []
    for path, data in runs:
        row = best_row(data)
        summaries.append({
            "run": data["run_name"], "learning_rate": data["config"]["settings"]["lr"],
            "best_epoch": data["training"]["best_epoch"], "epochs_ran": data["training"]["epochs_ran"],
            "best_val_macro_f1": row["val_macro_f1"], "val_balanced_accuracy": row["val_balanced_acc"],
            "train_loss_at_best": row["train_loss"], "val_loss_at_best": row["val_loss"],
            "stopped_early": data["training"]["stopped_early"],
        })
    summaries.sort(key=lambda row: row["learning_rate"], reverse=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(11, 4.2))
    for _, data in runs:
        hist = data["history"]
        epochs = [row["epoch"] for row in hist]
        name = data["run_name"]
        ax_loss.plot(epochs, [row["train_loss"] for row in hist], marker="o", label=f"{name} train")
        ax_loss.plot(epochs, [row["val_loss"] for row in hist], marker="o", linestyle="--", label=f"{name} validation")
        ax_f1.plot(epochs, [row["val_macro_f1"] for row in hist], marker="o", label=name)
    ax_loss.set(title="Loss by epoch", xlabel="Epoch", ylabel="Hierarchical loss")
    ax_loss.grid(alpha=0.25); ax_loss.legend(fontsize=8)
    ax_f1.set(title="Validation macro-F1", xlabel="Epoch", ylabel="Macro-F1", ylim=(0, 1))
    ax_f1.grid(alpha=0.25); ax_f1.legend()
    fig.tight_layout(); fig.savefig(out / "comparison.png", dpi=160); plt.close(fig)

    winner = max(summaries, key=lambda row: row["best_val_macro_f1"])
    runner_up = min(summaries, key=lambda row: row["best_val_macro_f1"])
    delta = winner["best_val_macro_f1"] - runner_up["best_val_macro_f1"]
    interpretation = (
        f"{winner['run']} had the higher best validation macro-F1 ({winner['best_val_macro_f1']:.4f}) "
        f"than {runner_up['run']} ({runner_up['best_val_macro_f1']:.4f}), a difference of {delta:.4f}. "
        "The controlled variable was learning rate; data metadata, patient splits, seed, model, loss, "
        "batch size, epoch cap, and other settings were checked for equality. This is one seed and one "
        "validation split, so the result is preliminary and does not establish a reliable generalization "
        "advantage. Test metrics were deliberately excluded from configuration selection."
    )
    lines = ["# Controlled training experiment", "", "| Run | Learning rate | Best epoch | Epochs run | Val macro-F1 | Val balanced accuracy | Train loss | Val loss | Early stopped |",
             "|---|---:|---:|---:|---:|---:|---:|---:|:---:|"]
    for row in summaries:
        lines.append(f"| {row['run']} | {row['learning_rate']:.1e} | {row['best_epoch']} | {row['epochs_ran']} | "
                     f"{row['best_val_macro_f1']:.4f} | {row['val_balanced_accuracy']:.4f} | "
                     f"{row['train_loss_at_best']:.4f} | {row['val_loss_at_best']:.4f} | {row['stopped_early']} |")
    lines += ["", "## Interpretation", "", interpretation, "", "See `comparison.png` for epoch-by-epoch curves.",
              "Check each run's `best_validation` per-class table for class-specific failures. The held-out test set is not used to choose between runs.", ""]
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print(interpretation)


if __name__ == "__main__":
    main()
