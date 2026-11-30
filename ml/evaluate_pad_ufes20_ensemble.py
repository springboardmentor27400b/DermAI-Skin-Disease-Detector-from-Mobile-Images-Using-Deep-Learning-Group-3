"""Evaluate a fixed soft-voting ensemble on PAD-UFES-20 validation/test splits.

The evaluator selects each backbone's checkpoint by validation macro-F1, then
selects an equal-weight member subset using validation macro-F1. No threshold or
weight is tuned on the held-out test partition.
Run from the project root with ``.ml-venv/Scripts/python.exe
ml/evaluate_pad_ufes20_ensemble.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader

from backend.app.ml.archs import build
from ml.training.train_pad_ufes20 import (CLASSES, LesionImages, load_frame, patient_split)

EXPECTED_ARCHITECTURES = {"resnet50", "densenet121", "efficientnet_b0", "mobilenet_v3_large",
                          "convnext_tiny", "resnet50_multiscale_fusion", "vit_b_16", "swin_t", "vit_tiny"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/PAD-UFES-20")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "backend/models")
    parser.add_argument("--out", type=Path, default=ROOT / "deliverables/pad_ufes20_ensemble")
    parser.add_argument("--members", nargs="+", default=None,
                        help="Optional checkpoint stems; must select the validation-best checkpoint for each architecture")
    parser.add_argument("--require-members", nargs="+", default=[], metavar="CHECKPOINT_STEM",
                        help="Require these checkpoints to be included in the validation-selected ensemble subset")
    parser.add_argument("--temperature-scale", action="store_true",
                        help="Fit one scalar temperature on selected ensemble probabilities using validation only")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=min(4, torch.get_num_threads()))
    return parser.parse_args()


def load_members(model_dir: Path, names: list[str], device):
    members = []
    cohort = None
    sizes = set()
    selected_architectures = set()
    candidates = {}
    selected_size_group = None
    excluded_size_candidates = []
    for metrics_path in model_dir.glob("*.metrics.json"):
        candidate_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        candidate_config = candidate_metrics.get("config") or {}
        candidate_arch = candidate_metrics.get("arch")
        candidate_score = float((candidate_metrics.get("best_validation") or {}).get("macro_f1", -1.0))
        candidate_cohort = (candidate_config.get("dataset_metadata_sha256"),
                            candidate_config.get("split_sha256"),
                            tuple(candidate_metrics.get("classes", [])))
        if candidate_arch in EXPECTED_ARCHITECTURES and candidate_cohort[0] and candidate_cohort[1]:
            candidate_name = metrics_path.stem.replace(".metrics", "")
            checkpoint_path = model_dir / f"{candidate_name}.pt"
            if not checkpoint_path.is_file():
                continue
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            candidate_size = int(checkpoint.get("input_size", checkpoint.get("size", 224)))
            previous = candidates.get(candidate_arch)
            if previous is None or candidate_score > previous[0]:
                candidates[candidate_arch] = (candidate_score, candidate_name, candidate_size)
    selected = {value[1] for value in candidates.values()}
    if names is None:
        groups = {}
        for arch, (score, name, size) in candidates.items():
            count, total_score = groups.get(size, (0, 0.0))
            groups[size] = (count + 1, total_score + score)
        if groups:
            selected_size_group = max(groups, key=lambda size: (groups[size][0], groups[size][1]))
        names = [candidates[arch][1] for arch in sorted(EXPECTED_ARCHITECTURES)
                 if arch in candidates and candidates[arch][2] == selected_size_group]
        excluded_size_candidates = [
            {"architecture": arch, "checkpoint": name, "input_size": size}
            for arch, (_, name, size) in sorted(candidates.items()) if size != selected_size_group
        ]
    elif not set(names).issubset(selected):
        raise ValueError("Each requested member must be the validation-best checkpoint for its architecture")
    for name in names:
        checkpoint_path = model_dir / f"{name}.pt"
        metrics_path = model_dir / f"{name}.metrics.json"
        if not checkpoint_path.is_file() or not metrics_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint or metrics for ensemble member {name!r}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = metrics.get("config") or {}
        current_cohort = (config.get("dataset_metadata_sha256"), config.get("split_sha256"),
                          tuple(metrics.get("classes", [])))
        if not all(current_cohort[:2]) or current_cohort[2] != tuple(CLASSES):
            raise ValueError(f"{name} has missing or incompatible PAD-UFES-20 cohort metadata")
        if cohort is None:
            cohort = current_cohort
        elif current_cohort != cohort:
            raise ValueError("Ensemble members must use identical dataset metadata, split, and class order")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        classes = list(checkpoint.get("classes", []))
        if classes != CLASSES:
            raise ValueError(f"{name} checkpoint class order does not match {CLASSES}")
        arch = checkpoint.get("arch")
        if arch in selected_architectures:
            raise ValueError(f"Only one checkpoint per architecture is allowed; duplicate {arch}")
        selected_architectures.add(arch)
        model, _ = build(arch, len(CLASSES), pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()
        temperature = float(checkpoint.get("temperature", 1.0))
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"{name} has an invalid temperature")
        sizes.add(int(checkpoint.get("input_size", checkpoint.get("size", 224))))
        members.append({"name": name, "path": checkpoint_path, "model": model,
                        "temperature": temperature, "validation_macro_f1": float(
                            (metrics.get("best_validation") or {}).get("macro_f1", 0.0))})
    if len(members) < 2:
        raise ValueError("An ensemble requires at least two compatible checkpoints")
    if len(sizes) != 1:
        raise ValueError(f"An ensemble requires one shared input size, found {sorted(sizes)}")
    return members, cohort, sizes.pop(), excluded_size_candidates


def probabilities(member, loader, device):
    batches = []
    with torch.inference_mode():
        for images, _ in loader:
            logits = member["model"](images.to(device)) / member["temperature"]
            batches.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(batches, axis=0)


def apply_temperature(probs, temperature):
    """Rescale class probabilities by a positive scalar temperature."""
    logits = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0))
    logits /= float(temperature)
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(probs, y_true):
    """Fit scalar temperature by validation negative log likelihood."""
    y_true = np.asarray(y_true, dtype=np.int64)
    log_probs = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0))

    def nll(log_temperature):
        scaled = log_probs / np.exp(log_temperature)
        scaled -= scaled.max(axis=1, keepdims=True)
        log_normalizer = np.log(np.exp(scaled).sum(axis=1))
        return float(np.mean(log_normalizer - scaled[np.arange(len(y_true)), y_true]))

    result = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded",
                             options={"xatol": 1e-5, "maxiter": 200})
    return float(np.exp(result.x))


def top_label_ece(y_true, probs, bins=15):
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y_true
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        included = ((confidence >= edges[i]) & (confidence < edges[i + 1])
                    if i < bins - 1 else (confidence >= edges[i]) & (confidence <= edges[i + 1]))
        if included.any():
            ece += float(included.mean()) * abs(float(correct[included].mean()) - float(confidence[included].mean()))
    return ece


def evaluate(y_true, probs):
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = probs.argmax(axis=1)
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    report = classification_report(y_true, y_pred, labels=range(len(CLASSES)),
                                   target_names=CLASSES, output_dict=True, zero_division=0)
    per_class = []
    for index, name in enumerate(CLASSES):
        tp = int(matrix[index, index])
        fn = int(matrix[index, :].sum() - tp)
        fp = int(matrix[:, index].sum() - tp)
        tn = int(matrix.sum() - tp - fn - fp)
        item = report[name]
        auc = float(roc_auc_score((y_true == index).astype(int), probs[:, index]))
        per_class.append({"class": name, "precision": float(item["precision"]),
                          "recall_sensitivity": float(item["recall"]),
                          "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
                          "f1": float(item["f1-score"]), "support": int(item["support"]),
                          "roc_auc_ovr": auc, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
                          "confusion_matrix_ovr": [[tn, fp], [fn, tp]]})
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=range(len(CLASSES)), average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_macro_sensitivity": float(recall_score(y_true, y_pred, labels=range(len(CLASSES)), average="macro", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(report["macro avg"]["f1-score"]),
        "f1_weighted": float(report["weighted avg"]["f1-score"]),
        "specificity_macro": float(np.mean([row["specificity"] for row in per_class])),
        "roc_auc_macro_ovr": float(roc_auc_score(y_true, probs, labels=range(len(CLASSES)), multi_class="ovr", average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "matthews_correlation_coefficient": float(matthews_corrcoef(y_true, y_pred)),
        "negative_log_likelihood": float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)).mean()),
        "multiclass_brier_score": float(np.mean(np.sum((probs - np.eye(len(CLASSES))[y_true]) ** 2, axis=1))),
        "top_label_ece_15_bins": top_label_ece(y_true, probs),
        "classification_report": report,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def save_confusion_matrix(path: Path, matrix, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ConfusionMatrixDisplay(np.asarray(matrix), display_labels=CLASSES).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=35)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_predictions(path: Path, frame: pd.DataFrame, y_true, probs):
    result = frame[["img_id", "patient_id", "diagnostic"]].copy()
    result["true_label"] = [CLASSES[i] for i in y_true]
    result["predicted_label"] = [CLASSES[i] for i in probs.argmax(axis=1)]
    for index, name in enumerate(CLASSES):
        result[f"prob_{name}"] = probs[:, index]
    result.to_csv(path, index=False)


def main():
    args = parse_args()
    if args.batch_size < 1 or args.threads < 1:
        raise ValueError("batch size and threads must be positive")
    args.model_dir, args.out = args.model_dir.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frame, metadata_hash = load_frame(args.data)
    parts = patient_split(frame, 42)
    split_frame = pd.concat([part.assign(split=name) for name, part in parts.items()], ignore_index=True)
    split_hash = hashlib.sha256(split_frame.sort_values("img_id")[
        ["img_id", "patient_id", "diagnostic", "split"]].to_csv(index=False).encode()).hexdigest()
    members, cohort, image_size, excluded_size_candidates = load_members(args.model_dir, args.members, device)
    member_names = [member["name"] for member in members]
    required_members = set(args.require_members)
    missing_required = required_members - set(member_names)
    if missing_required:
        raise ValueError(f"Required ensemble member(s) are not selected validation-best checkpoints: {sorted(missing_required)}")
    if metadata_hash != cohort[0] or split_hash != cohort[1]:
        raise ValueError("The current PAD-UFES-20 files or patient split differ from the checkpoints")

    split_probs = {split: {} for split in ("validation", "test")}
    split_labels = {}
    for split in ("validation", "test"):
        dataset = LesionImages(parts[split], image_size, augment=False)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        split_labels[split] = dataset.labels
        for member in members:
            print(f"Evaluating {member['name']} on {split} ({len(dataset)} images)", flush=True)
            split_probs[split][member["name"]] = probabilities(member, loader, device)

    calibration = {}
    confidence_temperature = 1.0

    model_results = {}
    rows = []
    for name, member in zip(member_names, members):
        result = {split: evaluate(split_labels[split], split_probs[split][name])
                  for split in ("validation", "test")}
        model_results[name] = result
        rows.append({"model": name, "validation_macro_f1": result["validation"]["f1_macro"],
                     "validation_accuracy": result["validation"]["accuracy"],
                     "validation_roc_auc": result["validation"]["roc_auc_macro_ovr"],
                     "validation_nll": result["validation"]["negative_log_likelihood"],
                     "validation_brier": result["validation"]["multiclass_brier_score"],
                     "validation_ece": result["validation"]["top_label_ece_15_bins"],
                     "test_accuracy": result["test"]["accuracy"],
                     "test_balanced_accuracy": result["test"]["balanced_accuracy"],
                     "test_macro_f1": result["test"]["f1_macro"],
                     "test_roc_auc": result["test"]["roc_auc_macro_ovr"],
                     "test_nll": result["test"]["negative_log_likelihood"],
                     "test_brier": result["test"]["multiclass_brier_score"],
                     "test_ece": result["test"]["top_label_ece_15_bins"],
                     "test_mcc": result["test"]["matthews_correlation_coefficient"]})
    all_weights = {name: 1.0 / len(member_names) for name in member_names}
    all_member_probs = {split: sum(split_probs[split][name] * all_weights[name] for name in member_names)
                        for split in ("validation", "test")}
    all_member_metrics = {split: evaluate(split_labels[split], all_member_probs[split])
                          for split in ("validation", "test")}
    rows.append({"model": "soft_voting_all_members", "validation_macro_f1": all_member_metrics["validation"]["f1_macro"],
                 "validation_accuracy": all_member_metrics["validation"]["accuracy"],
                 "validation_roc_auc": all_member_metrics["validation"]["roc_auc_macro_ovr"],
                 "validation_nll": all_member_metrics["validation"]["negative_log_likelihood"],
                 "validation_brier": all_member_metrics["validation"]["multiclass_brier_score"],
                 "validation_ece": all_member_metrics["validation"]["top_label_ece_15_bins"],
                 "test_accuracy": all_member_metrics["test"]["accuracy"],
                 "test_balanced_accuracy": all_member_metrics["test"]["balanced_accuracy"],
                 "test_macro_f1": all_member_metrics["test"]["f1_macro"],
                 "test_roc_auc": all_member_metrics["test"]["roc_auc_macro_ovr"],
                 "test_nll": all_member_metrics["test"]["negative_log_likelihood"],
                 "test_brier": all_member_metrics["test"]["multiclass_brier_score"],
                 "test_ece": all_member_metrics["test"]["top_label_ece_15_bins"],
                 "test_mcc": all_member_metrics["test"]["matthews_correlation_coefficient"]})

    # Select an equal-weight subset using validation macro-F1 only. The test
    # split is never used to choose members, weights, or a decision threshold.
    candidates = []
    for count in range(2, len(member_names) + 1):
        for subset in itertools.combinations(member_names, count):
            if not required_members.issubset(subset):
                continue
            candidate_probs = np.mean([split_probs["validation"][name] for name in subset], axis=0)
            candidate_metrics = evaluate(split_labels["validation"], candidate_probs)
            candidates.append((candidate_metrics["f1_macro"], candidate_metrics["accuracy"], -count,
                               subset, candidate_probs))
    if not candidates:
        raise ValueError("No ensemble subset satisfies the requested required members")
    _, _, _, selected_names, selected_validation_probs = max(candidates, key=lambda row: row[:3])
    selected_weights = {name: 1.0 / len(selected_names) for name in selected_names}
    ensemble_probs = {
        "validation": selected_validation_probs,
        "test": np.mean([split_probs["test"][name] for name in selected_names], axis=0),
    }
    uncalibrated_ensemble_metrics = {split: evaluate(split_labels[split], ensemble_probs[split])
                                     for split in ("validation", "test")}
    if args.temperature_scale:
        # Fit a single temperature on the validation-selected ensemble. Unlike
        # per-member scaling, this preserves every ensemble top-label decision.
        confidence_temperature = fit_temperature(ensemble_probs["validation"],
                                                 split_labels["validation"])
        ensemble_probs = {split: apply_temperature(probs, confidence_temperature)
                          for split, probs in ensemble_probs.items()}
    ensemble_metrics = {split: evaluate(split_labels[split], ensemble_probs[split])
                        for split in ("validation", "test")}
    if args.temperature_scale:
        calibration["selected_ensemble"] = {
            "members": list(selected_names),
            "temperature": confidence_temperature,
            "fit_split": "validation", "objective": "negative_log_likelihood",
            "before": {split: {key: uncalibrated_ensemble_metrics[split][key] for key in
                                ("negative_log_likelihood", "multiclass_brier_score", "top_label_ece_15_bins")}
                       for split in ("validation", "test")},
            "after": {split: {key: ensemble_metrics[split][key] for key in
                               ("negative_log_likelihood", "multiclass_brier_score", "top_label_ece_15_bins")}
                      for split in ("validation", "test")},
        }
    rows.append({"model": "validation_selected_ensemble", "validation_macro_f1": ensemble_metrics["validation"]["f1_macro"],
                 "validation_accuracy": ensemble_metrics["validation"]["accuracy"],
                 "validation_roc_auc": ensemble_metrics["validation"]["roc_auc_macro_ovr"],
                 "validation_nll": ensemble_metrics["validation"]["negative_log_likelihood"],
                 "validation_brier": ensemble_metrics["validation"]["multiclass_brier_score"],
                 "validation_ece": ensemble_metrics["validation"]["top_label_ece_15_bins"],
                 "test_accuracy": ensemble_metrics["test"]["accuracy"],
                 "test_balanced_accuracy": ensemble_metrics["test"]["balanced_accuracy"],
                 "test_macro_f1": ensemble_metrics["test"]["f1_macro"],
                 "test_roc_auc": ensemble_metrics["test"]["roc_auc_macro_ovr"],
                 "test_nll": ensemble_metrics["test"]["negative_log_likelihood"],
                 "test_brier": ensemble_metrics["test"]["multiclass_brier_score"],
                 "test_ece": ensemble_metrics["test"]["top_label_ece_15_bins"],
                 "test_mcc": ensemble_metrics["test"]["matthews_correlation_coefficient"]})

    for split in ("validation", "test"):
        split_dir = args.out / split
        split_dir.mkdir(exist_ok=True)
        metrics = ensemble_metrics[split]
        (split_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        pd.DataFrame(metrics["per_class"]).to_csv(split_dir / "per_class_metrics.csv", index=False)
        class_matrix_rows = []
        for values in metrics["per_class"]:
            label = values["class"]
            tn, fp = values["confusion_matrix_ovr"][0]
            fn, tp = values["confusion_matrix_ovr"][1]
            for actual_name, predicted_name, count in (
                (f"not {label}", f"not {label}", tn), (f"not {label}", label, fp),
                (label, f"not {label}", fn), (label, label, tp),
            ):
                class_matrix_rows.append({"class": label, "actual": actual_name,
                                          "predicted": predicted_name, "count": count})
        pd.DataFrame(class_matrix_rows).to_csv(split_dir / "class_confusion_matrices.csv", index=False)
        pd.DataFrame(metrics["confusion_matrix"], index=CLASSES, columns=CLASSES).rename_axis(
            "actual\\predicted").to_csv(split_dir / "confusion_matrix.csv")
        save_predictions(split_dir / "predictions.csv", parts[split], split_labels[split], ensemble_probs[split])
        save_confusion_matrix(split_dir / "confusion_matrix.png", metrics["confusion_matrix"],
                              f"PAD-UFES-20 ensemble — {split} split")
    comparison = pd.DataFrame(rows).sort_values("validation_macro_f1", ascending=False)
    comparison.to_csv(args.out / "comparison.csv", index=False)

    selection_policy = ("Validation-best checkpoint per architecture; validation macro-F1 selects an equal-weight subset; "
                        "test is reporting-only")
    if required_members:
        selection_policy += f"; required members: {', '.join(sorted(required_members))}"
    report = {
        "dataset": "PAD-UFES-20", "classes": CLASSES,
        "cohort": {"dataset_metadata_sha256": metadata_hash, "split_sha256": split_hash,
                   "split_rows": {name: len(part) for name, part in parts.items()}},
        "selection_policy": selection_policy,
        "input_size_filter": {"ensemble_input_size": image_size,
                              "excluded_candidates": excluded_size_candidates},
        "confidence_calibration": {
            "method": "ensemble scalar temperature scaling" if args.temperature_scale else "none",
            "ensemble_temperature": confidence_temperature if args.temperature_scale else None,
            "fit_split": "validation" if args.temperature_scale else None,
            "ensemble": calibration.get("selected_ensemble"),
            "metrics": "negative log likelihood, multiclass Brier score, and top-label ECE (15 equal-width bins)",
        },
        "ensemble": {"method": "mean of member softmax probabilities",
                     "weights": selected_weights, "members": list(selected_names),
                     "input_size": image_size, "best_validation": {
                         "macro_f1": ensemble_metrics["validation"]["f1_macro"]},
                     "validation": ensemble_metrics["validation"], "test": ensemble_metrics["test"]},
        "all_architecture_ensemble": {"weights": all_weights, "members": member_names,
                                      "validation": all_member_metrics["validation"],
                                      "test": all_member_metrics["test"]},
        "individual_models": model_results,
        "metrics_note": "These PAD-UFES-20 results are a small internal benchmark, not external validation or clinical diagnostic evidence.",
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    config = {
        "type": "soft_voting_ensemble",
        "version": "pad-ufes20-ensemble-calibrated-v2" if args.temperature_scale else "pad-ufes20-ensemble-v1",
        "arch": "soft_voting_ensemble", "dataset_version": "PAD-UFES-20 v1",
        "classes": CLASSES, "input_size": image_size,
        "confidence_temperature": confidence_temperature,
        "members": [{"path": f"{name}.pt", "weight": selected_weights[name],
                     "temperature": next(m["temperature"] for m in members if m["name"] == name)}
                    for name in selected_names],
        "config": {**report["cohort"], "classes": CLASSES, "dataset": "PAD-UFES-20"},
        "best_validation": report["ensemble"]["best_validation"],
        "validation": ensemble_metrics["validation"], "test": ensemble_metrics["test"],
        "selection_policy": report["selection_policy"],
        "confidence_calibration": report["confidence_calibration"],
        "metrics_note": report["metrics_note"],
    }
    (args.model_dir / "pad_ufes20_ensemble.ensemble.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8")
    lines = ["# PAD-UFES-20 classification evaluation", "",
             "The soft-voting ensemble averages probabilities from validation-best checkpoints, one per architecture. "
             "Validation macro-F1 selects an equal-weight subset; the held-out test split is reserved for final reporting.", "",
             "| Model | Validation accuracy | Validation macro-F1 | Validation ROC-AUC | Test accuracy | Test balanced accuracy | Test macro-F1 | Test ROC-AUC | Test MCC | Test NLL | Test Brier | Test ECE |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in comparison.to_dict(orient="records"):
        lines.append(f"| {row['model']} | {row['validation_accuracy']:.4f} | {row['validation_macro_f1']:.4f} | "
                     f"{row['validation_roc_auc']:.4f} | {row['test_accuracy']:.4f} | {row['test_balanced_accuracy']:.4f} | "
                     f"{row['test_macro_f1']:.4f} | {row['test_roc_auc']:.4f} | {row['test_mcc']:.4f} | "
                     f"{row['test_nll']:.4f} | {row['test_brier']:.4f} | {row['test_ece']:.4f} |")
    if args.temperature_scale:
        before = calibration["selected_ensemble"]["before"]["validation"]
        after = calibration["selected_ensemble"]["after"]["validation"]
        calibration_line = (f"Validation ensemble NLL: {before['negative_log_likelihood']:.4f} → "
                            f"{after['negative_log_likelihood']:.4f}; ECE: "
                            f"{before['top_label_ece_15_bins']:.4f} → {after['top_label_ece_15_bins']:.4f}.")
    else:
        calibration_line = "Confidence probabilities are uncalibrated; use --temperature-scale to fit temperatures on validation only."
    lines.extend(["", f"Selected ensemble members (equal weights): {', '.join(selected_names)}.",
                  f"Required members: {', '.join(sorted(required_members)) or 'none'}.",
                  calibration_line,
                  f"Ensemble validation metrics: `{args.out / 'validation' / 'metrics.json'}`.",
                  f"Held-out test metrics: `{args.out / 'test' / 'metrics.json'}`.", "",
                  "PAD-UFES-20 has only 10 MEL examples in this test split. Metrics for rare classes are unstable. "
                  "This internal benchmark is not external validation and must not be interpreted as clinical performance.", ""])
    (args.out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"selected_members": list(selected_names),
                      "excluded_input_size_candidates": excluded_size_candidates,
                      "ensemble_validation": {key: ensemble_metrics["validation"][key] for key in
                                               ("accuracy", "balanced_accuracy", "f1_macro", "roc_auc_macro_ovr", "matthews_correlation_coefficient")},
                      "ensemble_test": {key: ensemble_metrics["test"][key] for key in
                                         ("accuracy", "balanced_accuracy", "f1_macro", "roc_auc_macro_ovr", "matthews_correlation_coefficient")},
                      "output": str(args.out), "model_config": str(args.model_dir / "pad_ufes20_ensemble.ensemble.json")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
