"""Compare saved test reports; choose a model using validation macro-F1 only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def rank_evaluations(evaluations: list[dict]) -> dict:
    if not evaluations:
        raise ValueError("Provide at least one completed evaluation report")
    rows = []
    test_manifests = {evaluation.get("test_manifest_sha256") for evaluation in evaluations}
    if len(test_manifests) != 1 or None in test_manifests:
        raise ValueError("All model evaluations must use the same recorded held-out test manifest")
    for evaluation in evaluations:
        validation_f1 = evaluation.get("best_validation_macro_f1")
        if validation_f1 is None:
            raise ValueError("Each evaluation report must include validation macro-F1 from its checkpoint")
        rows.append(
            {
                "architecture": evaluation["architecture"],
                "model_version": evaluation.get("model_version", evaluation["architecture"]),
                "validation_macro_f1": float(validation_f1),
                "validation_loss": float(evaluation.get("best_validation_loss", float("inf"))),
                "test_accuracy": float(evaluation["accuracy"]),
                "test_macro_f1": float(evaluation["macro_f1"]),
                "test_weighted_f1": float(evaluation["weighted_f1"]),
                "test_rows": int(evaluation["test_rows"]),
            }
        )
    rows.sort(key=lambda row: (-row["validation_macro_f1"], row["validation_loss"], row["architecture"]))
    return {
        "selection_criterion": "Highest validation macro-F1; ties broken by lower validation loss. Test metrics are reported once for the untouched shared test split and do not select the model.",
        "selected_model": rows[0]["architecture"],
        "models": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluations", nargs="+", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("backend/models/comparison"))
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.evaluations]
    result = rank_evaluations(reports)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "model_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame(result["models"]).to_csv(args.output / "model_comparison.csv", index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
