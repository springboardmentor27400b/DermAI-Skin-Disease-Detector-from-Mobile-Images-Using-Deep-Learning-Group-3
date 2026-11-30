"""Compare all trained models and (optionally) register them with a running DermAI API.

  python ml/compare.py --models models
  python ml/compare.py --models models --api http://localhost:8000 --token <ml_engineer or admin JWT>"""
import argparse
import csv
import json
from pathlib import Path


def printable_metric(row, name):
    value = row.get(name)
    return float(value) if value is not None else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models"); ap.add_argument("--api"); ap.add_argument("--token")
    a = ap.parse_args()
    rows = []
    for f in sorted(Path(a.models).glob("*.metrics.json")):
        m = json.loads(f.read_text()); t = m["test"]
        val = m.get("best_validation") or {}
        mel = t["per_class"].get("mel", t["per_class"].get("MEL", {}))
        per_class = t.get("per_class") or {}
        legacy_macro = (t.get("classification_report") or {}).get("macro avg", {})
        specificity_values = [float(item["specificity"]) for item in per_class.values()
                              if item.get("specificity") is not None]
        macro_specificity = t.get("macro_specificity")
        if macro_specificity is None and specificity_values:
            macro_specificity = sum(specificity_values) / len(specificity_values)
        rows.append({"run": m.get("run_name", m["arch"]), "arch": m["arch"],
                     "val_macro_f1": val.get("macro_f1"), "val_balanced_acc": val.get("balanced_accuracy"),
                     "test_accuracy": t["accuracy"],
                     "test_macro_precision": t.get("macro_precision", legacy_macro.get("precision")),
                     "test_macro_recall_sensitivity": t.get("macro_recall", legacy_macro.get("recall")),
                     "test_macro_specificity": macro_specificity,
                     "test_macro_f1": t["macro_f1"],
                     "test_macro_auc_ovr": t.get("macro_auc_ovr"),
                     "test_balanced_acc": t["balanced_accuracy"],
                     "test_mcc": t["mcc"], "melanoma_sensitivity": mel.get("recall_sensitivity", 0), "temperature": m["temperature"]})
    rows.sort(key=lambda r: -(r["val_macro_f1"] if r["val_macro_f1"] is not None else -1))
    if not rows:
        return print("No *.metrics.json files found. Run a training entry point first.")
    with open(Path(a.models) / "comparison.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"{'model':22}{'valF1':>8}{'testAcc':>9}{'prec':>8}{'sens':>8}"
          f"{'spec':>8}{'F1':>8}{'AUCROC':>9}{'testBA':>9}{'MCC':>8}")
    for r in rows:
        val_f1 = r["val_macro_f1"] if r["val_macro_f1"] is not None else float("nan")
        print(f"{r['run']:22}{val_f1:8.3f}{printable_metric(r, 'test_accuracy'):9.3f}"
              f"{printable_metric(r, 'test_macro_precision'):8.3f}"
              f"{printable_metric(r, 'test_macro_recall_sensitivity'):8.3f}"
              f"{printable_metric(r, 'test_macro_specificity'):8.3f}"
              f"{printable_metric(r, 'test_macro_f1'):8.3f}"
              f"{printable_metric(r, 'test_macro_auc_ovr'):9.3f}"
              f"{printable_metric(r, 'test_balanced_acc'):9.3f}"
              f"{printable_metric(r, 'test_mcc'):8.3f}")
    print("\nRanked by validation macro-F1; test metrics are held-out reporting metrics, not selection criteria.")
    if a.api and a.token:
        import urllib.request
        for r in rows:
            meta = json.loads((Path(a.models) / f"{r['arch']}.metrics.json").read_text())
            body = json.dumps({"version": r["run"], "arch": r["arch"], "path": str(Path(a.models) / f"{r['arch']}.pt"), "metrics": meta}).encode()
            req = urllib.request.Request(a.api + "/api/models", body, {"Content-Type": "application/json", "Authorization": "Bearer " + a.token})
            try:
                urllib.request.urlopen(req); print("registered", r["run"])
            except Exception as e:  # noqa: BLE001
                print("skip", r["run"], e)


if __name__ == "__main__":
    main()
