"""Compare all trained models and (optionally) register them with a running DermAI API.

  python ml/compare.py --models models
  python ml/compare.py --models models --api http://localhost:8000 --token <ml_engineer or admin JWT>"""
import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models"); ap.add_argument("--api"); ap.add_argument("--token")
    a = ap.parse_args()
    rows = []
    for f in sorted(Path(a.models).glob("*.metrics.json")):
        m = json.loads(f.read_text()); t = m["test"]
        mel = t["per_class"].get("MEL", {})
        rows.append({"model": m["arch"], "macro_f1": t["macro_f1"], "balanced_acc": t["balanced_accuracy"], "accuracy": t["accuracy"],
                     "mcc": t["mcc"], "melanoma_sensitivity": mel.get("recall_sensitivity", 0), "temperature": m["temperature"]})
    rows.sort(key=lambda r: -r["macro_f1"])
    if not rows:
        return print("No *.metrics.json files found. Run ml/train.py first.")
    with open(Path(a.models) / "comparison.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"{'model':22}{'macroF1':>9}{'balAcc':>9}{'acc':>8}{'MCC':>8}{'MEL sens':>10}")
    for r in rows:
        print(f"{r['model']:22}{r['macro_f1']:9.3f}{r['balanced_acc']:9.3f}{r['accuracy']:8.3f}{r['mcc']:8.3f}{r['melanoma_sensitivity']:10.3f}")
    print("\nBest by macro-F1:", rows[0]["model"], "(also check sensitivity on the cancer classes before choosing a model)")
    if a.api and a.token:
        import urllib.request
        for r in rows:
            meta = json.loads((Path(a.models) / f"{r['model']}.metrics.json").read_text())
            body = json.dumps({"version": r["model"], "arch": r["model"], "path": str(Path(a.models) / f"{r['model']}.pt"), "metrics": meta}).encode()
            req = urllib.request.Request(a.api + "/api/models", body, {"Content-Type": "application/json", "Authorization": "Bearer " + a.token})
            try:
                urllib.request.urlopen(req); print("registered", r["model"])
            except Exception as e:  # noqa: BLE001
                print("skip", r["model"], e)


if __name__ == "__main__":
    main()
