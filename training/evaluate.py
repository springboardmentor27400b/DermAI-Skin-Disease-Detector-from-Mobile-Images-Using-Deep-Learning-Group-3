
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "training" / "outputs"

PREDICTIONS_FILE = OUTPUT_DIR / "test_predictions.csv"

if not PREDICTIONS_FILE.exists():
    raise FileNotFoundError(PREDICTIONS_FILE)

# Load verified predictions
df = pd.read_csv(PREDICTIONS_FILE)
df = df.dropna(subset=["actual", "predicted"])

actual = df["actual"].astype(str)
predicted = df["predicted"].astype(str)

classes = sorted(set(actual) | set(predicted))

# Calculate metrics
accuracy = accuracy_score(actual, predicted)

report_dict = classification_report(
    actual,
    predicted,
    labels=classes,
    output_dict=True,
    zero_division=0,
)

report = classification_report(
    actual,
    predicted,
    labels=classes,
    zero_division=0,
)

macro_f1 = report_dict["macro avg"]["f1-score"]
weighted_f1 = report_dict["weighted avg"]["f1-score"]

# Save class-wise report
class_report = pd.DataFrame([
    {
        "class": label,
        "precision": report_dict[label]["precision"],
        "recall": report_dict[label]["recall"],
        "f1_score": report_dict[label]["f1-score"],
        "support": report_dict[label]["support"],
    }
    for label in classes
])

class_report.to_csv(
    OUTPUT_DIR / "test_classification_report.csv",
    index=False,
)

# Save summary
summary = {
    "model": "EfficientNet-B0",
    "test_images": len(df),
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1,
    "classes": classes,
}

with open(
    OUTPUT_DIR / "evaluation_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

# Generate confusion matrix
cm = confusion_matrix(
    actual,
    predicted,
    labels=classes,
)

fig, ax = plt.subplots(figsize=(9, 7))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes,
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False,
)

plt.title("DermAI - EfficientNet-B0 Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300,
)

plt.close()

# Print results
print("\n========== DERM AI EVALUATION ==========")
print("Model: EfficientNet-B0")
print("Test images:", len(df))
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))
print("Weighted F1:", round(weighted_f1, 4))

print("\nClassification Report:")
print(report)

print("\nEvaluation files saved in:", OUTPUT_DIR)
print("========== EVALUATION COMPLETE ==========")
