from pathlib import Path
import csv
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

CSV_PATH = Path("training/outputs/test_predictions.csv")

print("========== PREDICTION VERIFICATION ==========")

# Check CSV row structure
with open(CSV_PATH, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.reader(file)
    header = next(reader)
    expected_columns = len(header)

    print("Expected columns:", expected_columns)

    bad_rows = []

    for line_number, row in enumerate(reader, start=2):
        if len(row) != expected_columns:
            bad_rows.append((line_number, len(row)))

    print("Rows with incorrect column count:", len(bad_rows))
    print("First problematic rows:", bad_rows[:10])

# Load predictions
df = pd.read_csv(CSV_PATH)

print("\nTotal prediction records:", len(df))
print("Available columns:", df.columns.tolist())

if not {"actual", "predicted"}.issubset(df.columns):
    raise ValueError("Missing actual or predicted columns")

df = df.dropna(subset=["actual", "predicted"])

actual = df["actual"].astype(str)
predicted = df["predicted"].astype(str)

labels = sorted(set(actual) | set(predicted))

print("\nAccuracy:", round(accuracy_score(actual, predicted), 4))

print("\nClassification Report:")
print(classification_report(
    actual,
    predicted,
    labels=labels,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(actual, predicted, labels=labels))

print("\nClass labels:", labels)
print("\n========== VERIFICATION COMPLETE ==========")