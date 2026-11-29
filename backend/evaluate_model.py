from pathlib import Path
import argparse
import json

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATASET_DIR = PROJECT_DIR / "dataset"
TEST_CSV = DATASET_DIR / "processed" / "test.csv"
IMAGE_DIR = DATASET_DIR / "processed" / "images" / "test"
MAPPING_PATH = BASE_DIR / "models" / "class_mapping.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image preprocessing (matching inference)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def evaluate(
    model_path=None,
    report_path=None,
    matrix_path=None,
    test_csv=TEST_CSV,
    image_dir=IMAGE_DIR,
):
    if model_path is None:
        model_path = BASE_DIR / "models" / "resnet18_weighted.pth"
        if not model_path.is_file():
            model_path = BASE_DIR / "models" / "best_model.pth"

    model_path = Path(model_path)

    if report_path is None:
        stem = model_path.stem
        suffix = "_weighted" if "weighted" in stem else ""
        report_path = BASE_DIR / "models" / f"evaluation_report{suffix}.txt"
    else:
        report_path = Path(report_path)

    if matrix_path is None:
        stem = model_path.stem
        suffix = "_weighted" if "weighted" in stem else ""
        matrix_path = BASE_DIR / "models" / f"confusion_matrix{suffix}.csv"
    else:
        matrix_path = Path(matrix_path)

    # Load class mapping
    with open(MAPPING_PATH, "r", encoding="utf-8") as file:
        class_to_idx = json.load(file)

    idx_to_class = {
        int(index): name for name, index in class_to_idx.items()
    }
    classes = [idx_to_class[i] for i in sorted(idx_to_class)]

    print(f"Loading model: {model_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Build model architecture
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))

    state_dict = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    # Read test dataset
    data = pd.read_csv(test_csv)

    actual = []
    predicted = []
    missing = []

    print(f"Starting test evaluation on {len(data)} records...")

    for _, row in data.iterrows():
        image_name = Path(str(row["img_id"]).strip()).stem + ".jpg"
        image_file = Path(image_dir) / image_name

        if not image_file.is_file():
            missing.append(image_name)
            continue

        try:
            with Image.open(image_file) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img_tensor = transform(img).unsqueeze(0).to(DEVICE)

            with torch.inference_mode():
                output = model(img_tensor)
                prediction_index = int(output.argmax(dim=1).item())

            actual.append(str(row["diagnostic"]).strip())
            predicted.append(idx_to_class[prediction_index])

        except Exception as error:
            print("Could not evaluate:", image_name, error)
            missing.append(image_name)

    if not actual:
        raise RuntimeError("No test images were evaluated.")

    accuracy = accuracy_score(actual, predicted)
    macro_f1 = f1_score(actual, predicted, average="macro", zero_division=0)
    weighted_f1 = f1_score(actual, predicted, average="weighted", zero_division=0)

    print("\n==========================================")
    print("         DERMAI EVALUATION RESULTS        ")
    print("==========================================")
    print(f"Model: {model_path.name}")
    print(f"Evaluated images: {len(actual)}")
    print(f"Missing or failed images: {len(missing)}")
    print(f"Accuracy:    {accuracy * 100:.2f}%")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print("------------------------------------------")

    print("\nClassification Report:")
    report = classification_report(
        actual,
        predicted,
        labels=classes,
        target_names=classes,
        digits=4,
        zero_division=0
    )
    print(report)

    print("\nConfusion Matrix:")
    matrix = confusion_matrix(actual, predicted, labels=classes)
    matrix_df = pd.DataFrame(matrix, index=classes, columns=classes)
    print(matrix_df)

    # Save reports
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("DermAI Model Evaluation\n")
        file.write(f"Model: {model_path.name}\n")
        file.write(f"Evaluated images: {len(actual)}\n")
        file.write(f"Missing or failed images: {len(missing)}\n")
        file.write(f"Accuracy:    {accuracy * 100:.2f}%\n")
        file.write(f"Macro F1:    {macro_f1:.4f}\n")
        file.write(f"Weighted F1: {weighted_f1:.4f}\n\n")
        file.write(report)

    matrix_df.to_csv(matrix_path)

    print("\nSaved evaluation reports:")
    print(f"  Report: {report_path}")
    print(f"  Matrix: {matrix_path}")

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "matrix": matrix_df,
        "report": report
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate DermAI Model on Test Split.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to the model .pth checkpoint to evaluate."
    )
    parser.add_argument(
        "--report-path",
        type=str,
        default=None,
        help="Path to output text evaluation report."
    )
    parser.add_argument(
        "--matrix-path",
        type=str,
        default=None,
        help="Path to output confusion matrix CSV."
    )
    args = parser.parse_args()

    evaluate(
        model_path=args.model_path,
        report_path=args.report_path,
        matrix_path=args.matrix_path
    )


if __name__ == "__main__":
    main()
