
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"
CSV_PATH = DATASET_DIR / "metadata.csv"
IMAGE_DIR = DATASET_DIR / "images"
OUTPUT_DIR = PROJECT_DIR / "backend" / "eda_outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load metadata
df = pd.read_csv(CSV_PATH)

print("\n========== DATASET OVERVIEW ==========")
print(f"Metadata rows: {len(df)}")
print(f"Metadata columns: {len(df.columns)}")
print("\nColumn names:")
print(df.columns.tolist())

# Locate extracted image files recursively
extensions = {".png", ".jpg", ".jpeg", ".webp"}

image_paths = [
    p for p in IMAGE_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
]

# Match images by filename, ignoring letter case
image_lookup = {}
for path in image_paths:
    image_lookup.setdefault(path.name.lower(), path)

print(f"\nImage files found: {len(image_paths)}")

# Data quality checks
print("\n========== DATA QUALITY ==========")

print("\nMissing values per column:")
missing = df.isna().sum().sort_values(ascending=False)
print(missing[missing > 0].to_string())

missing.to_csv(OUTPUT_DIR / "missing_values.csv")

print("\nDuplicate metadata rows:", df.duplicated().sum())

if "img_id" in df.columns:
    print("Duplicate image IDs:", df["img_id"].duplicated().sum())

    image_ids = df["img_id"].dropna().astype(str).str.strip()
    matched = image_ids.map(
        lambda name: name.lower() in image_lookup
    )

    print("Metadata image IDs:", len(image_ids))
    print("Matching images:", int(matched.sum()))
    print("Missing image files:", int((~matched).sum()))

    image_ids[~matched].to_csv(
        OUTPUT_DIR / "unmatched_image_ids.csv",
        index=False,
        header=["img_id"]
    )

# Disease category distribution
if "diagnostic" in df.columns:
    print("\n========== DIAGNOSTIC DISTRIBUTION ==========")

    diagnosis_counts = (
        df["diagnostic"]
        .fillna("Missing")
        .value_counts()
    )

    print(diagnosis_counts.to_string())

    diagnosis_counts.to_csv(
        OUTPUT_DIR / "diagnostic_counts.csv"
    )

    diagnosis_counts.plot(
        kind="bar",
        figsize=(9, 5),
        rot=45
    )
    plt.title("Skin Lesion Diagnostic Distribution")
    plt.xlabel("Diagnostic category")
    plt.ylabel("Number of records")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "diagnostic_distribution.png",
        dpi=150
    )
    plt.close()

# Missing values chart
missing_nonzero = missing[missing > 0]

if not missing_nonzero.empty:
    missing_nonzero.sort_values().plot(
        kind="barh",
        figsize=(9, 7)
    )
    plt.title("Missing Values by Column")
    plt.xlabel("Number of missing values")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "missing_values.png",
        dpi=150
    )
    plt.close()

# Display a sample of actual images
sample_paths = image_paths[:9]

if sample_paths:
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))

    for ax, path in zip(axes.flat, sample_paths):
        try:
            with Image.open(path) as img:
                preview = ImageOps.exif_transpose(img).convert("RGB")
                preview.thumbnail((300, 300))
                ax.imshow(preview)
                ax.set_title(path.name, fontsize=7)
                ax.axis("off")
        except Exception as exc:
            ax.set_title(f"Could not open: {path.name}")
            ax.axis("off")
            print(f"Image read error: {path.name}: {exc}")

    for ax in axes.flat[len(sample_paths):]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "sample_images.png",
        dpi=150
    )
    plt.close()

print("\n========== EDA COMPLETED ==========")
print(f"Reports and charts saved in: {OUTPUT_DIR}")
