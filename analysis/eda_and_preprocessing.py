"""
DermAI — Complete EDA & Data Preprocessing Pipeline (Milestone 1 & 2 Ready)
=============================================================================
This script provides an end-to-end pipeline for:
1. Metadata EDA (Class balance, missing values, patient overlap audit)
2. Patient-Level Stratified Splitting (Prevents data leakage across train/val/test)
3. Image Preprocessing & Standardization (EXIF correction, 224x224 Lanczos, RGB padding)
4. Class Weights Computation for severe class imbalance (e.g. MEL at 2.26% vs BCC at 36.77%)
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

# ---------------------------------------------------------------------------
# 1. METADATA EXPLORATORY DATA ANALYSIS (EDA)
# ---------------------------------------------------------------------------
def perform_metadata_eda(df: pd.DataFrame, out_dir: Path) -> dict:
    """
    Performs comprehensive metadata exploration on the dermatology dataset.
    """
    print("\n" + "=" * 60)
    print("STEP 1: METADATA EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)
    
    total_samples = len(df)
    unique_patients = df["patient_id"].nunique() if "patient_id" in df.columns else "N/A"
    unique_images = df["img_id"].nunique() if "img_id" in df.columns else "N/A"
    
    print(f"Total Records: {total_samples}")
    print(f"Unique Patient IDs: {unique_patients}")
    print(f"Unique Image IDs:   {unique_images}")
    
    if unique_patients != "N/A" and unique_patients < total_samples:
        repeat_ratio = (total_samples - unique_patients) / total_samples * 100
        print(f"⚠️  Patient Overlap Warning: Multiple lesions per patient detected ({repeat_ratio:.1f}% repeat rate).")
        print("    -> Strict patient-level grouping is required to prevent data leakage!")

    # Missing values audit
    missing_summary = df.isna().sum()
    missing_cols = missing_summary[missing_summary > 0]
    print("\nColumns with Missing Values:")
    if len(missing_cols) > 0:
        for col, count in missing_cols.items():
            print(f"  - {col}: {count} missing ({count / total_samples * 100:.2f}%)")
    else:
        print("  - None! All columns are fully populated.")

    # Diagnostic class distribution
    class_stats = None
    if "diagnostic" in df.columns:
        counts = df["diagnostic"].value_counts(dropna=False).rename_axis("diagnostic").reset_index(name="records")
        counts["percentage"] = (counts["records"] / total_samples * 100).round(2)
        counts.to_csv(out_dir / "eda_class_distribution.csv", index=False)
        print("\nDiagnostic Class Distribution:")
        for _, row in counts.iterrows():
            print(f"  [{row['diagnostic']}] : {row['records']:>5} records ({row['percentage']:>5.2f}%)")
        class_stats = counts

    return {
        "total_samples": total_samples,
        "unique_patients": unique_patients,
        "class_stats": class_stats
    }


# ---------------------------------------------------------------------------
# 2. PATIENT-LEVEL STRATIFIED SPLIT (LEAKAGE PREVENTION)
# ---------------------------------------------------------------------------
def split_dataset_by_patient(df: pd.DataFrame, out_dir: Path, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=42):
    """
    Splits the dataset into Train / Val / Test sets strictly grouped by patient_id.
    Ensures images from the same patient NEVER appear in both train and evaluation sets.
    """
    print("\n" + "=" * 60)
    print("STEP 2: PATIENT-LEVEL STRATIFIED DATA SPLITTING")
    print("=" * 60)
    
    np.random.seed(random_seed)
    
    if "patient_id" not in df.columns:
        raise ValueError(
            "Dataset splitting requires a 'patient_id' column. "
            "Image-level random splitting is disabled to prevent patient data leakage."
        )

    patient_series = df["patient_id"]
    if patient_series.isna().any() or (patient_series.astype(str).str.strip() == "").any():
        raise ValueError(
            "Dataset contains missing, null, or blank 'patient_id' values. "
            "All records must have a valid patient_id before patient-level splitting."
        )

    if "diagnostic" not in df.columns or df["diagnostic"].isna().any():
        raise ValueError("Dataset must contain a non-null 'diagnostic' column for stratified splitting.")

    # Group patients by primary diagnosis for balanced patient assignment
    patient_diag = df.groupby("patient_id")["diagnostic"].agg(lambda x: x.mode()[0]).reset_index()

    train_p, val_p, test_p = [], [], []
    for diag, group in patient_diag.groupby("diagnostic"):
        p_ids = group["patient_id"].sample(frac=1.0, random_state=random_seed).tolist()
        n_p = len(p_ids)
        n_train = int(n_p * train_ratio)
        n_val = int(n_p * val_ratio)

        train_p.extend(p_ids[:n_train])
        val_p.extend(p_ids[n_train:n_train + n_val])
        test_p.extend(p_ids[n_train + n_val:])

    train_df = df[df["patient_id"].isin(set(train_p))].copy()
    val_df = df[df["patient_id"].isin(set(val_p))].copy()
    test_df = df[df["patient_id"].isin(set(test_p))].copy()

    # Save split manifests
    train_df.to_csv(out_dir / "train_split.csv", index=False)
    val_df.to_csv(out_dir / "val_split.csv", index=False)
    test_df.to_csv(out_dir / "test_split.csv", index=False)

    print(f"Train Set: {len(train_df):>5} images ({len(train_df)/len(df)*100:0.1f}%) | Unique Patients: {train_df['patient_id'].nunique() if 'patient_id' in df else 'N/A'}")
    print(f"Val Set:   {len(val_df):>5} images ({len(val_df)/len(df)*100:0.1f}%) | Unique Patients: {val_df['patient_id'].nunique() if 'patient_id' in df else 'N/A'}")
    print(f"Test Set:  {len(test_df):>5} images ({len(test_df)/len(df)*100:0.1f}%) | Unique Patients: {test_df['patient_id'].nunique() if 'patient_id' in df else 'N/A'}")
    
    # Compute Class Weights to counter class imbalance (e.g. BCC vs MEL)
    if "diagnostic" in train_df.columns:
        class_counts = train_df["diagnostic"].value_counts()
        total_train = len(train_df)
        num_classes = len(class_counts)
        class_weights = {cls: round(total_train / (num_classes * cnt), 3) for cls, cnt in class_counts.items()}
        print("\nCalculated Balanced Class Weights for Training Loss:")
        for cls, wt in sorted(class_weights.items()):
            print(f"  Weight [{cls}]: {wt}")

    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# 3. STANDARDIZED IMAGE PREPROCESSING (224x224 RGB TENSOR)
# ---------------------------------------------------------------------------
def preprocess_single_image(input_path: Path, output_path: Path, target_size=(224, 224)) -> bool:
    """
    Standard DermAI image preprocessing:
    1. EXIF orientation correction
    2. Convert to 3-channel RGB
    3. High-quality Lanczos downscaling preserving aspect ratio
    4. Centered letterbox padding on white canvas (224x224)
    5. Save as deterministic PNG
    """
    try:
        with Image.open(input_path) as im:
            # Step 1 & 2: EXIF orientation transpose and 3-channel RGB conversion
            im = ImageOps.exif_transpose(im).convert("RGB")
            
            # Step 3: Aspect-ratio preserving thumbnail resize
            im_copy = im.copy()
            im_copy.thumbnail(target_size, Image.Resampling.LANCZOS)
            
            # Step 4: Pad onto 224x224 white canvas
            canvas = Image.new("RGB", target_size, (255, 255, 255))
            paste_x = (target_size[0] - im_copy.width) // 2
            paste_y = (target_size[1] - im_copy.height) // 2
            canvas.paste(im_copy, (paste_x, paste_y))
            
            # Step 5: Save processed image
            output_path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(output_path, format="PNG")
            return True
    except (UnidentifiedImageError, OSError, Exception) as e:
        print(f"  [ERROR] Failed to process {input_path.name}: {e}")
        return False


def batch_preprocess_images(image_dir: Path, output_dir: Path, target_size=(224, 224)):
    """
    Batch processes an entire directory of skin lesion photos.
    """
    print("\n" + "=" * 60)
    print(f"STEP 3: BATCH IMAGE PREPROCESSING -> {target_size[0]}x{target_size[1]} RGB")
    print("=" * 60)
    
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    raw_files = [f for f in image_dir.iterdir() if f.suffix.lower() in valid_exts]
    print(f"Found {len(raw_files)} raw images in {image_dir}")
    
    success_count = 0
    for idx, f in enumerate(raw_files, start=1):
        dest_file = output_dir / f"{f.stem}_preprocessed.png"
        if preprocess_single_image(f, dest_file, target_size=target_size):
            success_count += 1
        if idx % 100 == 0 or idx == len(raw_files):
            print(f"  Processed {idx}/{len(raw_files)} images...")
            
    print(f"\nCompleted: {success_count}/{len(raw_files)} images standardized to 224x224 RGB PNG.")


# ---------------------------------------------------------------------------
# MAIN PIPELINE ENTRY POINT
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="DermAI Complete EDA & Data Preprocessing Pipeline")
    parser.add_argument("--csv", help="Path to metadata.csv", default=None)
    parser.add_argument("--images", help="Path to raw image directory", default=None)
    parser.add_argument("--out", help="Output directory for reports & preprocessed files", default="analysis/output")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("          DERMAI DATA PREPROCESSING & EDA PIPELINE           ")
    print("=" * 60)

    # 1. Tabular / Metadata EDA & Patient Splitting
    if args.csv and Path(args.csv).exists():
        df = pd.read_csv(args.csv)
        perform_metadata_eda(df, out_dir)
        split_dataset_by_patient(df, out_dir)
    else:
        print("\n[NOTE] No --csv argument provided or file does not exist.")
        print("To run metadata EDA and patient-level splitting, use:")
        print("  python analysis/eda_and_preprocessing.py --csv path/to/metadata.csv")

    # 2. Image Preprocessing Pipeline
    if args.images and Path(args.images).exists():
        img_out = out_dir / "preprocessed_images"
        batch_preprocess_images(Path(args.images), img_out)
    else:
        print("\n[NOTE] No --images argument provided or directory does not exist.")
        print("To run batch 224x224 image preprocessing, use:")
        print("  python analysis/eda_and_preprocessing.py --images path/to/images_folder")

    print("\n" + "=" * 60)
    print(f"All outputs and manifests are saved in: {out_dir.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
