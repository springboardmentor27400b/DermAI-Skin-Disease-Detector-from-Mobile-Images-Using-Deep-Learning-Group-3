import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

EXPECTED_CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]


def inspect_images(df: pd.DataFrame, image_dir: Path, out: Path) -> dict:
    """Verify image readability, formats, and resolutions without exposing patient data."""
    file_map = {p.name: p for p in image_dir.rglob("*") if p.is_file()}
    expected_ids = df["img_id"].astype(str).tolist() if "img_id" in df.columns else []

    missing_files = [img_id for img_id in expected_ids if img_id not in file_map]
    corrupted_files = []
    formats = Counter()
    modes = Counter()
    resolutions = Counter()
    widths = []
    heights = []

    for img_id in expected_ids:
        path = file_map.get(img_id)
        if path is None:
            continue
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                w, h = im.size
                widths.append(w)
                heights.append(h)
                formats[str(im.format or "UNKNOWN")] += 1
                modes[str(im.mode)] += 1
                resolutions[f"{w}x{h}"] += 1
        except Exception as exc:
            corrupted_files.append({"img_id": img_id, "error": str(exc)})

    res_rows = [
        {"resolution": res, "count": cnt}
        for res, cnt in resolutions.most_common()
    ]
    pd.DataFrame(res_rows).to_csv(out / "image_resolution_distribution.csv", index=False)

    fmt_rows = [
        {"format": fmt, "count": cnt, "percentage": round(cnt / max(len(widths), 1) * 100, 2)}
        for fmt, cnt in formats.most_common()
    ]
    pd.DataFrame(fmt_rows).to_csv(out / "image_format_distribution.csv", index=False)

    quality_summary = {
        "image_dir": str(image_dir),
        "total_expected_images": len(expected_ids),
        "total_files_found_in_dir": len(file_map),
        "readable_images": len(widths),
        "missing_images_count": len(missing_files),
        "corrupted_images_count": len(corrupted_files),
        "formats": dict(formats),
        "color_modes": dict(modes),
        "width_min": min(widths) if widths else None,
        "width_max": max(widths) if widths else None,
        "width_median": float(pd.Series(widths).median()) if widths else None,
        "height_min": min(heights) if heights else None,
        "height_max": max(heights) if heights else None,
        "height_median": float(pd.Series(heights).median()) if heights else None,
        "top_resolutions": res_rows[:10],
        "corrupted_examples": corrupted_files[:10],
    }
    (out / "image_quality_summary.json").write_text(
        json.dumps(quality_summary, indent=2), encoding="utf-8"
    )
    return quality_summary


def main():
    parser = argparse.ArgumentParser(description="Explore DermAI PAD-UFES-20 metadata and images")
    parser.add_argument("--csv", required=True, help="Path to metadata.csv")
    parser.add_argument("--images", default=None, help="Optional path to extracted PAD-UFES-20 images directory")
    parser.add_argument("--out", default="analysis/output", help="Output directory")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    duplicate_img_ids = int(df["img_id"].duplicated().sum()) if "img_id" in df.columns else 0
    unique_imgs = int(df["img_id"].nunique()) if "img_id" in df.columns else 0
    unique_patients = int(df["patient_id"].nunique()) if "patient_id" in df.columns else 0

    # Aggregate patient-level statistics (no patient IDs exposed)
    patient_stats = {}
    if "patient_id" in df.columns:
        lesions_per_patient = df.groupby("patient_id").size()
        patient_stats = {
            "unique_patients": unique_patients,
            "total_images": len(df),
            "avg_images_per_patient": round(float(lesions_per_patient.mean()), 3),
            "median_images_per_patient": float(lesions_per_patient.median()),
            "max_images_per_patient": int(lesions_per_patient.max()),
            "patients_with_multiple_images": int((lesions_per_patient > 1).sum()),
            "patients_with_single_image": int((lesions_per_patient == 1).sum()),
        }

    # Missing values
    missing_df = (
        df.isna()
        .sum()
        .rename_axis("column")
        .reset_index(name="missing_count")
    )
    missing_df["missing_percentage"] = (missing_df["missing_count"] / len(df) * 100).round(2)
    missing_df = missing_df.sort_values(by="missing_count", ascending=False)
    missing_df.to_csv(out / "missing_values_analysis.csv", index=False)

    # Diagnostic class distribution & imbalance analysis
    counts = pd.DataFrame()
    imbalance_stats = {}
    invalid_labels = []
    if "diagnostic" in df.columns:
        counts = df["diagnostic"].value_counts(dropna=False).rename_axis("diagnostic").reset_index(name="records")
        counts["percentage"] = (counts["records"] / len(df) * 100).round(2)
        counts.to_csv(out / "class_distribution.csv", index=False)

        invalid_labels = sorted(set(df["diagnostic"].dropna().astype(str)) - set(EXPECTED_CLASSES))
        max_cnt = int(counts["records"].max())
        min_cnt = int(counts["records"].min())
        imbalance_stats = {
            "majority_class": str(counts.iloc[0]["diagnostic"]),
            "majority_count": max_cnt,
            "minority_class": str(counts.iloc[-1]["diagnostic"]),
            "minority_count": min_cnt,
            "imbalance_ratio": round(max_cnt / max(min_cnt, 1), 2),
            "invalid_labels": invalid_labels,
        }

        # Class distribution chart
        fig, ax = plt.subplots(figsize=(8, 4.5))
        bars = ax.bar(counts["diagnostic"].astype(str), counts["records"], color="#0f766e")
        ax.set_title("PAD-UFES-20 Diagnostic Class Distribution (n = 2,298)")
        ax.set_xlabel("Diagnostic Class")
        ax.set_ylabel("Number of Images")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, cnt, pct in zip(bars, counts["records"], counts["percentage"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 12,
                f"{cnt}\n({pct}%)",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_ylim(0, max_cnt * 1.18)
        plt.tight_layout()
        fig.savefig(out / "class_distribution_chart.png", dpi=150)
        plt.close(fig)

    # Image inspection if directory provided
    image_summary = None
    if args.images:
        img_dir = Path(args.images)
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Images directory not found: {img_dir}")
        image_summary = inspect_images(df, img_dir, out)

    dataset_quality = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "unique_image_ids": unique_imgs,
        "duplicate_image_ids": duplicate_img_ids,
        "invalid_disease_labels": invalid_labels,
        "patient_level_stats": patient_stats,
        "class_imbalance": imbalance_stats,
        "image_quality": image_summary,
    }
    (out / "dataset_quality_summary.json").write_text(
        json.dumps(dataset_quality, indent=2), encoding="utf-8"
    )

    lines = [
        "DERMAI METADATA & DATASET EDA",
        "=" * 45,
        f"Rows: {len(df)}",
        f"Columns: {len(df.columns)}",
        f"Unique image IDs: {unique_imgs} (duplicates: {duplicate_img_ids})",
        f"Unique patient IDs: {unique_patients}",
        f"Invalid disease labels: {invalid_labels}",
        "",
        "PATIENT-LEVEL AGGREGATE STATISTICS",
        json.dumps(patient_stats, indent=2),
        "",
        "CLASS IMBALANCE ANALYSIS",
        json.dumps(imbalance_stats, indent=2),
        "",
        "MISSING VALUES",
        missing_df.to_string(index=False),
    ]
    if not counts.empty:
        lines += ["", "DIAGNOSTIC CLASS DISTRIBUTION", counts.to_string(index=False)]
    if "age" in df.columns:
        lines += ["", "AGE SUMMARY", df["age"].describe().to_string()]
    if image_summary is not None:
        lines += ["", "IMAGE QUALITY & FORMAT SUMMARY", json.dumps(image_summary, indent=2)]

    (out / "eda_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved aggregate EDA outputs to: {out.resolve()}")


if __name__ == "__main__":
    main()
