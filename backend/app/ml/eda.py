"""
DermAI - Exploratory Data Analysis (EDA) Module
Performs comprehensive statistical analysis of the HAM10000 dataset,
generates high-resolution publication-quality visual charts, and exports
machine-readable reports.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from backend.app.ml.dataset import (
    CLASS_MAPPING,
    DATA_RAW_DIR,
    PROJECT_ROOT,
    RAW_IMAGES_DIR,
    REPORTS_DIR,
    load_metadata,
)

logger = logging.getLogger("dermai.eda")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def run_full_eda(
    metadata_path: Optional[Path] = None,
    images_dir: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes full exploratory data analysis on the real HAM10000 dataset.
    Generates charts and saves JSON and Markdown summaries.
    """
    out_dir = reports_dir or REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = images_dir or RAW_IMAGES_DIR

    df = load_metadata(metadata_path)
    logger.info(f"Loaded {len(df)} authentic metadata records.")

    # 1. Class Distribution Analysis
    class_series = df["dx"].value_counts()
    class_proportions = (df["dx"].value_counts(normalize=True) * 100).round(2)
    class_stats = []
    for code, count in class_series.items():
        meta = CLASS_MAPPING.get(code, {})
        class_stats.append({
            "code": code,
            "name": meta.get("name", code),
            "category": meta.get("category", "Unknown"),
            "count": int(count),
            "percentage": float(class_proportions[code]),
        })

    # 2. Demographic & Clinical Breakdown
    age_clean = df["age"].dropna()
    age_stats = {
        "count": int(len(age_clean)),
        "missing": int(df["age"].isnull().sum()),
        "mean": float(round(age_clean.mean(), 2)),
        "std": float(round(age_clean.std(), 2)),
        "median": float(round(age_clean.median(), 2)),
        "min": float(age_clean.min()),
        "max": float(age_clean.max()),
        "q25": float(age_clean.quantile(0.25)),
        "q75": float(age_clean.quantile(0.75)),
    }

    sex_stats = {str(k): int(v) for k, v in df["sex"].value_counts().items()}
    loc_stats = {str(k): int(v) for k, v in df["localization"].value_counts().items()}
    dx_type_stats = {str(k): int(v) for k, v in df["dx_type"].value_counts().items()}

    # 3. Lesion vs Image Multiplicity (Data Leakage Risk)
    total_images = len(df)
    unique_lesions = int(df["lesion_id"].nunique())
    lesions_with_multi_images = int((df["lesion_id"].value_counts() > 1).sum())
    max_images_per_lesion = int(df["lesion_id"].value_counts().max())

    # 4. Actual Local Image Inspection
    local_img_stats = inspect_local_images(img_dir)

    # 5. Generate Visual Charts
    generate_class_distribution_chart(class_stats, out_dir / "class_distribution.png")
    generate_demographics_chart(df, out_dir / "demographics_distribution.png")
    generate_localization_chart(loc_stats, out_dir / "localization_distribution.png")
    if local_img_stats["sample_dimensions"]:
        generate_dimensions_chart(local_img_stats["sample_dimensions"], out_dir / "image_dimensions.png")

    # 6. Assemble Summary Object
    eda_summary = {
        "dataset_name": "HAM10000",
        "total_records": total_images,
        "unique_lesions": unique_lesions,
        "lesions_with_multi_images": lesions_with_multi_images,
        "max_images_per_lesion": max_images_per_lesion,
        "class_breakdown": class_stats,
        "age_statistics": age_stats,
        "sex_distribution": sex_stats,
        "anatomical_localization": loc_stats,
        "ground_truth_verification": dx_type_stats,
        "local_images_status": local_img_stats,
    }

    # Save machine-readable JSON
    json_path = out_dir / "eda_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)
    logger.info(f"Saved EDA summary to {json_path}")

    return eda_summary


def inspect_local_images(images_dir: Path) -> Dict[str, Any]:
    """
    Validates physical images on disk for dimensions, formats, and channel counts.
    """
    if not images_dir.exists():
        return {"directory_exists": False, "count": 0, "sample_dimensions": []}

    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
    readable = 0
    corrupt = 0
    dimensions = []
    aspect_ratios = []
    modes = {}

    for f in image_files:
        try:
            with Image.open(f) as img:
                w, h = img.size
                mode = img.mode
                readable += 1
                dimensions.append({"width": w, "height": h})
                aspect_ratios.append(round(w / h, 3))
                modes[mode] = modes.get(mode, 0) + 1
        except Exception:
            corrupt += 1

    return {
        "directory_exists": True,
        "total_files": len(image_files),
        "readable_count": readable,
        "corrupt_count": corrupt,
        "color_modes": modes,
        "sample_dimensions": dimensions[:20],
        "mean_aspect_ratio": float(np.mean(aspect_ratios)) if aspect_ratios else None,
    }


# ==============================================================================
# Visualization Generators (Publication Quality, Tailored Color Palette)
# ==============================================================================

PALETTE = {
    "nv": "#4C6EF5",     # Indigo
    "mel": "#FA5252",    # Crimson / Red (Malignant)
    "bkl": "#7950F2",    # Violet
    "bcc": "#FD7E14",    # Orange (Malignant)
    "akiec": "#FAB005",  # Amber (Pre-cancer)
    "vasc": "#20C997",   # Teal
    "df": "#868E96",     # Muted Slate
}


def generate_class_distribution_chart(class_stats: list, save_path: Path) -> None:
    """Creates a stylized horizontal bar chart of the 7 diagnostic classes."""
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    fig.patch.set_facecolor("#FAF9F6")  # Warm ivory background
    ax.set_facecolor("#FAF9F6")

    labels = [f"{s['name']}\n({s['code'].upper()})" for s in reversed(class_stats)]
    counts = [s["count"] for s in reversed(class_stats)]
    colors = [PALETTE.get(s["code"], "#4C6EF5") for s in reversed(class_stats)]
    pcts = [s["percentage"] for s in reversed(class_stats)]

    bars = ax.barh(labels, counts, color=colors, height=0.65, edgecolor="none", zorder=3)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#ADB5BD", zorder=0)

    # Add count and percentage labels
    for bar, count, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_width() + 100,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,} ({pct}%)",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="600",
            color="#2B2C34",
        )

    ax.set_title("HAM10000 Class Distribution (10,015 Dermoscopy Records)", fontsize=13, fontweight="bold", pad=15, color="#1A1A24")
    ax.set_xlabel("Number of Cases", fontsize=10.5, fontweight="600", labelpad=10, color="#495057")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CED4DA")
    ax.spines["bottom"].set_color("#CED4DA")
    ax.set_xlim(0, max(counts) * 1.18)

    plt.tight_layout()
    plt.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    logger.info(f"Saved class distribution chart to {save_path}")


def generate_demographics_chart(df: pd.DataFrame, save_path: Path) -> None:
    """Plots age distribution histogram with sex breakdown."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300, gridspec_kw={"width_ratios": [1.8, 1]})
    fig.patch.set_facecolor("#FAF9F6")
    ax1.set_facecolor("#FAF9F6")
    ax2.set_facecolor("#FAF9F6")

    # Age Histogram
    age_clean = df["age"].dropna()
    ax1.hist(age_clean, bins=18, color="#5C7CFA", edgecolor="#FAF9F6", linewidth=1.2, alpha=0.9, zorder=3)
    ax1.axvline(age_clean.median(), color="#E03131", linestyle="--", linewidth=1.8, label=f"Median: {int(age_clean.median())} yrs", zorder=4)
    ax1.set_title("Age Distribution of Patients", fontsize=12, fontweight="bold", color="#1A1A24")
    ax1.set_xlabel("Age (Years)", fontsize=10, fontweight="600", color="#495057")
    ax1.set_ylabel("Patient Count", fontsize=10, fontweight="600", color="#495057")
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#ADB5BD", zorder=0)
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CED4DA")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Sex Donut Chart
    sex_counts = df["sex"].value_counts()
    sex_colors = ["#4DABF7", "#F06595", "#CED4DA"]
    wedges, texts, autotexts = ax2.pie(
        sex_counts,
        labels=[s.capitalize() for s in sex_counts.index],
        colors=sex_colors[: len(sex_counts)],
        autopct="%1.1f%%",
        startangle=140,
        pctdistance=0.75,
        textprops={"fontsize": 9.5, "fontweight": "500", "color": "#1A1A24"},
        wedgeprops={"width": 0.45, "edgecolor": "#FAF9F6", "linewidth": 2},
    )
    for at in autotexts:
        at.set_fontweight("bold")
        at.set_color("#FFFFFF")
    ax2.set_title("Sex Distribution", fontsize=12, fontweight="bold", color="#1A1A24")

    plt.tight_layout()
    plt.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    logger.info(f"Saved demographics chart to {save_path}")


def generate_localization_chart(loc_stats: Dict[str, int], save_path: Path) -> None:
    """Plots anatomical localization frequencies."""
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    fig.patch.set_facecolor("#FAF9F6")
    ax.set_facecolor("#FAF9F6")

    items = sorted(loc_stats.items(), key=lambda x: x[1], reverse=True)[:10]
    locs = [k.capitalize() for k, v in items]
    counts = [v for k, v in items]

    bars = ax.bar(locs, counts, color="#748FFC", width=0.6, zorder=3)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#ADB5BD", zorder=0)

    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 30,
            f"{int(bar.get_height()):,}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="600",
            color="#2B2C34",
        )

    ax.set_title("Top 10 Anatomical Lesion Locations", fontsize=12, fontweight="bold", pad=15, color="#1A1A24")
    ax.set_ylabel("Count", fontsize=10, fontweight="600", color="#495057")
    ax.set_xticklabels(locs, rotation=35, ha="right", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    logger.info(f"Saved localization chart to {save_path}")


def generate_dimensions_chart(dimensions: list, save_path: Path) -> None:
    """Plots scatter/histogram of inspected image resolutions."""
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    fig.patch.set_facecolor("#FAF9F6")
    ax.set_facecolor("#FAF9F6")

    widths = [d["width"] for d in dimensions]
    heights = [d["height"] for d in dimensions]

    ax.scatter(widths, heights, color="#38D9A9", s=80, alpha=0.8, edgecolors="#0CA678", linewidth=1.5, zorder=3)
    ax.grid(linestyle="--", alpha=0.35, color="#ADB5BD", zorder=0)

    ax.set_title("Sample Image Resolutions (Raw)", fontsize=11, fontweight="bold", color="#1A1A24")
    ax.set_xlabel("Width (px)", fontsize=9.5, fontweight="600", color="#495057")
    ax.set_ylabel("Height (px)", fontsize=9.5, fontweight="600", color="#495057")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


if __name__ == "__main__":
    summary = run_full_eda()
    print("EDA Complete. Summary generated successfully.")
