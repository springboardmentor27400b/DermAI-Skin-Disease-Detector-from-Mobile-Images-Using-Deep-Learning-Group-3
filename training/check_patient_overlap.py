import argparse
import json
from pathlib import Path
import pandas as pd

EXPECTED_CLASSES = {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}
DEFAULT_SPLIT_DIR = (
    Path.home()
    / "Downloads"
    / "DermAI_Milestone1"
    / "DermAI_Milestone1"
    / "outputs"
    / "splits"
)


def main():
    parser = argparse.ArgumentParser(description="Verify patient/image overlap and split integrity")
    parser.add_argument("--split-dir", default=str(DEFAULT_SPLIT_DIR), help="Directory containing train.csv, val.csv, test.csv")
    parser.add_argument("--image-dir", default=None, help="Optional directory containing dataset images to verify existence")
    parser.add_argument("--out", default=None, help="Optional JSON output path for split verification report")
    args = parser.parse_args()

    split_dir = Path(args.split_dir)

    print("\nDermAI - Patient Overlap & Split Verification")
    print("=" * 50)

    data = {}
    split_summary = {}

    for name in ["train", "val", "test"]:
        path = split_dir / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")

        df = pd.read_csv(path, dtype={"patient_id": "string", "img_id": "string", "diagnostic": "string"})
        required = {"patient_id", "img_id", "diagnostic"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{name}.csv missing columns: {missing}")

        if df["patient_id"].isna().any():
            raise ValueError(f"{name}.csv has missing patient IDs")
        if df["img_id"].isna().any():
            raise ValueError(f"{name}.csv has missing image IDs")
        if df["diagnostic"].isna().any():
            raise ValueError(f"{name}.csv has missing diagnostic labels")

        df["patient_id"] = df["patient_id"].str.strip()
        df["img_id"] = df["img_id"].str.strip()
        df["diagnostic"] = df["diagnostic"].str.strip()

        if (df["patient_id"] == "").any():
            raise ValueError(f"{name}.csv has blank patient IDs")
        if (df["img_id"] == "").any():
            raise ValueError(f"{name}.csv has blank image IDs")
        if df["img_id"].duplicated().any():
            raise ValueError(f"{name}.csv contains duplicate image IDs")

        present_classes = set(df["diagnostic"].unique())
        if present_classes != EXPECTED_CLASSES:
            raise ValueError(
                f"{name}.csv class mismatch: expected {sorted(EXPECTED_CLASSES)}, got {sorted(present_classes)}"
            )

        data[name] = df
        class_counts = {k: int(v) for k, v in df["diagnostic"].value_counts().to_dict().items()}
        split_summary[name] = {
            "images": int(len(df)),
            "unique_patients": int(df["patient_id"].nunique()),
            "class_counts": class_counts,
        }
        print(f"\n{name.upper()}")
        print("Images:", len(df))
        print("Unique patients:", df["patient_id"].nunique())
        print("Classes:", class_counts)

    print("\n" + "=" * 50)
    checks_passed = True
    overlap_results = {}

    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        patients_a = set(data[a]["patient_id"])
        patients_b = set(data[b]["patient_id"])
        images_a = set(data[a]["img_id"])
        images_b = set(data[b]["img_id"])

        patient_overlap = patients_a & patients_b
        image_overlap = images_a & images_b
        overlap_results[f"{a}_vs_{b}"] = {
            "patient_overlap": len(patient_overlap),
            "image_overlap": len(image_overlap),
        }

        print(f"\n{a.upper()} vs {b.upper()}")
        print("Overlapping patients:", len(patient_overlap))
        print("Overlapping image IDs:", len(image_overlap))

        if patient_overlap or image_overlap:
            checks_passed = False

    missing_images = []
    if args.image_dir:
        img_dir = Path(args.image_dir)
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {img_dir}")
        available_files = {p.name for p in img_dir.rglob("*") if p.is_file()}
        all_split_imgs = set().union(*(set(df["img_id"]) for df in data.values()))
        missing_images = sorted(all_split_imgs - available_files)
        print(f"\nImage existence check in {img_dir}: {len(all_split_imgs) - len(missing_images)}/{len(all_split_imgs)} found (missing: {len(missing_images)})")
        if missing_images:
            checks_passed = False

    total_images = sum(s["images"] for s in split_summary.values())
    report = {
        "split_dir": str(split_dir),
        "total_images": total_images,
        "splits": split_summary,
        "overlaps": overlap_results,
        "missing_images_count": len(missing_images),
        "checks_passed": checks_passed,
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 50)
    if checks_passed:
        print("PASS: No patient or image overlap, all 6 classes present, and all verified images exist.")
    else:
        print("FAIL: Verification failed. Review dataset splits or missing images.")
        raise SystemExit(1)
    print("=" * 50)


if __name__ == "__main__":
    main()
