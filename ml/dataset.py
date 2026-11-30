"""Load PAD-UFES-20 and DERM12345 into a shared hierarchical label space."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

PAD_TO_DERM = {"ACK": "ak", "BCC": "bcc", "MEL": "mel", "SCC": "scc", "SEK": "sk"}
PAD_LEAF = "nev_unspecified"


def _taxonomy_from_derm(supplemental):
    """Build stable superclass/main-class/leaf vocabularies from DERM12345."""
    frame = pd.read_csv(supplemental, dtype=str, keep_default_na=False)
    frame["superclass_name"] = frame["super_class"].str.strip() + "_" + frame["malignancy"].str.strip()
    frame["main_class_name"] = (frame["superclass_name"] + "_" + frame["main_class_1"].str.strip()
                                + "_" + frame["main_class_2"].str.strip())
    frame["subclass_name"] = frame["label"].str.strip().str.lower()
    # PAD's generic nevus is an additional, explicitly unspecified branch.
    frame = pd.concat([frame, pd.DataFrame([{
        "superclass_name": "melanocytic_benign", "main_class_name": "melanocytic_benign_nevus_unspecified",
        "subclass_name": PAD_LEAF,
    }])], ignore_index=True)
    supers = sorted(frame.superclass_name.dropna().unique())
    mains = sorted(frame.main_class_name.dropna().unique())
    leaves = sorted(frame.subclass_name.dropna().unique())
    return frame, supers, mains, leaves


CLASSES = None
SUPERCLASSES = None
MAIN_CLASSES = None
SPLIT_AUDIT = {}
LOAD_AUDIT = []


def load_metadata(root, validate_images=True) -> pd.DataFrame:
    """Load one dataset folder or a parent folder containing both datasets.

    Expected layout after extraction: ``root/PAD-UFES-20/metadata.csv`` and
    ``root/DERM12345/metadata.csv`` plus its ``supplements`` directory. PAD's
    nested image archives must be extracted alongside its metadata first.
    """
    root = Path(root)
    metadata_files = sorted(root.rglob("metadata.csv"))
    if not metadata_files:
        raise FileNotFoundError(f"No metadata.csv found under {root}")

    global LOAD_AUDIT
    LOAD_AUDIT = []
    frames = []
    taxonomy = None
    for metadata in metadata_files:
        df = pd.read_csv(metadata, dtype=str, keep_default_na=False)
        base = metadata.parent
        files = {p.name: p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")}
        raw_rows = len(df)
        taxonomy_unmatched = 0
        if "diagnostic" in df.columns and "img_id" in df.columns:  # PAD-UFES-20
            df["original_label"] = df["diagnostic"].astype(str)
            df["path"] = df["img_id"].map(files)
            df["dataset"] = "PAD-UFES-20"
            df["image_type"] = "clinical"
            df["class_name"] = df["diagnostic"].map(lambda x: PAD_TO_DERM.get(x, PAD_LEAF if x == "NEV" else None))
            df["superclass_name"] = df["diagnostic"].map(lambda x: "melanocytic_malignant" if x == "MEL" else
                "melanocytic_benign" if x == "NEV" else
                "nonmelanocytic_indeterminate" if x == "ACK" else
                "nonmelanocytic_malignant" if x in ("BCC", "SCC") else
                "nonmelanocytic_benign" if x == "SEK" else None)
            df["main_class_name"] = df["diagnostic"].map(lambda x: {
                "ACK": "nonmelanocytic_indeterminate_keratinocytic_keratinocytic",
                "BCC": "nonmelanocytic_malignant_keratinocytic_keratinocytic",
                "MEL": "melanocytic_malignant_melanoma_melanoma",
                "NEV": "melanocytic_benign_nevus_unspecified",
                "SCC": "nonmelanocytic_malignant_keratinocytic_keratinocytic",
                "SEK": "nonmelanocytic_benign_keratinocytic_keratinocytic",
            }.get(x))
            df["patient_group"] = df["patient_id"].where(df["patient_id"] != "", df["img_id"])
        elif "diagnosis_3" in df.columns and "isic_id" in df.columns:  # DERM12345 / ISIC taxonomy
            supp = base / "supplements" / "derm12345_supplemental.csv"
            if not supp.exists():
                if base.name.lower() == "isic":
                    print(f"warning: legacy ISIC metadata is not part of the requested DERM12345 taxonomy; skipping {metadata}")
                    continue
                raise FileNotFoundError(f"DERM12345 supplemental taxonomy not found: {supp}")
            if taxonomy is None:
                taxonomy = _taxonomy_from_derm(supp)
            tax, _, _, _ = taxonomy
            before_taxonomy = len(df)
            df = df.merge(tax[["isic_id", "superclass_name", "main_class_name", "subclass_name", "label", "split", "study_patient_id"]],
                          left_on="isic_id", right_on="isic_id", how="inner")
            taxonomy_unmatched = before_taxonomy - len(df)
            df["original_label"] = df["label"].astype(str)
            df["path"] = df["isic_id"].map(lambda image_id: files.get(image_id + ".jpg") or files.get(image_id + ".jpeg"))
            df["dataset"] = "DERM12345"
            df["image_type"] = df["image_type"].where(df["image_type"] != "", "dermoscopic")
            df["class_name"] = df["subclass_name"]
            df["official_split"] = df["split"]
            df["patient_group"] = df["study_patient_id"].where(df["study_patient_id"] != "", df["isic_id"])
        else:
            print(f"warning: unsupported metadata schema in {metadata}; skipping")
            continue

        missing = int(df["path"].isna().sum())
        unlabeled = int(df["class_name"].isna().sum())
        LOAD_AUDIT.append({"metadata_file": str(metadata), "rows_in_metadata": raw_rows,
                           "rows_without_taxonomy_match": taxonomy_unmatched,
                           "rows_without_image_file": missing, "rows_without_supported_label": unlabeled})
        if missing:
            print(f"warning: {missing} metadata rows have no image file in {base}; dropped")
        df = df.dropna(subset=["path", "class_name"]).copy()
        df = df[df["class_name"].notna()].copy()
        df["patient_group"] = df["dataset"] + ":" + df["patient_group"].astype(str)
        df["source_dataset"] = df["dataset"]
        frames.append(df)

    if not frames:
        raise ValueError(f"No supported labeled images found under {root}")
    combined = pd.concat(frames, ignore_index=True)
    corrupt_paths = []
    if validate_images:
        for path in combined.path.drop_duplicates():
            try:
                with Image.open(path) as im:
                    im.verify()
            except (OSError, ValueError) as exc:
                corrupt_paths.append((path, str(exc)))
        if corrupt_paths:
            bad = {path for path, _ in corrupt_paths}
            combined = combined[~combined.path.isin(bad)].copy()
            print(f"warning: excluded {len(bad)} corrupt or unreadable image files")
    LOAD_AUDIT.append({"corrupt_image_files_excluded": len(corrupt_paths),
                       "corrupt_examples": [{"path": p, "error": e} for p, e in corrupt_paths[:20]],
                       "rows_after_file_and_label_validation": int(len(combined))})
    global CLASSES, SUPERCLASSES, MAIN_CLASSES
    if taxonomy is None:
        # PAD-only use still shares the fixed DERM taxonomy with an empty image set.
        raise ValueError("DERM12345 metadata is required to establish the unified 41-class taxonomy")
    _, SUPERCLASSES, MAIN_CLASSES, CLASSES = taxonomy
    combined["label"] = combined["class_name"].map({c: i for i, c in enumerate(CLASSES)})
    combined["superclass"] = combined["superclass_name"].map({c: i for i, c in enumerate(SUPERCLASSES)})
    combined["main_class"] = combined["main_class_name"].map({c: i for i, c in enumerate(MAIN_CLASSES)})
    combined["subclass_target"] = combined["label"]
    print("combined image counts:", combined.groupby(["dataset", "class_name"]).size().to_dict())
    return combined


def split(df: pd.DataFrame, seed=42):
    """Keep DERM12345's official test split; patient-split PAD and DERM train rows."""
    from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
    global SPLIT_AUDIT
    SPLIT_AUDIT = {}
    parts = {"train": [], "validation": [], "test": []}
    for name, source in df.groupby("dataset", sort=False):
        if name == "DERM12345" and "official_split" in source:
            official_test = source[source.official_split == "test"]
            rest = source[source.official_split == "train"]
            test_groups = set(official_test.patient_group)
            overlap = rest[rest.patient_group.isin(test_groups)]
            # The published split notes exceptions for very rare classes. Keep its
            # test rows intact and exclude all same-patient training rows.
            rest = rest[~rest.patient_group.isin(test_groups)]
            SPLIT_AUDIT[name] = {
                "official_test_rows": len(official_test),
                "overlapping_patient_groups_removed_from_train_pool": sorted(overlap.patient_group.unique().tolist()),
                "overlapping_rows_removed_from_train_pool": len(overlap),
            }
            tr_idx, va_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(rest, groups=rest.patient_group))
            parts["train"].append(rest.iloc[tr_idx]); parts["validation"].append(rest.iloc[va_idx]); parts["test"].append(official_test)
        else:
            trval, test = next(StratifiedGroupKFold(7, shuffle=True, random_state=seed).split(source, source.label, source.patient_group))
            rest = source.iloc[trval]
            tr, va = next(StratifiedGroupKFold(6, shuffle=True, random_state=seed).split(rest, rest.label, rest.patient_group))
            parts["train"].append(rest.iloc[tr]); parts["validation"].append(rest.iloc[va]); parts["test"].append(source.iloc[test])
            SPLIT_AUDIT[name] = {"split_method": "StratifiedGroupKFold", "patient_group": "dataset-scoped patient_group"}
    return tuple(pd.concat(parts[key]).sample(frac=1, random_state=seed).reset_index(drop=True)
                 for key in ("train", "validation", "test"))


def class_weights(labels, n_classes=None) -> np.ndarray:
    n_classes = n_classes or len(CLASSES)
    cnt = np.bincount(labels, minlength=n_classes).astype(float)
    w = cnt.sum() / (n_classes * np.clip(cnt, 1, None))
    return w / w.mean()


class SkinDataset:
    def __init__(self, df, tf):
        self.paths = df["path"].tolist()
        self.targets = df[["label", "main_class", "superclass"]].to_numpy(dtype=np.int64)
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as image:
            image = ImageOps.exif_transpose(image)
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                image = Image.alpha_composite(background, rgba).convert("RGB")
            else:
                image = image.convert("RGB")
            image = image.copy()
        return self.tf(image), self.targets[i]
