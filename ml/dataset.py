"""PAD-UFES-20 loading and PATIENT-level splitting (images of one patient never cross splits, which avoids leakage)."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]


def load_metadata(root) -> pd.DataFrame:
    """root contains metadata.csv and the imgs_part_* folders (as in the Mendeley download)."""
    root = Path(root)
    df = pd.read_csv(root / "metadata.csv")
    df["diagnostic"] = df["diagnostic"].replace({"BOD": "SCC"})  # Bowen's disease = SCC in situ
    files = {p.name: p for p in root.rglob("*.png")}
    df["path"] = df["img_id"].map(files)
    missing = df["path"].isna().sum()
    if missing:
        print(f"warning: {missing} metadata rows have no image file and were dropped")
    df = df.dropna(subset=["path"]).reset_index(drop=True)
    df = df[df["diagnostic"].isin(CLASSES)].reset_index(drop=True)
    df["label"] = df["diagnostic"].map({c: i for i, c in enumerate(CLASSES)})
    return df


def split(df: pd.DataFrame, seed=42):
    """~70/15/15, stratified by class, grouped by patient_id."""
    from sklearn.model_selection import StratifiedGroupKFold
    g = df["patient_id"]
    trval, test = next(StratifiedGroupKFold(7, shuffle=True, random_state=seed).split(df, df["label"], g))
    rest = df.iloc[trval]
    tr, va = next(StratifiedGroupKFold(6, shuffle=True, random_state=seed).split(rest, rest["label"], rest["patient_id"]))
    return rest.iloc[tr], rest.iloc[va], df.iloc[test]


def class_weights(labels) -> np.ndarray:
    cnt = np.bincount(labels, minlength=len(CLASSES)).astype(float)
    w = cnt.sum() / (len(CLASSES) * np.clip(cnt, 1, None))
    return w / w.mean()


class SkinDataset:
    def __init__(self, df, tf):
        self.paths, self.labels, self.tf = df["path"].tolist(), df["label"].tolist(), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i]
