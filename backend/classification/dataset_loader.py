
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METADATA_PATH = PROJECT_ROOT / "metadata.csv"
IMAGE_ROOT = PROJECT_ROOT / "images"

CLASS_NAMES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]

CLASS_TO_INDEX = {
    name: index for index, name in enumerate(CLASS_NAMES)
}

IMAGE_SIZE = 224


def build_image_index():
    """Build an index of image filenames and their paths."""
    image_index = {}

    for image_path in IMAGE_ROOT.rglob("*"):
        if image_path.is_file() and image_path.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }:
            image_index[image_path.name] = image_path

    return image_index


def load_metadata():
    """Load metadata and match each record to its image."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_ROOT}"
        )

    df = pd.read_csv(METADATA_PATH, encoding="latin1")

    required_columns = {"patient_id", "img_id", "diagnostic"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df = df.dropna(
        subset=["patient_id", "img_id", "diagnostic"]
    ).copy()

    df["patient_id"] = df["patient_id"].astype(str).str.strip()
    df["img_id"] = df["img_id"].astype(str).str.strip()
    df["diagnostic"] = (
        df["diagnostic"].astype(str).str.strip().str.upper()
    )

    df = df[df["diagnostic"].isin(CLASS_NAMES)].copy()

    image_index = build_image_index()

    df["image_path"] = df["img_id"].map(image_index)

    missing_images = df["image_path"].isna().sum()

    if missing_images:
        print(f"Warning: {missing_images} images were not found.")

    df = df.dropna(subset=["image_path"]).reset_index(drop=True)

    df["label"] = df["diagnostic"].map(CLASS_TO_INDEX)

    if df.empty:
        raise ValueError("No valid image records were found.")

    return df


def split_by_patient(
    df,
    test_size=0.15,
    validation_size=0.15,
    random_state=42,
):
    """
    Split records by patient.

    Test size is 15% of the complete dataset.
    Validation size is 15% of the complete dataset.
    Remaining records are used for training.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1.")

    if test_size + validation_size >= 1:
        raise ValueError("Combined split sizes must be below 1.")

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )

    train_val_indices, test_indices = next(
        first_split.split(
            df,
            groups=df["patient_id"],
        )
    )

    train_val_df = df.iloc[train_val_indices].copy()
    test_df = df.iloc[test_indices].copy()

    relative_validation_size = (
        validation_size / (1 - test_size)
    )

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=relative_validation_size,
        random_state=random_state,
    )

    train_indices, validation_indices = next(
        second_split.split(
            train_val_df,
            groups=train_val_df["patient_id"],
        )
    )

    train_df = train_val_df.iloc[train_indices].copy()
    validation_df = train_val_df.iloc[validation_indices].copy()

    train_patients = set(train_df["patient_id"])
    validation_patients = set(validation_df["patient_id"])
    test_patients = set(test_df["patient_id"])

    assert train_patients.isdisjoint(validation_patients)
    assert train_patients.isdisjoint(test_patients)
    assert validation_patients.isdisjoint(test_patients)

    return (
        train_df.reset_index(drop=True),
        validation_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


class SkinDiseaseDataset(Dataset):
    """PAD-UFES-20 image classification dataset."""

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image_path = Path(row["image_path"])

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = int(row["label"])

        return image, label


def get_transforms():
    """Return ImageNet-normalized image transforms."""
    training_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    evaluation_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return training_transform, evaluation_transform
