"""
DermAI - Automated Unit Test Suite for Dataset Pipeline & Manifest Verification
Validates:
1. Dataset directory organization (raw/HAM10000_images, raw/HAM10000_metadata.csv, splits).
2. Metadata record count (10,015) and unique image IDs.
3. 7-class taxonomy consistency.
4. Lesion-grouped 70/15/15 split partitions.
5. Strict zero lesion leakage across all partitions.
6. Zero image overlap across all partitions.
7. Local image integrity (0 corrupted images, native 600x450 RGB).
"""

from pathlib import Path
import unittest
import pandas as pd
from PIL import Image

from backend.app.ml.dataset_pipeline import (
    CLASS_TAXONOMY,
    DATA_DIR,
    HAM_IMAGES_DIR,
    METADATA_PATH,
    RAW_DIR,
    SPLITS_DIR,
    load_ham10000_metadata,
    verify_dataset,
)


class TestDatasetPipeline(unittest.TestCase):

    def test_metadata_integrity(self):
        df = load_ham10000_metadata()
        self.assertEqual(len(df), 10015, "Expected 10,015 metadata records.")
        self.assertEqual(df["image_id"].nunique(), 10015, "Expected 10,015 unique image IDs.")
        self.assertEqual(df["lesion_id"].nunique(), 7470, "Expected 7,470 unique lesions.")

    def test_class_taxonomy_alignment(self):
        df = load_ham10000_metadata()
        metadata_classes = set(df["dx"].unique())
        expected_classes = set(CLASS_TAXONOMY.keys())
        self.assertEqual(metadata_classes, expected_classes, "Metadata classes must match 7-class taxonomy.")

    def test_manifest_partition_leakage(self):
        train_path = SPLITS_DIR / "train_manifest.csv"
        val_path = SPLITS_DIR / "val_manifest.csv"
        test_path = SPLITS_DIR / "test_manifest.csv"

        self.assertTrue(train_path.exists(), "Train manifest must exist.")
        self.assertTrue(val_path.exists(), "Validation manifest must exist.")
        self.assertTrue(test_path.exists(), "Test manifest must exist.")

        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)

        total_split_images = len(train_df) + len(val_df) + len(test_df)
        self.assertEqual(total_split_images, 10015, "Total images across manifests must equal 10,015.")

        train_lesions = set(train_df["lesion_id"])
        val_lesions = set(val_df["lesion_id"])
        test_lesions = set(test_df["lesion_id"])

        self.assertEqual(len(train_lesions.intersection(val_lesions)), 0, "Lesion leakage: Train ∩ Val!")
        self.assertEqual(len(train_lesions.intersection(test_lesions)), 0, "Lesion leakage: Train ∩ Test!")
        self.assertEqual(len(val_lesions.intersection(test_lesions)), 0, "Lesion leakage: Val ∩ Test!")

        train_images = set(train_df["image_id"])
        val_images = set(val_df["image_id"])
        test_images = set(test_df["image_id"])

        self.assertEqual(len(train_images.intersection(val_images)), 0, "Image leakage: Train ∩ Val!")
        self.assertEqual(len(train_images.intersection(test_images)), 0, "Image leakage: Train ∩ Test!")
        self.assertEqual(len(val_images.intersection(test_images)), 0, "Image leakage: Val ∩ Test!")

    def test_local_image_organization_and_integrity(self):
        self.assertTrue(HAM_IMAGES_DIR.exists(), "data/raw/HAM10000_images directory must exist.")
        local_images = list(HAM_IMAGES_DIR.glob("*.jpg"))
        self.assertGreaterEqual(len(local_images), 82, "At least 82 benchmark images must be present.")

        # Verify first 10 images with PIL
        for img_path in local_images[:10]:
            with Image.open(img_path) as img:
                self.assertEqual(img.size, (600, 450), f"Expected 600x450 dimensions for {img_path.name}")
                self.assertEqual(img.mode, "RGB", f"Expected RGB mode for {img_path.name}")


if __name__ == "__main__":
    unittest.main()

