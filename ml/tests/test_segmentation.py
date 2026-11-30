import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from segmentation_model import UNet, segmentation_metrics
from train_segmentation import pair_files, split_pairs


def test_pair_files_joins_isic_segmentation_suffix(tmp_path):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    Image.new("RGB", (32, 32), "white").save(images / "ISIC_0000001.jpg")
    Image.new("L", (32, 32), 255).save(masks / "ISIC_0000001_Segmentation.png")
    pairs = pair_files(images, masks)
    assert len(pairs) == 1
    assert pairs[0][0].stem == "ISIC_0000001"


def test_pair_files_rejects_unmatched_annotations(tmp_path):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    Image.new("RGB", (32, 32), "white").save(images / "image_a.jpg")
    Image.new("L", (32, 32), 255).save(masks / "different_mask.png")
    try:
        pair_files(images, masks)
    except ValueError as exc:
        assert "no image/mask pairs" in str(exc).lower() or "mismatch" in str(exc).lower()
    else:
        raise AssertionError("unmatched image and mask should fail")


def test_split_pairs_is_reproducible_and_disjoint():
    pairs = [(Path(f"i{i}"), Path(f"m{i}")) for i in range(20)]
    train_a, val_a = split_pairs(pairs, seed=42)
    train_b, val_b = split_pairs(pairs, seed=42)
    assert train_a == train_b and val_a == val_b
    assert set(train_a).isdisjoint(val_a)
    assert len(train_a) + len(val_a) == len(pairs)


def test_unet_preserves_spatial_shape():
    model = UNet(features=(8, 16, 32, 64))
    result = model(torch.zeros((1, 3, 128, 128)))
    assert result.shape == (1, 1, 128, 128)


def test_segmentation_metrics_match_known_mask():
    truth = np.zeros((1, 4, 4), dtype=np.float32)
    truth[0, :2, :2] = 1
    predicted = truth.copy()
    predicted[0, 0, 2] = 1
    metrics = segmentation_metrics(predicted, truth, threshold=0.5)
    assert metrics["image_count"] == 1
    assert abs(metrics["per_image"]["dice"]["mean"] - 8 / 9) < 1e-6
    assert abs(metrics["per_image"]["iou"]["mean"] - 4 / 5) < 1e-6
    assert abs(metrics["per_image"]["sensitivity"]["mean"] - 1.0) < 1e-6
    assert abs(metrics["per_image"]["specificity"]["mean"] - 11 / 12) < 1e-6
