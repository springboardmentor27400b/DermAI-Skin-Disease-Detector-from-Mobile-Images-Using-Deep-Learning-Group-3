from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from backend.ml.train_segmentation import (
    LesionMaskDataset,
    discover_pairs,
    dice_iou_from_binary,
    evaluate,
    select_threshold,
    split_pairs,
    write_manifests,
)


def _write_pair(image_dir: Path, mask_dir: Path, index: int) -> None:
    image = Image.new("RGB", (40, 32), (185, 120 + index % 20, 90))
    ImageDraw.Draw(image).rectangle((0, 0, index + 1, 4), fill=(index * 10, 0, 255 - index * 10))
    mask = Image.new("L", (40, 32), 0)
    ImageDraw.Draw(mask).ellipse((8 + index % 4, 7, 25 + index % 4, 24), fill=255)
    image.save(image_dir / f"ISIC_{index:07d}.jpg", quality=90)
    mask.save(mask_dir / f"ISIC_{index:07d}_segmentation.png")


def test_task1_pair_audit_split_manifests_and_binary_metrics(tmp_path):
    image_dir, mask_dir = tmp_path / "images", tmp_path / "masks"
    image_dir.mkdir(); mask_dir.mkdir()
    for index in range(20):
        _write_pair(image_dir, mask_dir, index)

    pairs = discover_pairs(image_dir, mask_dir)
    splits = split_pairs(pairs, seed=42)
    assert {name: len(rows) for name, rows in splits.items()} == {
        "train": 14, "validation": 3, "test": 3
    }
    assert not ({p.image_sha256 for p in splits["train"]} & {p.image_sha256 for p in splits["test"]})
    manifest_hashes = write_manifests(splits, tmp_path / "manifests")
    assert set(manifest_hashes) == {"train", "validation", "test"}

    images, masks = next(iter(torch.utils.data.DataLoader(
        LesionMaskDataset(splits["train"], training=False), batch_size=2
    )))
    assert images.shape == (2, 3, 256, 256)
    assert masks.shape == (2, 1, 256, 256)
    assert set(torch.unique(masks).tolist()) == {0.0, 1.0}

    perfect = torch.tensor([[0, 1], [1, 0]])
    assert dice_iou_from_binary(perfect, perfect) == (1.0, 1.0)
    empty = torch.zeros((2, 2), dtype=torch.uint8)
    assert dice_iou_from_binary(empty, empty) == (1.0, 1.0)


def test_task1_pair_audit_rejects_missing_and_nonbinary_masks(tmp_path):
    image_dir, mask_dir = tmp_path / "images", tmp_path / "masks"
    image_dir.mkdir(); mask_dir.mkdir()
    Image.new("RGB", (40, 32), (180, 120, 90)).save(image_dir / "ISIC_0000001.jpg", quality=90)
    with pytest.raises(ValueError, match="missing masks"):
        discover_pairs(image_dir, mask_dir)

    bad_mask = Image.new("L", (40, 32), 64)
    bad_mask.save(mask_dir / "ISIC_0000001_segmentation.png")
    with pytest.raises(ValueError, match="not binary"):
        discover_pairs(image_dir, mask_dir)


def test_validation_threshold_search_matches_single_threshold_metrics():
    logits = torch.tensor([
        [[[-2.0, 2.0], [-1.0, 3.0]]],
        [[[1.0, -1.0], [2.0, -2.0]]],
    ])
    masks = torch.tensor([
        [[[0.0, 1.0], [0.0, 1.0]]],
        [[[1.0, 0.0], [1.0, 0.0]]],
    ])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(logits, masks), batch_size=1)

    class IdentityLogits(torch.nn.Module):
        def forward(self, value):
            return value

    model = IdentityLogits()
    threshold, search = select_threshold(model, loader, torch.device("cpu"))
    assert len(search["candidates"]) == 5
    assert threshold == search["selected"]["threshold"]
    for candidate in search["candidates"]:
        single_pass = evaluate(model, loader, candidate["threshold"], torch.device("cpu"))
        assert candidate["mean_dice"] == pytest.approx(single_pass["mean_dice"])
        assert candidate["mean_iou"] == pytest.approx(single_pass["mean_iou"])
