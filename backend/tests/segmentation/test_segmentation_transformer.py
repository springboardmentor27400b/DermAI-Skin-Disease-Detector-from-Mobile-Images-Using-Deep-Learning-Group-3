import pytest
import torch

from segmentation.architectures.segmentation_transformer import (
    SegmentationTransformer,
)


def test_transformer_output_shape():
    model = SegmentationTransformer()
    image = torch.randn(1, 3, 256, 256)

    output = model(image)

    assert output.shape == (1, 1, 256, 256)


def test_transformer_odd_dimensions():
    model = SegmentationTransformer()
    image = torch.randn(1, 3, 255, 257)

    output = model(image)

    assert output.shape == (1, 1, 255, 257)


def test_transformer_rejects_small_images():
    model = SegmentationTransformer()
    image = torch.randn(1, 3, 8, 8)

    with pytest.raises(ValueError):
        model(image)


def test_transformer_rejects_non_4d_input():
    model = SegmentationTransformer()
    image = torch.randn(3, 256, 256)

    with pytest.raises(ValueError):
        model(image)


def test_transformer_supports_backpropagation():
    model = SegmentationTransformer()
    image = torch.randn(1, 3, 256, 256)
    target = torch.randint(0, 2, (1, 1, 256, 256)).float()

    output = model(image)
    loss = torch.nn.BCEWithLogitsLoss()(output, target)

    loss.backward()

    assert model.patch_embedding.weight.grad is not None
    assert model.patch_embedding.weight.grad.abs().sum() > 0
