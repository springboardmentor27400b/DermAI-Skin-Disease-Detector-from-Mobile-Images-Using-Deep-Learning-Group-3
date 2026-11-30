import pytest
import torch

from segmentation.architectures.deeplabv3_plus import DeepLabV3Plus


def test_output_shape():
    model = DeepLabV3Plus(base_channels=8)
    image = torch.randn(1, 3, 256, 256)

    with torch.no_grad():
        output = model(image)

    assert output.shape == (1, 1, 256, 256)


def test_odd_dimensions():
    model = DeepLabV3Plus(base_channels=8)
    image = torch.randn(1, 3, 255, 257)

    with torch.no_grad():
        output = model(image)

    assert output.shape == (1, 1, 255, 257)


def test_rejects_small_images():
    model = DeepLabV3Plus(base_channels=8)
    image = torch.randn(1, 3, 16, 16)

    with pytest.raises(ValueError):
        model(image)


def test_rejects_non_four_dimensional_input():
    model = DeepLabV3Plus(base_channels=8)
    image = torch.randn(3, 256, 256)

    with pytest.raises(ValueError):
        model(image)


def test_bce_loss_and_backpropagation():
    model = DeepLabV3Plus(base_channels=8)
    image = torch.randn(1, 3, 64, 64)
    target = torch.randint(0, 2, (1, 1, 64, 64)).float()

    output = model(image)
    loss = torch.nn.BCEWithLogitsLoss()(output, target)
    loss.backward()

    assert torch.isfinite(loss)
    assert model.classifier.weight.grad is not None
