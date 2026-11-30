import pytest
import torch

from segmentation.architectures.unet_plus_plus import UNetPlusPlus


def test_unet_plus_plus_output_shape():
    model = UNetPlusPlus()
    image = torch.randn(1, 3, 256, 256)

    with torch.no_grad():
        output = model(image)

    assert output.shape == (1, 1, 256, 256)


def test_unet_plus_plus_odd_dimensions():
    model = UNetPlusPlus()
    image = torch.randn(1, 3, 255, 257)

    with torch.no_grad():
        output = model(image)

    assert output.shape == (1, 1, 255, 257)


def test_unet_plus_plus_rejects_invalid_dimensions():
    model = UNetPlusPlus()

    with pytest.raises(ValueError):
        model(torch.randn(1, 3, 8, 8))


def test_unet_plus_plus_rejects_non_4d_input():
    model = UNetPlusPlus()

    with pytest.raises(ValueError):
        model(torch.randn(3, 256, 256))


def test_unet_plus_plus_supports_backpropagation():
    model = UNetPlusPlus()
    image = torch.randn(1, 3, 64, 64)
    target = torch.rand(1, 1, 64, 64)

    output = model(image)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        output, target
    )
    loss.backward()

    assert loss.item() > 0
    assert model.final.weight.grad is not None
