import pytest
import torch

from segmentation.architectures.attention_unet import AttentionUNet


def test_attention_unet_output_shape():
    model = AttentionUNet()
    image = torch.randn(1, 3, 256, 256)

    with torch.no_grad():
        output = model(image)

    assert output.shape == (1, 1, 256, 256)


def test_attention_unet_odd_dimensions():
    model = AttentionUNet()
    image = torch.randn(1, 3, 255, 257)

    with torch.no_grad():
        output = model(image)

    assert output.shape == (1, 1, 255, 257)


def test_attention_unet_rejects_invalid_dimensions():
    model = AttentionUNet()

    with pytest.raises(ValueError):
        model(torch.randn(1, 3, 8, 8))


def test_attention_unet_rejects_non_4d_input():
    model = AttentionUNet()

    with pytest.raises(ValueError):
        model(torch.randn(3, 256, 256))


def test_attention_unet_supports_backpropagation():
    model = AttentionUNet()
    image = torch.randn(1, 3, 64, 64)
    target = torch.rand(1, 1, 64, 64)

    output = model(image)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        output, target
    )
    loss.backward()

    assert loss.item() > 0
    assert model.final.weight.grad is not None
    assert model.att1.attention[1].weight.grad is not None
