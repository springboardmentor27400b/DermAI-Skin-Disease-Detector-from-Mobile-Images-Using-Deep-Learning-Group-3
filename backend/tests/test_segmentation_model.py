import pytest
from PIL import Image


def test_unet_forward_and_binary_mask_inference_are_deterministic_on_cpu():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from backend.ml.segmentation import UNet, predict_binary_mask

    model = UNet(base_channels=4).cpu().eval()
    loaded = {"model": model, "device": torch.device("cpu"), "input_size": 256, "threshold": 0.5, "model_version": "test"}
    image = Image.new("RGB", (512, 512), (150, 110, 90))
    first_mask, first_info = predict_binary_mask(image, loaded)
    second_mask, _ = predict_binary_mask(image, loaded)

    assert first_mask.shape == (512, 512)
    assert first_mask.dtype == bool
    assert (first_mask == second_mask).all()
    assert first_info["probabilities_calibrated"] is False


def test_external_unet_checkpoint_loads_only_with_matching_preprocessing(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from backend.ml.segmentation import UNet, load_segmentation_model

    model = UNet(base_channels=4)
    checkpoint = tmp_path / "external-unet.pt"
    torch.save({
        "architecture": "unet",
        "input_size": 256,
        "base_channels": 4,
        "pixel_range": "float_0_1_rgb",
        "model_state_dict": model.state_dict(),
        "model_version": "test-checkpoint",
    }, checkpoint)

    loaded = load_segmentation_model(checkpoint, device="cpu")
    assert loaded["model_version"] == "test-checkpoint"
    assert loaded["device"].type == "cpu"

    incompatible = tmp_path / "incompatible.pt"
    torch.save({
        "architecture": "unet",
        "input_size": 256,
        "base_channels": 4,
        "pixel_range": "imagenet_normalized",
        "model_state_dict": model.state_dict(),
    }, incompatible)
    with pytest.raises(ValueError, match="pixel_range"):
        load_segmentation_model(incompatible, device="cpu")
