from app.ml.archs import ARCHS, build


def test_swin_t_is_available_and_returns_six_pad_ufes20_logits():
    import torch

    assert "swin_t" in ARCHS
    model, target_layer = build("swin_t", n_classes=6, pretrained=False)
    model.eval()
    with torch.inference_mode():
        logits = model(torch.zeros(1, 3, 224, 224))

    assert target_layer is None
    assert tuple(logits.shape) == (1, 6)
