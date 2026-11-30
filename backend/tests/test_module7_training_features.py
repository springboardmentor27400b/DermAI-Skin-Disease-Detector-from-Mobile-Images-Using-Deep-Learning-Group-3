from collections import OrderedDict
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler, SequentialSampler

from classification import model_factory
from classification.model_factory import build_model, configure_finetuning
from classification.train_engine import (
    FocalLoss,
    build_loss_function,
    calculate_class_weights,
    calculate_sample_weights,
    create_dataloaders,
)
from classification.dataset_loader import CLASS_NAMES


# ---------------------------------------------------------
# SMALL MOCK MODELS - NO PRETRAINED DOWNLOADS
# ---------------------------------------------------------

class TinyResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(4, 4)
        self.layer2 = nn.Linear(4, 4)
        self.layer3 = nn.Linear(4, 4)
        self.layer4 = nn.Linear(4, 4)
        self.fc = nn.Linear(4, 3)


class TinyDenseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(OrderedDict([
            ("denseblock1", nn.Linear(4, 4)),
            ("transition1", nn.Linear(4, 4)),
            ("denseblock2", nn.Linear(4, 4)),
            ("norm5", nn.Linear(4, 4)),
        ]))
        self.classifier = nn.Linear(4, 3)


class TinyFeatureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(4, 4),
            nn.Linear(4, 4),
            nn.Linear(4, 4),
        )
        self.classifier = nn.Sequential(
            nn.Identity(),
            nn.Linear(4, 3),
        )


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layers = nn.Sequential(
            nn.Linear(4, 4),
            nn.Linear(4, 4),
            nn.Linear(4, 4),
        )
        self.heads = nn.Linear(4, 3)


class TinySwin(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(4, 4),
            nn.Linear(4, 4),
            nn.Linear(4, 4),
        )
        self.head = nn.Linear(4, 3)


def make_tiny_model(model_name):
    if model_name == "resnet50":
        return TinyResNet()

    if model_name == "densenet121":
        return TinyDenseNet()

    if model_name in {
        "efficientnet_b0",
        "mobilenet_v3_large",
        "convnext_tiny",
    }:
        return TinyFeatureModel()

    if model_name == "vit_b_16":
        return TinyViT()

    if model_name == "swin_t":
        return TinySwin()

    raise ValueError(model_name)


MODEL_NAMES = [
    "resnet50",
    "densenet121",
    "efficientnet_b0",
    "mobilenet_v3_large",
    "convnext_tiny",
    "vit_b_16",
    "swin_t",
]


# ---------------------------------------------------------
# TRANSFER LEARNING
# ---------------------------------------------------------

def test_pretrained_weights_are_selected(monkeypatch):
    received = {}

    def fake_builder(weights=None):
        received["weights"] = weights
        return TinyResNet()

    monkeypatch.setitem(
        model_factory.MODEL_CONFIGS,
        "resnet50",
        {
            "builder": fake_builder,
            "weights": "MOCK_IMAGENET_WEIGHTS",
        },
    )

    model = build_model("resnet50", num_classes=5, pretrained=True)

    assert received["weights"] == "MOCK_IMAGENET_WEIGHTS"
    assert model.fc.out_features == 5


def test_pretrained_false_disables_weights(monkeypatch):
    received = {}

    def fake_builder(weights=None):
        received["weights"] = weights
        return TinyResNet()

    monkeypatch.setitem(
        model_factory.MODEL_CONFIGS,
        "resnet50",
        {
            "builder": fake_builder,
            "weights": "MOCK_IMAGENET_WEIGHTS",
        },
    )

    build_model("resnet50", num_classes=5, pretrained=False)

    assert received["weights"] is None


def test_build_model_rejects_invalid_class_count():
    with pytest.raises(ValueError):
        build_model("resnet50", num_classes=1, pretrained=False)


def test_build_model_rejects_unknown_model():
    with pytest.raises(ValueError):
        build_model("unknown_model", num_classes=5, pretrained=False)


# ---------------------------------------------------------
# FINE-TUNING
# ---------------------------------------------------------

@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_feature_extraction_trains_only_classifier(model_name):
    model = make_tiny_model(model_name)

    configure_finetuning(
        model,
        model_name,
        strategy="feature_extraction",
    )

    if model_name == "resnet50":
        classifier = model.fc
    elif model_name == "densenet121":
        classifier = model.classifier
    elif model_name == "vit_b_16":
        classifier = model.heads
    elif model_name == "swin_t":
        classifier = model.head
    else:
        classifier = model.classifier[-1]

    assert all(p.requires_grad for p in classifier.parameters())

    classifier_parameter_ids = {
        id(parameter) for parameter in classifier.parameters()
    }

    backbone_parameters = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in classifier_parameter_ids
    ]

    assert all(not p.requires_grad for p in backbone_parameters)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_partial_finetuning_unfreezes_backbone(model_name):
    model = make_tiny_model(model_name)

    configure_finetuning(
        model,
        model_name,
        strategy="partial_finetune",
        unfreeze_last_n=1,
    )

    assert any(p.requires_grad for p in model.parameters())

    if model_name == "resnet50":
        assert all(p.requires_grad for p in model.layer4.parameters())
        assert all(not p.requires_grad for p in model.layer1.parameters())

    elif model_name == "densenet121":
        assert all(
            p.requires_grad
            for p in model.features.denseblock2.parameters()
        )
        assert all(
            not p.requires_grad
            for p in model.features.denseblock1.parameters()
        )

    elif model_name == "vit_b_16":
        assert all(
            p.requires_grad
            for p in model.encoder.layers[-1].parameters()
        )
        assert all(
            not p.requires_grad
            for p in model.encoder.layers[0].parameters()
        )

    else:
        assert all(
            p.requires_grad
            for p in model.features[-1].parameters()
        )
        assert all(
            not p.requires_grad
            for p in model.features[0].parameters()
        )


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_full_finetuning_trains_all_parameters(model_name):
    model = make_tiny_model(model_name)

    configure_finetuning(
        model,
        model_name,
        strategy="full_finetune",
    )

    assert all(p.requires_grad for p in model.parameters())


def test_finetuning_rejects_unknown_strategy():
    with pytest.raises(ValueError):
        configure_finetuning(
            TinyResNet(),
            "resnet50",
            strategy="invalid_strategy",
        )


def test_finetuning_rejects_invalid_unfreeze_count():
    with pytest.raises(ValueError):
        configure_finetuning(
            TinyResNet(),
            "resnet50",
            strategy="partial_finetune",
            unfreeze_last_n=0,
        )


# ---------------------------------------------------------
# FOCAL LOSS
# ---------------------------------------------------------

def test_focal_loss_returns_finite_value():
    loss_function = FocalLoss(gamma=2.0)

    inputs = torch.tensor([
        [2.0, 1.0, 0.5],
        [0.5, 2.0, 1.0],
    ])

    targets = torch.tensor([0, 1])

    loss = loss_function(inputs, targets)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_focal_loss_accepts_class_weights():
    loss_function = FocalLoss(
        alpha=torch.tensor([1.0, 2.0, 3.0]),
        gamma=2.0,
    )

    inputs = torch.randn(4, 3)
    targets = torch.tensor([0, 1, 2, 1])

    loss = loss_function(inputs, targets)

    assert torch.isfinite(loss)


def test_focal_loss_rejects_negative_gamma():
    with pytest.raises(ValueError):
        FocalLoss(gamma=-1.0)


# ---------------------------------------------------------
# WEIGHTED LOSS
# ---------------------------------------------------------

def test_cross_entropy_uses_class_weights():
    weights = torch.tensor([1.0, 2.0, 3.0])

    loss_function = build_loss_function(
        loss_type="cross_entropy",
        class_weights=weights,
        use_class_weights=True,
    )

    assert isinstance(loss_function, nn.CrossEntropyLoss)
    assert torch.equal(loss_function.weight, weights)


def test_cross_entropy_can_disable_class_weights():
    weights = torch.tensor([1.0, 2.0, 3.0])

    loss_function = build_loss_function(
        loss_type="cross_entropy",
        class_weights=weights,
        use_class_weights=False,
    )

    assert loss_function.weight is None


def test_focal_loss_factory_accepts_class_weights():
    weights = torch.tensor([1.0, 2.0, 3.0])

    loss_function = build_loss_function(
        loss_type="focal",
        class_weights=weights,
        use_class_weights=True,
    )

    assert isinstance(loss_function, FocalLoss)
    assert torch.equal(loss_function.alpha, weights)


def test_loss_factory_rejects_unknown_loss():
    with pytest.raises(ValueError):
        build_loss_function(loss_type="unknown_loss")


# ---------------------------------------------------------
# CLASS IMBALANCE
# ---------------------------------------------------------

def make_balanced_dataframe():
    labels = list(range(len(CLASS_NAMES))) * 2
    return pd.DataFrame({"label": labels})


def test_class_weights_are_finite_and_normalized():
    dataframe = make_balanced_dataframe()

    weights = calculate_class_weights(dataframe)

    assert len(weights) == len(CLASS_NAMES)
    assert torch.isfinite(weights).all()
    assert torch.allclose(
        weights.mean(),
        torch.tensor(1.0),
        atol=1e-5,
    )


def test_class_weights_reject_missing_class():
    dataframe = pd.DataFrame({"label": [0, 0, 1, 1]})

    with pytest.raises(ValueError):
        calculate_class_weights(dataframe)


def test_sample_weights_use_inverse_class_frequency():
    dataframe = pd.DataFrame({
        "label": [0, 0, 0, 1, 1, 2]
        + list(range(3, len(CLASS_NAMES)))
    })

    weights = calculate_sample_weights(dataframe)

    assert len(weights) == len(dataframe)
    assert weights.dtype == torch.double
    assert weights[0] == pytest.approx(1.0 / 3.0)
    assert weights[3] == pytest.approx(1.0 / 2.0)
    assert weights[5] == pytest.approx(1.0)


def test_sample_weights_reject_missing_class():
    dataframe = pd.DataFrame({"label": [0, 0, 1, 1]})

    with pytest.raises(ValueError):
        calculate_sample_weights(dataframe)


# ---------------------------------------------------------
# DATALOADER BALANCED SAMPLING
# ---------------------------------------------------------

def test_balanced_sampling_uses_weighted_sampler(monkeypatch):
    train_df = make_balanced_dataframe()
    validation_df = make_balanced_dataframe()
    test_df = make_balanced_dataframe()

    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self, dataframe, transform=None):
            self.dataframe = dataframe

        def __len__(self):
            return len(self.dataframe)

        def __getitem__(self, index):
            return torch.zeros(3, 8, 8), int(
                self.dataframe.iloc[index]["label"]
            )

    monkeypatch.setattr(
        "classification.train_engine.load_metadata",
        lambda: object(),
    )

    monkeypatch.setattr(
        "classification.train_engine.split_by_patient",
        lambda *args, **kwargs: (
            train_df,
            validation_df,
            test_df,
        ),
    )

    monkeypatch.setattr(
        "classification.train_engine.get_transforms",
        lambda: (None, None),
    )

    monkeypatch.setattr(
        "classification.train_engine.SkinDiseaseDataset",
        DummyDataset,
    )

    (
        returned_train_df,
        train_loader,
        validation_loader,
        returned_test_df,
        test_loader,
    ) = create_dataloaders(
        batch_size=4,
        use_balanced_sampling=True,
    )

    assert isinstance(train_loader.sampler, WeightedRandomSampler)
    assert len(train_loader.sampler.weights) == len(train_df)
    assert train_loader.sampler.num_samples == len(train_df)
    assert train_loader.sampler.replacement is True

    assert isinstance(validation_loader.sampler, SequentialSampler)
    assert isinstance(test_loader.sampler, SequentialSampler)

    assert len(returned_train_df) == len(train_df)
    assert len(returned_test_df) == len(test_df)


def test_balanced_sampling_disabled_does_not_use_weighted_sampler(
    monkeypatch,
):
    train_df = make_balanced_dataframe()
    validation_df = make_balanced_dataframe()
    test_df = make_balanced_dataframe()

    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self, dataframe, transform=None):
            self.dataframe = dataframe

        def __len__(self):
            return len(self.dataframe)

        def __getitem__(self, index):
            return torch.zeros(3, 8, 8), int(
                self.dataframe.iloc[index]["label"]
            )

    monkeypatch.setattr(
        "classification.train_engine.load_metadata",
        lambda: object(),
    )

    monkeypatch.setattr(
        "classification.train_engine.split_by_patient",
        lambda *args, **kwargs: (
            train_df,
            validation_df,
            test_df,
        ),
    )

    monkeypatch.setattr(
        "classification.train_engine.get_transforms",
        lambda: (None, None),
    )

    monkeypatch.setattr(
        "classification.train_engine.SkinDiseaseDataset",
        DummyDataset,
    )

    _, train_loader, _, _, _ = create_dataloaders(
        batch_size=4,
        use_balanced_sampling=False,
    )

    assert not isinstance(train_loader.sampler, WeightedRandomSampler)


# ---------------------------------------------------------
# END OF MODULE 7 TESTS
# ---------------------------------------------------------
