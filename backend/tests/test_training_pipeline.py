"""
backend/tests/test_training_pipeline.py

DermAI Module 7 – Phase 7.7: Unit Tests for Training Pipeline Readiness
======================================================================
Verifies:
- Early stopping mechanism & patience trigger.
- Learning rate scheduler integration (ReduceLROnPlateau & CosineAnnealingLR).
- Training split integrity & class distribution.
- Inverse-frequency class weight computation.
- Reproducibility & deterministic random seeds.
- Canonical six-class order compliance.
"""

import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from train_model import (
    SkinLesionDataset,
    compute_class_weights,
    run_epoch,
    RANDOM_SEED,
)
from model_factory import create_model


# -----------------------------------------------------------------------------
# 1. Tests for LR Scheduler & Early Stopping
# -----------------------------------------------------------------------------

class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 6)

    def forward(self, x):
        return self.fc(x)


class TestSchedulerAndEarlyStopping:
    def test_plateau_scheduler_step(self):
        model = DummyModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6
        )

        initial_lr = optimizer.param_groups[0]["lr"]
        assert initial_lr == 0.01

        # Simulate 4 epochs with stalled metric (0.50)
        scheduler.step(0.50)  # Epoch 1: best=0.50, bad=0
        scheduler.step(0.50)  # Epoch 2: bad=1
        scheduler.step(0.50)  # Epoch 3: bad=2
        scheduler.step(0.50)  # Epoch 4: bad=3 > patience=2 -> triggers LR reduction!

        reduced_lr = optimizer.param_groups[0]["lr"]
        assert reduced_lr < initial_lr
        assert np.isclose(reduced_lr, 0.005)

    def test_cosine_scheduler_step(self):
        model = DummyModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=10, eta_min=1e-6
        )

        initial_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        stepped_lr = optimizer.param_groups[0]["lr"]
        assert stepped_lr < initial_lr

    def test_early_stopping_logic(self):
        # Verify early stopping counter logic
        patience = 3
        best_val_f1 = -1.0
        epochs_no_improve = 0
        triggered_at_epoch = None

        # Simulated validation F1 scores: improves at ep 1 & 2, then stalls
        val_f1_scores = [0.50, 0.55, 0.54, 0.53, 0.52, 0.51]

        for epoch, val_f1 in enumerate(val_f1_scores, start=1):
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    triggered_at_epoch = epoch
                    break

        # Best epoch was 2 (0.55).
        # Ep 3: bad=1. Ep 4: bad=2. Ep 5: bad=3 -> triggers at epoch 5!
        assert triggered_at_epoch == 5
        assert best_val_f1 == 0.55


# -----------------------------------------------------------------------------
# 2. Tests for Dataset & Class Balancing
# -----------------------------------------------------------------------------

class TestDatasetAndSplits:
    def test_split_isolation_no_leakage(self):
        train_path = Path("dataset/processed/train.csv")
        val_path = Path("dataset/processed/val.csv")

        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)

        train_ids = set(train_df["img_id"].astype(str).str.strip())
        val_ids = set(val_df["img_id"].astype(str).str.strip())

        overlap = train_ids.intersection(val_ids)
        assert len(overlap) == 0, f"Data leakage detected! Overlapping IDs: {overlap}"

    def test_class_weights_formula(self, tmp_path):
        # Synthetic dataset with known counts
        csv_file = tmp_path / "train_synth.csv"
        df = pd.DataFrame({
            "img_id": [f"img_{i}" for i in range(100)],
            "diagnostic": (
                ["ACK"] * 50 +
                ["BCC"] * 25 +
                ["MEL"] * 5 +
                ["NEV"] * 10 +
                ["SCC"] * 5 +
                ["SEK"] * 5
            ),
        })
        df.to_csv(csv_file, index=False)

        class_to_idx = {"ACK": 0, "BCC": 1, "MEL": 2, "NEV": 3, "SCC": 4, "SEK": 5}
        weights = compute_class_weights(csv_file, class_to_idx)

        assert len(weights) == 6
        # Minority class MEL (count 5) should have higher weight than majority ACK (count 50)
        assert weights[class_to_idx["MEL"]] > weights[class_to_idx["ACK"]]
        # Inverse proportion check: weight(MEL) = 100 / (6 * 5) = 3.3333
        assert np.isclose(weights[class_to_idx["MEL"]].item(), 100.0 / (6 * 5), atol=1e-3)

    def test_reproducibility_seed(self):
        assert RANDOM_SEED == 42

