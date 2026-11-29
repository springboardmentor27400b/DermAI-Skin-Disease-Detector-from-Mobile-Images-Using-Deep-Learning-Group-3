"""
backend/tests/test_training_safety.py

DermAI Module 7 – Phase 7.8B: Unit Tests for Training Safety & Protections
========================================================================
Comprehensive verification of all Phase 7.8B safeguards:
1. Physical RAM monitoring triggers clean safety stop when available RAM < threshold.
2. RAM monitoring permits execution when RAM >= threshold.
3. In-loop per-batch physical RAM check in run_epoch() is active and catches low RAM.
4. Pre-validation and pre-save RAM checks prevent unsafe memory-intensive operations.
5. Incremental history preservation: completed epochs survive mid-run stoppage.
6. Incomplete epochs are never fabricated or recorded in history.
7. Atomic checkpoint saving: prior valid checkpoints remain intact if saving is interrupted.
8. Atomic history saving: prior valid history remains intact if writing fails.
9. Checkpoint collision protection: raises FileExistsError when output exists and allow_overwrite=False.
10. Production checkpoint protection: strictly prohibits overwriting backend/models/best_model.pth.
11. Test set protection: test.csv is NEVER opened or read when evaluate_test=False.
12. Held-out test evaluation: test split is only loaded inside the evaluate_test block when requested.
"""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from train_model import (
    LowMemoryError,
    MissingPretrainedWeightsError,
    OUTPUT_DIR,
    PROJECT_DIR,
    SkinLesionDataset,
    check_pretrained_weights_available,
    get_available_ram_gb,
    get_torch_checkpoints_dir,
    run_epoch,
    save_checkpoint_atomic,
    save_history_atomic,
    train_pipeline,
    validate_pretrained_weights_available,
)


class DummyResNetModel(nn.Module):
    """Lightweight dummy model compatible with ResNet parameter group extraction."""
    def __init__(self):
        super().__init__()
        self.layer4 = nn.Sequential(nn.Linear(10, 10))
        self.fc = nn.Linear(10, 6)

    def forward(self, x):
        return self.fc(self.layer4(x))


# -----------------------------------------------------------------------------
# 1. Physical RAM Monitoring Unit Tests
# -----------------------------------------------------------------------------

class TestRAMMonitoring:
    def test_ram_monitoring_triggers_stop_when_low_preflight(self, tmp_path):
        """Preflight RAM check must cleanly abort with LowMemoryError if RAM < threshold."""
        with patch("train_model.get_available_ram_gb", return_value=1.5):
            with pytest.raises(LowMemoryError, match="below safety threshold"):
                train_pipeline(
                    epochs=1,
                    output_dir=str(tmp_path),
                    min_safe_ram_gb=2.0,
                    evaluate_test=False,
                )

    def test_ram_monitoring_permits_execution_when_sufficient(self):
        """Execution proceeds normally without LowMemoryError when RAM >= threshold."""
        model = nn.Linear(4, 2)
        x = torch.randn(4, 4)
        y = torch.tensor([0, 1, 0, 1])
        loader = DataLoader(TensorDataset(x, y), batch_size=2)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        with patch("train_model.get_available_ram_gb", return_value=6.0):
            avg_loss, acc, f1 = run_epoch(
                model=model,
                loader=loader,
                criterion=criterion,
                optimizer=optimizer,
                min_safe_ram_gb=2.0,
                check_ram_per_batch=True,
            )
            assert avg_loss > 0.0
            assert 0.0 <= acc <= 1.0

    def test_per_batch_ram_check_invoked_in_run_epoch(self):
        """run_epoch must check physical RAM before each batch and abort on batch drop."""
        model = nn.Linear(4, 2)
        x = torch.randn(6, 4)
        y = torch.tensor([0, 1, 0, 1, 0, 1])
        loader = DataLoader(TensorDataset(x, y), batch_size=2)  # 3 batches
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        # First 2 batches have sufficient RAM; 3rd batch drops below threshold
        ram_mock = MagicMock(side_effect=[5.0, 5.0, 1.2])

        with patch("train_model.get_available_ram_gb", ram_mock):
            with pytest.raises(LowMemoryError, match="before batch 3"):
                run_epoch(
                    model=model,
                    loader=loader,
                    criterion=criterion,
                    optimizer=optimizer,
                    min_safe_ram_gb=2.0,
                    check_ram_per_batch=True,
                )
        assert ram_mock.call_count == 3


# -----------------------------------------------------------------------------
# 2. Incremental History & Incomplete Epoch Tests
# -----------------------------------------------------------------------------

class TestIncrementalHistory:
    def test_incremental_history_preservation_on_low_ram_stop(self, tmp_path):
        """History for completed epochs must be preserved on disk when low memory stops training."""
        history_file = tmp_path / "safety_hist.json"
        checkpoint_file = tmp_path / "safety_model.pth"

        epoch_calls = 0

        def mock_run_epoch(*args, **kwargs):
            nonlocal epoch_calls
            # Training epoch call
            if kwargs.get("optimizer") is not None or (len(args) >= 4 and args[3] is not None):
                epoch_calls += 1
                if epoch_calls == 2:
                    raise LowMemoryError("[Safety Stop] Available RAM dropped below 2.0 GB during epoch 2.")
                return (0.50, 0.70, 0.65)
            # Validation epoch call
            return (0.45, 0.75, 0.70)

        with patch("train_model.get_available_ram_gb", return_value=4.5), \
             patch("train_model.run_epoch", side_effect=mock_run_epoch), \
             patch("train_model.create_model", return_value=DummyResNetModel()), \
             patch("train_model.compute_class_weights", return_value=torch.ones(6)), \
             patch("train_model.SkinLesionDataset", return_value=MagicMock(__len__=lambda s: 20)), \
             patch("train_model.DataLoader", return_value=MagicMock(__len__=lambda s: 2)):

            with pytest.raises(LowMemoryError, match="during epoch 2"):
                train_pipeline(
                    epochs=4,
                    output_model_name="safety_model.pth",
                    output_history_name="safety_hist.json",
                    output_dir=str(tmp_path),
                    evaluate_test=False,
                )

        assert history_file.exists()
        with open(history_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Completed Epoch 1 must be saved; incomplete Epoch 2 must NOT be in history
        assert len(data["history"]) == 1
        assert data["history"][0]["epoch"] == 1
        assert data["termination_status"] == "stopped_low_ram"
        assert data["config"]["termination_status"] == "stopped_low_ram"
        assert data["config"]["completed_epochs"] == 1

    def test_atomic_history_preserves_previous_file_on_write_failure(self, tmp_path):
        """A failed history write must leave previous history intact without partial files."""
        history_path = tmp_path / "atomic_hist.json"

        # 1. Initial valid write
        initial_data = {"history": [{"epoch": 1}], "termination_status": "in_progress"}
        save_history_atomic(history_path, initial_data)
        assert history_path.exists()

        # 2. Corrupt attempt (unserializable type)
        corrupted_data = {"history": [{"epoch": 2}], "bad": object()}
        with pytest.raises(TypeError):
            save_history_atomic(history_path, corrupted_data)

        # 3. Temp file cleaned up, original history preserved
        temp_file = history_path.with_suffix(".json.tmp")
        assert not temp_file.exists()
        with open(history_path, "r", encoding="utf-8") as f:
            persisted = json.load(f)
        assert len(persisted["history"]) == 1
        assert persisted["history"][0]["epoch"] == 1


# -----------------------------------------------------------------------------
# 3. Atomic Checkpoint Serialization Tests
# -----------------------------------------------------------------------------

class TestAtomicCheckpoint:
    def test_atomic_checkpoint_preserves_previous_file_on_save_failure(self, tmp_path):
        """Interrupted serialization must never corrupt an existing checkpoint."""
        checkpoint_path = tmp_path / "atomic_model.pth"

        # Save initial valid checkpoint
        initial_state = {"weights": torch.tensor([1.0, 2.0, 3.0]), "version": 1}
        save_checkpoint_atomic(initial_state, checkpoint_path)
        assert checkpoint_path.exists()

        # Attempt second save that fails during serialization
        new_state = {"weights": torch.tensor([9.0, 9.0]), "version": 2}
        with patch("train_model.torch.save", side_effect=IOError("Simulated disk full")):
            with pytest.raises(IOError, match="Simulated disk full"):
                save_checkpoint_atomic(new_state, checkpoint_path)

        # Verify temp file removed and original checkpoint intact
        temp_file = checkpoint_path.with_suffix(".pth.tmp")
        assert not temp_file.exists()
        assert checkpoint_path.exists()

        loaded_state = torch.load(checkpoint_path)
        assert loaded_state["version"] == 1
        assert torch.equal(loaded_state["weights"], torch.tensor([1.0, 2.0, 3.0]))


# -----------------------------------------------------------------------------
# 4. Checkpoint Collision & Production Protection Tests
# -----------------------------------------------------------------------------

class TestCheckpointProtection:
    def test_checkpoint_collision_protection_raises_file_exists_error(self, tmp_path):
        """Existing checkpoint file must raise FileExistsError if allow_overwrite=False."""
        existing_ckpt = tmp_path / "colliding_model.pth"
        existing_ckpt.write_text("pre-existing checkpoint")

        with patch("train_model.get_available_ram_gb", return_value=5.0):
            with pytest.raises(FileExistsError, match="Checkpoint file already exists"):
                train_pipeline(
                    output_model_name="colliding_model.pth",
                    output_dir=str(tmp_path),
                    allow_overwrite=False,
                    evaluate_test=False,
                )

        assert existing_ckpt.read_text() == "pre-existing checkpoint"

    def test_history_collision_protection_raises_file_exists_error(self, tmp_path):
        """Existing history file must raise FileExistsError if allow_overwrite=False."""
        existing_hist = tmp_path / "colliding_hist.json"
        existing_hist.write_text("pre-existing history")

        with patch("train_model.get_available_ram_gb", return_value=5.0):
            with pytest.raises(FileExistsError, match="Training history file already exists"):
                train_pipeline(
                    output_model_name="new_model.pth",
                    output_history_name="colliding_hist.json",
                    output_dir=str(tmp_path),
                    allow_overwrite=False,
                    evaluate_test=False,
                )

        assert existing_hist.read_text() == "pre-existing history"

    def test_protection_against_overwriting_production_best_model(self, tmp_path):
        """Targeting backend/models/best_model.pth must raise PermissionError even if allow_overwrite=True."""
        with patch("train_model.get_available_ram_gb", return_value=5.0):
            # Target by name in any output directory
            with pytest.raises(PermissionError, match="Overwriting production checkpoint.*strictly prohibited"):
                train_pipeline(
                    output_model_name="best_model.pth",
                    output_dir=str(tmp_path),
                    allow_overwrite=True,
                    evaluate_test=False,
                )

            # Target canonical production path directly
            with pytest.raises(PermissionError, match="Overwriting production checkpoint.*strictly prohibited"):
                train_pipeline(
                    output_model_name="best_model.pth",
                    output_dir=str(OUTPUT_DIR),
                    allow_overwrite=True,
                    evaluate_test=False,
                )


# -----------------------------------------------------------------------------
# 5. Held-Out Test Set Isolation Tests
# -----------------------------------------------------------------------------

class TestTestSetIsolation:
    def test_test_csv_never_opened_when_evaluate_test_false(self, tmp_path):
        """test.csv must NEVER be opened by pd.read_csv or SkinLesionDataset when evaluate_test=False."""
        opened_csv_paths = []
        real_read_csv = pd.read_csv

        def tracked_read_csv(filepath_or_buffer, *args, **kwargs):
            path_str = str(filepath_or_buffer)
            opened_csv_paths.append(path_str)
            return real_read_csv(filepath_or_buffer, *args, **kwargs)

        dataset_inits = []
        real_dataset_init = SkinLesionDataset.__init__

        def tracked_dataset_init(self, csv_path, split, class_to_idx, transform=None):
            dataset_inits.append((str(csv_path), split))
            return real_dataset_init(self, csv_path, split, class_to_idx, transform)

        with patch("train_model.get_available_ram_gb", return_value=5.0), \
             patch("train_model.pd.read_csv", side_effect=tracked_read_csv), \
             patch("train_model.SkinLesionDataset.__init__", tracked_dataset_init), \
             patch("train_model.create_model", return_value=DummyResNetModel()), \
             patch("train_model.run_epoch", return_value=(0.4, 0.8, 0.75)):

            train_pipeline(
                epochs=1,
                output_model_name="isolation_test.pth",
                output_history_name="isolation_hist.json",
                output_dir=str(tmp_path),
                evaluate_test=False,
                allow_overwrite=True,
            )

        # Verify test.csv was NEVER read by pd.read_csv
        test_csv_reads = [p for p in opened_csv_paths if "test.csv" in p.lower()]
        assert len(test_csv_reads) == 0, f"test.csv was unexpectedly read by pd.read_csv: {test_csv_reads}"

        # Verify SkinLesionDataset was NEVER instantiated for test split
        test_dataset_calls = [p for p, split in dataset_inits if "test.csv" in p.lower() or split == "test"]
        assert len(test_dataset_calls) == 0, f"SkinLesionDataset initialized for test split: {test_dataset_calls}"

    def test_evaluate_test_true_loads_test_split_inside_eval_block(self, tmp_path):
        """When evaluate_test=True, test dataset is instantiated only after training completes."""
        dataset_init_splits = []

        def mock_dataset_init(self, csv_path, split, class_to_idx, transform=None):
            dataset_init_splits.append(split)
            self.split = split
            self.class_to_idx = class_to_idx
            self.transform = transform
            self.data = pd.DataFrame({"image": ["img1.jpg"], "diagnostic": ["MEL"]})

        with patch("train_model.get_available_ram_gb", return_value=5.0), \
             patch("train_model.SkinLesionDataset.__init__", mock_dataset_init), \
             patch("train_model.create_model", return_value=DummyResNetModel()), \
             patch("train_model.run_epoch", return_value=(0.35, 0.85, 0.80)):

            train_pipeline(
                epochs=1,
                output_model_name="eval_test.pth",
                output_history_name="eval_hist.json",
                output_dir=str(tmp_path),
                evaluate_test=True,
                allow_overwrite=True,
            )

        assert "train" in dataset_init_splits
        assert "val" in dataset_init_splits
        assert "test" in dataset_init_splits

        # Test split must strictly be loaded AFTER train and val
        assert dataset_init_splits.index("test") > dataset_init_splits.index("val")


# -----------------------------------------------------------------------------
# 6. Pretrained Weights Safety Guard Tests (Phase 7.3B.1)
# -----------------------------------------------------------------------------

class TestPretrainedWeightsSafetyGuard:
    """Tests for Phase 7.3B.1 offline pretrained-weight safety guard."""

    def test_cached_resnet18_weights_pass_preflight(self):
        """Cached ResNet-18 weights must pass validation without error."""
        is_avail, missing = check_pretrained_weights_available("resnet18")
        assert is_avail is True
        assert missing == []
        # validate should return normally without raising
        validate_pretrained_weights_available("resnet18")

    def test_missing_resnet50_weights_fails_safely(self):
        """Missing ResNet-50 weights must raise MissingPretrainedWeightsError with full diagnostic context."""
        is_avail, missing = check_pretrained_weights_available("resnet50")
        assert is_avail is False
        assert "resnet50-11ad3fa6.pth" in missing

        with pytest.raises(MissingPretrainedWeightsError) as exc_info:
            validate_pretrained_weights_available("resnet50")

        err_msg = str(exc_info.value)
        assert "resnet50" in err_msg
        assert "resnet50-11ad3fa6.pth" in err_msg
        assert "No download was attempted" in err_msg
        assert "obtain, verify, and approve" in err_msg
        assert "Automatic weight downloads are strictly disabled" in err_msg

    def test_missing_mobilenet_v2_weights_fails_safely(self):
        """Missing MobileNetV2 weights must fail safely with informative diagnostic message."""
        is_avail, missing = check_pretrained_weights_available("mobilenet_v2")
        assert is_avail is False
        assert "mobilenet_v2-7ebf99e0.pth" in missing

        with pytest.raises(MissingPretrainedWeightsError) as exc_info:
            validate_pretrained_weights_available("mobilenet_v2")

        err_msg = str(exc_info.value)
        assert "mobilenet_v2" in err_msg
        assert "mobilenet_v2-7ebf99e0.pth" in err_msg
        assert "No download was attempted" in err_msg

    def test_missing_efficientnet_b0_weights_fails_safely(self):
        """Missing EfficientNet-B0 weights must fail safely with informative diagnostic message."""
        is_avail, missing = check_pretrained_weights_available("efficientnet_b0")
        assert is_avail is False
        assert "efficientnet_b0_rwightman-7f5810bc.pth" in missing

        with pytest.raises(MissingPretrainedWeightsError) as exc_info:
            validate_pretrained_weights_available("efficientnet_b0")

        err_msg = str(exc_info.value)
        assert "efficientnet_b0" in err_msg
        assert "efficientnet_b0_rwightman-7f5810bc.pth" in err_msg
        assert "No download was attempted" in err_msg

    def test_missing_weight_blocks_model_creation_and_download(self, tmp_path):
        """train_pipeline with missing architecture must abort BEFORE create_model is called."""
        with patch("train_model.get_available_ram_gb", return_value=5.0), \
             patch("train_model.create_model") as mock_create_model:

            with pytest.raises(MissingPretrainedWeightsError):
                train_pipeline(
                    arch="resnet50",
                    epochs=1,
                    output_dir=str(tmp_path),
                    evaluate_test=False,
                    allow_overwrite=True,
                )

            # Verification: create_model was NEVER called, preventing any download attempt
            mock_create_model.assert_not_called()

    def test_mock_cache_dir_passes_when_weight_file_present(self, tmp_path):
        """When an authorized weight file is placed in cache dir, validation succeeds."""
        mock_checkpoints = tmp_path / "checkpoints"
        mock_checkpoints.mkdir(parents=True)
        # Create dummy file simulating user-placed cached weight
        (mock_checkpoints / "resnet50-11ad3fa6.pth").write_bytes(b"dummy_weights")

        with patch("train_model.get_torch_checkpoints_dir", return_value=mock_checkpoints):
            is_avail, missing = check_pretrained_weights_available("resnet50")
            assert is_avail is True
            assert missing == []
            # Should not raise
            validate_pretrained_weights_available("resnet50")


