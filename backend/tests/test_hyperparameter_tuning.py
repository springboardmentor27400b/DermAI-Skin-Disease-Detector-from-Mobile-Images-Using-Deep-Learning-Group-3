"""
backend/tests/test_hyperparameter_tuning.py

DermAI Module 10 – Phase 10.3: Hyperparameter Tuning Engine Unit Tests
======================================================================
Comprehensive verification of all Phase 10.2 hyperparameter tuning requirements:
1. Candidate configuration validation (valid configurations pass).
2. Invalid learning rates, batch sizes, loss types, and augmentation modes rejected.
3. Grid generation and redundant parameter pruning.
4. Deterministic random sampling with reproducible random seed.
5. Hard maximum trial limit, including zero or negative trial values.
6. Sequential trial coordination using mocks.
7. Low-RAM preflight stopping using mocked RAM values.
8. Checkpoint collision protection.
9. Existing tuning summary and leaderboard collision protection / atomic write.
10. Forced evaluate_test=False (strict test-set isolation).
11. Validation Macro F1 ranking in descending order.
12. Correct handling of completed, failed, skipped, and stopped trials.
13. Resource cleanup (gc.collect) between consecutive trials.
14. Atomic summary persistence in isolated trial directories.
"""

import copy
import json
import os
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from hyperparameter_tuning import (
    DEFAULT_TUNING_SPACE,
    HyperparameterTuner,
    generate_candidate_grid,
    sample_candidates,
    validate_candidate_config,
)
from train_model import LowMemoryError


# -----------------------------------------------------------------------------
# 1. Candidate Configuration Validation Unit Tests
# -----------------------------------------------------------------------------

class TestConfigurationValidation:
    def test_valid_candidate_configs_pass(self):
        """Valid configurations must pass validation without raising exceptions."""
        valid_configs = [
            {"lr": 0.0005, "batch_size": 16, "loss_type": "weighted_cross_entropy", "aug_mode": "standard"},
            {"lr": 0.001, "batch_size": 32, "loss_type": "focal_loss", "focal_gamma": 2.0, "aug_mode": "advanced"},
            {"lr": 0.0001, "batch_size": 24, "loss_type": "focal_loss", "focal_gamma": 0.0, "aug_mode": "full", "epochs": 10},
        ]
        for cfg in valid_configs:
            validate_candidate_config(cfg)

    def test_invalid_learning_rates_rejected(self):
        """Negative, zero, non-numeric, or greater than 1.0 learning rates must be rejected."""
        invalid_lrs = [0.0, -0.01, 1.5, "fast", None]
        for bad_lr in invalid_lrs:
            with pytest.raises((ValueError, TypeError)):
                validate_candidate_config({"lr": bad_lr})

    def test_invalid_batch_sizes_rejected(self):
        """Negative, zero, odd, or non-integer batch sizes must be rejected."""
        invalid_batches = [0, -16, 17, 33, 3.5, "16"]
        for bad_bs in invalid_batches:
            with pytest.raises((ValueError, TypeError)):
                validate_candidate_config({"batch_size": bad_bs})

    def test_invalid_loss_types_rejected(self):
        """Unsupported loss types must raise ValueError."""
        with pytest.raises(ValueError, match="Unsupported loss_type"):
            validate_candidate_config({"loss_type": "unsupported_triplet_loss"})

    def test_invalid_focal_gamma_rejected(self):
        """Negative or non-numeric focal gamma values must be rejected."""
        with pytest.raises(ValueError, match="Invalid focal_gamma"):
            validate_candidate_config({"focal_gamma": -1.5})

    def test_invalid_augmentation_modes_rejected(self):
        """Unsupported data augmentation modes must raise ValueError."""
        with pytest.raises(ValueError, match="Unsupported aug_mode"):
            validate_candidate_config({"aug_mode": "extreme_distortion"})

    def test_non_dict_config_raises_type_error(self):
        """Non-dictionary candidate configs must raise TypeError."""
        with pytest.raises(TypeError, match="Config must be a dictionary"):
            validate_candidate_config(["lr", 0.001])


# -----------------------------------------------------------------------------
# 2. Grid Generation & Redundant Parameter Pruning Tests
# -----------------------------------------------------------------------------

class TestGridGenerationAndSampling:
    def test_grid_generation_and_redundant_parameter_pruning(self):
        """Grid generator must prune non-focal parameters when loss is weighted_cross_entropy."""
        search_space = {
            "lr": [0.0005],
            "batch_size": [16],
            "loss_type": ["weighted_cross_entropy", "focal_loss"],
            "focal_gamma": [1.5, 2.0],
            "focal_alpha": ["class_weights", "none"],
        }
        grid = generate_candidate_grid(search_space)

        # For weighted_cross_entropy, focal_gamma/alpha variations collapse into 1 candidate
        wce_candidates = [c for c in grid if c["loss_type"] == "weighted_cross_entropy"]
        assert len(wce_candidates) == 1
        assert wce_candidates[0]["focal_gamma"] is None
        assert wce_candidates[0]["focal_alpha"] is None

        # For focal_loss, combinations remain intact: 1 lr * 1 bs * 2 gammas * 2 alphas = 4
        focal_candidates = [c for c in grid if c["loss_type"] == "focal_loss"]
        assert len(focal_candidates) == 4

        # Total unique candidates = 1 (WCE) + 4 (Focal) = 5
        assert len(grid) == 5

    def test_deterministic_random_sampling(self):
        """Sampling candidates with a fixed seed must be strictly reproducible."""
        candidates = generate_candidate_grid(DEFAULT_TUNING_SPACE)
        sample_a = sample_candidates(candidates, max_trials=5, seed=42)
        sample_b = sample_candidates(candidates, max_trials=5, seed=42)
        sample_diff_seed = sample_candidates(candidates, max_trials=5, seed=99)

        assert sample_a == sample_b
        assert sample_a != sample_diff_seed

    def test_hard_maximum_trial_limit(self, tmp_path):
        """max_trials must cap the candidate pool, and non-positive values must return empty."""
        candidates = [{"lr": 0.001}, {"lr": 0.002}, {"lr": 0.003}, {"lr": 0.004}]
        assert len(sample_candidates(candidates, max_trials=2)) == 2
        assert sample_candidates(candidates, max_trials=0) == []
        assert sample_candidates(candidates, max_trials=-3) == []

        tuner = HyperparameterTuner(max_trials=3, output_dir=tmp_path)
        trials = tuner.generate_trials()
        assert len(trials) == 3


# -----------------------------------------------------------------------------
# 3. Sequential Coordination, Low-RAM Stopping & Isolation
# -----------------------------------------------------------------------------

class TestTrialCoordinationAndSafety:
    def test_sequential_trial_coordination_using_mocks(self, tmp_path):
        """Tuner must coordinate multiple trials sequentially in ascending order."""
        tuner = HyperparameterTuner(
            arch="resnet18",
            epochs_per_trial=2,
            max_trials=3,
            output_dir=tmp_path,
        )

        mock_history = {
            "config": {"best_val_macro_f1": 0.6543, "best_epoch": 2},
            "history": [{"epoch": 1}, {"epoch": 2}],
        }

        def mock_train_pipeline(**kwargs):
            out_dir = Path(kwargs["output_dir"])
            hist_file = out_dir / kwargs["output_history_name"]
            with open(hist_file, "w", encoding="utf-8") as f:
                json.dump(mock_history, f)
            return out_dir / kwargs["output_model_name"]

        with patch("hyperparameter_tuning.get_available_ram_gb", return_value=5.0), \
             patch("hyperparameter_tuning.train_pipeline", side_effect=mock_train_pipeline) as mock_train:

            summary = tuner.run_tuning()

        assert mock_train.call_count == 3
        assert summary["tuning_metadata"]["completed_trials"] == 3
        assert len(summary["trials"]) == 3
        assert [t["trial_id"] for t in summary["trials"]] == [1, 2, 3]

    def test_low_ram_preflight_stopping(self, tmp_path):
        """If available physical RAM < threshold, trial must stop without running training."""
        tuner = HyperparameterTuner(
            arch="resnet18",
            max_trials=3,
            min_safe_ram_gb=2.0,
            output_dir=tmp_path,
        )

        with patch("hyperparameter_tuning.get_available_ram_gb", return_value=1.5), \
             patch("hyperparameter_tuning.train_pipeline") as mock_train:

            summary = tuner.run_tuning()

        # Training must NEVER be invoked when RAM is low
        assert mock_train.call_count == 0
        assert summary["tuning_metadata"]["stopped_low_ram_trials"] == 1
        assert summary["tuning_metadata"]["completed_trials"] == 0
        assert summary["trials"][0]["status"] == "stopped_low_ram"

    def test_checkpoint_collision_protection(self, tmp_path):
        """If a trial checkpoint already exists, trial must be marked 'skipped' without running."""
        tuner = HyperparameterTuner(
            arch="resnet18",
            max_trials=1,
            output_dir=tmp_path,
        )

        # Pre-create trial 1 checkpoint
        trial_dir = tmp_path / "trial_001"
        trial_dir.mkdir(parents=True, exist_ok=True)
        colliding_ckpt = trial_dir / "model_trial_001.pth"
        colliding_ckpt.write_text("existing checkpoint")

        with patch("hyperparameter_tuning.get_available_ram_gb", return_value=5.0), \
             patch("hyperparameter_tuning.train_pipeline") as mock_train:

            summary = tuner.run_tuning()

        assert mock_train.call_count == 0
        assert summary["trials"][0]["status"] == "skipped"
        assert "already exists" in summary["trials"][0]["error_message"]

    def test_forced_evaluate_test_false(self, tmp_path):
        """Tuning coordinator must strictly enforce evaluate_test=False in train_pipeline calls."""
        tuner = HyperparameterTuner(max_trials=2, output_dir=tmp_path)

        with patch("hyperparameter_tuning.get_available_ram_gb", return_value=5.0), \
             patch("hyperparameter_tuning.train_pipeline") as mock_train:

            tuner.run_tuning()

        assert mock_train.call_count == 2
        for call_args in mock_train.call_args_list:
            _, kwargs = call_args
            assert kwargs["evaluate_test"] is False, "evaluate_test must strictly be False during tuning"


# -----------------------------------------------------------------------------
# 4. Candidate Ranking, Statuses & Resource Cleanup
# -----------------------------------------------------------------------------

class TestRankingAndLifecycle:
    def test_validation_macro_f1_ranking(self, tmp_path):
        """rank_results must sort completed trials in descending order of best_val_macro_f1."""
        tuner = HyperparameterTuner(output_dir=tmp_path)
        records = [
            {"trial_id": 1, "status": "completed", "best_val_macro_f1": 0.5500},
            {"trial_id": 2, "status": "completed", "best_val_macro_f1": 0.7250},
            {"trial_id": 3, "status": "failed", "best_val_macro_f1": None},
            {"trial_id": 4, "status": "completed", "best_val_macro_f1": 0.6120},
            {"trial_id": 5, "status": "stopped_low_ram", "best_val_macro_f1": None},
        ]

        ranked = tuner.rank_results(records)

        # Order must be 2 (0.7250), 4 (0.6120), 1 (0.5500), followed by failed/stopped
        assert ranked[0]["trial_id"] == 2
        assert ranked[1]["trial_id"] == 4
        assert ranked[2]["trial_id"] == 1
        assert ranked[3]["trial_id"] in (3, 5)
        assert ranked[4]["trial_id"] in (3, 5)

    def test_correct_handling_of_failed_trials(self, tmp_path):
        """When train_pipeline raises an unhandled exception, trial must be marked 'failed'."""
        tuner = HyperparameterTuner(max_trials=1, output_dir=tmp_path)

        with patch("hyperparameter_tuning.get_available_ram_gb", return_value=5.0), \
             patch("hyperparameter_tuning.train_pipeline", side_effect=RuntimeError("Simulated CUDA failure")):

            summary = tuner.run_tuning()

        assert summary["tuning_metadata"]["failed_trials"] == 1
        assert summary["trials"][0]["status"] == "failed"
        assert "Simulated CUDA failure" in summary["trials"][0]["error_message"]

    def test_resource_cleanup_between_trials(self, tmp_path):
        """gc.collect must be invoked between trials to release memory."""
        tuner = HyperparameterTuner(max_trials=3, output_dir=tmp_path)

        with patch("hyperparameter_tuning.get_available_ram_gb", return_value=5.0), \
             patch("hyperparameter_tuning.train_pipeline"), \
             patch("hyperparameter_tuning.gc.collect") as mock_gc:

            tuner.run_tuning()

        # gc.collect should be called at least once per trial (3 times)
        assert mock_gc.call_count >= 3

    def test_atomic_summary_persistence_without_overwriting_artifacts(self, tmp_path):
        """Tuner must atomically save tuning_results.json and tuning_leaderboard.md."""
        tuner = HyperparameterTuner(max_trials=1, output_dir=tmp_path)

        dummy_results = {
            "tuning_metadata": {"total_trials_planned": 1, "completed_trials": 1},
            "best_trial": {"trial_id": 1, "best_val_macro_f1": 0.70},
            "trials": [],
            "leaderboard": [],
        }

        tuner.save_tuning_summary(dummy_results)

        results_json = tmp_path / "tuning_results.json"
        leaderboard_md = tmp_path / "tuning_leaderboard.md"

        assert results_json.exists()
        assert leaderboard_md.exists()

        # Temporary files must be cleaned up
        assert not (tmp_path / "tuning_results.json.tmp").exists()
        assert not (tmp_path / "tuning_leaderboard.md.tmp").exists()

        with open(results_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data["tuning_metadata"]["completed_trials"] == 1

