"""
backend/tests/test_ensemble.py

DermAI Module 7 – Phase 7.6A: Unit Tests for Core Ensemble Engine
================================================================
Comprehensive verification of ensemble learning primitives:
- Equal-weight soft voting
- Weighted soft voting
- Logit averaging with temperature scaling & numerical stability
- Hard voting with deterministic tie-breaking (lowest index, confidence, melanoma priority)
- Input validation (shapes, weights, probability conservation)
- NaN and Inf robustness
- Sequential vs concurrent memory-safe inference parity
- Full six-class PAD-UFES-20 schema compliance
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from ensemble import (
    PAD_CLASSES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    NUM_CLASSES,
    validate_weights,
    validate_probability_matrix,
    validate_logits_matrix,
    soft_voting,
    logit_averaging,
    hard_voting,
    SoftVotingEnsemble,
    LogitAveragingEnsemble,
    HardVotingEnsemble,
    EnsemblePredictor,
    PREDICTION_DISCLAIMER,
)


# -----------------------------------------------------------------------------
# Fixtures and Mock Models
# -----------------------------------------------------------------------------

class MockSkinModel(nn.Module):
    """Lightweight deterministic mock model outputting fixed 6-class logits."""

    def __init__(self, fixed_logits: Sequence[float], arch_name: str = "mock_cnn"):
        super().__init__()
        self.arch_name = arch_name
        self.register_buffer(
            "fixed_logits",
            torch.tensor(fixed_logits, dtype=torch.float32).unsqueeze(0)
        )
        # Dummy parameter to satisfy PyTorch optimizer inspection if needed
        self.dummy_param = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        return self.fixed_logits.repeat(batch_size, 1)


@pytest.fixture
def sample_probs_m1():
    # Model 1 strongly predicts BCC (idx 1): [ACK, BCC, MEL, NEV, SCC, SEK]
    return np.array([
        [0.05, 0.70, 0.05, 0.10, 0.05, 0.05],
        [0.10, 0.10, 0.60, 0.10, 0.05, 0.05],  # Sample 2: MEL (idx 2)
    ], dtype=np.float64)


@pytest.fixture
def sample_probs_m2():
    # Model 2 predicts BCC for sample 1, but ACK for sample 2
    return np.array([
        [0.10, 0.60, 0.10, 0.10, 0.05, 0.05],
        [0.50, 0.10, 0.20, 0.10, 0.05, 0.05],  # Sample 2: ACK (idx 0)
    ], dtype=np.float64)


@pytest.fixture
def sample_probs_m3():
    # Model 3
    return np.array([
        [0.15, 0.50, 0.15, 0.10, 0.05, 0.05],
        [0.20, 0.10, 0.50, 0.10, 0.05, 0.05],  # Sample 2: MEL (idx 2)
    ], dtype=np.float64)


# -----------------------------------------------------------------------------
# 1. Tests for Weight Validation
# -----------------------------------------------------------------------------

class TestWeightValidation:
    def test_default_uniform_weights(self):
        w = validate_weights(None, num_models=4)
        assert len(w) == 4
        assert np.allclose(w, 0.25)

    def test_valid_custom_weights(self):
        w = validate_weights([0.6, 0.4], num_models=2)
        assert np.allclose(w, [0.6, 0.4])

    def test_normalize_flag(self):
        w = validate_weights([3.0, 1.0], num_models=2, normalize=True)
        assert np.allclose(w, [0.75, 0.25])

    def test_invalid_length(self):
        with pytest.raises(ValueError, match="Weights length mismatch"):
            validate_weights([0.5, 0.5], num_models=3)

    def test_negative_weight_rejected(self):
        with pytest.raises(ValueError, match="must be non-negative"):
            validate_weights([-0.2, 1.2], num_models=2)

    def test_all_zero_weights_rejected(self):
        with pytest.raises(ValueError, match="strictly positive"):
            validate_weights([0.0, 0.0], num_models=2)

    def test_weights_sum_mismatch_rejected(self):
        with pytest.raises(ValueError, match="must sum to 1.0"):
            validate_weights([0.4, 0.4], num_models=2, normalize=False)

    def test_nan_or_inf_weights_rejected(self):
        with pytest.raises(ValueError, match="must be finite"):
            validate_weights([float("nan"), 0.5], num_models=2)
        with pytest.raises(ValueError, match="must be finite"):
            validate_weights([float("inf"), 0.5], num_models=2)


# -----------------------------------------------------------------------------
# 2. Tests for Probability & Logit Validation
# -----------------------------------------------------------------------------

class TestInputValidation:
    def test_valid_probability_matrix(self, sample_probs_m1):
        p = validate_probability_matrix(sample_probs_m1)
        assert p.shape == (2, 6)
        assert np.allclose(np.sum(p, axis=1), 1.0)

    def test_1d_probability_vector_expansion(self):
        vec = np.array([0.1, 0.2, 0.3, 0.1, 0.1, 0.2])
        p = validate_probability_matrix(vec)
        assert p.shape == (1, 6)

    def test_torch_tensor_conversion(self, sample_probs_m1):
        t = torch.from_numpy(sample_probs_m1).float()
        p = validate_probability_matrix(t)
        assert isinstance(p, np.ndarray)
        assert p.shape == (2, 6)

    def test_wrong_class_count_rejected(self):
        # 5 classes instead of 6
        bad = np.array([[0.2, 0.2, 0.2, 0.2, 0.2]])
        with pytest.raises(ValueError, match="Expected 2D probability matrix of shape"):
            validate_probability_matrix(bad, num_classes=6)

    def test_non_summing_probabilities_rejected(self):
        bad = np.array([[0.5, 0.5, 0.5, 0.5, 0.5, 0.5]])  # sum = 3.0
        with pytest.raises(ValueError, match="must sum to 1.0"):
            validate_probability_matrix(bad)

    def test_nan_in_probabilities_rejected(self):
        bad = np.array([[float("nan"), 0.2, 0.2, 0.2, 0.2, 0.2]])
        with pytest.raises(ValueError, match="must be finite"):
            validate_probability_matrix(bad)

    def test_inf_in_logits_rejected(self):
        bad = np.array([[float("inf"), 1.0, 2.0, 0.0, 0.0, 0.0]])
        with pytest.raises(ValueError, match="must be finite"):
            validate_logits_matrix(bad)


# -----------------------------------------------------------------------------
# 3. Tests for Soft Voting
# -----------------------------------------------------------------------------

class TestSoftVoting:
    def test_equal_weight_soft_voting(self, sample_probs_m1, sample_probs_m2):
        consensus = soft_voting([sample_probs_m1, sample_probs_m2])
        assert consensus.shape == (2, 6)

        # Expected arithmetic mean for sample 0:
        # m1[0] = [0.05, 0.70, 0.05, 0.10, 0.05, 0.05]
        # m2[0] = [0.10, 0.60, 0.10, 0.10, 0.05, 0.05]
        # avg   = [0.075, 0.65, 0.075, 0.10, 0.05, 0.05]
        expected_s0 = np.array([0.075, 0.65, 0.075, 0.10, 0.05, 0.05])
        assert np.allclose(consensus[0], expected_s0)

        # Simplex check: row sums must be 1.0
        assert np.allclose(np.sum(consensus, axis=1), 1.0)

    def test_weighted_soft_voting(self, sample_probs_m1, sample_probs_m2):
        # 80% weight to m1, 20% to m2
        weights = [0.8, 0.2]
        consensus = soft_voting([sample_probs_m1, sample_probs_m2], weights=weights)

        # Sample 1: m1 has MEL=0.60, m2 has ACK=0.50
        # Expected MEL: 0.8 * 0.60 + 0.2 * 0.20 = 0.48 + 0.04 = 0.52
        # Expected ACK: 0.8 * 0.10 + 0.2 * 0.50 = 0.08 + 0.10 = 0.18
        assert np.isclose(consensus[1, CLASS_TO_IDX["MEL"]], 0.52)
        assert np.isclose(consensus[1, CLASS_TO_IDX["ACK"]], 0.18)

    def test_soft_voting_return_tensor(self, sample_probs_m1, sample_probs_m2):
        consensus_t = soft_voting([sample_probs_m1, sample_probs_m2], return_tensor=True)
        assert isinstance(consensus_t, torch.Tensor)
        assert consensus_t.shape == (2, 6)

    def test_soft_voting_batch_size_mismatch_rejected(self, sample_probs_m1):
        # Model 2 has only 1 sample while Model 1 has 2 samples
        bad_m2 = sample_probs_m1[:1]
        with pytest.raises(ValueError, match="Batch size mismatch"):
            soft_voting([sample_probs_m1, bad_m2])

    def test_soft_voting_ensemble_class(self, sample_probs_m1, sample_probs_m2):
        ens = SoftVotingEnsemble(weights=[0.5, 0.5])
        preds = ens.predict_classes([sample_probs_m1, sample_probs_m2])
        # Sample 0 -> BCC (1), Sample 1 -> MEL (2)
        assert np.array_equal(preds, [1, 2])


# -----------------------------------------------------------------------------
# 4. Tests for Logit Averaging
# -----------------------------------------------------------------------------

class TestLogitAveraging:
    def test_equal_weight_logit_averaging(self):
        logits1 = np.array([[0.0, 2.0, 0.0, 0.0, 0.0, 0.0]])
        logits2 = np.array([[0.0, 4.0, 0.0, 0.0, 0.0, 0.0]])
        # Fused logits = [0.0, 3.0, 0.0, 0.0, 0.0, 0.0]
        probs = logit_averaging([logits1, logits2])
        assert probs.shape == (1, 6)
        assert np.argmax(probs[0]) == 1
        assert np.allclose(np.sum(probs, axis=1), 1.0)

    def test_temperature_scaling(self):
        logits = [np.array([[0.0, 2.0, 0.0, 0.0, 0.0, 0.0]])]
        probs_t1 = logit_averaging(logits, temperature=1.0)
        probs_t2 = logit_averaging(logits, temperature=2.0)  # smoother
        probs_t05 = logit_averaging(logits, temperature=0.5) # sharper

        # Higher temperature reduces peak confidence
        assert probs_t05[0, 1] > probs_t1[0, 1] > probs_t2[0, 1]

    def test_numerical_stability_large_logits(self):
        # Extreme logits that would overflow exp(1000) if not stabilized
        logits1 = np.array([[1000.0, 1005.0, 1000.0, 1000.0, 1000.0, 1000.0]])
        logits2 = np.array([[1002.0, 1004.0, 1000.0, 1000.0, 1000.0, 1000.0]])
        probs = logit_averaging([logits1, logits2])
        assert not np.isnan(probs).any()
        assert not np.isinf(probs).any()
        assert np.allclose(np.sum(probs, axis=1), 1.0)
        assert np.argmax(probs[0]) == 1

    def test_invalid_temperature_rejected(self):
        with pytest.raises(ValueError, match="strictly positive"):
            logit_averaging([np.zeros((1, 6))], temperature=0.0)
        with pytest.raises(ValueError, match="strictly positive"):
            logit_averaging([np.zeros((1, 6))], temperature=-1.5)


# -----------------------------------------------------------------------------
# 5. Tests for Hard Voting and Deterministic Tie-Breaking
# -----------------------------------------------------------------------------

class TestHardVoting:
    def test_clear_majority(self):
        # 3 models: predictions are [1, 1, 2] -> consensus 1
        p1 = [1, 0]
        p2 = [1, 2]
        p3 = [2, 0]
        consensus = hard_voting([p1, p2, p3])
        # Sample 0: majority is 1 (2 votes)
        # Sample 1: majority is 0 (2 votes)
        assert np.array_equal(consensus, [1, 0])

    def test_tie_lowest_index_fallback(self):
        # 2 models tie: m1 predicts 3 (NEV), m2 predicts 1 (BCC)
        p1 = [3]
        p2 = [1]
        consensus = hard_voting([p1, p2], tie_breaker="lowest_index")
        # Lowest index between 1 and 3 is 1
        assert consensus[0] == 1

    def test_tie_confidence_tie_breaking(self):
        # 2 models tie on votes: m1 predicts 0 (ACK), m2 predicts 4 (SCC)
        p1 = [0]
        p2 = [4]
        # Model 1 has high confidence in class 0 (0.90)
        prob1 = np.array([[0.90, 0.02, 0.02, 0.02, 0.02, 0.02]])
        # Model 2 has weak confidence in class 4 (0.40)
        prob2 = np.array([[0.30, 0.10, 0.10, 0.05, 0.40, 0.05]])

        consensus = hard_voting(
            [p1, p2],
            probabilities_list=[prob1, prob2],
            tie_breaker="confidence"
        )
        # Class 0 cum prob: 0.5*0.90 + 0.5*0.30 = 0.60
        # Class 4 cum prob: 0.5*0.02 + 0.5*0.40 = 0.21
        # Class 0 wins!
        assert consensus[0] == 0

    def test_tie_melanoma_priority(self):
        # Tie between MEL (class 2) and NEV (class 3)
        p1 = [2]
        p2 = [3]
        consensus = hard_voting([p1, p2], tie_breaker="melanoma_priority")
        # Must select MEL (2) for clinical safety
        assert consensus[0] == CLASS_TO_IDX["MEL"]

    def test_weighted_hard_voting(self):
        # Model 1 has weight 0.7, Model 2 has weight 0.3
        p1 = [4]
        p2 = [1]
        consensus = hard_voting([p1, p2], weights=[0.7, 0.3])
        assert consensus[0] == 4


# -----------------------------------------------------------------------------
# 6. Tests for EnsemblePredictor with Mock Models
# -----------------------------------------------------------------------------

class TestEnsemblePredictor:
    def test_predictor_initialization_with_instances(self):
        m1 = MockSkinModel([0.0, 3.0, 0.0, 0.0, 0.0, 0.0], arch_name="mock_resnet")
        m2 = MockSkinModel([0.0, 2.0, 1.0, 0.0, 0.0, 0.0], arch_name="mock_mobilenet")

        predictor = EnsemblePredictor(
            models=[m1, m2],
            weights=[0.6, 0.4],
            method="soft_voting",
            sequential=True
        )
        assert predictor.model_count == 2
        assert np.allclose(predictor.weights, [0.6, 0.4])

    def test_predictor_forward_tensor_single_sample(self):
        m1 = MockSkinModel([0.0, 5.0, 0.0, 0.0, 0.0, 0.0], arch_name="mock_resnet")
        m2 = MockSkinModel([0.0, 4.0, 0.0, 0.0, 0.0, 0.0], arch_name="mock_cbam")

        predictor = EnsemblePredictor(models=[m1, m2], method="soft_voting")
        dummy_input = torch.randn(1, 3, 224, 224)
        res = predictor.predict_tensor(dummy_input, top_n=3)

        # Verification of DermAI clinical contract
        assert res["predicted_class"] == "BCC"
        assert res["disease_name"] == "Basal Cell Carcinoma"
        assert res["risk_level"] == "high"
        assert res["confidence"] > 90.0
        assert PREDICTION_DISCLAIMER in res["message"]

        # Validate 6-class probability distribution
        assert set(res["probabilities"].keys()) == set(PAD_CLASSES)
        assert abs(sum(res["probabilities"].values()) - 100.0) <= 0.05

        # Validate Top-3 differential
        assert len(res["top_predictions"]) == 3
        assert res["top_predictions"][0]["class_code"] == "BCC"

        # Validate ensemble metadata
        assert res["ensemble_details"]["model_count"] == 2
        assert res["ensemble_details"]["method"] == "soft_voting"
        assert len(res["ensemble_details"]["models"]) == 2

    def test_sequential_vs_concurrent_parity(self):
        # Verify sequential inference produces exactly identical numerical outputs
        m1 = MockSkinModel([1.0, 2.5, 0.5, 0.1, 0.2, 0.1])
        m2 = MockSkinModel([0.5, 3.0, 1.2, 0.0, 0.1, 0.0])

        pred_seq = EnsemblePredictor(models=[m1, m2], sequential=True)
        pred_conc = EnsemblePredictor(models=[m1, m2], sequential=False)

        x = torch.randn(2, 3, 224, 224)
        res_seq = pred_seq.predict_tensor(x)
        res_conc = pred_conc.predict_tensor(x)

        assert np.allclose(
            res_seq["consensus_probabilities"],
            res_conc["consensus_probabilities"]
        )
        assert np.array_equal(
            res_seq["consensus_indices"],
            res_conc["consensus_indices"]
        )

    def test_predictor_batch_tensor(self):
        m1 = MockSkinModel([1.0, 2.0, 0.0, 0.0, 0.0, 0.0])
        m2 = MockSkinModel([1.0, 3.0, 0.0, 0.0, 0.0, 0.0])
        predictor = EnsemblePredictor(models=[m1, m2])

        batch_x = torch.randn(4, 3, 224, 224)
        res = predictor.predict_tensor(batch_x)

        assert res["batch_size"] == 4
        assert len(res["predictions"]) == 4
        assert res["consensus_probabilities"].shape == (4, 6)
        assert len(res["consensus_indices"]) == 4

    def test_predictor_image_input(self, tmp_path):
        # Create a small temporary synthetic image
        img_path = tmp_path / "synthetic_lesion.jpg"
        img = Image.new("RGB", (100, 100), color=(180, 120, 100))
        img.save(img_path)

        m1 = MockSkinModel([0.0, 4.0, 0.0, 0.0, 0.0, 0.0])
        m2 = MockSkinModel([0.0, 3.0, 0.0, 0.0, 0.0, 0.0])
        predictor = EnsemblePredictor(models=[m1, m2])

        res = predictor.predict_image(img_path)
        assert res["predicted_class"] == "BCC"
        assert res["confidence"] > 80.0

    def test_invalid_input_shapes_rejected(self):
        m = MockSkinModel([0, 1, 0, 0, 0, 0])
        predictor = EnsemblePredictor(models=[m])

        # Wrong channels (1 instead of 3)
        bad_channels = torch.randn(1, 1, 224, 224)
        with pytest.raises(ValueError, match="Expected 3 channels"):
            predictor.predict_tensor(bad_channels)

        # Wrong dimensions (5D tensor)
        bad_5d = torch.randn(1, 3, 224, 224, 1)
        with pytest.raises(ValueError, match="must be 3D .* or 4D"):
            predictor.predict_tensor(bad_5d)
