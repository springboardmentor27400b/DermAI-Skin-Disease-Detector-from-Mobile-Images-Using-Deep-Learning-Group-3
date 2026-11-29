"""
backend/tests/test_benchmark_engine.py

Unit tests for DermAI Model Benchmarking and Comparison Engine (Phase 7.4 Stage 2B).
Tests:
1. Confusion matrix calculation
2. Overall accuracy calculation
3. Per-class precision, recall, and F1-score
4. Sensitivity and specificity
5. Balanced accuracy calculation (and valid class count)
6. Multiclass Matthews Correlation Coefficient (Gorodkin formula)
7. ROC-AUC against analytically known values
8. ROC-AUC tied-score handling
9. Undefined ROC-AUC handling (zero-support classes return None)
10. Average Precision against analytically known values
11. Average Precision tied-score handling
12. Undefined AP handling (zero-support classes return None)
13. Probability validation and row-sum tolerance
14. Invalid input handling (empty, shape, non-integers, out-of-range)
15. Strict JSON serialization (null for undefined values, no NaN/Inf)
16. Markdown leaderboard formatting with 'N/A'
17. Parameter counting with tiny mock model
18. Frozen vs trainable parameter counts
19. Checkpoint-size calculation using temporary file
20. Latency profiler using tiny mock model
21. Historical Experiment A–E parsing
22. Missing historical metrics handling
23. Leaderboard generation and ranking
24. Verification that test.csv is never accessed
"""

import json
import math
import os
from pathlib import Path
import tempfile
import pytest
import numpy as np
import torch
import torch.nn as nn

from benchmark_engine import (
    PAD_CLASSES,
    NUM_CLASSES,
    validate_classification_inputs,
    compute_confusion_matrix,
    compute_multiclass_mcc,
    compute_classification_metrics,
    compute_roc_auc_ovr,
    compute_average_precision_ovr,
    identify_common_confusions,
    identify_poorly_performing_classes,
    profile_model_parameters,
    get_checkpoint_size_mb,
    measure_inference_latency,
    load_historical_experiments,
    evaluate_predictions,
    generate_json_leaderboard,
    generate_markdown_leaderboard,
)


# -----------------------------------------------------------------------------
# Test Fixtures & Synthetic Helper Data
# -----------------------------------------------------------------------------

@pytest.fixture
def perfect_multiclass_data():
    """6 samples, 1 for each class, predicted perfectly."""
    y_true = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    y_pred = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    y_probs = np.eye(6, dtype=np.float64)
    return y_true, y_pred, y_probs


@pytest.fixture
def known_imbalanced_data():
    """
    Known 10-sample distribution:
    Class 0: 3 samples (2 correct, 1 misclassified as 1)
    Class 1: 3 samples (3 correct)
    Class 2: 2 samples (1 correct, 1 misclassified as 0)
    Class 3: 2 samples (2 correct)
    Class 4: 0 samples (zero support!)
    Class 5: 0 samples (zero support!)
    """
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 3, 3], dtype=np.int64)
    y_pred = np.array([0, 0, 1, 1, 1, 1, 2, 0, 3, 3], dtype=np.int64)
    return y_true, y_pred


# -----------------------------------------------------------------------------
# 1. Confusion Matrix, Accuracy, and Classification Metrics
# -----------------------------------------------------------------------------

class TestClassificationMetrics:
    def test_confusion_matrix_perfect(self, perfect_multiclass_data):
        y_true, y_pred, _ = perfect_multiclass_data
        cm = compute_confusion_matrix(y_true, y_pred, num_classes=6)
        assert cm.shape == (6, 6)
        assert np.array_equal(cm, np.eye(6, dtype=np.int64))

    def test_accuracy_calculation(self, perfect_multiclass_data):
        y_true, y_pred, _ = perfect_multiclass_data
        metrics = compute_classification_metrics(y_true, y_pred)
        assert metrics["accuracy"] == 1.0
        assert metrics["macro_f1"] == 1.0
        assert metrics["weighted_f1"] == 1.0
        assert metrics["mcc"] == 1.0

    def test_precision_recall_f1_imbalanced(self, known_imbalanced_data):
        y_true, y_pred = known_imbalanced_data
        metrics = compute_classification_metrics(y_true, y_pred)

        # Total 10 samples, 8 correct -> accuracy = 0.8
        assert metrics["accuracy"] == 0.8

        # Class 0 (ACK): true=3, pred=3 (2 TP, 1 FP from class 2). TP=2, FP=1, FN=1 -> Prec=2/3, Rec=2/3
        ack = metrics["per_class"]["ACK"]
        assert ack["tp"] == 2
        assert ack["fp"] == 1
        assert ack["fn"] == 1
        assert math.isclose(ack["precision"], 2 / 3, abs_tol=1e-3)
        assert math.isclose(ack["recall"], 2 / 3, abs_tol=1e-3)

        # Class 1 (BCC): true=3, pred=4 (3 TP, 1 FP from class 0). TP=3, FP=1, FN=0 -> Prec=3/4, Rec=1.0
        bcc = metrics["per_class"]["BCC"]
        assert bcc["tp"] == 3
        assert bcc["fp"] == 1
        assert bcc["fn"] == 0
        assert math.isclose(bcc["precision"], 0.75, abs_tol=1e-3)
        assert math.isclose(bcc["recall"], 1.0, abs_tol=1e-3)

    def test_sensitivity_and_specificity(self, known_imbalanced_data):
        y_true, y_pred = known_imbalanced_data
        metrics = compute_classification_metrics(y_true, y_pred)

        # Class 1: TP=3, FP=1, FN=0, TN=6 (total 10)
        bcc = metrics["per_class"]["BCC"]
        assert bcc["sensitivity"] == 1.0
        assert math.isclose(bcc["specificity"], 6 / (6 + 1), abs_tol=1e-3)

        # Classes 4 and 5 have 0 support -> sensitivity should be None
        scc = metrics["per_class"]["SCC"]
        assert scc["sensitivity"] is None
        assert scc["support"] == 0

    def test_balanced_accuracy_with_undefined_classes(self, known_imbalanced_data):
        y_true, y_pred = known_imbalanced_data
        metrics = compute_classification_metrics(y_true, y_pred)

        # 4 classes have support (0, 1, 2, 3)
        # Sensitivities: Class 0 = 2/3, Class 1 = 1.0, Class 2 = 1/2, Class 3 = 1.0
        expected_bal_acc = (2 / 3 + 1.0 + 0.5 + 1.0) / 4.0
        assert metrics["balanced_accuracy_valid_classes"] == 4
        assert math.isclose(metrics["balanced_accuracy"], expected_bal_acc, abs_tol=1e-3)


# -----------------------------------------------------------------------------
# 2. Multiclass Matthews Correlation Coefficient (MCC)
# -----------------------------------------------------------------------------

class TestMulticlassMCC:
    def test_mcc_perfect_prediction(self):
        cm = np.diag([10, 20, 5, 15, 8, 12])
        mcc = compute_multiclass_mcc(cm)
        assert math.isclose(mcc, 1.0, abs_tol=1e-5)

    def test_mcc_constant_prediction(self):
        """All samples predicted as class 0: denominator has zero variance, MCC must be 0.0."""
        cm = np.zeros((6, 6), dtype=np.int64)
        cm[:, 0] = [10, 10, 10, 10, 10, 10]
        mcc = compute_multiclass_mcc(cm)
        assert mcc == 0.0

    def test_mcc_binary_equivalence(self):
        """Verify 2x2 multi-class formula matches standard binary formula."""
        # 2-class CM: TP=40, FN=10, FP=5, TN=45
        cm = np.array([[40, 10], [5, 45]], dtype=np.int64)
        mcc = compute_multiclass_mcc(cm)
        # Binary MCC = (40*45 - 5*10) / sqrt(50 * 50 * 45 * 55) = 1750 / sqrt(6187500) = 0.703526
        expected = (40 * 45 - 5 * 10) / math.sqrt(50 * 50 * 45 * 55)
        assert math.isclose(mcc, expected, abs_tol=1e-4)


# -----------------------------------------------------------------------------
# 3. Multiclass ROC-AUC (One-vs-Rest)
# -----------------------------------------------------------------------------

class TestMulticlassROCAUC:
    def test_roc_auc_known_values(self):
        """Binary test with separable vs reversed scores."""
        # Class 0: perfectly separated (scores 0.9, 0.8 for positives, 0.2, 0.1 for negatives)
        y_true = np.array([0, 0, 1, 1], dtype=np.int64)
        y_probs = np.array([
            [0.9, 0.1, 0.0, 0.0, 0.0, 0.0],
            [0.8, 0.2, 0.0, 0.0, 0.0, 0.0],
            [0.2, 0.8, 0.0, 0.0, 0.0, 0.0],
            [0.1, 0.9, 0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float64)

        roc = compute_roc_auc_ovr(y_true, y_probs)
        assert roc["per_class_roc_auc"]["ACK"] == 1.0
        assert roc["per_class_roc_auc"]["BCC"] == 1.0
        # Classes 2..5 have zero positives -> None
        assert roc["per_class_roc_auc"]["MEL"] is None
        assert roc["valid_class_count"] == 2
        assert roc["macro_roc_auc"] == 1.0

    def test_roc_auc_tied_scores_grouped(self):
        """Tied scores should evaluate in a single threshold group, yielding 0.5."""
        y_true = np.array([0, 1], dtype=np.int64)
        y_probs = np.array([
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float64)

        roc = compute_roc_auc_ovr(y_true, y_probs)
        assert roc["per_class_roc_auc"]["ACK"] == 0.5
        assert roc["per_class_roc_auc"]["BCC"] == 0.5

    def test_roc_auc_undefined_when_no_positives_or_negatives(self):
        """If split contains all zeros or all ones for a class, ROC-AUC must be None."""
        y_true = np.array([1, 1, 1, 1], dtype=np.int64)
        y_probs = np.full((4, 6), 1.0 / 6.0)

        roc = compute_roc_auc_ovr(y_true, y_probs)
        # Class 1 has 0 negatives -> None
        assert roc["per_class_roc_auc"]["BCC"] is None
        # Class 0 has 0 positives -> None
        assert roc["per_class_roc_auc"]["ACK"] is None
        assert roc["macro_roc_auc"] is None
        assert roc["valid_class_count"] == 0


# -----------------------------------------------------------------------------
# 4. Multiclass Average Precision (AP)
# -----------------------------------------------------------------------------

class TestAveragePrecision:
    def test_average_precision_perfect_ranking(self):
        """Positives at ranks 1 and 2: precisions are 1/1 and 2/2 -> AP = 1.0."""
        y_true = np.array([0, 0, 1, 1], dtype=np.int64)
        y_probs = np.array([
            [0.9, 0.1, 0.0, 0.0, 0.0, 0.0],
            [0.8, 0.2, 0.0, 0.0, 0.0, 0.0],
            [0.3, 0.7, 0.0, 0.0, 0.0, 0.0],
            [0.1, 0.9, 0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float64)

        ap = compute_average_precision_ovr(y_true, y_probs)
        assert ap["per_class_average_precision"]["ACK"] == 1.0
        assert ap["per_class_average_precision"]["BCC"] == 1.0
        assert ap["valid_class_count"] == 2
        assert ap["macro_average_precision"] == 1.0

    def test_average_precision_interleaved_ranking(self):
        """
        Target has positives at rank 1 and rank 3 out of 4:
        Rank 1: positive -> Precision@1 = 1/1 = 1.0
        Rank 2: negative -> Precision@2 = 1/2 = 0.5
        Rank 3: positive -> Precision@3 = 2/3 = 0.6667
        AP = (1.0 + 2/3) / 2 = 1.6667 / 2 = 0.8333
        """
        y_true = np.array([0, 1, 0, 1], dtype=np.int64)
        # Probabilities for class 0 descending: 0.9, 0.7, 0.5, 0.2
        y_probs = np.array([
            [0.9, 0.1, 0.0, 0.0, 0.0, 0.0],
            [0.7, 0.3, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.2, 0.8, 0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float64)

        ap = compute_average_precision_ovr(y_true, y_probs)
        expected_ap_0 = (1.0 + 2.0 / 3.0) / 2.0
        assert math.isclose(ap["per_class_average_precision"]["ACK"], expected_ap_0, abs_tol=1e-3)

    def test_average_precision_tied_scores(self):
        """Tied positive and negative at same score receive group precision."""
        y_true = np.array([0, 1], dtype=np.int64)
        y_probs = np.array([
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float64)

        ap = compute_average_precision_ovr(y_true, y_probs)
        # Cutoff 2: 1 positive out of 2 samples -> precision = 0.5. AP = 0.5
        assert ap["per_class_average_precision"]["ACK"] == 0.5

    def test_average_precision_undefined_class(self):
        """Zero positive examples returns None, never zero."""
        y_true = np.array([1, 1], dtype=np.int64)
        y_probs = np.array([
            [0.1, 0.9, 0.0, 0.0, 0.0, 0.0],
            [0.2, 0.8, 0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float64)

        ap = compute_average_precision_ovr(y_true, y_probs)
        assert ap["per_class_average_precision"]["ACK"] is None
        assert ap["per_class_average_precision"]["BCC"] == 1.0


# -----------------------------------------------------------------------------
# 5. Input Validation & Error Handling
# -----------------------------------------------------------------------------

class TestInputValidation:
    def test_empty_arrays_raise_error(self):
        with pytest.raises(ValueError, match="non-empty"):
            validate_classification_inputs([], [])

    def test_shape_mismatch_raise_error(self):
        with pytest.raises(ValueError, match="Length mismatch"):
            validate_classification_inputs([0, 1], [0])

    def test_invalid_class_index_raises_error(self):
        with pytest.raises(ValueError, match="outside valid range"):
            validate_classification_inputs([0, 6], [0, 1])

    def test_probability_shape_mismatch_raises_error(self):
        with pytest.raises(ValueError, match="y_probs must be 2D"):
            validate_classification_inputs([0, 1], [0, 1], y_probs=[0.5, 0.5])

    def test_probability_row_sum_deviation_raises_error(self):
        bad_probs = [[0.8, 0.1, 0.0, 0.0, 0.0, 0.0], [0.1, 0.1, 0.1, 0.1, 0.1, 0.1]]  # row 0 sums to 0.9
        with pytest.raises(ValueError, match="rows must sum to 1.0"):
            validate_classification_inputs([0, 1], [0, 1], y_probs=bad_probs)

    def test_non_finite_probability_raises_error(self):
        bad_probs = [[float("nan"), 0.5, 0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0, 0.0, 0.0]]
        with pytest.raises(ValueError, match="non-finite"):
            validate_classification_inputs([0, 1], [0, 1], y_probs=bad_probs)


# -----------------------------------------------------------------------------
# 6. Model Profiling: Parameters, Checkpoint Size, Latency
# -----------------------------------------------------------------------------

class TinyMockModel(nn.Module):
    """Tiny CPU-safe neural network with 4 input and 6 output features for testing profiling."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)   # 4*8 + 8 = 40 params
        self.fc2 = nn.Linear(8, 6)   # 8*6 + 6 = 54 params -> Total = 94 params

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class TestModelProfiling:
    def test_parameter_counting_all_trainable(self):
        model = TinyMockModel()
        p = profile_model_parameters(model)
        assert p["total_parameters"] == 94
        assert p["trainable_parameters"] == 94
        assert p["frozen_parameters"] == 0

    def test_parameter_counting_partially_frozen(self):
        model = TinyMockModel()
        for param in model.fc1.parameters():
            param.requires_grad = False

        p = profile_model_parameters(model)
        assert p["total_parameters"] == 94
        assert p["trainable_parameters"] == 54
        assert p["frozen_parameters"] == 40

    def test_checkpoint_size_reporting_temp_file(self):
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            f.write(b"0" * (1024 * 1024 * 2))  # Exactly 2.0 MB
            temp_path = f.name

        try:
            size_mb = get_checkpoint_size_mb(temp_path)
            assert size_mb == 2.0
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_checkpoint_size_missing_file_returns_none(self):
        assert get_checkpoint_size_mb("non_existent_model_checkpoint.pth") is None

    def test_latency_profiler_with_mock_model(self):
        model = TinyMockModel()
        dummy_input = torch.randn(2, 4)  # batch size 2

        stats = measure_inference_latency(model, dummy_input, warmup_iterations=2, timed_iterations=5)
        assert stats["batch_size"] == 2
        assert stats["iterations"] == 5
        assert stats["mean_latency_ms"] >= 0.0
        assert stats["median_latency_ms"] >= 0.0
        assert stats["p95_latency_ms"] >= 0.0
        assert stats["throughput_fps"] > 0.0


# -----------------------------------------------------------------------------
# 7. Historical Experiments A–E Ingestion
# -----------------------------------------------------------------------------

class TestHistoricalExperiments:
    def test_load_historical_experiments(self):
        records = load_historical_experiments()
        assert len(records) == 5

        # Verify Exp A
        exp_a = next(r for r in records if r["experiment_id"] == "A")
        assert exp_a["accuracy"] == 65.75
        assert exp_a["macro_f1"] == 0.6220
        assert exp_a["weighted_f1"] == 0.6714
        assert exp_a["mel_recall"] == 85.71
        assert exp_a["scc_recall"] == 30.77
        assert exp_a["best_epoch"] == 7
        assert exp_a["macro_roc_auc"] is None  # Not fabricated!
        assert exp_a["mcc"] is None

        # Verify Exp B
        exp_b = next(r for r in records if r["experiment_id"] == "B")
        assert exp_b["accuracy"] == 71.56
        assert exp_b["macro_f1"] == 0.6045
        assert exp_b["best_epoch"] == 5

        # Verify Exp C
        exp_c = next(r for r in records if r["experiment_id"] == "C")
        assert exp_c["accuracy"] == 62.69
        assert exp_c["macro_f1"] == 0.5890
        assert exp_c["best_epoch"] == 6

        # Verify Exp D
        exp_d = next(r for r in records if r["experiment_id"] == "D")
        assert exp_d["accuracy"] == 69.11
        assert exp_d["macro_f1"] == 0.5783
        assert exp_d["best_epoch"] == 4

        # Verify Exp E
        exp_e = next(r for r in records if r["experiment_id"] == "E")
        assert exp_e["accuracy"] == 65.75
        assert exp_e["macro_f1"] == 0.5730
        assert exp_e["best_epoch"] == 7


# -----------------------------------------------------------------------------
# 8. Leaderboard Exporters: JSON and Markdown
# -----------------------------------------------------------------------------

class TestLeaderboardExporters:
    def test_strict_json_serialization_handles_null(self):
        record = {
            "model_name": "TestModel",
            "accuracy": 85.0,
            "macro_f1": 0.82,
            "undefined_metric": None,
            "nested": {"val": None, "score": 0.5},
        }
        json_output = generate_json_leaderboard([record])
        # Verify valid JSON
        parsed = json.loads(json_output)
        assert parsed["leaderboard"][0]["undefined_metric"] is None
        assert parsed["leaderboard"][0]["accuracy"] == 85.0
        # Verify raw string contains explicit "null"
        assert '"undefined_metric": null' in json_output

    def test_markdown_leaderboard_na_formatting(self):
        records = load_historical_experiments()
        md_table = generate_markdown_leaderboard(records)
        assert "# DermAI Model Benchmarking & Comparison Leaderboard" in md_table
        assert "| **Experiment A (Baseline)** |" in md_table
        assert "65.75%" in md_table
        assert "0.6220" in md_table
        assert "N/A" in md_table  # For unavailable historical metrics

    def test_evaluate_predictions_aggregation(self):
        y_true = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
        y_pred = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
        y_probs = np.eye(6, dtype=np.float64)

        model = TinyMockModel()
        record = evaluate_predictions(
            y_true,
            y_pred,
            y_probs,
            model_name="MockCNN",
            architecture="tiny_mock",
            model=model,
        )

        assert record["model_name"] == "MockCNN"
        assert record["accuracy"] == 100.0
        assert record["total_parameters"] == 94
        assert record["macro_roc_auc"] == 1.0
        assert record["macro_average_precision"] == 1.0


# -----------------------------------------------------------------------------
# 9. Confusion Matrix Normalization (Module 12 Phase 12.2)
# -----------------------------------------------------------------------------

class TestConfusionMatrixNormalization:
    """Tests for compute_confusion_matrix normalize options: None, 'true', 'pred', 'all'."""

    def test_normalize_none_returns_raw_int_matrix(self, known_imbalanced_data):
        y_true, y_pred = known_imbalanced_data
        cm = compute_confusion_matrix(y_true, y_pred, num_classes=6, normalize=None)
        assert cm.dtype == np.int64
        assert np.issubdtype(cm.dtype, np.integer)
        assert cm[0, 0] == 2
        assert cm[0, 1] == 1
        assert np.sum(cm) == len(y_true)

    def test_normalize_true_row_normalization(self, known_imbalanced_data):
        y_true, y_pred = known_imbalanced_data
        cm_norm = compute_confusion_matrix(y_true, y_pred, num_classes=6, normalize="true")
        assert cm_norm.dtype == np.float64
        # Class 0: 3 true samples -> row sum must be 1.0
        assert math.isclose(np.sum(cm_norm[0, :]), 1.0, abs_tol=1e-5)
        # Class 0: 2 correct out of 3 -> 2/3
        assert math.isclose(cm_norm[0, 0], 2 / 3, abs_tol=1e-5)
        # Class 0 misclassified as 1: 1 out of 3 -> 1/3
        assert math.isclose(cm_norm[0, 1], 1 / 3, abs_tol=1e-5)
        # Class 1: 3 true samples, 3 correct -> 1.0 on diagonal
        assert math.isclose(cm_norm[1, 1], 1.0, abs_tol=1e-5)
        assert math.isclose(np.sum(cm_norm[1, :]), 1.0, abs_tol=1e-5)

    def test_normalize_pred_column_normalization(self, known_imbalanced_data):
        y_true, y_pred = known_imbalanced_data
        cm_norm = compute_confusion_matrix(y_true, y_pred, num_classes=6, normalize="pred")
        assert cm_norm.dtype == np.float64
        # Column 0: predicted class 0 has 2 from class 0 and 1 from class 2 -> sum 3
        assert math.isclose(np.sum(cm_norm[:, 0]), 1.0, abs_tol=1e-5)
        assert math.isclose(cm_norm[0, 0], 2 / 3, abs_tol=1e-5)
        assert math.isclose(cm_norm[2, 0], 1 / 3, abs_tol=1e-5)
        # Column 1: predicted class 1 has 1 from class 0 and 3 from class 1 -> sum 4
        assert math.isclose(np.sum(cm_norm[:, 1]), 1.0, abs_tol=1e-5)
        assert math.isclose(cm_norm[0, 1], 1 / 4, abs_tol=1e-5)
        assert math.isclose(cm_norm[1, 1], 3 / 4, abs_tol=1e-5)

    def test_normalize_all_total_normalization(self, known_imbalanced_data):
        y_true, y_pred = known_imbalanced_data
        cm_norm = compute_confusion_matrix(y_true, y_pred, num_classes=6, normalize="all")
        assert cm_norm.dtype == np.float64
        assert math.isclose(np.sum(cm_norm), 1.0, abs_tol=1e-5)
        # 10 total samples, cm[0, 0] was 2 -> 2/10 = 0.2
        assert math.isclose(cm_norm[0, 0], 0.2, abs_tol=1e-5)

    def test_normalize_zero_support_row_safe(self, known_imbalanced_data):
        y_true, y_pred = known_imbalanced_data
        # Classes 4 and 5 have 0 support in known_imbalanced_data
        cm_norm = compute_confusion_matrix(y_true, y_pred, num_classes=6, normalize="true")
        assert np.all(cm_norm[4, :] == 0.0)
        assert np.all(cm_norm[5, :] == 0.0)
        assert not np.any(np.isnan(cm_norm))
        assert not np.any(np.isinf(cm_norm))

    def test_normalize_zero_predicted_column_safe(self, known_imbalanced_data):
        y_true, y_pred = known_imbalanced_data
        # Classes 4 and 5 were never predicted
        cm_norm = compute_confusion_matrix(y_true, y_pred, num_classes=6, normalize="pred")
        assert np.all(cm_norm[:, 4] == 0.0)
        assert np.all(cm_norm[:, 5] == 0.0)
        assert not np.any(np.isnan(cm_norm))
        assert not np.any(np.isinf(cm_norm))

    def test_normalize_invalid_option_raises_value_error(self, known_imbalanced_data):
        y_true, y_pred = known_imbalanced_data
        with pytest.raises(ValueError, match="Invalid normalize option"):
            compute_confusion_matrix(y_true, y_pred, normalize="invalid_mode")


# -----------------------------------------------------------------------------
# 10. Common Confusion Identification (Module 12 Phase 12.2)
# -----------------------------------------------------------------------------

class TestCommonConfusionIdentification:
    """Tests for identify_common_confusions ranking, filtering, and validation."""

    def test_identify_common_confusions_ranking(self):
        # 3x3 matrix:
        # Class 0: 10 correct, 5 misclassified as 1, 2 misclassified as 2 -> row sum 17
        # Class 1: 8 correct, 1 misclassified as 0, 4 misclassified as 2 -> row sum 13
        # Class 2: 15 correct, 0 misclassified
        cm = np.array([
            [10, 5, 2],
            [1, 8, 4],
            [0, 0, 15],
        ], dtype=np.int64)
        names = ["ACK", "BCC", "MEL"]

        confusions = identify_common_confusions(cm, class_names=names, top_k=5)
        assert len(confusions) == 4
        # Highest count: (0, 1) with count=5
        assert confusions[0]["true_class"] == "ACK"
        assert confusions[0]["predicted_class"] == "BCC"
        assert confusions[0]["count"] == 5
        assert math.isclose(confusions[0]["error_rate"], 5 / 17, abs_tol=1e-3)
        assert confusions[0]["true_class_support"] == 17

        # Second highest: (1, 2) with count=4
        assert confusions[1]["true_class"] == "BCC"
        assert confusions[1]["predicted_class"] == "MEL"
        assert confusions[1]["count"] == 4
        assert math.isclose(confusions[1]["error_rate"], 4 / 13, abs_tol=1e-3)

        # Third highest: (0, 2) with count=2
        assert confusions[2]["true_class"] == "ACK"
        assert confusions[2]["predicted_class"] == "MEL"
        assert confusions[2]["count"] == 2

        # Fourth highest: (1, 0) with count=1
        assert confusions[3]["true_class"] == "BCC"
        assert confusions[3]["predicted_class"] == "ACK"
        assert confusions[3]["count"] == 1

    def test_identify_common_confusions_excludes_diagonal(self):
        # Perfectly diagonal confusion matrix
        cm = np.diag([10, 20, 30, 40, 50, 60])
        confusions = identify_common_confusions(cm)
        assert confusions == []

    def test_identify_common_confusions_top_k(self):
        # 4 misclassifications, request top_k=2
        cm = np.array([
            [10, 4, 3],
            [2, 10, 1],
            [0, 0, 10],
        ], dtype=np.int64)
        names = ["ACK", "BCC", "MEL"]
        confusions = identify_common_confusions(cm, class_names=names, top_k=2)
        assert len(confusions) == 2
        assert confusions[0]["count"] == 4
        assert confusions[1]["count"] == 3

    def test_identify_common_confusions_zero_support_row(self):
        cm = np.zeros((3, 3), dtype=np.int64)
        cm[0, 0] = 5
        # Row 1 and Row 2 have 0 support
        confusions = identify_common_confusions(cm, class_names=["A", "B", "C"])
        assert confusions == []

    def test_identify_common_confusions_non_square_raises_error(self):
        cm = np.ones((3, 4), dtype=np.int64)
        with pytest.raises(ValueError, match="square"):
            identify_common_confusions(cm)

    def test_identify_common_confusions_class_name_length_mismatch(self):
        cm = np.eye(3, dtype=np.int64)
        with pytest.raises(ValueError, match="Length of class_names"):
            identify_common_confusions(cm, class_names=["A", "B"])

    def test_identify_common_confusions_invalid_top_k(self):
        cm = np.eye(6, dtype=np.int64)
        with pytest.raises(ValueError, match="top_k"):
            identify_common_confusions(cm, top_k=0)
        with pytest.raises(ValueError, match="top_k"):
            identify_common_confusions(cm, top_k=-1)


# -----------------------------------------------------------------------------
# 11. Poorly Performing Class Identification (Module 12 Phase 12.2)
# -----------------------------------------------------------------------------

class TestPoorlyPerformingClasses:
    """Tests for identify_poorly_performing_classes thresholding and triage."""

    def test_identify_poorly_performing_classes_flags_low_recall_and_f1(self):
        metrics = {
            "per_class": {
                "ACK": {"recall": 0.85, "f1": 0.80, "support": 100},
                "BCC": {"recall": 0.55, "f1": 0.70, "support": 80},   # Recall < 0.60
                "MEL": {"recall": 0.70, "f1": 0.50, "support": 40},   # F1 < 0.60
                "NEV": {"recall": 0.40, "f1": 0.45, "support": 50},   # Both < 0.60
                "SCC": {"recall": None, "f1": 0.00, "support": 0},    # Zero support
                "SEK": {"recall": 0.90, "f1": 0.88, "support": 120},  # Well-performing
            }
        }

        flagged = identify_poorly_performing_classes(metrics, threshold=0.60)
        flagged_names = [item["class_name"] for item in flagged]

        assert "ACK" not in flagged_names
        assert "SEK" not in flagged_names
        assert "BCC" in flagged_names
        assert "MEL" in flagged_names
        assert "NEV" in flagged_names
        assert "SCC" in flagged_names

        bcc_info = next(item for item in flagged if item["class_name"] == "BCC")
        assert bcc_info["reasons"] == ["recall_below_threshold"]

        mel_info = next(item for item in flagged if item["class_name"] == "MEL")
        assert mel_info["reasons"] == ["f1_below_threshold"]

        nev_info = next(item for item in flagged if item["class_name"] == "NEV")
        assert "recall_below_threshold" in nev_info["reasons"]
        assert "f1_below_threshold" in nev_info["reasons"]

        scc_info = next(item for item in flagged if item["class_name"] == "SCC")
        assert "zero_support" in scc_info["reasons"]
        assert scc_info["recall"] is None

    def test_identify_poorly_performing_classes_none_flagged_when_all_pass(self):
        metrics = {
            "per_class": {
                "ACK": {"recall": 0.80, "f1": 0.80, "support": 50},
                "BCC": {"recall": 0.75, "f1": 0.70, "support": 50},
            }
        }
        flagged = identify_poorly_performing_classes(metrics, threshold=0.60)
        assert flagged == []

    def test_identify_poorly_performing_classes_custom_threshold(self):
        metrics = {
            "per_class": {
                "ACK": {"recall": 0.75, "f1": 0.75, "support": 50},
            }
        }
        assert identify_poorly_performing_classes(metrics, threshold=0.70) == []
        flagged = identify_poorly_performing_classes(metrics, threshold=0.80)
        assert len(flagged) == 1
        assert flagged[0]["class_name"] == "ACK"
        assert flagged[0]["threshold"] == 0.80

    def test_identify_poorly_performing_classes_invalid_threshold_raises_error(self):
        metrics = {"per_class": {}}
        with pytest.raises(ValueError, match="threshold"):
            identify_poorly_performing_classes(metrics, threshold=-0.1)
        with pytest.raises(ValueError, match="threshold"):
            identify_poorly_performing_classes(metrics, threshold=1.1)
        with pytest.raises(ValueError, match="threshold"):
            identify_poorly_performing_classes(metrics, threshold="high")

    def test_identify_poorly_performing_classes_missing_per_class_raises_error(self):
        with pytest.raises(ValueError, match="'per_class'"):
            identify_poorly_performing_classes({})


# -----------------------------------------------------------------------------
# 12. Safety & Dataset Isolation Verification
# -----------------------------------------------------------------------------

class TestSafetyAndDatasetIsolation:
    def test_test_csv_is_never_accessed(self):
        """Verify benchmark engine does not hardcode or access dataset/processed/test.csv."""
        import benchmark_engine
        engine_source = Path(benchmark_engine.__file__).read_text(encoding="utf-8")
        assert "test.csv" not in engine_source, "benchmark_engine.py must not contain references to test.csv!"

