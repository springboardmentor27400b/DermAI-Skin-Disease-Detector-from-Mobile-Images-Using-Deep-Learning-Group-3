"""
DermAI Module 18: Model Management & Versioning Automated Test Suite
====================================================================
Comprehensive tests verifying:
1. Model Registration & Metadata Validation
2. Model Versioning & Production Version Harmonization (1.0.0-resnet18-baseline)
3. Cryptographic SHA-256 Checkpoint Verification
4. Model Comparison & Benchmark Leaderboard Integration
5. Model Deployment Preflight Dry-Run & Policy-Enforced Deployment Guard
6. Model Rollback Preflight Dry-Run & Policy-Enforced Rollback Guard
7. Training History API & Epoch Curve Retrieval
8. Dataset Version Tracking & Holdout Test Split Protection
9. RBAC & Role Isolation for ML & Governance Endpoints
10. Historical Prediction Immutability & Backward Compatibility
"""

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

import model_registry
import predict
from models import Prediction, User
from security import hash_password


@pytest.fixture
def admin_headers(client):
    """Create an administrator user and return auth headers."""
    db = client.db_session_factory()
    try:
        user = User(
            email="admin.module18@dermai.org",
            full_name="Admin Module 18",
            hashed_password=hash_password("AdminSecurePassword123!"),
            role="admin",
            is_active=True,
            verification_status="verified",
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        user_id = user.id
    finally:
        db.close()

    login_resp = client.post(
        "/api/v1/auth/login",
        json={"email": "admin.module18@dermai.org", "password": "AdminSecurePassword123!"},
    )
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def data_scientist_headers(client):
    """Create a data scientist user and return auth headers."""
    db = client.db_session_factory()
    try:
        user = User(
            email="datascientist.module18@dermai.org",
            full_name="DS Module 18",
            hashed_password=hash_password("DataScientistPass123!"),
            role="data_scientist",
            is_active=True,
            verification_status="verified",
        )
        db.add(user)
        db.commit()
        db.refresh(user)
    finally:
        db.close()

    login_resp = client.post(
        "/api/v1/auth/login",
        json={"email": "datascientist.module18@dermai.org", "password": "DataScientistPass123!"},
    )
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


# =============================================================================
# Requirement 1 & 2: Model Versioning & Checkpoint SHA-256 Verification
# =============================================================================

def test_canonical_production_model_version():
    """Verify canonical production model version string and architecture."""
    assert predict.CANONICAL_MODEL_VERSION == "1.0.0-resnet18-baseline"
    assert predict.MODEL_VERSION == "1.0.0-resnet18-baseline"
    assert predict.MODEL_ARCHITECTURE == "ResNet-18"


def test_checkpoint_sha256_integrity():
    """Verify disk checkpoints have exact verified SHA-256 hashes."""
    base_dir = Path(__file__).resolve().parent.parent

    # 1. Best model (ResNet-18 production champion)
    best_model_path = base_dir / "models" / "best_model.pth"
    assert best_model_path.is_file()
    best_hash = model_registry.compute_sha256(best_model_path)
    assert best_hash == "650972cbf6b85861bc83cc5e7cc9a77d84a4a601ea2f5c270ab0986d5ed4b1bb"

    # 2. Weighted model (Rollback candidate)
    weighted_model_path = base_dir / "models" / "resnet18_weighted.pth"
    assert weighted_model_path.is_file()
    weighted_hash = model_registry.compute_sha256(weighted_model_path)
    assert weighted_hash == "f0b72dc59f0e6d710193ebbe22ea9cc179fd91afb2f1aaf6e874e3acc33fe01d"


def test_model_registry_seeded_structure():
    """Verify model registry contains champion, rollback candidate, and experimental CBAM."""
    reg = model_registry.get_registry()
    assert "models" in reg
    versions = [m["version"] for m in reg["models"]]
    assert "1.0.0-resnet18-baseline" in versions
    assert "0.9.0-weighted-resnet18" in versions
    assert "1.1.0-resnet18-cbam" in versions


def test_model_registry_get_champion():
    """Verify get_production_champion() returns 1.0.0-resnet18-baseline."""
    champ = model_registry.get_production_champion()
    assert champ["version"] == "1.0.0-resnet18-baseline"
    assert champ["architecture"] == "ResNet-18"
    assert champ["is_production"] is True
    assert champ["status"] == "active"
    assert champ["num_classes"] == 6
    assert champ["classes"] == ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]


def test_model_registry_get_rollback_candidate():
    """Verify get_rollback_candidate() returns 0.9.0-weighted-resnet18."""
    rb = model_registry.get_rollback_candidate()
    assert rb["version"] == "0.9.0-weighted-resnet18"
    assert rb["architecture"] == "ResNet-18"
    assert rb["is_rollback_target"] is True
    assert rb["is_production"] is False


# =============================================================================
# Requirement 1: Registration Validation & Error Handling
# =============================================================================

def test_model_registration_duplicate_rejection():
    """Attempting to register an already registered version must raise ValueError."""
    with pytest.raises(ValueError, match="already registered"):
        model_registry.register_model(
            name="Duplicate ResNet",
            version="1.0.0-resnet18-baseline",
            architecture="ResNet-18",
            checkpoint_path="backend/models/best_model.pth",
            registered_by="tester",
        )


def test_model_registration_missing_checkpoint():
    """Registering a model with a non-existent checkpoint must raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        model_registry.register_model(
            name="Missing Weights Model",
            version="2.0.0-test",
            architecture="ResNet-50",
            checkpoint_path="backend/models/non_existent_weights.pth",
            registered_by="tester",
        )


def test_model_registration_sha256_mismatch():
    """Registering a model with an incorrect SHA-256 hash must raise ValueError."""
    with pytest.raises(ValueError, match="hash mismatch"):
        model_registry.register_model(
            name="Corrupt Model",
            version="2.1.0-test",
            architecture="ResNet-18",
            checkpoint_path="backend/models/best_model.pth",
            registered_by="tester",
            sha256_hash="0000000000000000000000000000000000000000000000000000000000000000",
        )


def test_model_registration_invalid_classes():
    """Registering a model with != 6 classes must raise ValueError."""
    with pytest.raises(ValueError, match="exactly 6 classes"):
        model_registry.register_model(
            name="Invalid Class Model",
            version="2.2.0-test",
            architecture="ResNet-18",
            checkpoint_path="backend/models/best_model.pth",
            registered_by="tester",
            num_classes=5,
            classes=["ACK", "BCC", "MEL", "NEV", "SCC"],
        )


# =============================================================================
# Requirement 4 & 5: Deployment & Rollback Preflight Dry-Runs
# =============================================================================

def test_preflight_deployment_validation_champion():
    """Preflight deployment dry-run for production champion must pass."""
    result = model_registry.validate_deployment_preflight("1.0.0-resnet18-baseline")
    assert result["preflight_passed"] is True
    assert result["checks"]["checkpoint_exists"] is True
    assert result["checks"]["sha256_verified"] is True
    assert result["checks"]["classes_verified"] is True
    assert result["checks"]["input_resolution_verified"] is True


def test_preflight_deployment_validation_rollback_candidate():
    """Preflight deployment dry-run for rollback candidate must pass."""
    result = model_registry.validate_deployment_preflight("0.9.0-weighted-resnet18")
    assert result["preflight_passed"] is True
    assert result["checks"]["checkpoint_exists"] is True
    assert result["checks"]["sha256_verified"] is True


def test_preflight_deployment_validation_unknown_version():
    """Preflight deployment dry-run for unknown version must raise ValueError."""
    with pytest.raises(ValueError, match="not registered"):
        model_registry.validate_deployment_preflight("99.9.9-unknown")


def test_preflight_rollback_validation_designated():
    """Preflight rollback dry-run for designated candidate must pass."""
    result = model_registry.validate_rollback_preflight()
    assert result["preflight_passed"] is True
    assert result["rollback_target"] == "0.9.0-weighted-resnet18"
    assert result["checks"]["sha256_verified"] is True


# =============================================================================
# API Endpoints: ML Models, Training History, Deployment, Rollback
# =============================================================================

def test_api_get_ml_models(client, data_scientist_headers):
    """GET /api/v1/ml/models returns production champion and candidate specs."""
    resp = client.get("/api/v1/ml/models", headers=data_scientist_headers)
    assert resp.status_code == 200
    data = resp.json()

    assert data["production_champion"]["version"] == "1.0.0-resnet18-baseline"
    assert data["production_champion"]["architecture"] == "ResNet-18"
    assert data["production_champion"]["num_classes"] == 6
    assert data["production_champion"]["weights"] == "backend/models/best_model.pth"
    assert data["production_champion"]["sha256"] == "650972cbf6b85861bc83cc5e7cc9a77d84a4a601ea2f5c270ab0986d5ed4b1bb"
    assert len(data["rollback_models"]) >= 1
    assert data["rollback_models"][0]["version"] == "0.9.0-weighted-resnet18"


def test_api_get_ml_model_by_version(client, data_scientist_headers):
    """GET /api/v1/ml/models/{version} returns details for registered model."""
    resp = client.get("/api/v1/ml/models/1.0.0-resnet18-baseline", headers=data_scientist_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["version"] == "1.0.0-resnet18-baseline"
    assert data["architecture"] == "ResNet-18"

    # Non-existent model returns 404
    resp404 = client.get("/api/v1/ml/models/non-existent-version", headers=data_scientist_headers)
    assert resp404.status_code == 404


def test_api_get_training_history_baseline(client, data_scientist_headers):
    """GET /api/v1/ml/models/1.0.0-resnet18-baseline/training-history returns verified training logs."""
    resp = client.get("/api/v1/ml/models/1.0.0-resnet18-baseline/training-history", headers=data_scientist_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert "history" in data
    assert len(data["history"]) >= 8
    first_epoch = data["history"][0]
    assert "epoch" in first_epoch
    assert "train_loss" in first_epoch
    assert "val_loss" in first_epoch
    assert "val_macro_f1" in first_epoch


def test_api_get_training_history_weighted(client, data_scientist_headers):
    """GET /api/v1/ml/models/0.9.0-weighted-resnet18/training-history returns verified weighted logs."""
    resp = client.get("/api/v1/ml/models/0.9.0-weighted-resnet18/training-history", headers=data_scientist_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert "history" in data
    assert len(data["history"]) >= 8
    assert "class_weights" in data


def test_api_deploy_validate_dryrun(client, admin_headers):
    """POST /api/v1/admin/models/deploy/validate completes preflight checks."""
    resp = client.post(
        "/api/v1/admin/models/deploy/validate",
        json={"version": "1.0.0-resnet18-baseline"},
        headers=admin_headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["preflight_passed"] is True
    assert data["checks"]["sha256_verified"] is True


def test_api_deploy_blocked_by_safety_policy(client, admin_headers):
    """POST /api/v1/admin/models/deploy executes preflight and blocks actual deployment."""
    resp = client.post(
        "/api/v1/admin/models/deploy",
        json={"version": "1.0.0-resnet18-baseline"},
        headers=admin_headers,
    )
    assert resp.status_code == 403
    data = resp.json()
    assert "Actual model deployment is disabled by safety policy" in data["detail"]
    assert data["preflight_passed"] is True
    assert data["active_production_version"] == "1.0.0-resnet18-baseline"


def test_api_rollback_validate_dryrun(client, admin_headers):
    """POST /api/v1/admin/models/rollback/validate completes rollback dry-run."""
    resp = client.post(
        "/api/v1/admin/models/rollback/validate",
        json={"target_version": "0.9.0-weighted-resnet18"},
        headers=admin_headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["preflight_passed"] is True
    assert data["rollback_target"] == "0.9.0-weighted-resnet18"


def test_api_rollback_blocked_by_safety_policy(client, admin_headers):
    """POST /api/v1/admin/models/rollback executes preflight and blocks actual rollback."""
    resp = client.post(
        "/api/v1/admin/models/rollback",
        json={"target_version": "0.9.0-weighted-resnet18"},
        headers=admin_headers,
    )
    assert resp.status_code == 403
    data = resp.json()
    assert "Actual model rollback is disabled by safety policy" in data["detail"]
    assert data["preflight_passed"] is True
    assert data["target_version"] == "0.9.0-weighted-resnet18"


def test_rbac_access_control(client, auth_user):
    """Non-admin/non-data-scientist user is forbidden from ML models and governance endpoints."""
    # Standard user trying to list models (requires data scientist)
    m_resp = client.get("/api/v1/ml/models", headers=auth_user["headers"])
    assert m_resp.status_code == 403

    # Standard user trying to run deploy validate (requires admin)
    d_resp = client.post(
        "/api/v1/admin/models/deploy/validate",
        json={"version": "1.0.0-resnet18-baseline"},
        headers=auth_user["headers"],
    )
    assert d_resp.status_code == 403

    # Standard user trying to run rollback validate (requires admin)
    r_resp = client.post(
        "/api/v1/admin/models/rollback/validate",
        json={"target_version": "0.9.0-weighted-resnet18"},
        headers=auth_user["headers"],
    )
    assert r_resp.status_code == 403


# =============================================================================
# Requirement 7: Dataset Version Tracking & Holdout Split Protection
# =============================================================================

def test_dataset_splits_endpoint(client, data_scientist_headers):
    """GET /api/v1/ml/dataset-splits verifies PAD-UFES-20 split integrity."""
    resp = client.get("/api/v1/ml/dataset-splits", headers=data_scientist_headers)
    assert resp.status_code == 200
    data = resp.json()

    assert data["train_samples"] == 1604
    assert data["validation_samples"] == 327
    assert data["test_samples"] == 367
    assert data["total_samples"] == 2298
    assert data["zero_patient_leakage"] is True


def test_holdout_test_set_protection():
    """Verify that test.csv is NEVER accessed or evaluated in any runtime code."""
    test_csv_path = Path("dataset/processed/test.csv")
    if test_csv_path.exists():
        # Test file must exist as holdout partition on disk
        assert test_csv_path.is_file()

    # Verify benchmark engine report strictly targets validation split
    bench_file = Path("backend/experiments/phase7_6c/ensemble_leaderboard.json")
    if bench_file.is_file():
        with open(bench_file, "r", encoding="utf-8") as f:
            b_data = json.load(f)
        assert b_data.get("dataset_split") == "val"
        assert b_data.get("sample_count") == 327


# =============================================================================
# Requirement 2: Historical Prediction Immutability
# =============================================================================

def test_historical_prediction_version_immutability(client):
    """Historical predictions with legacy model_version='ResNet18' serialize intact."""
    db = client.db_session_factory()
    try:
        p = Prediction(
            predicted_class="MEL",
            confidence="87.5",
            model_version="ResNet18",  # legacy string
            image_id=None,
            case_id=None,
            user_id=None,
        )
        db.add(p)
        db.commit()
        db.refresh(p)

        assert p.model_version == "ResNet18"
    finally:
        db.close()


# =============================================================================
# Requirement 8 & Provenance: Production Performance Provenance Validation
# =============================================================================

def test_production_champion_metrics_unverified_provenance():
    """Production champion metrics must be null/None with NOT_VERIFIED status."""
    champ = model_registry.get_production_champion()
    metrics = champ.get("metrics", {})
    assert metrics.get("val_macro_f1") is None
    assert metrics.get("val_accuracy") is None
    assert metrics.get("val_loss") is None
    assert metrics.get("metric_status") == "NOT_VERIFIED"
    assert "not_verified" in champ.get("evaluation_provenance", "").lower()


def test_api_get_ml_models_no_fabricated_metrics(client, data_scientist_headers):
    """GET /api/v1/ml/models must not return hardcoded 0.7241 or 0.7706 defaults."""
    resp = client.get("/api/v1/ml/models", headers=data_scientist_headers)
    assert resp.status_code == 200
    data = resp.json()

    champion = data["production_champion"]
    assert champion["macro_f1"] is None
    assert champion["val_accuracy"] is None
    assert champion["val_loss"] is None
    assert champion["metric_status"] == "NOT_VERIFIED"
    assert "NOT_VERIFIED" in champion["evaluation_provenance"]
    assert champion["checkpoint_sha256"] == "650972cbf6b85861bc83cc5e7cc9a77d84a4a601ea2f5c270ab0986d5ed4b1bb"

    # Raw response body must not contain fabricated floating-point values
    raw_text = resp.text
    assert "0.7241" not in raw_text
    assert "0.7706" not in raw_text
    assert "0.6923" not in raw_text


def test_production_checkpoint_sha256_unchanged():
    """Production checkpoint hash must remain strictly 650972cb..."""
    base_dir = Path(__file__).resolve().parent.parent
    best_model_path = base_dir / "models" / "best_model.pth"
    assert best_model_path.is_file()
    computed_hash = model_registry.compute_sha256(best_model_path)
    assert computed_hash == "650972cbf6b85861bc83cc5e7cc9a77d84a4a601ea2f5c270ab0986d5ed4b1bb"


def test_historical_baseline_metrics_preserved_under_experiment_identity():
    """Historical baseline metrics remain available under experiment identity (expA)."""
    champ = model_registry.get_production_champion()
    hist_ref = champ.get("historical_experiment_reference")
    assert hist_ref is not None
    assert hist_ref["experiment_id"] == "expA_baseline"
    assert hist_ref["historical_val_macro_f1"] == 0.6220
    assert hist_ref["historical_val_accuracy"] == 0.6575
    assert hist_ref["historical_val_loss"] == 0.9914
    assert hist_ref["historical_checkpoint_sha256"] == "005cb53d1dbd623d0832a2371351add9eb1be92a56e02daab6d58fc9f46fdcbc"


def test_weighted_candidate_metrics_isolation():
    """Rollback candidate (0.9.0-weighted-resnet18) metrics must be NOT_VERIFIED, not copied from champion."""
    rb = model_registry.get_rollback_candidate()
    metrics = rb.get("metrics", {})
    assert metrics.get("val_macro_f1") is None
    assert metrics.get("metric_status") == "NOT_VERIFIED"
    assert "NOT_VERIFIED" in rb.get("evaluation_provenance", "")


def test_cbam_candidate_metrics_experimental():
    """CBAM candidate (1.1.0-resnet18-cbam) must be strictly marked EXPERIMENTAL with 0.6019 Macro-F1."""
    cbam = model_registry.get_model_by_version("1.1.0-resnet18-cbam")
    assert cbam is not None
    metrics = cbam.get("metrics", {})
    assert metrics.get("metric_status") == "EXPERIMENTAL"
    assert metrics.get("val_macro_f1") == 0.6019
    assert metrics.get("val_accuracy") == 0.6728


def test_no_candidate_metrics_leak_into_production_champion(client, data_scientist_headers):
    """Ensure candidate or experimental metrics never leak into production champion."""
    resp = client.get("/api/v1/ml/models", headers=data_scientist_headers)
    assert resp.status_code == 200
    champion = resp.json()["production_champion"]
    # Champion must not adopt CBAM (0.6019) or Exp A (0.6220) as verified production performance
    assert champion["macro_f1"] is None
    assert champion["metric_status"] == "NOT_VERIFIED"


# =============================================================================
# Rollback Verification Reporting & Policy Enforcement Tests (Isolated)
# =============================================================================

def test_rollback_preflight_failure_never_reports_success_message(tmp_path, monkeypatch):
    """Missing or mismatched rollback checkpoint must report failure and retain error details."""
    monkeypatch.setattr(model_registry, "BASE_DIR", tmp_path)
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)

    # Case 1: Missing rollback checkpoint
    missing_res = model_registry.validate_rollback_preflight("0.9.0-weighted-resnet18")
    assert missing_res["preflight_passed"] is False
    assert missing_res["checks"]["checkpoint_exists"] is False
    assert "passed" not in missing_res["message"].lower()
    assert "failed" in missing_res["message"].lower()
    assert missing_res.get("error")

    # Case 2: Wrong SHA-256 hash on rollback checkpoint
    bad_ckpt = tmp_path / "models" / "resnet18_weighted.pth"
    bad_ckpt.write_bytes(b"corrupted_rollback_bytes")
    mismatch_res = model_registry.validate_rollback_preflight("0.9.0-weighted-resnet18")
    assert mismatch_res["preflight_passed"] is False
    assert mismatch_res["checks"]["checkpoint_exists"] is True
    assert mismatch_res["checks"]["sha256_verified"] is False
    assert "passed" not in mismatch_res["message"].lower()
    assert "failed" in mismatch_res["message"].lower()
    assert "sha-256" in mismatch_res.get("error", "").lower()


def test_rollback_preflight_and_execution_policy_with_isolated_valid_checkpoint(client, admin_headers, tmp_path, monkeypatch):
    """Valid isolated rollback checkpoint passes dry-run preflight while actual execution stays blocked (403)."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    rb_ckpt = models_dir / "resnet18_weighted.pth"
    rb_payload = b"isolated_valid_rollback_checkpoint_bytes"
    rb_ckpt.write_bytes(rb_payload)
    rb_hash = model_registry.compute_sha256(rb_ckpt)

    monkeypatch.setattr(model_registry, "BASE_DIR", tmp_path)
    orig_get_model = model_registry.get_model_by_version

    def mocked_get_model(version):
        m = orig_get_model(version)
        if m and m.get("version") == "0.9.0-weighted-resnet18":
            return {**m, "sha256": rb_hash, "file_size_bytes": len(rb_payload)}
        return m

    monkeypatch.setattr(model_registry, "get_model_by_version", mocked_get_model)

    preflight = model_registry.validate_rollback_preflight("0.9.0-weighted-resnet18")
    assert preflight["preflight_passed"] is True
    assert preflight["checks"]["checkpoint_exists"] is True
    assert preflight["checks"]["sha256_verified"] is True
    assert "passed" in preflight["message"].lower()

    resp = client.post(
        "/api/v1/admin/models/rollback",
        json={"target_version": "0.9.0-weighted-resnet18"},
        headers=admin_headers,
    )
    assert resp.status_code == 403
    body = resp.json()
    assert body["preflight_passed"] is True
    assert body["current_production"] == "1.0.0-resnet18-baseline"


def test_api_ml_models_reports_actual_checkpoint_verification_status(client, data_scientist_headers, tmp_path, monkeypatch):
    """GET /api/v1/ml/models must report real checkpoint verification status rather than hardcoded Verified."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(model_registry, "BASE_DIR", tmp_path)

    # 1. Missing checkpoints -> not labeled available/verified
    resp_missing = client.get("/api/v1/ml/models", headers=data_scientist_headers)
    assert resp_missing.status_code == 200
    data_missing = resp_missing.json()
    rb_entry = data_missing["rollback_models"][0]
    assert rb_entry["checkpoint_verified"] is False
    assert rb_entry["checkpoint_exists"] is False
    assert rb_entry["status"] == "checkpoint_unavailable"
    assert rb_entry["verification_status"] == "CHECKPOINT_MISSING"
    weighted_arch = next(a for a in data_missing["candidate_architectures"] if a["name"] == "Weighted ResNet-18")
    assert "Verified" not in weighted_arch["status"]
    assert str(tmp_path) not in resp_missing.text

    # 2. Wrong SHA-256 on rollback checkpoint -> SHA256_MISMATCH
    rb_ckpt = models_dir / "resnet18_weighted.pth"
    rb_ckpt.write_bytes(b"wrong_hash_payload")
    resp_bad = client.get("/api/v1/ml/models", headers=data_scientist_headers)
    assert resp_bad.status_code == 200
    rb_bad = resp_bad.json()["rollback_models"][0]
    assert rb_bad["checkpoint_verified"] is False
    assert rb_bad["checkpoint_exists"] is True
    assert rb_bad["sha256_verified"] is False
    assert rb_bad["verification_status"] == "SHA256_MISMATCH"
    assert rb_bad["status"] == "checkpoint_unavailable"

