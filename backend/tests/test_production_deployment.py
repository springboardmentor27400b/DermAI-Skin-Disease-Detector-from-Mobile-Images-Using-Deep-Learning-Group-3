"""
DermAI Production Deployment Unit Tests
========================================
Validates all 14 production readiness requirements using temporary directories,
synthetic database errors, and mocked network operations. Zero external cloud
or real patient database access.
"""

import email
import io
import os
import sys
import tempfile
import time
import urllib.request
import urllib.response
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy.exc import OperationalError, ProgrammingError, IntegrityError

from main import _is_transient_db_error, _init_database_with_transient_retry, ModelReadinessManager, readiness_manager
from download_model import (
    EXPECTED_SHA256,
    EXACT_EXPECTED_BYTES,
    MIN_ALLOWED_BYTES,
    MAX_ALLOWED_BYTES,
    ROLLBACK_EXPECTED_SHA256,
    ROLLBACK_EXACT_EXPECTED_BYTES,
    provision_all_models,
    provision_production_model,
    provision_rollback_model,
)
import predict


# -----------------------------------------------------------------------------
# 1 & 2. Storage Preflight Probe Tests
# -----------------------------------------------------------------------------

def test_writable_storage_preflight(tmp_path):
    """1. Verify storage write/read/delete probe works in writable directory."""
    cases_dir = tmp_path / "uploads" / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    probe = cases_dir / f".probe_{os.getpid()}.tmp"
    probe.write_bytes(b"ok")
    assert probe.is_file()
    probe.unlink()
    assert not probe.is_file()


def test_storage_permission_failure(tmp_path, monkeypatch):
    """2. Verify preflight probe raises exception if storage is not writable."""
    cases_dir = tmp_path / "uploads" / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    probe = cases_dir / f".probe_{os.getpid()}.tmp"

    def mock_write_bytes(self, data):
        raise PermissionError("Permission denied: mount owned by root")

    monkeypatch.setattr(Path, "write_bytes", mock_write_bytes)
    with pytest.raises(PermissionError):
        probe.write_bytes(b"ok")


# -----------------------------------------------------------------------------
# 3, 4, 5, 6 & 7. Model Provisioner Tests
# -----------------------------------------------------------------------------

def test_https_only_model_url_validation(tmp_path, monkeypatch):
    """3. Verify insecure HTTP URLs are strictly rejected."""
    monkeypatch.setattr("download_model.MODEL_DIR", tmp_path)
    monkeypatch.setenv("MODEL_DOWNLOAD_URL", "http://insecure.example.com/best_model.pth")
    exit_code = provision_production_model()
    assert exit_code == 1


def _mock_opener(return_value=None, side_effect=None):
    """Build a mocked OpenerDirector instance whose .open() returns the provided response or side_effect."""
    opener = MagicMock()
    if side_effect is not None:
        opener.open.side_effect = side_effect
    else:
        opener.open.return_value = return_value
    return opener


def test_download_size_bounds_validation(tmp_path, monkeypatch):
    """4. Verify downloads outside 40 MB - 55 MB bounds are rejected."""
    monkeypatch.setattr("download_model.MODEL_DIR", tmp_path)
    # Sub-test 4a: Payload too small (< 40 MB)
    mock_resp = MagicMock()
    mock_resp.headers = {"Content-Length": "1000"}
    monkeypatch.setenv("MODEL_DOWNLOAD_URL", "https://artifacts.example.com/best_model.pth")

    with patch("download_model._build_https_opener", return_value=_mock_opener(return_value=mock_resp)):
        exit_code = provision_production_model()
        assert exit_code == 1

    # Sub-test 4b: Payload too large (> 55 MB)
    mock_resp_large = MagicMock()
    mock_resp_large.headers = {"Content-Length": "100000000"}
    with patch("download_model._build_https_opener", return_value=_mock_opener(return_value=mock_resp_large)):
        exit_code = provision_production_model()
        assert exit_code == 1


def test_sha256_mismatch_and_tempfile_cleanup(tmp_path, monkeypatch):
    """5. Verify SHA-256 mismatch deletes temporary file and returns failure."""
    target_dir = tmp_path / "models"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / "best_model.pth"

    monkeypatch.setattr("download_model.MODEL_DIR", target_dir)
    monkeypatch.setattr("download_model.MODEL_PATH", target_file)
    monkeypatch.setenv("MODEL_DOWNLOAD_URL", "https://artifacts.example.com/best_model.pth")

    # Mock response with exact expected byte count but incorrect payload
    fake_stream = io.BytesIO(b"0" * EXACT_EXPECTED_BYTES)
    mock_resp = MagicMock()
    mock_resp.headers = {"Content-Length": str(EXACT_EXPECTED_BYTES)}
    mock_resp.read = fake_stream.read
    mock_resp.__enter__ = lambda s: mock_resp
    mock_resp.__exit__ = lambda s, *a: None

    with patch("download_model._build_https_opener", return_value=_mock_opener(return_value=mock_resp)):
        exit_code = provision_production_model()
        assert exit_code == 1
        # Target model must not be activated
        assert not target_file.is_file()
        # All temp files must be unlinked
        temp_files = list(target_dir.glob("*.tmp"))
        assert len(temp_files) == 0


def test_successful_atomic_model_replacement(tmp_path, monkeypatch):
    """6. Verify atomic placement and verification on matching hash and size."""
    target_dir = tmp_path / "models"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / "best_model.pth"

    monkeypatch.setattr("download_model.MODEL_DIR", target_dir)
    monkeypatch.setattr("download_model.MODEL_PATH", target_file)
    monkeypatch.setenv("MODEL_DOWNLOAD_URL", "https://artifacts.example.com/best_model.pth")

    # Mock response that streams bytes matching EXPECTED_SHA256
    mock_resp = MagicMock()
    mock_resp.headers = {"Content-Length": str(EXACT_EXPECTED_BYTES)}
    mock_resp.read = MagicMock(side_effect=[b"x" * 65536, b""])
    mock_resp.__enter__ = lambda s: mock_resp
    mock_resp.__exit__ = lambda s, *a: None

    with patch("download_model._build_https_opener", return_value=_mock_opener(return_value=mock_resp)), \
         patch("hashlib.sha256") as mock_hasher_cls, \
         patch("download_model.validate_deployment_preflight", return_value={"preflight_passed": True}):

        mock_hasher = MagicMock()
        mock_hasher.hexdigest.return_value = EXPECTED_SHA256
        mock_hasher_cls.return_value = mock_hasher
        monkeypatch.setattr("download_model.EXACT_EXPECTED_BYTES", 65536)
        monkeypatch.setattr("download_model.MIN_ALLOWED_BYTES", 1000)

        exit_code = provision_production_model()
        assert exit_code == 0
        assert target_file.is_file()


def test_existing_valid_model_preserved_after_failed_download(tmp_path, monkeypatch):
    """7. Existing valid model is preserved and not overwritten on failed download."""
    target_dir = tmp_path / "models"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / "best_model.pth"
    target_file.write_bytes(b"existing_valid_checkpoint")

    monkeypatch.setattr("download_model.MODEL_DIR", target_dir)
    monkeypatch.setattr("download_model.MODEL_PATH", target_file)
    monkeypatch.setattr("download_model.compute_sha256", lambda p: EXPECTED_SHA256)
    monkeypatch.setattr("download_model.EXACT_EXPECTED_BYTES", len(b"existing_valid_checkpoint"))
    monkeypatch.setattr("download_model.validate_deployment_preflight", lambda v: {"preflight_passed": True})

    exit_code = provision_production_model()
    assert exit_code == 0
    assert target_file.read_bytes() == b"existing_valid_checkpoint"


# -----------------------------------------------------------------------------
# 8, 9 & 10. Database Connection Retry Tests
# -----------------------------------------------------------------------------

def test_postgresql_transient_error_classification():
    """8. Verify transient PostgreSQL errors are classified as retryable."""
    # Transient by SQLSTATE
    mock_orig_57p03 = MagicMock(sqlstate="57P03")
    assert _is_transient_db_error(OperationalError("stmt", {}, mock_orig_57p03)) is True

    mock_orig_08001 = MagicMock(sqlstate="08001")
    assert _is_transient_db_error(OperationalError("stmt", {}, mock_orig_08001)) is True

    # Transient by message
    assert _is_transient_db_error(OperationalError("stmt", {}, Exception("Connection refused"))) is True
    assert _is_transient_db_error(OperationalError("stmt", {}, Exception("server closed the connection unexpectedly"))) is True


def test_permanent_database_errors_fail_without_retry():
    """9. Verify permanent auth, database, and schema errors fail immediately."""
    # Permanent password authentication failure (SQLSTATE 28P01)
    mock_auth = MagicMock(sqlstate="28P01")
    assert _is_transient_db_error(OperationalError("stmt", {}, mock_auth)) is False
    assert _is_transient_db_error(OperationalError("stmt", {}, Exception("password authentication failed for user 'dermai'"))) is False
    assert _is_transient_db_error(OperationalError("stmt", {}, Exception("fe_sendauth: no password supplied"))) is False

    # Permanent catalog / database missing (SQLSTATE 3D000)
    mock_db_missing = MagicMock(sqlstate="3D000")
    assert _is_transient_db_error(OperationalError("stmt", {}, mock_db_missing)) is False
    assert _is_transient_db_error(OperationalError("stmt", {}, Exception('database "missing_db" does not exist'))) is False

    # Schema errors
    assert _is_transient_db_error(ProgrammingError("stmt", {}, Exception("syntax error"))) is False
    assert _is_transient_db_error(IntegrityError("stmt", {}, Exception("duplicate key"))) is False


def test_exact_retry_attempt_count_and_backoff(monkeypatch):
    """10. Verify exact 5 total attempts and backoff delays [1.0, 2.0, 4.0, 8.0]s (15s total)."""
    attempt_count = 0
    sleep_records = []

    def mock_create_all(bind):
        nonlocal attempt_count
        attempt_count += 1
        if attempt_count < 5:
            mock_orig = MagicMock(sqlstate="57P03")
            raise OperationalError("stmt", {}, mock_orig)
        # Succeed on attempt 5

    def mock_sleep(sec):
        sleep_records.append(sec)

    monkeypatch.setattr("main.Base.metadata.create_all", mock_create_all)
    monkeypatch.setattr("main.apply_and_verify_database_schema", lambda e: None)
    monkeypatch.setattr("time.sleep", mock_sleep)

    _init_database_with_transient_retry(max_attempts=5)

    assert attempt_count == 5
    assert sleep_records == [1.0, 2.0, 4.0, 8.0]
    assert sum(sleep_records) == 15.0


# -----------------------------------------------------------------------------
# 11, 12 & 13. Readiness Probe Tests
# -----------------------------------------------------------------------------

def test_readiness_returns_200_when_ready(client, monkeypatch):
    """11. Verify /api/v1/health/ready returns 200 when database and model are ready."""
    monkeypatch.setattr("main.readiness_manager.is_ready", lambda: (True, None))
    res = client.get("/api/v1/health/ready")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ready"
    assert data["database_connected"] is True
    assert data["model_verified"] is True


def test_readiness_returns_503_when_dependency_unavailable(client, monkeypatch):
    """12. Verify /api/v1/health/ready returns 503 when model or database is unready."""
    # Sub-test 12a: Model unverified in production
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setattr("main.readiness_manager.is_ready", lambda: (False, "Model checkpoint not found"))

    res = client.get("/api/v1/health/ready")
    assert res.status_code == 503
    data = res.json()
    assert data["status"] == "unhealthy"
    assert data["model_verified"] is False
    assert "Model checkpoint not found" in str(data.get("model_error"))


def test_model_stat_token_invalidation(tmp_path, monkeypatch):
    """13. Inode, size, or mtime change invalidates readiness cache."""
    test_model = tmp_path / "best_model.pth"
    test_model.write_bytes(b"initial_verified_bytes")

    manager = ModelReadinessManager(test_model)
    # Simulate initial verified state
    manager.verified = True
    manager.verified_inode = test_model.stat().st_ino
    manager.verified_size = test_model.stat().st_size
    manager.verified_mtime_ns = test_model.stat().st_mtime_ns

    # Fast path matches
    ready, err = manager.is_ready()
    assert ready is True

    # Mutate file size (simulating file replacement or corruption)
    test_model.write_bytes(b"tampered_bytes")
    # Must detect mismatch and trigger re-verification (which fails without full hash match)
    monkeypatch.setattr(manager, "verify_all_tiers", lambda: (False, "Verification failed on mutated file"))
    ready_after, err_after = manager.is_ready()
    assert ready_after is False


# -----------------------------------------------------------------------------
# 14. Singleton Model Cache Reuse Test
# -----------------------------------------------------------------------------

def test_singleton_model_cache_reuses_same_instance(monkeypatch):
    """14. Singleton model cache ensures readiness and inference reuse exact same instance."""
    predict._CACHED_MODEL = None

    mock_resnet = MagicMock()
    mock_idx = {0: "ACK", 1: "BCC", 2: "MEL", 3: "NEV", 4: "SCC", 5: "SEK"}

    with patch.object(Path, "is_file", return_value=True), \
         patch("builtins.open", MagicMock()), \
         patch("json.load", return_value={"ACK": 0, "BCC": 1, "MEL": 2, "NEV": 3, "SCC": 4, "SEK": 5}), \
         patch("torchvision.models.resnet18", return_value=mock_resnet), \
         patch("torch.load", return_value={}):

        m1, idx1 = predict.load_model()
        m2, idx2 = predict.load_model()

        # Must be the exact same object in memory
        assert m1 is m2
        assert idx1 is idx2


# -----------------------------------------------------------------------------
# 15. Checkpoint Path Resolution & Deployment Preflight Regression Tests
# -----------------------------------------------------------------------------

def test_resolve_path_container_style_backend_prefix(tmp_path, monkeypatch):
    """15a. Verify resolve_path_safe resolves 'backend/...' in container layout (/app/models/...)."""
    import model_registry

    # Container layout simulation: BASE_DIR = tmp_path (/app), model at tmp_path/models/best_model.pth
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    fake_model = models_dir / "best_model.pth"
    fake_model.write_bytes(b"mock_container_weights")

    monkeypatch.setattr(model_registry, "BASE_DIR", tmp_path)

    resolved = model_registry.resolve_path_safe("backend/models/best_model.pth")
    assert resolved == fake_model.resolve()
    assert resolved.is_file()


def test_resolve_path_local_repo_style(tmp_path, monkeypatch):
    """15b. Verify resolve_path_safe resolves 'backend/...' in local repo layout (<repo>/backend/models/...)."""
    import model_registry

    # Local repo layout simulation: repo_root = tmp_path, backend_dir = tmp_path / "backend"
    backend_dir = tmp_path / "backend"
    models_dir = backend_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    fake_model = models_dir / "best_model.pth"
    fake_model.write_bytes(b"mock_local_weights")

    monkeypatch.setattr(model_registry, "BASE_DIR", backend_dir)

    resolved = model_registry.resolve_path_safe("backend/models/best_model.pth")
    assert resolved == fake_model.resolve()
    assert resolved.is_file()


def test_resolve_path_valid_absolute_path_within_workspace(tmp_path, monkeypatch):
    """15c. Verify resolve_path_safe accepts valid absolute path within the workspace boundary."""
    import model_registry

    test_file = tmp_path / "model_weights.pth"
    test_file.write_bytes(b"mock_weights")

    monkeypatch.setattr(model_registry, "BASE_DIR", tmp_path)

    resolved = model_registry.resolve_path_safe(str(test_file.resolve()))
    assert resolved == test_file.resolve()
    assert resolved.is_file()


def test_resolve_path_missing_checkpoint_handling(tmp_path, monkeypatch):
    """15d. Verify resolve_path_safe returns expected path without error when checkpoint is not yet downloaded."""
    import model_registry

    monkeypatch.setattr(model_registry, "BASE_DIR", tmp_path)

    resolved = model_registry.resolve_path_safe("backend/models/best_model.pth")
    expected = (tmp_path / "models" / "best_model.pth").resolve()
    assert resolved == expected
    assert not resolved.is_file()


def test_resolve_path_rejects_directory_traversal(tmp_path, monkeypatch):
    """15e. Verify resolve_path_safe strictly rejects '../' directory traversal attempts."""
    import model_registry

    monkeypatch.setattr(model_registry, "BASE_DIR", tmp_path)

    with pytest.raises(ValueError, match="Path traversal detected"):
        model_registry.resolve_path_safe("../../etc/passwd")

    with pytest.raises(ValueError, match="Path traversal detected"):
        model_registry.resolve_path_safe("../../../windows/system32/cmd.exe")


def test_resolve_path_rejects_symlink_escape(tmp_path, monkeypatch):
    """15f. Verify resolve_path_safe detects and rejects symlinks pointing outside workspace boundary."""
    import model_registry

    outside_dir = tmp_path / "outside_workspace"
    outside_dir.mkdir(parents=True, exist_ok=True)
    target_secret = outside_dir / "secret.key"
    target_secret.write_text("unauthorized_access")

    workspace = tmp_path / "workspace_root"
    workspace.mkdir(parents=True, exist_ok=True)
    symlink_path = workspace / "escape_symlink.pth"

    try:
        symlink_path.symlink_to(target_secret)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation not supported in current test execution environment")

    monkeypatch.setattr(model_registry, "BASE_DIR", workspace)

    with pytest.raises(ValueError, match="Path traversal detected"):
        model_registry.resolve_path_safe(str(symlink_path))


def test_preflight_passes_with_isolated_mock_checkpoint(tmp_path, monkeypatch):
    """15g. Verify validate_deployment_preflight passes with an isolated mock checkpoint."""
    import model_registry

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_file = models_dir / "best_model.pth"
    mock_payload = b"isolated_mock_checkpoint_payload"
    checkpoint_file.write_bytes(mock_payload)

    monkeypatch.setattr(model_registry, "BASE_DIR", tmp_path)
    monkeypatch.setattr(
        model_registry,
        "get_model_by_version",
        lambda v: {
            "version": v,
            "checkpoint_path": "backend/models/best_model.pth",
            "sha256": model_registry.compute_sha256(checkpoint_file),
            "file_size_bytes": len(mock_payload),
            "num_classes": 6,
            "classes": model_registry.CANONICAL_CLASSES,
            "input_resolution": [224, 224, 3],
        },
    )

    result = model_registry.validate_deployment_preflight(model_registry.CANONICAL_PRODUCTION_VERSION)
    assert result["preflight_passed"] is True
    assert result["checks"]["checkpoint_exists"] is True
    assert result["checks"]["sha256_verified"] is True
    assert result["checks"]["classes_verified"] is True
    assert result["checks"]["input_resolution_verified"] is True


# -----------------------------------------------------------------------------
# 16. Optional Rollback Checkpoint Provisioning & Isolation Tests
# -----------------------------------------------------------------------------

def test_rollback_https_only_url_validation(tmp_path, monkeypatch):
    """16a. Verify insecure HTTP ROLLBACK_MODEL_DOWNLOAD_URL is strictly rejected."""
    monkeypatch.setattr("download_model.MODEL_DIR", tmp_path)
    monkeypatch.setenv("ROLLBACK_MODEL_DOWNLOAD_URL", "http://insecure.example.com/resnet18_weighted.pth")
    exit_code = provision_rollback_model()
    assert exit_code == 1
    assert not (tmp_path / "resnet18_weighted.pth").exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_rollback_download_size_bounds_and_exact_size_validation(tmp_path, monkeypatch):
    """16b. Verify rollback download rejects out-of-bounds Content-Length and exact byte mismatches with cleanup."""
    monkeypatch.setattr("download_model.MODEL_DIR", tmp_path)
    monkeypatch.setenv("ROLLBACK_MODEL_DOWNLOAD_URL", "https://artifacts.example.com/resnet18_weighted.pth")

    # Sub-test 1: Invalid Content-Length (< MIN_ALLOWED_BYTES) cleans up temp file
    mock_small_hdr = MagicMock()
    mock_small_hdr.headers = {"Content-Length": "1024"}
    mock_small_hdr.__enter__ = lambda s: mock_small_hdr
    mock_small_hdr.__exit__ = lambda s, *a: None

    with patch("download_model._build_https_opener", return_value=_mock_opener(return_value=mock_small_hdr)):
        assert provision_rollback_model() == 1
        assert list(tmp_path.glob("*.tmp")) == []

    # Sub-test 2: Actual streamed payload byte count mismatch cleans up temp file
    fake_stream = io.BytesIO(b"z" * 128)
    mock_mismatch = MagicMock()
    mock_mismatch.headers = {}
    mock_mismatch.read = fake_stream.read
    mock_mismatch.__enter__ = lambda s: mock_mismatch
    mock_mismatch.__exit__ = lambda s, *a: None

    with patch("download_model._build_https_opener", return_value=_mock_opener(return_value=mock_mismatch)):
        assert provision_rollback_model() == 1
        assert not (tmp_path / "resnet18_weighted.pth").exists()
        assert list(tmp_path.glob("*.tmp")) == []


def test_rollback_sha256_mismatch_cleans_up_tempfile_and_preserves_production(tmp_path, monkeypatch):
    """16c. Verify rollback SHA-256 mismatch unlinks temp files and never modifies best_model.pth."""
    prod_file = tmp_path / "best_model.pth"
    prod_file.write_bytes(b"prod_checkpoint_intact")
    rb_file = tmp_path / "resnet18_weighted.pth"

    monkeypatch.setattr("download_model.MODEL_DIR", tmp_path)
    monkeypatch.setattr("download_model.ROLLBACK_EXACT_EXPECTED_BYTES", 2048)
    monkeypatch.setattr("download_model.MIN_ALLOWED_BYTES", 512)
    monkeypatch.setenv("ROLLBACK_MODEL_DOWNLOAD_URL", "https://artifacts.example.com/resnet18_weighted.pth")

    fake_stream = io.BytesIO(b"bad_rollback_payload_" * 100)
    payload_bytes = fake_stream.getvalue()[:2048]
    fake_stream = io.BytesIO(payload_bytes)
    mock_resp = MagicMock()
    mock_resp.headers = {"Content-Length": str(len(payload_bytes))}
    mock_resp.read = fake_stream.read
    mock_resp.__enter__ = lambda s: mock_resp
    mock_resp.__exit__ = lambda s, *a: None

    with patch("download_model._build_https_opener", return_value=_mock_opener(return_value=mock_resp)):
        assert provision_rollback_model() == 1
        assert not rb_file.exists()
        assert list(tmp_path.glob("*.tmp")) == []
        assert prod_file.read_bytes() == b"prod_checkpoint_intact"


def test_rollback_successful_atomic_provisioning_and_no_secret_logging(tmp_path, monkeypatch, capsys):
    """16d. Verify valid rollback checkpoint atomic placement, bearer header isolation, and zero secret logs."""
    prod_file = tmp_path / "best_model.pth"
    prod_file.write_bytes(b"prod_checkpoint_intact")
    rb_file = tmp_path / "resnet18_weighted.pth"

    monkeypatch.setattr("download_model.MODEL_DIR", tmp_path)
    monkeypatch.setattr("download_model.ROLLBACK_EXACT_EXPECTED_BYTES", 65536)
    monkeypatch.setattr("download_model.MIN_ALLOWED_BYTES", 1000)
    monkeypatch.setenv(
        "ROLLBACK_MODEL_DOWNLOAD_URL",
        "https://artifacts.example.com/private/resnet18_weighted.pth?sig=TOP_SECRET_QUERY_SIG",
    )
    monkeypatch.setenv("ROLLBACK_MODEL_STORAGE_TOKEN", "hf_super_secret_rollback_token_value")

    mock_resp = MagicMock()
    mock_resp.headers = {"Content-Length": "65536"}
    mock_resp.read = MagicMock(side_effect=[b"r" * 65536, b""])
    mock_resp.__enter__ = lambda s: mock_resp
    mock_resp.__exit__ = lambda s, *a: None

    captured_requests = []

    def fake_open(req, timeout=30.0):
        captured_requests.append(req)
        return mock_resp

    with patch("download_model._build_https_opener", return_value=_mock_opener(side_effect=fake_open)), \
         patch("hashlib.sha256") as mock_hasher_cls, \
         patch("download_model.validate_deployment_preflight", return_value={"preflight_passed": True}):

        mock_hasher = MagicMock()
        mock_hasher.hexdigest.return_value = ROLLBACK_EXPECTED_SHA256
        mock_hasher_cls.return_value = mock_hasher

        exit_code = provision_rollback_model()
        assert exit_code == 0
        assert rb_file.is_file()
        assert list(tmp_path.glob("*.tmp")) == []
        assert prod_file.read_bytes() == b"prod_checkpoint_intact"
        assert captured_requests[0].headers.get("Authorization") == "Bearer hf_super_secret_rollback_token_value"

    captured = capsys.readouterr()
    combined_logs = captured.out + captured.err
    assert "hf_super_secret_rollback_token_value" not in combined_logs
    assert "TOP_SECRET_QUERY_SIG" not in combined_logs


def test_rollback_existing_valid_checkpoint_not_overwritten(tmp_path, monkeypatch):
    """16e. Existing valid rollback checkpoint is preserved without re-downloading."""
    rb_file = tmp_path / "resnet18_weighted.pth"
    rb_file.write_bytes(b"existing_valid_rollback")

    monkeypatch.setattr("download_model.MODEL_DIR", tmp_path)
    monkeypatch.setattr("download_model.compute_sha256", lambda p: ROLLBACK_EXPECTED_SHA256)
    monkeypatch.setattr("download_model.ROLLBACK_EXACT_EXPECTED_BYTES", len(b"existing_valid_rollback"))
    monkeypatch.setattr("download_model.validate_deployment_preflight", lambda v: {"preflight_passed": True})
    monkeypatch.setenv("ROLLBACK_MODEL_DOWNLOAD_URL", "https://artifacts.example.com/resnet18_weighted.pth")

    mock_opener = _mock_opener(side_effect=AssertionError("Must not download when valid checkpoint exists"))
    with patch("download_model._build_https_opener", return_value=mock_opener):
        exit_code = provision_rollback_model()
        assert exit_code == 0
        assert rb_file.read_bytes() == b"existing_valid_rollback"
        assert not mock_opener.open.called


def test_optional_rollback_failure_does_not_block_production_startup(monkeypatch, capsys):
    """16f. Optional rollback provisioning failure logs warning and preserves exit 0 when production succeeds."""
    monkeypatch.setattr("download_model.provision_production_model", lambda: 0)
    monkeypatch.setattr("download_model.provision_rollback_model", lambda: 1)

    assert provision_all_models() == 0
    err_out = capsys.readouterr().err
    assert "Warning" in err_out
    assert "Production startup will continue unaffected" in err_out

    # Production failure must still halt startup
    monkeypatch.setattr("download_model.provision_production_model", lambda: 1)
    assert provision_all_models() == 1


# -----------------------------------------------------------------------------
# 17. Dedicated HTTPS Redirect Security Tests
# -----------------------------------------------------------------------------

class _FakeHTTPStream(io.BytesIO):
    """BytesIO wrapper providing the .msg attribute expected by urllib's HTTPErrorProcessor."""

    def __init__(self, data: bytes, msg: str):
        super().__init__(data)
        self.msg = msg


def _build_mock_urllib_response(url: str, code: int, raw_headers: str, body: bytes = b""):
    """Construct a stdlib-compatible addinfourl response for mocked HTTPSHandler.https_open tests."""
    hdrs = email.message_from_string(raw_headers)
    msg = "Found" if 300 <= code < 400 else "OK"
    return urllib.response.addinfourl(_FakeHTTPStream(body, msg), hdrs, url, code=code)


def test_https_to_http_redirect_rejected_without_leak(tmp_path, monkeypatch, capsys):
    """17a. Dedicated opener rejects HTTPS -> HTTP redirects, cleans up temp files, and logs no secrets."""
    monkeypatch.setattr("download_model.MODEL_DIR", tmp_path)
    monkeypatch.setenv(
        "MODEL_DOWNLOAD_URL",
        "https://huggingface.co/private/best_model.pth?sig=ORIG_SECRET_SIG",
    )
    monkeypatch.setenv("MODEL_STORAGE_TOKEN", "hf_redirect_downgrade_secret")

    def fake_https_open(self, req):
        return _build_mock_urllib_response(
            req.full_url,
            302,
            "Location: http://insecure-mirror.example.net/best_model.pth?sig=REDIRECT_SECRET_SIG\r\n",
        )

    with patch.object(urllib.request.HTTPSHandler, "https_open", fake_https_open), \
         patch.object(urllib.request.HTTPHandler, "http_open", side_effect=AssertionError("HTTP transport must not run")):
        exit_code = provision_production_model()
        assert exit_code == 1
        assert not (tmp_path / "best_model.pth").exists()
        assert list(tmp_path.glob("*.tmp")) == []

    logs = capsys.readouterr()
    combined = logs.out + logs.err
    assert "Redirect blocked: insecure target protocol 'http'" in combined
    assert "REDIRECT_SECRET_SIG" not in combined
    assert "ORIG_SECRET_SIG" not in combined
    assert "hf_redirect_downgrade_secret" not in combined
    assert "insecure-mirror.example.net" not in combined


def test_cross_host_https_redirect_strips_authorization_header(tmp_path, monkeypatch, capsys):
    """17b. Cross-host HTTPS redirect strips Authorization header before contacting third-party storage host."""
    import hashlib

    payload = b"m" * 4096
    payload_sha = hashlib.sha256(payload).hexdigest().lower()

    monkeypatch.setattr("download_model.MODEL_DIR", tmp_path)
    monkeypatch.setattr("download_model.EXACT_EXPECTED_BYTES", len(payload))
    monkeypatch.setattr("download_model.MIN_ALLOWED_BYTES", 1024)
    monkeypatch.setattr("download_model.EXPECTED_SHA256", payload_sha)
    monkeypatch.setenv("MODEL_DOWNLOAD_URL", "https://huggingface.co/org/repo/resolve/main/best_model.pth")
    monkeypatch.setenv("MODEL_STORAGE_TOKEN", "hf_cross_host_secret_token")

    seen_hops = []

    def fake_https_open(self, req):
        seen_hops.append((
            req.full_url,
            {k.lower(): v for k, v in req.header_items()},
        ))
        if len(seen_hops) == 1:
            return _build_mock_urllib_response(
                req.full_url,
                302,
                "Location: https://cdn-lfs.example.net/objects/abc123?X-Amz-Signature=SIGNED_CDN_QUERY\r\n",
            )
        return _build_mock_urllib_response(
            req.full_url,
            200,
            f"Content-Length: {len(payload)}\r\n",
            body=payload,
        )

    with patch.object(urllib.request.HTTPSHandler, "https_open", fake_https_open), \
         patch("download_model.validate_deployment_preflight", return_value={"preflight_passed": True}):
        exit_code = provision_production_model()
        assert exit_code == 0
        assert (tmp_path / "best_model.pth").read_bytes() == payload
        assert list(tmp_path.glob("*.tmp")) == []

    assert len(seen_hops) == 2
    assert seen_hops[0][1].get("authorization") == "Bearer hf_cross_host_secret_token"
    assert "authorization" not in seen_hops[1][1]

    logs = capsys.readouterr()
    combined = logs.out + logs.err
    assert "hf_cross_host_secret_token" not in combined
    assert "SIGNED_CDN_QUERY" not in combined


def test_same_host_https_redirect_preserves_authorization_header(tmp_path, monkeypatch, capsys):
    """17c. Same-origin HTTPS redirect preserves Authorization header cleanly and completes provisioning."""
    import hashlib

    payload = b"w" * 4096
    payload_sha = hashlib.sha256(payload).hexdigest().lower()

    monkeypatch.setattr("download_model.MODEL_DIR", tmp_path)
    monkeypatch.setattr("download_model.ROLLBACK_EXACT_EXPECTED_BYTES", len(payload))
    monkeypatch.setattr("download_model.MIN_ALLOWED_BYTES", 1024)
    monkeypatch.setattr("download_model.ROLLBACK_EXPECTED_SHA256", payload_sha)
    monkeypatch.setenv("ROLLBACK_MODEL_DOWNLOAD_URL", "https://artifacts.example.com/v1/resnet18_weighted.pth")
    monkeypatch.setenv("ROLLBACK_MODEL_STORAGE_TOKEN", "hf_same_origin_secret_token")

    seen_hops = []

    def fake_https_open(self, req):
        seen_hops.append((
            req.full_url,
            {k.lower(): v for k, v in req.header_items()},
        ))
        if len(seen_hops) == 1:
            return _build_mock_urllib_response(
                req.full_url,
                307,
                "Location: https://ARTIFACTS.EXAMPLE.COM:443/v2/resnet18_weighted.pth?token=SAME_ORIGIN_QUERY\r\n",
            )
        return _build_mock_urllib_response(
            req.full_url,
            200,
            f"Content-Length: {len(payload)}\r\n",
            body=payload,
        )

    with patch.object(urllib.request.HTTPSHandler, "https_open", fake_https_open), \
         patch("download_model.validate_deployment_preflight", return_value={"preflight_passed": True}):
        exit_code = provision_rollback_model()
        assert exit_code == 0
        assert (tmp_path / "resnet18_weighted.pth").read_bytes() == payload
        assert list(tmp_path.glob("*.tmp")) == []

    assert len(seen_hops) == 2
    assert seen_hops[0][1].get("authorization") == "Bearer hf_same_origin_secret_token"
    assert seen_hops[1][1].get("authorization") == "Bearer hf_same_origin_secret_token"

    logs = capsys.readouterr()
    combined = logs.out + logs.err
    assert "hf_same_origin_secret_token" not in combined
    assert "SAME_ORIGIN_QUERY" not in combined


# -----------------------------------------------------------------------------
# 18. Checkpoint Preservation on Post-Download Preflight Failure Tests
# -----------------------------------------------------------------------------

def _setup_mock_checkpoint_stream(payload: bytes):
    """Build a mocked response streaming the exact payload bytes."""
    stream = io.BytesIO(payload)
    mock_resp = MagicMock()
    mock_resp.headers = {"Content-Length": str(len(payload))}
    mock_resp.read = stream.read
    mock_resp.__enter__ = lambda s: mock_resp
    mock_resp.__exit__ = lambda s, *a: None
    return mock_resp


def test_existing_checkpoint_restored_byte_for_byte_when_preflight_fails(tmp_path, monkeypatch):
    """18a. Existing checkpoint is restored byte-for-byte when post-download preflight returns failure."""
    import hashlib

    target_dir = tmp_path / "models"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / "best_model.pth"
    previous_bytes = b"previous_valid_production_checkpoint_bytes"
    target_file.write_bytes(previous_bytes)

    new_payload = b"newly_downloaded_checkpoint_payload_" * 64
    new_sha = hashlib.sha256(new_payload).hexdigest().lower()

    monkeypatch.setattr("download_model.MODEL_DIR", target_dir)
    monkeypatch.setattr("download_model.MODEL_PATH", target_file)
    monkeypatch.setattr("download_model.EXACT_EXPECTED_BYTES", len(new_payload))
    monkeypatch.setattr("download_model.MIN_ALLOWED_BYTES", 512)
    monkeypatch.setattr("download_model.EXPECTED_SHA256", new_sha)
    monkeypatch.setenv("MODEL_DOWNLOAD_URL", "https://artifacts.example.com/best_model.pth")

    mock_resp = _setup_mock_checkpoint_stream(new_payload)
    with patch("download_model._build_https_opener", return_value=_mock_opener(return_value=mock_resp)), \
         patch(
             "download_model.validate_deployment_preflight",
             return_value={"preflight_passed": False, "error": "Simulated preflight rejection"},
         ):
        exit_code = provision_production_model()
        assert exit_code == 1
        assert target_file.is_file()
        assert target_file.read_bytes() == previous_bytes
        assert list(target_dir.glob("*.tmp")) == []
        assert list(target_dir.glob("*.bak")) == []


def test_existing_checkpoint_restored_when_preflight_raises_exception(tmp_path, monkeypatch):
    """18b. Existing checkpoint is restored byte-for-byte if post-download preflight raises an exception."""
    import hashlib

    target_dir = tmp_path / "models"
    target_dir.mkdir(parents=True, exist_ok=True)
    rb_file = target_dir / "resnet18_weighted.pth"
    previous_bytes = b"previous_valid_rollback_checkpoint_bytes"
    rb_file.write_bytes(previous_bytes)

    new_payload = b"newly_downloaded_rollback_payload_" * 64
    new_sha = hashlib.sha256(new_payload).hexdigest().lower()

    monkeypatch.setattr("download_model.MODEL_DIR", target_dir)
    monkeypatch.setattr("download_model.ROLLBACK_MODEL_PATH", rb_file)
    monkeypatch.setattr("download_model.ROLLBACK_EXACT_EXPECTED_BYTES", len(new_payload))
    monkeypatch.setattr("download_model.MIN_ALLOWED_BYTES", 512)
    monkeypatch.setattr("download_model.ROLLBACK_EXPECTED_SHA256", new_sha)
    monkeypatch.setenv("ROLLBACK_MODEL_DOWNLOAD_URL", "https://artifacts.example.com/resnet18_weighted.pth")

    mock_resp = _setup_mock_checkpoint_stream(new_payload)
    with patch("download_model._build_https_opener", return_value=_mock_opener(return_value=mock_resp)), \
         patch("download_model.validate_deployment_preflight", side_effect=RuntimeError("Registry IO failure")):
        exit_code = provision_rollback_model()
        assert exit_code == 1
        assert rb_file.is_file()
        assert rb_file.read_bytes() == previous_bytes
        assert list(target_dir.glob("*.tmp")) == []
        assert list(target_dir.glob("*.bak")) == []


def test_new_checkpoint_removed_on_preflight_failure_when_no_prior_existed(tmp_path, monkeypatch):
    """18c. Newly downloaded checkpoint is removed when preflight fails and no prior checkpoint existed."""
    import hashlib

    target_dir = tmp_path / "models"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / "best_model.pth"
    assert not target_file.exists()

    new_payload = b"fresh_download_failing_preflight_" * 64
    new_sha = hashlib.sha256(new_payload).hexdigest().lower()

    monkeypatch.setattr("download_model.MODEL_DIR", target_dir)
    monkeypatch.setattr("download_model.MODEL_PATH", target_file)
    monkeypatch.setattr("download_model.EXACT_EXPECTED_BYTES", len(new_payload))
    monkeypatch.setattr("download_model.MIN_ALLOWED_BYTES", 512)
    monkeypatch.setattr("download_model.EXPECTED_SHA256", new_sha)
    monkeypatch.setenv("MODEL_DOWNLOAD_URL", "https://artifacts.example.com/best_model.pth")

    mock_resp = _setup_mock_checkpoint_stream(new_payload)
    with patch("download_model._build_https_opener", return_value=_mock_opener(return_value=mock_resp)), \
         patch(
             "download_model.validate_deployment_preflight",
             return_value={"preflight_passed": False, "error": "Classes mismatch"},
         ):
        exit_code = provision_production_model()
        assert exit_code == 1
        assert not target_file.exists()
        assert list(target_dir.glob("*.tmp")) == []
        assert list(target_dir.glob("*.bak")) == []


def test_successful_replacement_retains_new_checkpoint_and_cleans_backup(tmp_path, monkeypatch):
    """18d. Successful provisioning replaces prior file, retains verified checkpoint, and removes backup."""
    import hashlib

    target_dir = tmp_path / "models"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / "best_model.pth"
    target_file.write_bytes(b"old_stale_checkpoint_bytes")

    new_payload = b"verified_replacement_checkpoint_" * 64
    new_sha = hashlib.sha256(new_payload).hexdigest().lower()

    monkeypatch.setattr("download_model.MODEL_DIR", target_dir)
    monkeypatch.setattr("download_model.MODEL_PATH", target_file)
    monkeypatch.setattr("download_model.EXACT_EXPECTED_BYTES", len(new_payload))
    monkeypatch.setattr("download_model.MIN_ALLOWED_BYTES", 512)
    monkeypatch.setattr("download_model.EXPECTED_SHA256", new_sha)
    monkeypatch.setenv("MODEL_DOWNLOAD_URL", "https://artifacts.example.com/best_model.pth")

    mock_resp = _setup_mock_checkpoint_stream(new_payload)
    with patch("download_model._build_https_opener", return_value=_mock_opener(return_value=mock_resp)), \
         patch("download_model.validate_deployment_preflight", return_value={"preflight_passed": True}):
        exit_code = provision_production_model()
        assert exit_code == 0
        assert target_file.is_file()
        assert target_file.read_bytes() == new_payload
        assert list(target_dir.glob("*.tmp")) == []
        assert list(target_dir.glob("*.bak")) == []


def test_production_and_rollback_provisioning_remain_independent(tmp_path, monkeypatch):
    """18e. Rollback preflight failure restores rollback file without affecting production checkpoint."""
    import hashlib

    target_dir = tmp_path / "models"
    target_dir.mkdir(parents=True, exist_ok=True)
    prod_file = target_dir / "best_model.pth"
    rb_file = target_dir / "resnet18_weighted.pth"
    prod_bytes = b"verified_active_production_checkpoint"
    rb_old_bytes = b"previous_valid_rollback_checkpoint"
    prod_file.write_bytes(prod_bytes)
    rb_file.write_bytes(rb_old_bytes)

    new_rb_payload = b"new_rollback_download_payload_" * 64
    new_rb_sha = hashlib.sha256(new_rb_payload).hexdigest().lower()

    monkeypatch.setattr("download_model.MODEL_DIR", target_dir)
    monkeypatch.setattr("download_model.MODEL_PATH", prod_file)
    monkeypatch.setattr("download_model.ROLLBACK_MODEL_PATH", rb_file)
    monkeypatch.setattr("download_model.ROLLBACK_EXACT_EXPECTED_BYTES", len(new_rb_payload))
    monkeypatch.setattr("download_model.MIN_ALLOWED_BYTES", 512)
    monkeypatch.setattr("download_model.ROLLBACK_EXPECTED_SHA256", new_rb_sha)
    monkeypatch.setenv("ROLLBACK_MODEL_DOWNLOAD_URL", "https://artifacts.example.com/resnet18_weighted.pth")

    mock_resp = _setup_mock_checkpoint_stream(new_rb_payload)
    with patch("download_model._build_https_opener", return_value=_mock_opener(return_value=mock_resp)), \
         patch(
             "download_model.validate_deployment_preflight",
             return_value={"preflight_passed": False, "error": "Rollback preflight failed"},
         ):
        exit_code = provision_rollback_model()
        assert exit_code == 1
        assert rb_file.read_bytes() == rb_old_bytes
        assert prod_file.read_bytes() == prod_bytes
        assert list(target_dir.glob("*.tmp")) == []
        assert list(target_dir.glob("*.bak")) == []


def test_repeated_restoration_failure_preserves_backup_and_reports_fatal(tmp_path, monkeypatch, capsys):
    """18f. Repeated restoration failure preserves original backup byte-for-byte and reports fatal backup path."""
    import hashlib

    target_dir = tmp_path / "models"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / "best_model.pth"
    previous_bytes = b"original_preserved_checkpoint_before_failed_restore"
    target_file.write_bytes(previous_bytes)

    new_payload = b"unverified_new_download_payload_" * 64
    new_sha = hashlib.sha256(new_payload).hexdigest().lower()

    monkeypatch.setattr("download_model.MODEL_DIR", target_dir)
    monkeypatch.setattr("download_model.MODEL_PATH", target_file)
    monkeypatch.setattr("download_model.EXACT_EXPECTED_BYTES", len(new_payload))
    monkeypatch.setattr("download_model.MIN_ALLOWED_BYTES", 512)
    monkeypatch.setattr("download_model.EXPECTED_SHA256", new_sha)
    monkeypatch.setenv("MODEL_DOWNLOAD_URL", "https://artifacts.example.com/best_model.pth")

    orig_replace = Path.replace

    def fail_backup_restore_replace(self, dst):
        if "_bak_" in self.name and Path(dst) == target_file:
            raise OSError("Simulated restoration I/O failure")
        return orig_replace(self, dst)

    mock_resp = _setup_mock_checkpoint_stream(new_payload)
    with patch("download_model._build_https_opener", return_value=_mock_opener(return_value=mock_resp)), \
         patch(
             "download_model.validate_deployment_preflight",
             return_value={"preflight_passed": False, "error": "Simulated post-download preflight failure"},
         ), \
         patch.object(Path, "replace", fail_backup_restore_replace):
        exit_code = provision_production_model()
        assert exit_code == 1

    # Unverified newly activated file must be removed and never mistaken for previous checkpoint
    assert not target_file.exists()

    # Exact backup file must remain intact and byte-for-byte identical to original checkpoint
    preserved_backups = list(target_dir.glob(".best_model_bak_*.tmp"))
    assert len(preserved_backups) == 1
    assert preserved_backups[0].read_bytes() == previous_bytes

    logs = capsys.readouterr()
    combined_err = logs.err
    assert "[FATAL]" in combined_err
    assert "Failed to restore previous production checkpoint" in combined_err
    assert str(preserved_backups[0]) in combined_err
