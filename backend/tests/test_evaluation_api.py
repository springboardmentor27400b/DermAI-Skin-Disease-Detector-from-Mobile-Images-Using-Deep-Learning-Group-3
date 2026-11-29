"""
backend/tests/test_evaluation_api.py

Automated integration test suite for DermAI Module 12 – Phase 12.3:
Secure Read-Only Evaluation API (GET /api/v1/ml/evaluation/benchmark).
==============================================================================
Validates:
1. Authorized requests with data_scientist role return valid precomputed evaluation JSON.
2. Authorized requests with admin role return 200 OK.
3. Unauthorized anonymous requests return 401 Unauthorized.
4. Insufficient permissions (patient, clinician) return 403 Forbidden.
5. Missing evaluation report safely returns 404 Not Found with clean detail.
6. Malformed JSON safely returns 500 Internal Server Error without exposing stack traces.
7. Operating system read failures safely return 500 Internal Server Error without internal paths.
8. Arbitrary path parameters or query strings are strictly ignored (fixed server path).
9. Historical metadata correctly identifies the report as historical and not latest.
10. Verification that model inference, weight loading, or training are never invoked.
11. Verification that dataset/processed/test.csv is never accessed.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from database import get_db
from models import User
from security import hash_password


# -----------------------------------------------------------------------------
# Test Helpers
# -----------------------------------------------------------------------------

def register_user(client, email, password, role="patient", **extra_fields):
    """Helper to register and log in a user with a specific role."""
    payload = {"email": email, "password": password, "role": role, **extra_fields}
    reg_resp = client.post("/api/v1/auth/register", json=payload)
    assert reg_resp.status_code == 201, reg_resp.text

    login_resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login_resp.status_code == 200, login_resp.text
    token = login_resp.json()["access_token"]
    return {
        "id": reg_resp.json()["id"],
        "email": email,
        "role": reg_resp.json()["role"],
        "headers": {"Authorization": f"Bearer {token}"},
    }


def create_admin_and_data_scientist(client):
    """Helper to provision a verified administrator and a data scientist account."""
    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        admin = db.query(User).filter(User.email == "eval_admin@dermai.org").first()
        if not admin:
            admin = User(
                email="eval_admin@dermai.org",
                hashed_password=hash_password("AdminPass123!"),
                role="admin",
                full_name="Evaluation Administrator",
                is_active=True,
                verification_status="verified",
            )
            db.add(admin)
            db.commit()
            db.refresh(admin)
        admin_id = admin.id
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass

    admin_login = client.post("/api/v1/auth/login", json={"email": "eval_admin@dermai.org", "password": "AdminPass123!"})
    assert admin_login.status_code == 200
    admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

    # Admin provisions Data Scientist
    ds_prov = client.post(
        "/api/v1/admin/users",
        json={
            "email": "eval_ds@dermai.org",
            "password": "DSPassword123!",
            "role": "data_scientist",
            "full_name": "Evaluation Data Scientist",
        },
        headers=admin_headers,
    )
    assert ds_prov.status_code == 201, ds_prov.text

    ds_login = client.post("/api/v1/auth/login", json={"email": "eval_ds@dermai.org", "password": "DSPassword123!"})
    assert ds_login.status_code == 200
    ds_headers = {"Authorization": f"Bearer {ds_login.json()['access_token']}"}

    return {
        "admin": {"headers": admin_headers},
        "data_scientist": {"headers": ds_headers},
    }


# -----------------------------------------------------------------------------
# 1. Authentication & RBAC Authorization Tests
# -----------------------------------------------------------------------------

class TestEvaluationAPIAuthenticationAndRBAC:
    def test_anonymous_request_rejected_401(self, client):
        """Unauthenticated requests must be rejected with 401 Unauthorized."""
        resp = client.get("/api/v1/ml/evaluation/benchmark")
        assert resp.status_code == 401
        assert "Invalid or expired authentication token" in resp.json()["detail"]

    def test_patient_role_forbidden_403(self, client):
        """Patients must be rejected with 403 Forbidden."""
        patient = register_user(client, "eval_patient@dermai.org", "Pass1234!", role="patient")
        resp = client.get("/api/v1/ml/evaluation/benchmark", headers=patient["headers"])
        assert resp.status_code == 403
        assert "data scientist role required" in resp.json()["detail"]

    def test_clinician_role_forbidden_403(self, client):
        """Clinicians must be rejected with 403 Forbidden."""
        clinician = register_user(
            client,
            "eval_clinician@dermai.org",
            "Pass1234!",
            role="clinician",
            license_number="LIC-12345",
            specialization="Dermatology",
            hospital_affiliation="University Hospital",
        )
        resp = client.get("/api/v1/ml/evaluation/benchmark", headers=clinician["headers"])
        assert resp.status_code == 403
        assert "data scientist role required" in resp.json()["detail"]

    def test_data_scientist_role_authorized_200(self, client):
        """Data scientists must receive 200 OK with valid evaluation report structure."""
        users = create_admin_and_data_scientist(client)
        resp = client.get("/api/v1/ml/evaluation/benchmark", headers=users["data_scientist"]["headers"])
        assert resp.status_code == 200
        data = resp.json()

        # Structure & metadata verification
        assert data["report_status"] == "historical"
        assert data["is_historical"] is True
        assert data["is_latest_evaluation"] is False
        assert data["report_phase"] == "7.6C"
        assert data["task"] == "Ensemble Comparison & Leaderboard"
        assert data["dataset_split"] == "val"
        assert data["sample_count"] == 327
        assert data["classes"] == ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
        assert "evaluation_timestamp" in data
        assert isinstance(data["leaderboard"], list)
        assert len(data["leaderboard"]) >= 1
        assert "disclaimer" in data

    def test_admin_role_authorized_200(self, client):
        """Administrators must also receive 200 OK."""
        users = create_admin_and_data_scientist(client)
        resp = client.get("/api/v1/ml/evaluation/benchmark", headers=users["admin"]["headers"])
        assert resp.status_code == 200
        data = resp.json()
        assert data["report_status"] == "historical"
        assert len(data["leaderboard"]) >= 1


# -----------------------------------------------------------------------------
# 2. Error Handling & Path Security Tests
# -----------------------------------------------------------------------------

class TestEvaluationAPIErrorHandlingAndSecurity:
    def test_missing_report_file_returns_404(self, client, tmp_path):
        """When benchmark report file does not exist, returns 404 without internal paths."""
        users = create_admin_and_data_scientist(client)
        non_existent = tmp_path / "does_not_exist.json"
        with patch("main.BENCHMARK_REPORT_PATH", non_existent):
            resp = client.get("/api/v1/ml/evaluation/benchmark", headers=users["data_scientist"]["headers"])
            assert resp.status_code == 404
            detail = resp.json()["detail"]
            assert detail == "Benchmark evaluation report not found."
            # Ensure no system paths are leaked
            assert "C:" not in detail
            assert "experiments" not in detail
            assert "does_not_exist" not in detail

    def test_malformed_json_returns_500(self, client, tmp_path):
        """When JSON is corrupt, returns 500 without leaking stack traces or internal paths."""
        users = create_admin_and_data_scientist(client)
        corrupt_file = tmp_path / "corrupt.json"
        corrupt_file.write_text("<<<NOT JSON>>>", encoding="utf-8")
        with patch("main.BENCHMARK_REPORT_PATH", corrupt_file):
            resp = client.get("/api/v1/ml/evaluation/benchmark", headers=users["data_scientist"]["headers"])
            assert resp.status_code == 500
            detail = resp.json()["detail"]
            assert detail == "Benchmark evaluation report contains malformed data."
            assert "JSONDecodeError" not in detail
            assert "C:" not in detail
            assert "corrupt.json" not in detail

    def test_os_read_error_returns_500(self, client):
        """When filesystem read error occurs, returns 500 safely."""
        users = create_admin_and_data_scientist(client)
        mock_path = MagicMock()
        mock_path.is_file.return_value = True
        mock_path.read_text.side_effect = OSError("Simulated disk read failure")
        with patch("main.BENCHMARK_REPORT_PATH", mock_path):
            resp = client.get("/api/v1/ml/evaluation/benchmark", headers=users["data_scientist"]["headers"])
            assert resp.status_code == 500
            detail = resp.json()["detail"]
            assert detail == "Unable to read benchmark evaluation report."
            assert "Simulated disk read failure" not in detail

    def test_caller_cannot_inject_arbitrary_file_paths(self, client):
        """Query parameters or injected paths cannot override the fixed server report."""
        users = create_admin_and_data_scientist(client)
        # Attempt path traversal via query params
        resp = client.get(
            "/api/v1/ml/evaluation/benchmark?file=../../models/best_model.pth&path=/etc/passwd",
            headers=users["data_scientist"]["headers"],
        )
        assert resp.status_code == 200
        data = resp.json()
        # Still returns the precomputed benchmark leaderboard
        assert data["report_phase"] == "7.6C"
        assert data["task"] == "Ensemble Comparison & Leaderboard"


# -----------------------------------------------------------------------------
# 3. Read-Only Safety & Model Execution Prevention Tests
# -----------------------------------------------------------------------------

class TestEvaluationAPIReadOnlySafety:
    def test_no_model_instantiation_training_or_evaluation(self, client):
        """Verify that zero models, checkpoints, or training pipelines are invoked."""
        users = create_admin_and_data_scientist(client)

        with patch("torch.load") as mock_torch_load, \
             patch("benchmark_engine.evaluate_predictions") as mock_eval:
            resp = client.get("/api/v1/ml/evaluation/benchmark", headers=users["data_scientist"]["headers"])
            assert resp.status_code == 200

            mock_torch_load.assert_not_called()
            mock_eval.assert_not_called()

    def test_test_csv_is_never_accessed_during_api_call(self, client):
        """Verify that dataset/processed/test.csv is never opened or read."""
        users = create_admin_and_data_scientist(client)

        real_open = open
        opened_files = []

        def tracked_open(file, *args, **kwargs):
            opened_files.append(str(file))
            return real_open(file, *args, **kwargs)

        with patch("builtins.open", side_effect=tracked_open):
            resp = client.get("/api/v1/ml/evaluation/benchmark", headers=users["data_scientist"]["headers"])
            assert resp.status_code == 200

            for f in opened_files:
                assert "test.csv" not in f, f"test.csv was unexpectedly accessed: {f}"
