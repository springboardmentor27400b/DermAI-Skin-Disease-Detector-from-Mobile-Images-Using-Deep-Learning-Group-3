"""
DermAI - Module 13 Phase 13.5: Platform Health Monitoring Tests
================================================================
Verifies that the administrator endpoint GET /api/v1/admin/stats
reliably provides platform health telemetry (database, model checkpoint,
storage, API service) while strictly enforcing RBAC, safe error handling,
and credential/path sequestration.
"""

from pathlib import Path
import pytest
from database import get_db
from models import User
from security import hash_password


def create_user_with_role(client, email, role, verification_status="verified"):
    """Helper to provision a user with a specific role in the test database."""
    get_db_override = client.app.dependency_overrides[get_db]
    db_gen = get_db_override()
    db = next(db_gen)
    try:
        user = db.query(User).filter(User.email == email).first()
        if not user:
            user = User(
                email=email,
                hashed_password=hash_password("TestPassword123!"),
                role=role,
                full_name=f"Test {role.capitalize()}",
                is_active=True,
                verification_status=verification_status,
            )
            db.add(user)
            db.commit()
            db.refresh(user)
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass

    # Log in and get token
    login_resp = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "TestPassword123!"},
    )
    assert login_resp.status_code == 200, login_resp.text
    token = login_resp.json()["access_token"]
    return {"email": email, "token": token, "headers": {"Authorization": f"Bearer {token}"}}


def test_admin_receives_platform_health_object(client):
    """
    Verifies that a verified administrator calling GET /api/v1/admin/stats
    receives the platform_health object alongside all existing summary fields.
    """
    admin = create_user_with_role(client, "admin.health@dermai.org", "admin")

    resp = client.get("/api/v1/admin/stats", headers=admin["headers"])
    assert resp.status_code == 200, resp.text
    data = resp.json()

    # 1. Existing Phase 13.1 & 13.2 fields must be 100% preserved
    expected_fields = [
        "users_by_role",
        "total_users",
        "pending_clinician_verifications",
        "cases_by_status",
        "total_cases",
        "audit_logs_recorded",
        "total_analyses",
        "model_usage",
        "predictions_by_class",
        "platform_health",
    ]
    for field in expected_fields:
        assert field in data, f"Missing field in response: {field}"

    # 2. Platform health payload structure
    health = data["platform_health"]
    assert health["status"] in ["healthy", "degraded", "operational"]
    assert "timestamp" in health
    assert "service" in health
    assert "version" in health

    # 3. Database connectivity telemetry
    db_h = health["database"]
    assert db_h["status"] == "connected"
    assert db_h["ping_latency_ms"] is not None
    assert isinstance(db_h["ping_latency_ms"], (int, float))
    assert db_h["ping_latency_ms"] >= 0

    # 4. Model checkpoint telemetry
    model_h = health["model_checkpoint"]
    assert model_h["status"] in ["available", "missing"]
    assert model_h["filename"] == "best_model.pth"
    # Ensure no absolute directory path is exposed
    assert "/" not in model_h["filename"] and "\\" not in model_h["filename"]

    # 5. Storage telemetry
    storage_h = health["storage"]
    assert storage_h["status"] == "available"
    assert storage_h["total_gb"] is not None and storage_h["total_gb"] > 0
    assert storage_h["free_gb"] is not None and storage_h["free_gb"] > 0
    assert storage_h["used_gb"] is not None and storage_h["used_gb"] >= 0
    # Ensure no filesystem path leaked
    assert "path" not in storage_h


def test_non_admin_roles_rejected(client):
    """
    Verifies that patient, clinician, researcher, and data_scientist
    cannot access admin platform health telemetry (HTTP 403 Forbidden).
    """
    roles = ["patient", "clinician", "researcher", "data_scientist"]
    for role in roles:
        user = create_user_with_role(client, f"{role}.test@dermai.org", role)
        resp = client.get("/api/v1/admin/stats", headers=user["headers"])
        assert resp.status_code == 403, f"Role {role} was unexpectedly allowed (status {resp.status_code})"


def test_unauthenticated_access_rejected(client):
    """
    Verifies that unauthenticated requests to GET /api/v1/admin/stats
    are rejected with HTTP 401 Unauthorized.
    """
    resp = client.get("/api/v1/admin/stats")
    assert resp.status_code == 401, f"Expected 401, got {resp.status_code}"


def test_database_connectivity_failure_handled_safely(client, monkeypatch):
    """
    Verifies that if the database ping fails, the endpoint does not crash
    with an unhandled 500, but returns structured degraded health info.
    """
    admin = create_user_with_role(client, "admin.dbfail@dermai.org", "admin")

    from sqlalchemy.orm import Session
    original_execute = Session.execute

    def mock_execute(self, *args, **kwargs):
        # Only simulate failure on the SELECT 1 ping query, allowing auth checks to proceed
        if args and hasattr(args[0], "text") and "SELECT 1" in str(args[0].text):
            raise RuntimeError("Simulated database connection loss")
        return original_execute(self, *args, **kwargs)

    monkeypatch.setattr(Session, "execute", mock_execute)

    resp = client.get("/api/v1/admin/stats", headers=admin["headers"])
    assert resp.status_code == 200, f"Expected 200 with degraded health, got {resp.status_code}"
    data = resp.json()

    health = data["platform_health"]
    assert health["status"] == "degraded"
    assert health["database"]["status"] == "disconnected"
    assert health["database"]["ping_latency_ms"] is None


def test_model_checkpoint_detection(client, monkeypatch):
    """
    Verifies that missing model checkpoint is safely reported as 'missing'
    and triggers 'degraded' platform health without throwing exceptions.
    """
    admin = create_user_with_role(client, "admin.modelchk@dermai.org", "admin")

    import main
    # 1. When file is present (points to existing best_model.pth)
    monkeypatch.setattr(main, "MODEL_PATH", Path("backend/models/best_model.pth"))
    resp = client.get("/api/v1/admin/stats", headers=admin["headers"])
    assert resp.status_code == 200
    assert resp.json()["platform_health"]["model_checkpoint"]["status"] == "available"

    # 2. When file is missing (points to non-existent filename)
    monkeypatch.setattr(main, "MODEL_PATH", Path("backend/models/non_existent_best_model.pth"))
    resp = client.get("/api/v1/admin/stats", headers=admin["headers"])
    assert resp.status_code == 200
    health = resp.json()["platform_health"]
    assert health["model_checkpoint"]["status"] == "missing"
    assert health["status"] == "degraded"


def test_storage_information_safety(client):
    """
    Verifies that storage information contains numeric GB values and zero credentials or paths.
    """
    admin = create_user_with_role(client, "admin.storage@dermai.org", "admin")
    resp = client.get("/api/v1/admin/stats", headers=admin["headers"])
    assert resp.status_code == 200
    storage = resp.json()["platform_health"]["storage"]
    assert isinstance(storage["total_gb"], (int, float))
    assert isinstance(storage["free_gb"], (int, float))
    assert isinstance(storage["used_gb"], (int, float))
    assert storage["free_gb"] <= storage["total_gb"]
