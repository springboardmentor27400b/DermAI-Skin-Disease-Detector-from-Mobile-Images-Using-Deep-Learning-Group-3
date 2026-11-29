"""
Tests for System Health & Overview Endpoints
============================================
Milestone 1 Verification: GET /api/v1/health and GET /
"""


def test_health_check_endpoint(client):
    """
    Verifies that GET /api/v1/health responds with HTTP 200, status 'healthy',
    active API version, and the required clinical research disclaimer.
    """
    response = client.get("/api/v1/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "DermAI Backend API"
    assert data["version"] == "1.0.0"
    assert "timestamp" in data
    assert "disclaimer" in data
    assert "Preliminary research" in data["disclaimer"]
    assert "Not a confirmed medical diagnosis" in data["disclaimer"]


def test_root_endpoint(client):
    """
    Verifies that the root endpoint (GET /) returns service discovery links
    and academic disclaimer.
    """
    response = client.get("/")
    assert response.status_code == 200

    data = response.json()
    assert "message" in data
    assert data["documentation"] == "/docs"
    assert data["health_check"] == "/api/v1/health"
    assert "disclaimer" in data
