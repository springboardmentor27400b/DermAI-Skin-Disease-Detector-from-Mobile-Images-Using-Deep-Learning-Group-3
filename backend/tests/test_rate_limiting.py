"""
Automated Test Suite for Authentication Rate Limiting
=====================================================

Validates rate limiting behavior across DermAI Module 1 authentication endpoints:
1. POST /api/v1/auth/login (5 requests per minute)
2. POST /api/v1/auth/token (5 requests per minute)
3. POST /api/v1/auth/forgot-password (3 requests per minute)
4. POST /api/v1/auth/reset-password (5 requests per minute)
5. GET  /api/v1/auth/oauth/google/authorize (10 requests per minute)
6. GET  /api/v1/auth/oauth/google/callback (10 requests per minute)
7. POST /api/v1/auth/oauth/exchange (10 requests per minute)
8. Client IP isolation (different IPs get independent quotas)
9. Security verification (Retry-After header, no secrets in audit logs, 429 detail message)
"""

import os
import pytest
from models import AuditLog


def test_login_json_rate_limiting(client):
    """
    Verifies that POST /api/v1/auth/login enforces a limit of 5 requests per minute per IP.
    The 6th request must return HTTP 429 with Retry-After header.
    """
    creds = {"email": "ratelimit.user@dermai.org", "password": "SecurePassword123!"}
    client.post("/api/v1/auth/register", json=creds)

    # First 5 login attempts should be processed (returns 200)
    for i in range(5):
        resp = client.post("/api/v1/auth/login", json=creds)
        assert resp.status_code == 200, f"Attempt {i+1} failed with status {resp.status_code}"

    # 6th attempt must be blocked with HTTP 429 Too Many Requests
    blocked_resp = client.post("/api/v1/auth/login", json=creds)
    assert blocked_resp.status_code == 429
    assert "Retry-After" in blocked_resp.headers or "retry-after" in blocked_resp.headers
    data = blocked_resp.json()
    assert "detail" in data
    assert "Rate limit exceeded" in data["detail"]


def test_login_oauth_token_rate_limiting(client):
    """
    Verifies that POST /api/v1/auth/token enforces a limit of 5 requests per minute per IP.
    The 6th request must return HTTP 429.
    """
    form_data = {"username": "token.user@dermai.org", "password": "WrongPassword123!"}

    # 5 attempts within window
    for _ in range(5):
        resp = client.post("/api/v1/auth/token", data=form_data)
        assert resp.status_code in (401, 404, 200)

    # 6th attempt must trigger HTTP 429
    blocked_resp = client.post("/api/v1/auth/token", data=form_data)
    assert blocked_resp.status_code == 429
    assert "Retry-After" in blocked_resp.headers or "retry-after" in blocked_resp.headers


def test_forgot_password_rate_limiting(client):
    """
    Verifies that POST /api/v1/auth/forgot-password enforces a strict limit of 3 requests per minute.
    The 4th request must return HTTP 429.
    """
    email_payload = {"email": "doctor.reset@dermai.org"}

    # First 3 requests are allowed and return HTTP 200
    for i in range(3):
        resp = client.post("/api/v1/auth/forgot-password", json=email_payload)
        assert resp.status_code == 200, f"Attempt {i+1} failed"

    # 4th request must trigger HTTP 429
    blocked_resp = client.post("/api/v1/auth/forgot-password", json=email_payload)
    assert blocked_resp.status_code == 429
    assert "Retry-After" in blocked_resp.headers or "retry-after" in blocked_resp.headers
    assert "Rate limit exceeded" in blocked_resp.json()["detail"]


def test_reset_password_rate_limiting(client):
    """
    Verifies that POST /api/v1/auth/reset-password enforces a limit of 5 requests per minute per IP.
    The 6th request must return HTTP 429.
    """
    reset_payload = {
        "token": "fake_token_for_rate_limiting_test_12345",
        "new_password": "NewValidPassword123!",
    }

    # 5 attempts
    for _ in range(5):
        resp = client.post("/api/v1/auth/reset-password", json=reset_payload)
        # Invalid token returns 400
        assert resp.status_code == 400

    # 6th attempt must trigger HTTP 429
    blocked_resp = client.post("/api/v1/auth/reset-password", json=reset_payload)
    assert blocked_resp.status_code == 429
    assert "Retry-After" in blocked_resp.headers or "retry-after" in blocked_resp.headers


def test_google_oauth_authorize_rate_limiting(client):
    """
    Verifies that GET /api/v1/auth/oauth/google/authorize allows 10 requests per minute and blocks the 11th.
    """
    # 10 attempts
    for _ in range(10):
        resp = client.get("/api/v1/auth/oauth/google/authorize")
        # Allowed responses: 200 or 500 (if credentials missing in test environment) or redirect
        assert resp.status_code != 429

    # 11th attempt must trigger HTTP 429
    blocked_resp = client.get("/api/v1/auth/oauth/google/authorize")
    assert blocked_resp.status_code == 429
    assert "Retry-After" in blocked_resp.headers or "retry-after" in blocked_resp.headers


def test_google_oauth_callback_rate_limiting(client):
    """
    Verifies that GET /api/v1/auth/oauth/google/callback enforces a rate limit of 10 requests per minute.
    The first 10 requests from the same IP are processed (not 429), and the 11th request returns HTTP 429
    with a valid positive integer Retry-After header.
    """
    # First 10 requests must not be rejected with HTTP 429
    for i in range(10):
        resp = client.get("/api/v1/auth/oauth/google/callback", follow_redirects=False)
        assert resp.status_code != 429, f"Request {i+1} was unexpectedly rate-limited"

    # 11th request must be rejected with HTTP 429 Too Many Requests
    blocked_resp = client.get("/api/v1/auth/oauth/google/callback", follow_redirects=False)
    assert blocked_resp.status_code == 429

    # Verify Retry-After header is present and contains a valid positive integer
    retry_after = blocked_resp.headers.get("Retry-After") or blocked_resp.headers.get("retry-after")
    assert retry_after is not None, "Retry-After header missing from HTTP 429 response"
    assert int(retry_after) > 0, f"Retry-After must be a positive integer, got {retry_after}"

    data = blocked_resp.json()
    assert "detail" in data
    assert "Rate limit exceeded" in data["detail"]


def test_google_oauth_exchange_rate_limiting(client):
    """
    Verifies that POST /api/v1/auth/oauth/exchange allows 10 requests per minute and blocks the 11th.
    """
    payload = {"code": "non_existent_auth_code_12345"}

    # 10 attempts
    for _ in range(10):
        resp = client.post("/api/v1/auth/oauth/exchange", json=payload)
        assert resp.status_code == 400  # Invalid auth code

    # 11th attempt must trigger HTTP 429
    blocked_resp = client.post("/api/v1/auth/oauth/exchange", json=payload)
    assert blocked_resp.status_code == 429
    assert "Retry-After" in blocked_resp.headers or "retry-after" in blocked_resp.headers


def test_rate_limiting_ip_isolation(client, monkeypatch):
    """
    Verifies that rate limiting isolates quotas by client IP.
    When TRUSTED_PROXIES includes the proxy/client, requests with different
    X-Forwarded-For headers receive independent quotas.
    """
    # Configure testclient host as a trusted proxy for this test
    monkeypatch.setenv("TRUSTED_PROXIES", "testclient,127.0.0.1")

    creds = {"email": "isolation.user@dermai.org", "password": "SecurePassword123!"}
    client.post("/api/v1/auth/register", json=creds)

    ip_a_headers = {"X-Forwarded-For": "203.0.113.10"}
    ip_b_headers = {"X-Forwarded-For": "203.0.113.20"}

    # IP A exhausts its 5-request limit
    for _ in range(5):
        resp = client.post("/api/v1/auth/login", json=creds, headers=ip_a_headers)
        assert resp.status_code == 200

    # 6th request from IP A is blocked
    blocked_a = client.post("/api/v1/auth/login", json=creds, headers=ip_a_headers)
    assert blocked_a.status_code == 429

    # Request from IP B must STILL succeed because quotas are isolated by IP
    resp_b = client.post("/api/v1/auth/login", json=creds, headers=ip_b_headers)
    assert resp_b.status_code == 200


def test_rate_limiting_audit_logging(client, db_session):
    """
    Verifies that exceeding the rate limit records an audit log entry
    with action='auth.rate_limit.exceeded' and never logs sensitive information.
    """
    creds = {"email": "audit.ratelimit@dermai.org", "password": "SecretPassword123!"}
    client.post("/api/v1/auth/register", json=creds)

    # Exhaust limit
    for _ in range(5):
        client.post("/api/v1/auth/login", json=creds)

    # Trigger 429
    blocked_resp = client.post("/api/v1/auth/login", json=creds)
    assert blocked_resp.status_code == 429

    # Check audit log in database
    log = (
        db_session.query(AuditLog)
        .filter(AuditLog.action == "auth.rate_limit.exceeded")
        .order_by(AuditLog.id.desc())
        .first()
    )
    assert log is not None, "Audit log record for rate limit exceeded was not created"
    assert "Rate limit exceeded" in log.details
    assert "SecretPassword123!" not in log.details

