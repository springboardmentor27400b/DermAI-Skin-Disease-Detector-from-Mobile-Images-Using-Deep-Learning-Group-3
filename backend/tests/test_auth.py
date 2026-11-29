"""
Tests for Authentication & User Registration Endpoints
======================================================
Milestone 1 Verification:
  - POST /api/v1/auth/register
  - POST /api/v1/auth/login
  - GET  /api/v1/auth/me
"""


def test_user_registration_success(client):
    """
    Verifies that a new user can register successfully with valid credentials,
    returning HTTP 201, the user ID, email, and created_at timestamp without leaking
    hashed passwords.
    """
    payload = {
        "email": "dr.smith@university.edu",
        "password": "StrongPassword123!",
    }
    response = client.post("/api/v1/auth/register", json=payload)
    assert response.status_code == 201

    data = response.json()
    assert data["id"] is not None
    assert data["email"] == "dr.smith@university.edu"
    assert "created_at" in data
    assert "password" not in data
    assert "hashed_password" not in data


def test_user_registration_duplicate_email(client):
    """
    Verifies that registering an account with an already registered email returns HTTP 409 Conflict.
    """
    payload = {
        "email": "duplicate@dermai.org",
        "password": "FirstPassword123!",
    }
    first_resp = client.post("/api/v1/auth/register", json=payload)
    assert first_resp.status_code == 201

    duplicate_resp = client.post(
        "/api/v1/auth/register",
        json={"email": "duplicate@dermai.org", "password": "SecondPassword456!"},
    )
    assert duplicate_resp.status_code == 409
    assert "already exists" in duplicate_resp.json()["detail"]


def test_user_registration_case_insensitivity(client):
    """
    Verifies that email registration normalizes casing (e.g., USER@DOMAIN.COM and user@domain.com)
    and prevents case-variant duplicate accounts.
    """
    client.post(
        "/api/v1/auth/register",
        json={"email": "CASE.INSENSITIVE@dermai.org", "password": "Password123!"},
    )

    duplicate_resp = client.post(
        "/api/v1/auth/register",
        json={"email": "case.insensitive@dermai.org", "password": "Password123!"},
    )
    assert duplicate_resp.status_code == 409


def test_user_registration_validation_rules(client):
    """
    Verifies that Pydantic enforces minimum length rules for email (>= 5) and password (>= 8).
    """
    # Short password (< 8 chars)
    short_pw_resp = client.post(
        "/api/v1/auth/register",
        json={"email": "valid@email.com", "password": "short"},
    )
    assert short_pw_resp.status_code == 422

    # Short email (< 5 chars)
    short_email_resp = client.post(
        "/api/v1/auth/register",
        json={"email": "a@b", "password": "ValidPassword123!"},
    )
    assert short_email_resp.status_code == 422


def test_user_login_success(client):
    """
    Verifies that logging in with valid registered credentials returns HTTP 200
    with a valid JWT access token and token_type 'bearer'.
    """
    creds = {"email": "login.test@dermai.org", "password": "LoginPassword123!"}
    client.post("/api/v1/auth/register", json=creds)

    login_resp = client.post("/api/v1/auth/login", json=creds)
    assert login_resp.status_code == 200

    token_data = login_resp.json()
    assert "access_token" in token_data
    assert token_data["token_type"] == "bearer"
    assert len(token_data["access_token"]) > 20


def test_user_login_invalid_credentials(client):
    """
    Verifies that logging in with an incorrect password or non-existent email
    returns HTTP 401 Unauthorized.
    """
    creds = {"email": "auth.fail@dermai.org", "password": "CorrectPassword123!"}
    client.post("/api/v1/auth/register", json=creds)

    # Wrong password
    wrong_pw_resp = client.post(
        "/api/v1/auth/login",
        json={"email": "auth.fail@dermai.org", "password": "WrongPassword999!"},
    )
    assert wrong_pw_resp.status_code == 401
    assert "Incorrect email or password" in wrong_pw_resp.json()["detail"]

    # Non-existent email
    unknown_email_resp = client.post(
        "/api/v1/auth/login",
        json={"email": "nonexistent@dermai.org", "password": "SomePassword123!"},
    )
    assert unknown_email_resp.status_code == 401


def test_read_current_user_me(client, auth_user):
    """
    Verifies that GET /api/v1/auth/me returns the authenticated user's details
    when supplied with a valid Bearer token.
    """
    response = client.get("/api/v1/auth/me", headers=auth_user["headers"])
    assert response.status_code == 200

    data = response.json()
    assert data["id"] == auth_user["id"]
    assert data["email"] == auth_user["email"]
    assert "created_at" in data


def test_read_current_user_me_unauthorized(client):
    """
    Verifies that GET /api/v1/auth/me rejects requests without a token or with an invalid token.
    """
    # No header
    no_auth_resp = client.get("/api/v1/auth/me")
    assert no_auth_resp.status_code == 401

    # Invalid token string
    invalid_token_resp = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": "Bearer totally.invalid.jwt"},
    )
    assert invalid_token_resp.status_code == 401


def test_forgot_password_and_reset_workflow(client):
    """
    Verifies the end-to-end password reset workflow:
    1. Request reset token for registered user.
    2. Reset password using the valid token.
    3. Verify new password allows login and old password fails.
    """
    email = "reset.user@dermai.org"
    old_pw = "OldPassword123!"
    new_pw = "NewPassword456!"

    # Register user
    reg_resp = client.post("/api/v1/auth/register", json={"email": email, "password": old_pw})
    assert reg_resp.status_code == 201

    # Request forgot-password
    forgot_resp = client.post("/api/v1/auth/forgot-password", json={"email": email})
    assert forgot_resp.status_code == 200
    forgot_data = forgot_resp.json()
    assert "message" in forgot_data
    assert forgot_data["dev_token"] is not None

    token = forgot_data["dev_token"]

    # Reset password with valid token
    reset_resp = client.post("/api/v1/auth/reset-password", json={"token": token, "new_password": new_pw})
    assert reset_resp.status_code == 200
    assert "successfully reset" in reset_resp.json()["message"]

    # Attempt login with old password - should fail
    old_login = client.post("/api/v1/auth/login", json={"email": email, "password": old_pw})
    assert old_login.status_code == 401

    # Attempt login with new password - should succeed
    new_login = client.post("/api/v1/auth/login", json={"email": email, "password": new_pw})
    assert new_login.status_code == 200
    assert "access_token" in new_login.json()


def test_reset_password_one_time_use(client):
    """
    Verifies that a reset token cannot be reused once consumed.
    """
    email = "onetime@dermai.org"
    password = "InitialPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password})
    forgot_resp = client.post("/api/v1/auth/forgot-password", json={"email": email})
    token = forgot_resp.json()["dev_token"]

    # First use succeeds
    resp1 = client.post("/api/v1/auth/reset-password", json={"token": token, "new_password": "NewValidPassword123!"})
    assert resp1.status_code == 200

    # Second use fails
    resp2 = client.post("/api/v1/auth/reset-password", json={"token": token, "new_password": "AnotherPassword123!"})
    assert resp2.status_code == 400
    assert "Invalid or already used" in resp2.json()["detail"]


def test_reset_password_invalid_token(client):
    """
    Verifies that non-existent or invalid tokens return HTTP 400 Bad Request.
    """
    resp = client.post("/api/v1/auth/reset-password", json={"token": "totally_invalid_nonexistent_token_12345", "new_password": "NewPassword123!"})
    assert resp.status_code == 400
    assert "Invalid or already used" in resp.json()["detail"]


def test_forgot_password_nonexistent_email(client):
    """
    Verifies that forgot-password gracefully handles non-existent emails without error.
    """
    resp = client.post("/api/v1/auth/forgot-password", json={"email": "nonexistent@dermai.org"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["dev_token"] is None
    assert "message" in data


# =============================================================================
# Logout & Session Management Tests (Module 1 - Task 2)
# =============================================================================

def test_logout_success_revokes_token(client):
    """
    Verifies that calling POST /api/v1/auth/logout with a valid token revokes
    the token on the server, returning HTTP 200, and immediately renders that token
    unusable on subsequent requests (HTTP 401).
    """
    email = "logout.test@dermai.org"
    password = "ValidPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password})
    login_resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    token = login_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Initial check: token works
    assert client.get("/api/v1/auth/me", headers=headers).status_code == 200

    # Execute logout
    logout_resp = client.post("/api/v1/auth/logout", headers=headers)
    assert logout_resp.status_code == 200
    data = logout_resp.json()
    assert "Successfully logged out" in data["message"]
    assert data["all_sessions_revoked"] is False

    # Token must now be rejected on subsequent authenticated calls
    followup_resp = client.get("/api/v1/auth/me", headers=headers)
    assert followup_resp.status_code == 401
    assert "Invalid or expired" in followup_resp.json()["detail"]


def test_normal_logout_preserves_other_sessions(client):
    """
    Verifies Option 3 hybrid behavior: a normal logout revokes ONLY the token used
    to execute the logout, preserving active sessions on other devices.
    """
    email = "multisession@dermai.org"
    password = "MultiPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password})

    # Device A (e.g., Desktop) logs in
    login_a = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    token_a = login_a.json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    # Device B (e.g., Mobile) logs in
    login_b = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    token_b = login_b.json()["access_token"]
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # Both tokens are initially valid
    assert client.get("/api/v1/auth/me", headers=headers_a).status_code == 200
    assert client.get("/api/v1/auth/me", headers=headers_b).status_code == 200

    # User logs out on Device A (normal logout, all_sessions=false)
    logout_a = client.post("/api/v1/auth/logout", headers=headers_a)
    assert logout_a.status_code == 200

    # Device A token is revoked (401)
    assert client.get("/api/v1/auth/me", headers=headers_a).status_code == 401

    # Device B token REMAINS VALID (200)
    resp_b = client.get("/api/v1/auth/me", headers=headers_b)
    assert resp_b.status_code == 200
    assert resp_b.json()["email"] == email


def test_all_sessions_logout_invalidates_all_tokens(client):
    """
    Verifies that calling POST /api/v1/auth/logout?all_sessions=true
    increments token_version, invalidating all outstanding tokens across all devices.
    """
    email = "all_sessions@dermai.org"
    password = "GlobalPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password})

    # Issue two active tokens
    token_1 = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]
    token_2 = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]
    headers_1 = {"Authorization": f"Bearer {token_1}"}
    headers_2 = {"Authorization": f"Bearer {token_2}"}

    # Execute all-sessions logout from Device 1
    logout_resp = client.post("/api/v1/auth/logout?all_sessions=true", headers=headers_1)
    assert logout_resp.status_code == 200
    data = logout_resp.json()
    assert "All active sessions have been successfully logged out" in data["message"]
    assert data["all_sessions_revoked"] is True

    # Both tokens MUST now be rejected with 401
    assert client.get("/api/v1/auth/me", headers=headers_1).status_code == 401
    assert client.get("/api/v1/auth/me", headers=headers_2).status_code == 401


def test_logout_unauthenticated_fails(client):
    """
    Verifies that calling POST /api/v1/auth/logout without credentials or with
    an invalid token returns HTTP 401 Unauthorized.
    """
    no_auth_resp = client.post("/api/v1/auth/logout")
    assert no_auth_resp.status_code == 401

    bad_token_resp = client.post(
        "/api/v1/auth/logout",
        headers={"Authorization": "Bearer invalid_garbage_token_value_here"},
    )
    assert bad_token_resp.status_code == 401


def test_revoked_token_cannot_logout_again(client):
    """
    Verifies that once a token is revoked, attempting to use it to call logout
    again fails with HTTP 401 Unauthorized.
    """
    email = "double_logout@dermai.org"
    password = "ValidPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password})
    token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # First logout succeeds
    assert client.post("/api/v1/auth/logout", headers=headers).status_code == 200

    # Second logout with same token fails with 401
    second_resp = client.post("/api/v1/auth/logout", headers=headers)
    assert second_resp.status_code == 401
    assert "Invalid or expired" in second_resp.json()["detail"]


def test_fresh_login_succeeds_after_logout(client):
    """
    Verifies that after logging out, a user can log in again, receive a new token,
    and access protected endpoints without issue.
    """
    email = "relogin@dermai.org"
    password = "ReloginPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password})

    # Initial login and logout
    old_token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]
    client.post("/api/v1/auth/logout?all_sessions=true", headers={"Authorization": f"Bearer {old_token}"})

    # Re-login with same credentials
    relogin_resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert relogin_resp.status_code == 200
    new_token = relogin_resp.json()["access_token"]

    # New token works
    new_headers = {"Authorization": f"Bearer {new_token}"}
    me_resp = client.get("/api/v1/auth/me", headers=new_headers)
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == email


def test_logout_audit_logging(client, db_session):
    """
    Verifies that logout operations record appropriate audit log entries.
    """
    from models import AuditLog

    email = "audit.logout@dermai.org"
    password = "AuditPassword123!"

    reg_resp = client.post("/api/v1/auth/register", json={"email": email, "password": password})
    user_id = reg_resp.json()["id"]

    token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Perform normal logout
    resp1 = client.post("/api/v1/auth/logout", headers=headers)
    assert resp1.status_code == 200

    # Check audit log
    db_session.expire_all()
    normal_log = db_session.query(AuditLog).filter(
        AuditLog.user_id == user_id,
        AuditLog.action == "auth.logout",
    ).first()
    assert normal_log is not None
    assert "Current session revoked" in normal_log.details

    # Re-login and perform all-sessions logout
    login2 = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login2.status_code == 200
    token2 = login2.json()["access_token"]
    resp2 = client.post("/api/v1/auth/logout?all_sessions=true", headers={"Authorization": f"Bearer {token2}"})
    assert resp2.status_code == 200

    db_session.expire_all()
    all_log = db_session.query(AuditLog).filter(
        AuditLog.user_id == user_id,
        AuditLog.action == "auth.logout.all",
    ).first()
    assert all_log is not None
    assert "All active user sessions invalidated" in all_log.details

