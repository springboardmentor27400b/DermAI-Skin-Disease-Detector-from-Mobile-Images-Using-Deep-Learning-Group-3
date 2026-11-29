"""
DermAI - Module 1: Comprehensive OAuth2 & OIDC Security Verification Suite
==========================================================================
Verifies all security corrections implemented for DermAI Google OAuth2/OIDC:
  1. Cryptographic Google ID-token signature verification using real RS256 RSA keys.
  2. Rejection of invalid, tampered, or improperly signed RS256 signatures.
  3. Rejection of unsupported signing algorithms (e.g. HS256, none).
  4. Rejection of missing key IDs ('kid') or unresolved JWKS keys.
  5. Cryptographic validation of aud, iss, exp, nonce, and email_verified.
  6. Database-backed shared OAuthState: multi-worker safety, expiration, and replay prevention.
  7. Mandatory CSRF state cookie presence and constant-time match verification.
  8. Delivery of short-lived single-use authorization code (NO JWT in redirect URLs).
  9. Authorization code exchange endpoint (POST /api/v1/auth/oauth/exchange).
  10. Single-use and expiration enforcement on authorization codes.
  11. Prevention of unsafe automatic account linking of existing password-based accounts.
  12. Explicit account linking for authenticated users without privilege alteration.
  13. Strict provisioning of new Google accounts as 'patient'.
  14. Password authentication prevention on OAuth-only accounts.
"""

import json
import time
from unittest.mock import MagicMock, patch

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
import jwt
from jwt import PyJWK
from jwt.algorithms import RSAAlgorithm
import pytest
from sqlalchemy.orm import Session

from models import AuditLog, OAuthAuthorizationCode, OAuthState, User
from oauth import (
    compute_pkce_challenge,
    consume_authorization_code,
    consume_oauth_state,
    create_authorization_code,
    create_oauth_state,
    verify_google_id_token,
    verify_pkce,
)
from security import hash_password


# =============================================================================
# Cryptographic Test Fixtures (Real RSA Key Pairs & PyJWK Mock)
# =============================================================================

@pytest.fixture(scope="session")
def rsa_keypair():
    """Generates a genuine 2048-bit RSA keypair for real cryptographic RS256 testing."""
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()

    pem_private = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pem_public = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    jwk_dict = json.loads(RSAAlgorithm.to_jwk(public_key))
    jwk_dict["kid"] = "google-rsa-kid-001"
    jwk_dict["alg"] = "RS256"
    jwk_dict["use"] = "sig"

    pyjwk = PyJWK(jwk_dict)

    mock_jwks_client = MagicMock()
    mock_jwks_client.get_signing_key_from_jwt.return_value = pyjwk

    return {
        "private_key": private_key,
        "public_key": public_key,
        "pem_private": pem_private,
        "pem_public": pem_public,
        "kid": "google-rsa-kid-001",
        "mock_jwks_client": mock_jwks_client,
    }


@pytest.fixture(autouse=True)
def setup_test_oauth_env(monkeypatch):
    """Configures placeholder test environment variables for Google OAuth."""
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "test-google-client-id.apps.googleusercontent.com")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "test-google-client-secret-key")
    monkeypatch.setenv("GOOGLE_REDIRECT_URI", "http://localhost:8000/api/v1/auth/oauth/google/callback")
    monkeypatch.setenv("FRONTEND_URL", "http://localhost:5173")


# =============================================================================
# 1. Cryptographic Google ID-Token RS256 Verification Tests
# =============================================================================

def test_verify_google_id_token_valid_rs256(rsa_keypair):
    """Confirms that a valid Google ID token signed with real RS256 cryptographically passes."""
    client_id = "test-google-client-id.apps.googleusercontent.com"
    nonce = "session-nonce-valid-123"

    claims = {
        "iss": "https://accounts.google.com",
        "aud": client_id,
        "sub": "google-sub-crypto-1",
        "email": "doctor.rsa@gmail.com",
        "email_verified": True,
        "nonce": nonce,
        "exp": time.time() + 3600,
        "name": "Dr. RSA Tester",
    }
    token = jwt.encode(
        claims,
        rsa_keypair["pem_private"],
        algorithm="RS256",
        headers={"kid": rsa_keypair["kid"]},
    )

    verified = verify_google_id_token(
        token,
        expected_nonce=nonce,
        client_id=client_id,
        jwks_client=rsa_keypair["mock_jwks_client"],
    )
    assert verified["sub"] == "google-sub-crypto-1"
    assert verified["email"] == "doctor.rsa@gmail.com"


def test_verify_google_id_token_tampered_signature_rejected(rsa_keypair):
    """Confirms that altering the cryptographic signature causes verification to fail."""
    client_id = "test-google-client-id.apps.googleusercontent.com"
    nonce = "session-nonce-tamper-456"

    claims = {
        "iss": "https://accounts.google.com",
        "aud": client_id,
        "sub": "google-sub-tamper",
        "email": "tamper@gmail.com",
        "email_verified": True,
        "nonce": nonce,
        "exp": time.time() + 3600,
    }
    token = jwt.encode(
        claims,
        rsa_keypair["pem_private"],
        algorithm="RS256",
        headers={"kid": rsa_keypair["kid"]},
    )

    # Tamper with the cryptographic signature segment (last characters)
    tampered_token = token[:-6] + ("AAAAAA" if token[-6:] != "AAAAAA" else "BBBBBB")

    with pytest.raises(ValueError, match="signature verification failed"):
        verify_google_id_token(
            tampered_token,
            expected_nonce=nonce,
            client_id=client_id,
            jwks_client=rsa_keypair["mock_jwks_client"],
        )


def test_verify_google_id_token_unsupported_algorithm_rejected():
    """Confirms that tokens signed with non-RS256 algorithms (e.g. HS256) are rejected."""
    claims = {
        "iss": "https://accounts.google.com",
        "aud": "test-google-client-id.apps.googleusercontent.com",
        "sub": "hacker-sub",
        "email": "hacker@gmail.com",
        "email_verified": True,
        "nonce": "n1",
        "exp": time.time() + 3600,
    }
    # Sign with HS256
    hs_token = jwt.encode(
        claims,
        "symmetric-secret-key-that-is-at-least-32-bytes-long",
        algorithm="HS256",
        headers={"kid": "fake-kid"},
    )

    with pytest.raises(ValueError, match="Unsupported signing algorithm 'HS256'"):
        verify_google_id_token(
            hs_token,
            expected_nonce="n1",
            client_id="test-google-client-id.apps.googleusercontent.com",
        )


def test_verify_google_id_token_missing_kid_rejected(rsa_keypair):
    """Confirms that tokens missing the 'kid' header parameter are rejected."""
    token = jwt.encode(
        {"iss": "https://accounts.google.com", "aud": "aud1", "sub": "s1", "exp": time.time() + 3600},
        rsa_keypair["pem_private"],
        algorithm="RS256",
        # No kid in headers
    )
    with pytest.raises(ValueError, match="missing key ID"):
        verify_google_id_token(
            token,
            expected_nonce="any",
            client_id="aud1",
            jwks_client=rsa_keypair["mock_jwks_client"],
        )


def test_verify_google_id_token_wrong_audience_rejected(rsa_keypair):
    """Confirms that tokens for a different client_id are rejected."""
    token = jwt.encode(
        {
            "iss": "https://accounts.google.com",
            "aud": "attacker-client-id.apps.googleusercontent.com",
            "sub": "s1",
            "exp": time.time() + 3600,
            "nonce": "n1",
            "email": "user@gmail.com",
            "email_verified": True,
        },
        rsa_keypair["pem_private"],
        algorithm="RS256",
        headers={"kid": rsa_keypair["kid"]},
    )
    with pytest.raises(ValueError, match="Invalid ID token audience"):
        verify_google_id_token(
            token,
            expected_nonce="n1",
            client_id="expected-dermai-client-id.apps.googleusercontent.com",
            jwks_client=rsa_keypair["mock_jwks_client"],
        )


def test_verify_google_id_token_wrong_issuer_rejected(rsa_keypair):
    """Confirms that tokens with an untrusted issuer are rejected."""
    token = jwt.encode(
        {
            "iss": "https://evil-oauth-provider.com",
            "aud": "my-client-id",
            "sub": "s1",
            "exp": time.time() + 3600,
            "nonce": "n1",
            "email": "user@gmail.com",
            "email_verified": True,
        },
        rsa_keypair["pem_private"],
        algorithm="RS256",
        headers={"kid": rsa_keypair["kid"]},
    )
    with pytest.raises(ValueError, match="Invalid ID token issuer"):
        verify_google_id_token(
            token,
            expected_nonce="n1",
            client_id="my-client-id",
            jwks_client=rsa_keypair["mock_jwks_client"],
        )


def test_verify_google_id_token_expired_rejected(rsa_keypair):
    """Confirms that expired tokens are cryptographically rejected."""
    token = jwt.encode(
        {
            "iss": "https://accounts.google.com",
            "aud": "my-client-id",
            "sub": "s1",
            "exp": time.time() - 60,  # Expired
            "nonce": "n1",
            "email": "user@gmail.com",
            "email_verified": True,
        },
        rsa_keypair["pem_private"],
        algorithm="RS256",
        headers={"kid": rsa_keypair["kid"]},
    )
    with pytest.raises(ValueError, match="Google ID token has expired"):
        verify_google_id_token(
            token,
            expected_nonce="n1",
            client_id="my-client-id",
            jwks_client=rsa_keypair["mock_jwks_client"],
        )


def test_verify_google_id_token_nonce_mismatch_rejected(rsa_keypair):
    """Confirms that session nonce mismatches are rejected to prevent replay attacks."""
    token = jwt.encode(
        {
            "iss": "https://accounts.google.com",
            "aud": "my-client-id",
            "sub": "s1",
            "exp": time.time() + 3600,
            "nonce": "old-session-nonce",
            "email": "user@gmail.com",
            "email_verified": True,
        },
        rsa_keypair["pem_private"],
        algorithm="RS256",
        headers={"kid": rsa_keypair["kid"]},
    )
    with pytest.raises(ValueError, match="nonce mismatch"):
        verify_google_id_token(
            token,
            expected_nonce="new-session-nonce",
            client_id="my-client-id",
            jwks_client=rsa_keypair["mock_jwks_client"],
        )


def test_verify_google_id_token_unverified_email_rejected(rsa_keypair):
    """Confirms that unverified Google accounts (email_verified=False) are rejected."""
    token = jwt.encode(
        {
            "iss": "https://accounts.google.com",
            "aud": "my-client-id",
            "sub": "s1",
            "exp": time.time() + 3600,
            "nonce": "n1",
            "email": "unverified@gmail.com",
            "email_verified": False,
        },
        rsa_keypair["pem_private"],
        algorithm="RS256",
        headers={"kid": rsa_keypair["kid"]},
    )
    with pytest.raises(ValueError, match="not verified by Google"):
        verify_google_id_token(
            token,
            expected_nonce="n1",
            client_id="my-client-id",
            jwks_client=rsa_keypair["mock_jwks_client"],
        )


# =============================================================================
# 2. Database-Backed OAuth State & PKCE Storage (Multi-Worker Safety)
# =============================================================================

def test_oauth_db_state_creation_and_single_use(db_session):
    """
    Verifies that create_oauth_state stores the state in the database and
    consume_oauth_state operates atomically and strictly once.
    """
    state, nonce, verifier, challenge = create_oauth_state(db=db_session, ttl_seconds=60)
    assert len(state) >= 32
    assert len(verifier) >= 43
    assert verify_pkce(verifier, challenge) is True

    # State can be consumed once (simulating Worker B consuming state created by Worker A)
    consumed = consume_oauth_state(db=db_session, state=state)
    assert consumed is not None
    assert consumed.code_verifier == verifier
    assert consumed.nonce == nonce

    # Replay attempt: second consumption MUST return None
    replayed = consume_oauth_state(db=db_session, state=state)
    assert replayed is None


def test_oauth_db_state_expired_rejection(db_session):
    """Verifies that expired state records cannot be consumed."""
    state, nonce, verifier, challenge = create_oauth_state(db=db_session, ttl_seconds=-10)
    assert consume_oauth_state(db=db_session, state=state) is None


# =============================================================================
# 3. CSRF State Cookie Verification
# =============================================================================

def test_oauth_callback_missing_state_cookie_rejected(client, db_session):
    """Verifies 400 rejection when the dermai_oauth_state cookie is missing."""
    state, nonce, verifier, challenge = create_oauth_state(db=db_session)

    # Make request without state cookie
    client.cookies.clear()
    resp = client.get(
        f"/api/v1/auth/oauth/google/callback?code=mock_code&state={state}",
        headers={"Accept": "application/json"},
    )
    assert resp.status_code == 400
    assert "Missing or mismatched OAuth state cookie" in resp.json()["detail"]


def test_oauth_callback_mismatched_state_cookie_rejected(client, db_session):
    """Verifies 400 rejection when state cookie does not match the state parameter."""
    state, nonce, verifier, challenge = create_oauth_state(db=db_session)

    client.cookies.set("dermai_oauth_state", "attacker-forged-state-value")
    resp = client.get(
        f"/api/v1/auth/oauth/google/callback?code=mock_code&state={state}",
        headers={"Accept": "application/json"},
    )
    assert resp.status_code == 400
    assert "Missing or mismatched OAuth state cookie" in resp.json()["detail"]


# =============================================================================
# 4. Token Delivery via Single-Use Authorization Code Exchange (No URL JWT)
# =============================================================================

def test_oauth_callback_delivers_code_not_jwt(client, db_session, rsa_keypair):
    """
    Verifies that the Google callback redirects with a single-use authorization code,
    and NEVER exposes a JWT or email in the redirect URL.
    """
    state, nonce, verifier, challenge = create_oauth_state(db=db_session)
    client.cookies.set("dermai_oauth_state", state)

    mock_claims = {
        "iss": "https://accounts.google.com",
        "aud": "test-google-client-id.apps.googleusercontent.com",
        "sub": "google-sub-new-patient-001",
        "email": "new.patient@gmail.com",
        "email_verified": True,
        "nonce": nonce,
        "name": "Alex Patient",
        "exp": time.time() + 3600,
    }
    mock_id_token = jwt.encode(
        mock_claims,
        rsa_keypair["pem_private"],
        algorithm="RS256",
        headers={"kid": rsa_keypair["kid"]},
    )

    with patch("main.exchange_google_code", return_value={"id_token": mock_id_token}), \
         patch("main.verify_google_id_token", side_effect=lambda id_token, expected_nonce, client_id: verify_google_id_token(
             id_token, expected_nonce, client_id, jwks_client=rsa_keypair["mock_jwks_client"]
         )):
        resp = client.get(
            f"/api/v1/auth/oauth/google/callback?code=google_auth_code&state={state}",
            follow_redirects=False,
        )

    assert resp.status_code == 302
    location = resp.headers.get("location", "")

    # Security Assertion: URL must contain ?code=..., and MUST NOT contain ?token= or &email=
    assert "code=" in location
    assert "token=" not in location
    assert "email=" not in location

    # Extract code from URL
    from urllib.parse import parse_qs, urlparse
    parsed = urlparse(location)
    query_params = parse_qs(parsed.query)
    auth_code = query_params["code"][0]
    assert len(auth_code) >= 32

    # Exchange code via POST /api/v1/auth/oauth/exchange
    exchange_resp = client.post(
        "/api/v1/auth/oauth/exchange",
        json={"code": auth_code},
    )
    assert exchange_resp.status_code == 200
    token_data = exchange_resp.json()
    assert "access_token" in token_data
    assert token_data["token_type"] == "bearer"

    # Verify single-use: Replaying the code must fail with 400
    replay_resp = client.post(
        "/api/v1/auth/oauth/exchange",
        json={"code": auth_code},
    )
    assert replay_resp.status_code == 400
    assert "Invalid, expired, or already-used" in replay_resp.json()["detail"]


def test_oauth_code_exchange_expired_rejected(client, db_session):
    """Verifies that expired authorization codes are rejected."""
    user = User(
        email="patient.expired@dermai.org",
        hashed_password=None,
        role="patient",
        is_active=True,
        verification_status="verified",
    )
    db_session.add(user)
    db_session.commit()

    code = create_authorization_code(db=db_session, user_id=user.id, ttl_seconds=-10)

    resp = client.post("/api/v1/auth/oauth/exchange", json={"code": code})
    assert resp.status_code == 400
    assert "Invalid, expired, or already-used" in resp.json()["detail"]


# =============================================================================
# 5. Prevention of Unsafe Automatic Account Linking
# =============================================================================

def test_oauth_callback_existing_password_account_not_auto_linked(client, db_session, rsa_keypair):
    """
    Security Test: An existing password-based account CANNOT be automatically linked by Google login.
    The user is instructed to sign in with their password first (preventing Pre-Account Takeover).
    """
    email = "existing.clinician@dermai.org"
    password = "ClinicianSecurePass123!"

    # Create existing clinician with password
    clinician = User(
        email=email,
        hashed_password=hash_password(password),
        role="clinician",
        full_name="Dr. Existing",
        is_active=True,
        verification_status="verified",
        token_version=1,
    )
    db_session.add(clinician)
    db_session.commit()
    clinician_id = clinician.id

    state, nonce, verifier, challenge = create_oauth_state(db=db_session)
    client.cookies.set("dermai_oauth_state", state)

    mock_claims = {
        "iss": "https://accounts.google.com",
        "aud": "test-google-client-id.apps.googleusercontent.com",
        "sub": "attacker-or-victim-google-sub-999",
        "email": email,
        "email_verified": True,
        "nonce": nonce,
        "exp": time.time() + 3600,
    }
    mock_id_token = jwt.encode(
        mock_claims,
        rsa_keypair["pem_private"],
        algorithm="RS256",
        headers={"kid": rsa_keypair["kid"]},
    )

    with patch("main.exchange_google_code", return_value={"id_token": mock_id_token}), \
         patch("main.verify_google_id_token", side_effect=lambda id_token, expected_nonce, client_id: verify_google_id_token(
             id_token, expected_nonce, client_id, jwks_client=rsa_keypair["mock_jwks_client"]
         )):
        resp = client.get(
            f"/api/v1/auth/oauth/google/callback?code=mock_code&state={state}",
            headers={"Accept": "application/json"},
        )

    # Must reject with 409 Conflict
    assert resp.status_code == 409
    assert "exists with a password" in resp.json()["detail"]
    assert "sign in with your DermAI password first" in resp.json()["detail"]

    # Verify database: account was NOT linked
    db_session.expire_all()
    unaltered = db_session.query(User).filter(User.id == clinician_id).first()
    assert unaltered.oauth_provider is None
    assert unaltered.oauth_id is None
    assert unaltered.role == "clinician"


def test_oauth_explicit_account_linking_workflow(client, db_session, rsa_keypair):
    """
    Verifies that an authenticated user can safely initiate explicit account linking,
    preserving their existing role, profile, and credentials.
    """
    email = "link.clinician@dermai.org"
    password = "ClinicianLinkPass123!"

    # 1. Register & login to get authenticated session
    reg_resp = client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": "clinician"})
    assert reg_resp.status_code == 201
    user_id = reg_resp.json()["id"]

    login_resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]
    auth_headers = {"Authorization": f"Bearer {token}"}

    # 2. Initiate explicit linking via GET /api/v1/auth/oauth/google/link
    link_resp = client.get(
        "/api/v1/auth/oauth/google/link",
        headers=auth_headers,
        follow_redirects=False,
    )
    assert link_resp.status_code == 307
    link_cookie = link_resp.cookies.get("dermai_oauth_state")
    assert link_cookie is not None

    # Parse state from redirect URL
    from urllib.parse import parse_qs, urlparse
    parsed = urlparse(link_resp.headers.get("location"))
    state = parse_qs(parsed.query)["state"][0]

    # Verify state in DB has action="link" and user_id=user_id
    db_state = db_session.query(OAuthState).filter(OAuthState.user_id == user_id).first()
    assert db_state is not None
    assert db_state.action == "link"

    # 3. Simulate Google callback with matching email
    google_sub = "google-sub-explicit-link-777"
    mock_claims = {
        "iss": "https://accounts.google.com",
        "aud": "test-google-client-id.apps.googleusercontent.com",
        "sub": google_sub,
        "email": email,
        "email_verified": True,
        "nonce": db_state.nonce,
        "exp": time.time() + 3600,
    }
    mock_id_token = jwt.encode(
        mock_claims,
        rsa_keypair["pem_private"],
        algorithm="RS256",
        headers={"kid": rsa_keypair["kid"]},
    )

    client.cookies.set("dermai_oauth_state", link_cookie)
    with patch("main.exchange_google_code", return_value={"id_token": mock_id_token}), \
         patch("main.verify_google_id_token", side_effect=lambda id_token, expected_nonce, client_id: verify_google_id_token(
             id_token, expected_nonce, client_id, jwks_client=rsa_keypair["mock_jwks_client"]
         )):
        callback_resp = client.get(
            f"/api/v1/auth/oauth/google/callback?code=link_auth_code&state={state}",
            follow_redirects=False,
        )

    assert callback_resp.status_code == 302
    assert "code=" in callback_resp.headers.get("location")

    # Verify user record is now linked while preserving role
    db_session.expire_all()
    linked_user = db_session.query(User).filter(User.id == user_id).first()
    assert linked_user.oauth_provider == "google"
    assert linked_user.oauth_id == google_sub
    assert linked_user.role == "clinician"  # Must NOT be modified to patient!
    assert linked_user.hashed_password is not None  # Password preserved


def test_oauth_explicit_linking_unauthenticated_rejected(client):
    """Verifies that initiating explicit linking without authentication returns 401."""
    resp = client.get("/api/v1/auth/oauth/google/link")
    assert resp.status_code == 401


# =============================================================================
# 6. Role & Password Restrictions on Google-Only Users
# =============================================================================

def test_oauth_new_user_provisioned_strictly_as_patient(client, db_session, rsa_keypair):
    """Verifies new Google users receive only the 'patient' role with hashed_password=None."""
    state, nonce, verifier, challenge = create_oauth_state(db=db_session)
    client.cookies.set("dermai_oauth_state", state)

    mock_claims = {
        "iss": "https://accounts.google.com",
        "aud": "test-google-client-id.apps.googleusercontent.com",
        "sub": "google-sub-patient-strictly-patient",
        "email": "auto.patient@gmail.com",
        "email_verified": True,
        "nonce": nonce,
        "exp": time.time() + 3600,
    }
    mock_id_token = jwt.encode(
        mock_claims,
        rsa_keypair["pem_private"],
        algorithm="RS256",
        headers={"kid": rsa_keypair["kid"]},
    )

    with patch("main.exchange_google_code", return_value={"id_token": mock_id_token}), \
         patch("main.verify_google_id_token", side_effect=lambda id_token, expected_nonce, client_id: verify_google_id_token(
             id_token, expected_nonce, client_id, jwks_client=rsa_keypair["mock_jwks_client"]
         )):
        client.get(
            f"/api/v1/auth/oauth/google/callback?code=mock_code&state={state}",
            follow_redirects=False,
        )

    user = db_session.query(User).filter(User.email == "auto.patient@gmail.com").first()
    assert user is not None
    assert user.role == "patient"
    assert user.hashed_password is None
    assert user.verification_status == "verified"


def test_oauth_only_user_cannot_authenticate_with_password(client, db_session):
    """Verifies that an OAuth-registered user cannot authenticate via password login."""
    user = User(
        email="oauth.only@gmail.com",
        hashed_password=None,
        role="patient",
        oauth_provider="google",
        oauth_id="google-sub-oauth-only",
        is_active=True,
        verification_status="verified",
    )
    db_session.add(user)
    db_session.commit()

    # Attempt JSON password login
    resp = client.post("/api/v1/auth/login", json={"email": "oauth.only@gmail.com", "password": "Password123!"})
    assert resp.status_code == 401

    # Attempt OAuth2 form login
    resp2 = client.post("/api/v1/auth/token", data={"username": "oauth.only@gmail.com", "password": "Password123!"})
    assert resp2.status_code == 401


# =============================================================================
# 7. Backward Compatibility: Password Form Login & JSON Login
# =============================================================================

def test_oauth2_password_form_success(client):
    """Verifies OAuth2 form login via application/x-www-form-urlencoded works."""
    email = "form.auth.user@dermai.org"
    password = "FormPassword123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password})
    resp = client.post("/api/v1/auth/token", data={"username": email, "password": password})
    assert resp.status_code == 200
    assert "access_token" in resp.json()
    assert resp.json()["token_type"].lower() == "bearer"


def test_json_login_backward_compatibility(client):
    """Verifies existing JSON login endpoint works identically."""
    email = "json.auth.user@dermai.org"
    password = "JsonPropertyPass123!"

    client.post("/api/v1/auth/register", json={"email": email, "password": password})
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200
    assert "access_token" in resp.json()
