"""
DermAI - Google OpenID Connect & OAuth2 PKCE Module
===================================================
Implements the OAuth 2.0 Authorization Code Flow with PKCE (RFC 7636)
and OpenID Connect Core 1.0 ID Token Cryptographic Verification with RS256 and Google JWKS.
Never exposes client secrets to clients or in logs.
"""

import base64
import hashlib
import os
import secrets
import time
from typing import Optional
from urllib.parse import urlencode

import httpx
import jwt
from jwt import PyJWKClient
from jwt.exceptions import (
    ExpiredSignatureError,
    InvalidAudienceError,
    InvalidIssuerError,
    InvalidSignatureError,
    PyJWKClientError,
    PyJWTError,
)
from sqlalchemy.orm import Session

from models import OAuthAuthorizationCode, OAuthState


GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
_jwks_client: Optional[PyJWKClient] = None


def get_jwks_client() -> PyJWKClient:
    """
    Returns a cached PyJWKClient configured with Google's public JWKS endpoint.
    Caches keys for 1 hour and dynamically updates on key rotation.
    """
    global _jwks_client
    if _jwks_client is None:
        _jwks_client = PyJWKClient(
            GOOGLE_JWKS_URL,
            cache_keys=True,
            max_cached_keys=16,
            lifespan=3600,
        )
    return _jwks_client


# =============================================================================
# Database-Backed Persistent OAuth State & PKCE Management
# =============================================================================

def compute_pkce_challenge(code_verifier: str) -> str:
    """Computes RFC 7636 S256 code challenge from a code verifier."""
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def verify_pkce(code_verifier: str, code_challenge: str) -> bool:
    """Verifies that code_verifier matches code_challenge under S256."""
    if not code_verifier or not code_challenge:
        return False
    computed = compute_pkce_challenge(code_verifier)
    return secrets.compare_digest(computed, code_challenge)


def create_oauth_state(
    db: Session,
    user_id: Optional[int] = None,
    action: str = "login",
    ttl_seconds: int = 600,
) -> tuple[str, str, str, str]:
    """
    Generates cryptographically secure state, nonce, PKCE code_verifier, and S256 challenge.
    Persists them in the shared database (OAuthState) to ensure safety across
    multiple Uvicorn worker processes and server restarts.
    Returns: (state, nonce, code_verifier, code_challenge)
    """
    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    code_verifier = secrets.token_urlsafe(64)
    code_challenge = compute_pkce_challenge(code_verifier)

    state_hash = hashlib.sha256(state.encode("ascii")).hexdigest()
    expires_at = time.time() + ttl_seconds

    record = OAuthState(
        state_hash=state_hash,
        nonce=nonce,
        code_verifier=code_verifier,
        code_challenge=code_challenge,
        user_id=user_id,
        action=action,
        is_consumed=False,
        expires_at=expires_at,
    )
    db.add(record)
    db.commit()

    return state, nonce, code_verifier, code_challenge


def consume_oauth_state(db: Session, state: str) -> Optional[OAuthState]:
    """
    Validates that the state exists, is unconsumed, and is not expired.
    Atomically consumes it (single-use) to prevent replay attacks.
    Returns the OAuthState object or None if invalid/expired.
    """
    if not state:
        return None

    state_hash = hashlib.sha256(state.encode("ascii")).hexdigest()
    record = (
        db.query(OAuthState)
        .filter(OAuthState.state_hash == state_hash, OAuthState.is_consumed == False)  # noqa: E712
        .first()
    )
    if not record:
        return None

    if time.time() > record.expires_at:
        record.is_consumed = True
        db.commit()
        return None

    # Mark as consumed immediately
    record.is_consumed = True
    db.commit()
    db.refresh(record)
    return record


# =============================================================================
# Database-Backed Single-Use Authorization Codes
# =============================================================================

def create_authorization_code(db: Session, user_id: int, ttl_seconds: int = 60) -> str:
    """
    Creates a short-lived, single-use authorization code for delivering access tokens
    to the frontend without exposing JWTs in redirect URLs, browser history, or Referer headers.
    Stores only the SHA-256 hash in the database.
    """
    raw_code = secrets.token_urlsafe(32)
    code_hash = hashlib.sha256(raw_code.encode("ascii")).hexdigest()
    expires_at = time.time() + ttl_seconds

    record = OAuthAuthorizationCode(
        code_hash=code_hash,
        user_id=user_id,
        is_used=False,
        expires_at=expires_at,
    )
    db.add(record)
    db.commit()
    return raw_code


def consume_authorization_code(db: Session, raw_code: str) -> Optional[int]:
    """
    Validates and consumes a single-use authorization code.
    Returns the user_id if valid, or None if invalid, expired, or already used.
    """
    if not raw_code:
        return None

    code_hash = hashlib.sha256(raw_code.encode("ascii")).hexdigest()
    record = (
        db.query(OAuthAuthorizationCode)
        .filter(OAuthAuthorizationCode.code_hash == code_hash, OAuthAuthorizationCode.is_used == False)  # noqa: E712
        .first()
    )
    if not record:
        return None

    if time.time() > record.expires_at:
        record.is_used = True
        db.commit()
        return None

    # Single-use consumption
    record.is_used = True
    db.commit()
    return record.user_id


# =============================================================================
# Google OAuth Configuration & Endpoints
# =============================================================================

def get_google_oauth_config() -> dict:
    """
    Safely retrieves Google OAuth credentials from the environment.
    Never logs or leaks credentials.
    """
    client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
    redirect_uri = os.getenv("GOOGLE_REDIRECT_URI", "").strip()

    if not client_id or not client_secret or not redirect_uri:
        raise ValueError(
            "Google OAuth is not fully configured. Required environment variables: "
            "GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, GOOGLE_REDIRECT_URI."
        )

    return {
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
    }


def build_google_auth_url(
    client_id: str,
    redirect_uri: str,
    state: str,
    nonce: str,
    code_challenge: str,
) -> str:
    """
    Constructs the Google OAuth 2.0 authorization request URL with PKCE (S256).
    """
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "nonce": nonce,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "access_type": "online",
        "prompt": "select_account",
    }
    return f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}"


def exchange_google_code(
    code: str,
    code_verifier: str,
    client_id: str,
    client_secret: str,
    redirect_uri: str,
) -> dict:
    """
    Exchanges authorization code and PKCE code_verifier for Google tokens.
    """
    data = {
        "code": code,
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
        "code_verifier": code_verifier,
    }
    with httpx.Client(timeout=10.0) as http_client:
        resp = http_client.post("https://oauth2.googleapis.com/token", data=data)
        if resp.status_code != 200:
            raise ValueError(f"Google token exchange failed with status {resp.status_code}.")
        return resp.json()


# =============================================================================
# Cryptographic Google ID-Token Verification (RS256 & Google JWKS)
# =============================================================================

def verify_google_id_token(
    id_token: str,
    expected_nonce: str,
    client_id: str,
    jwks_client: Optional[PyJWKClient] = None,
) -> dict:
    """
    Cryptographically validates a Google OpenID Connect ID Token:
      1. Rejects tokens not signed with RS256.
      2. Retrieves the public RSA signing key from Google's JWKS using the token's kid.
      3. Cryptographically verifies the signature with the RS256 algorithm.
      4. Validates iss, aud, and exp.
      5. Validates session nonce to prevent replay attacks.
      6. Enforces email_verified == True and non-empty email.
    Never accepts unverified tokens (verify_signature=False is strictly forbidden).
    """
    if not id_token or not isinstance(id_token, str):
        raise ValueError("Invalid Google ID token format.")

    # 1. Parse and inspect unverified header to check alg and kid
    try:
        unverified_header = jwt.get_unverified_header(id_token)
    except Exception as exc:
        raise ValueError(f"Malformed Google ID token header: {exc}") from exc

    alg = unverified_header.get("alg")
    if alg != "RS256":
        raise ValueError(f"Unsupported signing algorithm '{alg}'. Only RS256 is accepted.")

    kid = unverified_header.get("kid")
    if not kid:
        raise ValueError("Google ID token header is missing key ID ('kid').")

    # 2. Retrieve public RSA signing key from JWKS
    client = jwks_client or get_jwks_client()
    try:
        signing_key = client.get_signing_key_from_jwt(id_token)
    except PyJWKClientError as exc:
        raise ValueError(f"Failed to retrieve Google public signing key: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Unable to resolve Google signing key for kid '{kid}': {exc}") from exc

    # 3. Cryptographically verify signature and standard claims
    try:
        claims = jwt.decode(
            id_token,
            key=signing_key.key,
            algorithms=["RS256"],
            audience=client_id,
            issuer=["https://accounts.google.com", "accounts.google.com"],
            options={
                "verify_signature": True,
                "verify_aud": True,
                "verify_iss": True,
                "verify_exp": True,
                "require": ["exp", "iss", "aud", "sub"],
            },
        )
    except ExpiredSignatureError as exc:
        raise ValueError("Google ID token has expired.") from exc
    except InvalidAudienceError as exc:
        raise ValueError(f"Invalid ID token audience: expected '{client_id}'.") from exc
    except InvalidIssuerError as exc:
        raise ValueError("Invalid ID token issuer.") from exc
    except InvalidSignatureError as exc:
        raise ValueError("Google ID token signature verification failed.") from exc
    except PyJWTError as exc:
        raise ValueError(f"Google ID token cryptographic verification failed: {exc}") from exc

    # 4. Nonce verification
    token_nonce = claims.get("nonce")
    if not token_nonce or not secrets.compare_digest(token_nonce, expected_nonce):
        raise ValueError("Google ID token nonce mismatch. Possible replay attempt.")

    # 5. Email verification requirement (Never trust unverified emails)
    email_verified = claims.get("email_verified")
    is_verified = (email_verified is True) or (str(email_verified).strip().lower() == "true")
    if not is_verified:
        raise ValueError("Google account email address is not verified by Google.")

    email = claims.get("email", "").strip().lower()
    if not email or "@" not in email:
        raise ValueError("Google ID token is missing a valid email address.")

    return claims
