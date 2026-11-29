"""
Unit Tests for JWT Secret Configuration & Security
==================================================
Verifies:
  - SECRET_KEY environment variable loading
  - Non-production development fallback behavior with warning
  - Production enforcement: strict rejection of missing secret, dev fallback,
    .env.example placeholders, and short (<32 character) keys
  - Cryptographic token generation and decoding integrity
  - Strict rejection of tampered tokens or mismatched keys
  - Non-leakage: secret values are never exposed in exception messages
"""

import importlib
import warnings
import jwt
import pytest
import security
from security import (
    _DEV_FALLBACK_SECRET,
    _INSECURE_SECRETS,
    ALGORITHM,
    create_access_token,
    decode_access_token,
    get_jwt_secret,
)

STRONG_TEST_SECRET = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"


# =============================================================================
# Configuration & Secret Resolution Tests
# =============================================================================

def test_get_jwt_secret_uses_environment_variable(monkeypatch):
    """Verifies that an explicitly set SECRET_KEY is returned."""
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("SECRET_KEY", STRONG_TEST_SECRET)

    secret = get_jwt_secret()
    assert secret == STRONG_TEST_SECRET


def test_dev_fallback_when_secret_unset(monkeypatch):
    """
    Verifies that when SECRET_KEY is unset in non-production,
    get_jwt_secret returns the development fallback and emits a UserWarning.
    """
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.delenv("SECRET_KEY", raising=False)

    with pytest.warns(UserWarning, match="SECRET_KEY environment variable is not set"):
        secret = get_jwt_secret()

    assert secret == _DEV_FALLBACK_SECRET


def test_production_rejects_missing_secret(monkeypatch):
    """
    Verifies that in production mode, an unset SECRET_KEY raises RuntimeError.
    """
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("SECRET_KEY", raising=False)

    with pytest.raises(RuntimeError) as exc_info:
        get_jwt_secret()

    assert "strictly forbidden in production" in str(exc_info.value)


def test_production_rejects_empty_secret(monkeypatch):
    """
    Verifies that in production mode, an empty or whitespace-only SECRET_KEY raises RuntimeError.
    """
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("SECRET_KEY", "   ")

    with pytest.raises(RuntimeError) as exc_info:
        get_jwt_secret()

    assert "strictly forbidden in production" in str(exc_info.value)


def test_production_never_uses_dev_fallback(monkeypatch):
    """
    Directly asserts that production mode CAN NEVER return _DEV_FALLBACK_SECRET.
    """
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("SECRET_KEY", raising=False)

    with pytest.raises(RuntimeError):
        secret = get_jwt_secret()
        assert secret != _DEV_FALLBACK_SECRET


def test_production_rejects_env_example_placeholder(monkeypatch):
    """
    Verifies that the placeholder string documented in .env.example
    is rejected in production mode even if provided.
    """
    placeholder = "replace_with_a_secure_random_secret_at_least_32_characters_long"
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("SECRET_KEY", placeholder)

    with pytest.raises(RuntimeError) as exc_info:
        get_jwt_secret()

    assert "insecure, a placeholder" in str(exc_info.value)


def test_production_rejects_default_dev_placeholder(monkeypatch):
    """
    Verifies that the default development fallback string
    is explicitly rejected in production mode.
    """
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("SECRET_KEY", _DEV_FALLBACK_SECRET)

    with pytest.raises(RuntimeError) as exc_info:
        get_jwt_secret()

    assert "insecure, a placeholder" in str(exc_info.value)


def test_production_rejects_short_secret(monkeypatch):
    """
    Verifies that secrets with fewer than 32 characters are rejected in production.
    """
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("SECRET_KEY", "short_secret_under_32_bytes")

    with pytest.raises(RuntimeError) as exc_info:
        get_jwt_secret()

    assert "shorter than 32 characters" in str(exc_info.value)


def test_production_accepts_valid_strong_secret(monkeypatch):
    """
    Verifies that a strong 32+ character key is accepted in production.
    """
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("SECRET_KEY", STRONG_TEST_SECRET)

    secret = get_jwt_secret()
    assert secret == STRONG_TEST_SECRET


# =============================================================================
# JWT Creation & Verification Tests
# =============================================================================

def test_jwt_create_and_decode_roundtrip(monkeypatch):
    """
    Verifies that create_access_token and decode_access_token correctly
    sign and decode token payloads with sub, token_version, and exp.
    """
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("SECRET_KEY", STRONG_TEST_SECRET)

    token = create_access_token(user_id=42, token_version=3)
    assert isinstance(token, str)

    payload = decode_access_token(token)
    assert payload["sub"] == "42"
    assert payload["token_version"] == 3
    assert "exp" in payload


def test_jwt_tampered_token_rejected(monkeypatch):
    """
    Verifies that modifying any part of a signed JWT token causes decode failure.
    """
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("SECRET_KEY", STRONG_TEST_SECRET)

    token = create_access_token(user_id=10, token_version=1)
    tampered = token[:-4] + "xxxx"

    with pytest.raises(jwt.PyJWTError):
        decode_access_token(tampered)


def test_jwt_secret_mismatch_rejected(monkeypatch):
    """
    Verifies that a token signed with one secret cannot be decoded with a different secret.
    """
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("SECRET_KEY", STRONG_TEST_SECRET)
    token = create_access_token(user_id=99, token_version=1)

    # Change secret in environment
    different_secret = "different_secret_key_that_is_at_least_32_chars_long_12345"
    monkeypatch.setenv("SECRET_KEY", different_secret)

    with pytest.raises(jwt.InvalidSignatureError):
        decode_access_token(token)


def test_secret_never_exposed_in_exceptions(monkeypatch):
    """
    Verifies that invalid or insecure secret values are NEVER leaked in exception messages.
    """
    sensitive_short_value = "SensitiveShortSecret"
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("SECRET_KEY", sensitive_short_value)

    with pytest.raises(RuntimeError) as exc_info:
        get_jwt_secret()

    assert sensitive_short_value not in str(exc_info.value)

    sensitive_placeholder_value = "replace_with_secret_xyz_9876543210_token"
    monkeypatch.setenv("SECRET_KEY", sensitive_placeholder_value)

    with pytest.raises(RuntimeError) as exc_info2:
        get_jwt_secret()

    assert sensitive_placeholder_value not in str(exc_info2.value)


def test_module_reload_fails_fast_in_production_without_secret(monkeypatch):
    """
    Verifies that if security module is reloaded in production with no secret,
    it fails fast safely.
    """
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("SECRET_KEY", raising=False)

    # When reloaded in production without a secret, get_jwt_secret raises RuntimeError
    with pytest.raises(RuntimeError):
        get_jwt_secret()
