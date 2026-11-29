import os
import secrets
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
from pwdlib import PasswordHash

# Attempt to load local environment if python-dotenv is available
try:
    from dotenv import load_dotenv

    _ENV_PATH = Path(__file__).resolve().parent / ".env"
    if _ENV_PATH.is_file():
        load_dotenv(_ENV_PATH)
except ImportError:
    pass

# Known insecure or placeholder secret values that must be strictly rejected in production
_INSECURE_SECRETS = {
    "change-this-to-a-long-random-secret-before-deployment",
    "replace_with_a_secure_random_secret_at_least_32_characters_long",
    "secret",
    "changeme",
    "password",
    "admin",
    "your_jwt_secret_here",
    "your_secret_key_here",
    "replace_this_with_a_secure_random_key",
}

_DEV_FALLBACK_SECRET = "CHANGE-THIS-TO-A-LONG-RANDOM-SECRET-BEFORE-DEPLOYMENT"

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

password_hash = PasswordHash.recommended()


def get_jwt_secret() -> str:
    """
    Retrieves and validates the JWT secret key from the environment.

    Security Rules:
      - In production (ENVIRONMENT=production):
          * The SECRET_KEY environment variable MUST be explicitly set.
          * The development fallback is strictly forbidden in production.
          * Known insecure or placeholder secrets are strictly rejected.
          * The secret must contain at least 32 characters (256 bits).
          * Raises RuntimeError if any security requirement is violated.
      - In non-production (e.g., development, test, CI):
          * If SECRET_KEY is set in the environment, it is used.
          * If unset or empty, falls back to _DEV_FALLBACK_SECRET with a UserWarning.

    Never prints or leaks the secret in error messages or logs.
    """
    raw_env = os.getenv("ENVIRONMENT", "").strip().lower()
    is_production = raw_env == "production"

    secret = os.getenv("SECRET_KEY")

    if is_production:
        if not secret or not secret.strip():
            raise RuntimeError(
                "CRITICAL CONFIGURATION ERROR: SECRET_KEY environment variable is required in production mode, "
                "but was not set. The development fallback is strictly forbidden in production."
            )

        trimmed = secret.strip()
        normalized = trimmed.lower()

        if (
            normalized in _INSECURE_SECRETS
            or "replace_with" in normalized
            or "change-this" in normalized
            or "changeme" in normalized
            or len(trimmed) < 32
        ):
            raise RuntimeError(
                "CRITICAL CONFIGURATION ERROR: The configured SECRET_KEY is insecure, a placeholder, "
                "or shorter than 32 characters. Production mode requires a cryptographically secure key "
                "(minimum 32 characters / 256 bits)."
            )

        return trimmed

    # Non-production environments (development, test)
    if secret and secret.strip():
        return secret.strip()

    warnings.warn(
        "SECRET_KEY environment variable is not set. Using default development secret. "
        "DO NOT use this fallback in production environments.",
        UserWarning,
        stacklevel=2,
    )
    return _DEV_FALLBACK_SECRET


# Backwards compatibility: export SECRET_KEY as module attribute
try:
    SECRET_KEY = get_jwt_secret()
except RuntimeError:
    SECRET_KEY = ""


def hash_password(password: str) -> str:
    return password_hash.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    return password_hash.verify(password, hashed_password)


def create_access_token(user_id: int, token_version: int = 1) -> str:
    expires_at = datetime.now(timezone.utc) + timedelta(
        minutes=ACCESS_TOKEN_EXPIRE_MINUTES
    )

    payload = {
        "sub": str(user_id),
        "token_version": token_version,
        "exp": expires_at,
        "jti": secrets.token_hex(16),
    }

    return jwt.encode(payload, get_jwt_secret(), algorithm=ALGORITHM)


def decode_access_token(token: str) -> dict:
    return jwt.decode(token, get_jwt_secret(), algorithms=[ALGORITHM])
