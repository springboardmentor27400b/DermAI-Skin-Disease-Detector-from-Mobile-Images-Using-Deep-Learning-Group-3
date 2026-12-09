"""
DermAI - Authentication & Security Module (MongoDB Edition)
Provides secure PBKDF2-HMAC-SHA256 password hashing, timing-safe verification,
canonical role mapping, role-based authorization (RBAC), password reset tokens,
and JWT token management directly on MongoDB.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import logging
import os
from pathlib import Path
import re
import secrets
from typing import Any, Dict, List, Optional
from bson import ObjectId
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt

from backend.app.mongo_db import get_mongo_db, log_audit_event, serialize_doc

logger = logging.getLogger("dermai.auth")

# Load environment configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "dermai_research_clinical_secure_key_2026_x89a")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_HOURS = int(os.getenv("ACCESS_TOKEN_EXPIRE_HOURS", "24"))
RESET_TOKEN_EXPIRE_MINUTES = 60
PBKDF2_ITERATIONS = 100_000

security = HTTPBearer(auto_error=False)

# Role Canonicalization Mapping: supports user-friendly aliases across all 5 clinical tiers
ROLE_CANONICAL_MAP: Dict[str, str] = {
    # 1. Patient / General User
    "patient": "patient",
    "user": "patient",
    "general_user": "patient",
    "outpatient": "patient",
    # 2. Dermatologist / Clinician
    "dermatologist": "dermatologist",
    "clinician": "dermatologist",
    "doctor": "dermatologist",
    "physician": "dermatologist",
    # 3. Medical Researcher
    "researcher": "researcher",
    "medical_researcher": "researcher",
    "scientist": "researcher",
    # 4. Data Scientist / ML Engineer
    "ml_engineer": "ml_engineer",
    "data_scientist": "ml_engineer",
    "ai_engineer": "ml_engineer",
    # 5. Administrator
    "admin": "admin",
    "administrator": "admin",
    "sysadmin": "admin",
}

VALID_ROLES: List[str] = ["patient", "dermatologist", "researcher", "ml_engineer", "admin"]


def canonicalize_role(role_name: Optional[str]) -> str:
    """Maps user-provided role alias to canonical role representation."""
    if not role_name:
        return "patient"
    cleaned = role_name.strip().lower()
    return ROLE_CANONICAL_MAP.get(cleaned, "patient")


# ==============================================================================
# Password Hashing & Constant-Time Verification
# ==============================================================================

def hash_password(password: str) -> str:
    """Cryptographically hashes password with PBKDF2-HMAC-SHA256 and 16-byte random salt."""
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")

    salt = secrets.token_hex(16)
    key = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        PBKDF2_ITERATIONS,
    ).hex()

    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${key}"


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Constant-time verification of plain password against stored PBKDF2 hash."""
    try:
        parts = hashed_password.split("$")
        if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
            return False

        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        stored_key = parts[3]

        computed_key = hashlib.pbkdf2_hmac(
            "sha256",
            plain_password.encode("utf-8"),
            salt,
            iterations,
        ).hex()

        return hmac.compare_digest(computed_key, stored_key)
    except Exception as e:
        logger.error(f"Error verifying password: {e}")
        return False


# ==============================================================================
# Database User Lookup Helper
# ==============================================================================

def find_user_by_identity(identifier: str) -> Optional[Dict[str, Any]]:
    """
    Finds user by email (case-insensitive regex) or ObjectId string.
    """
    if not identifier:
        return None
    db = get_mongo_db()
    clean_id = identifier.strip()

    # 1. Case-insensitive email lookup
    user = db.users.find_one({"email": {"$regex": f"^{re.escape(clean_id)}$", "$options": "i"}})
    if user:
        return user

    # 2. ObjectId lookup if 24-character hex
    if len(clean_id) == 24:
        try:
            user = db.users.find_one({"_id": ObjectId(clean_id)})
            if user:
                return user
        except Exception:
            pass
    return None


# ==============================================================================
# JWT Access Token Management
# ==============================================================================

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Creates a cryptographically signed JWT access token."""
    to_encode = data.copy()
    now = datetime.now(timezone.utc)
    expire = now + (expires_delta or timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS))

    to_encode.update({"iat": now, "exp": expire})
    encoded_jwt = jwt.encode(to_encode, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return encoded_jwt


def decode_access_token(token: str) -> Optional[dict]:
    """Decodes and verifies a JWT token. Returns payload dict or None."""
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        return payload
    except jwt.PyJWTError as e:
        logger.warning(f"Invalid JWT token: {e}")
        return None


# ==============================================================================
# Password Reset Tokens (Cryptographically Signed)
# ==============================================================================

def generate_password_reset_token(email: str) -> str:
    """Generates a secure 1-hour signed JWT specifically for password recovery."""
    now = datetime.now(timezone.utc)
    expire = now + timedelta(minutes=RESET_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub": email.strip().lower(),
        "type": "password_reset",
        "iat": now,
        "exp": expire,
        "nonce": secrets.token_hex(8),
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def verify_password_reset_token(token: str) -> Optional[str]:
    """Verifies a password reset token and returns user email if valid."""
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        if payload.get("type") != "password_reset":
            return None
        return payload.get("sub")
    except jwt.PyJWTError:
        return None


# ==============================================================================
# FastAPI Security Dependencies & RBAC
# ==============================================================================

async def get_current_user(
    auth: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> Dict[str, Any]:
    """Enforces valid JWT Bearer authentication against MongoDB with active tracking."""
    if not auth or not auth.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please provide a valid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(auth.credentials)
    if not payload or "sub" not in payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session token expired or invalid.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_identifier = payload["sub"]
    user = find_user_by_identity(user_identifier)

    # Fallback lookup by user_id if sub was an email that changed
    if not user and "user_id" in payload:
        user = find_user_by_identity(payload["user_id"])

    if not user or not user.get("is_active", True):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or deactivated.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Active User Tracking: update timestamp in MongoDB
    now = datetime.now(timezone.utc)
    db = get_mongo_db()
    db.users.update_one({"_id": user["_id"]}, {"$set": {"last_active_at": now}})
    user["last_active_at"] = now

    return serialize_doc(user)


async def get_optional_current_user(
    auth: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> Optional[Dict[str, Any]]:
    """Returns authenticated user if valid Bearer token provided, else None."""
    if not auth or not auth.credentials:
        return None

    payload = decode_access_token(auth.credentials)
    if not payload or "sub" not in payload:
        return None

    try:
        user = find_user_by_identity(payload["sub"])
        if not user and "user_id" in payload:
            user = find_user_by_identity(payload["user_id"])

        if user and user.get("is_active", True):
            now = datetime.now(timezone.utc)
            db = get_mongo_db()
            db.users.update_one({"_id": user["_id"]}, {"$set": {"last_active_at": now}})
            user["last_active_at"] = now
            return serialize_doc(user)
    except Exception:
        pass
    return None


async def get_authenticated_user_flexible(
    request: Request,
    auth: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> Dict[str, Any]:
    """
    Authenticates via Authorization Bearer header OR ?token= query parameter.
    Useful for protected <img src> and report stream tags while preserving strict 401 enforcement.
    """
    raw_token: Optional[str] = auth.credentials if (auth and auth.credentials) else request.query_params.get("token")
    if not raw_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in to view clinical resources.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = decode_access_token(raw_token)
    if not payload or "sub" not in payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session token expired or invalid.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user = find_user_by_identity(payload["sub"])
    if not user and "user_id" in payload:
        user = find_user_by_identity(payload["user_id"])
    if not user or not user.get("is_active", True):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or deactivated.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return serialize_doc(user)


def ensure_approved_account(current_user: Dict[str, Any]) -> Dict[str, Any]:
    """
    Enforces active account status without blocking clinicians, researchers,
    or ML engineers behind administrator approval.
    """
    if not current_user.get("is_active", True):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account is inactive.",
        )
    return current_user


def require_roles(allowed_roles: List[str]):
    """Factory for role-enforcement dependencies supporting aliases."""
    canonical_allowed = {canonicalize_role(r) for r in allowed_roles}

    async def role_checker(current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        user_role = canonicalize_role(current_user.get("role"))
        if user_role not in canonical_allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access denied. Requires one of: {', '.join(sorted(canonical_allowed))}.",
            )
        return current_user

    return role_checker


async def get_current_admin_user(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Enforces administrator privileges."""
    checker = require_roles(["admin"])
    return await checker(current_user)


async def get_current_clinician_or_admin(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Enforces active clinician (dermatologist) or administrator privileges."""
    role = canonicalize_role(current_user.get("role"))
    if role in ("admin", "dermatologist"):
        ensure_approved_account(current_user)
        return current_user
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Access denied. Requires clinician or administrator access.",
    )


async def get_current_verified_clinician(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Requires an active clinician account."""
    role = canonicalize_role(current_user.get("role"))
    if role != "dermatologist":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access restricted to registered clinicians.",
        )
    ensure_approved_account(current_user)
    return current_user


async def get_current_researcher_or_admin(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Enforces verified researcher or administrator privileges."""
    role = canonicalize_role(current_user.get("role"))
    if role == "admin":
        return current_user
    if role == "researcher":
        ensure_approved_account(current_user)
        return current_user
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Access denied. Requires approved Medical Researcher or Administrator access.",
    )


async def get_current_data_scientist_or_admin(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Enforces verified ML Engineer (data scientist) or administrator privileges."""
    role = canonicalize_role(current_user.get("role"))
    if role == "admin":
        return current_user
    if role == "ml_engineer":
        ensure_approved_account(current_user)
        return current_user
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Access denied. Requires approved ML Engineer or Administrator access.",
    )


async def get_current_verified_researcher_or_mle_or_admin(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Enforces approved Researcher, ML Engineer, or Administrator privileges."""
    role = canonicalize_role(current_user.get("role"))
    if role == "admin":
        return current_user
    if role in ("researcher", "ml_engineer"):
        ensure_approved_account(current_user)
        return current_user
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Access denied. Requires approved Researcher, ML Engineer, or Administrator privileges.",
    )
