import hashlib
from typing import Callable
from fastapi import Depends, HTTPException, status
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
    OAuth2PasswordBearer,
)
from sqlalchemy.orm import Session

from database import get_db
from models import RevokedToken, User
from security import decode_access_token

bearer_scheme = HTTPBearer(auto_error=False)
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token", auto_error=False)


def get_current_user(
    token_str: str | None = Depends(oauth2_scheme),
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """
    Validates the Bearer JWT token, loads the user from the database,
    and enforces that the account is active.
    Supports both standard Bearer headers and OAuth2 password form authorization for Swagger UI.
    """
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token",
        headers={"WWW-Authenticate": "Bearer"},
    )

    raw_token: str | None = None
    if credentials is not None and credentials.credentials:
        raw_token = credentials.credentials
    elif token_str:
        raw_token = token_str

    if not raw_token:
        raise unauthorized

    try:
        payload = decode_access_token(raw_token)
        user_id = int(payload["sub"])
        token_version = payload.get("token_version")
    except (ValueError, KeyError, TypeError):
        raise unauthorized
    except Exception as exc:
        import jwt

        if isinstance(exc, jwt.InvalidTokenError):
            raise unauthorized
        raise

    # Verify that the specific access token has not been revoked on the server
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    if db.query(RevokedToken.id).filter(RevokedToken.token_hash == token_hash).first():
        raise unauthorized

    user = db.query(User).filter(User.id == user_id).first()

    if user is None:
        raise unauthorized

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is inactive or deactivated. Please contact an administrator.",
        )

    expected_version = user.token_version if user.token_version is not None else 1
    if token_version is None or token_version != expected_version:
        raise unauthorized

    return user


def require_roles(*allowed_roles: str) -> Callable:
    """Dependency factory that restricts access to users with one of the allowed roles."""
    def role_checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access forbidden: this action requires one of the following roles: {', '.join(allowed_roles)}.",
            )
        return current_user

    return role_checker


def require_verified_clinician(
    current_user: User = Depends(get_current_user),
) -> User:
    """
    Enforces that the authenticated user has the clinician role AND
    has been verified by an administrator.
    """
    if current_user.role != "clinician":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: clinician role required.",
        )

    if current_user.verification_status != "verified":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: clinician verification is pending administrator approval.",
        )

    return current_user


def require_researcher(
    current_user: User = Depends(get_current_user),
) -> User:
    """Enforces that the user has the researcher role or administrator role."""
    if current_user.role not in {"researcher", "admin"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: researcher role required.",
        )
    return current_user


def require_data_scientist(
    current_user: User = Depends(get_current_user),
) -> User:
    """Enforces that the user has the data_scientist role or administrator role."""
    if current_user.role not in {"data_scientist", "admin"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: data scientist role required.",
        )
    return current_user


def require_admin(
    current_user: User = Depends(get_current_user),
) -> User:
    """Enforces that the user has the administrator role."""
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: administrator role required.",
        )
    return current_user
