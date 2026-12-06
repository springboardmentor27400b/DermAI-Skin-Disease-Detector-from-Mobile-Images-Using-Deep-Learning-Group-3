from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jwt.exceptions import InvalidTokenError
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.core.access import write_audit
from app.models.revoked_token import RevokedToken
import jwt

from app.core.security import (
    JWT_ALGORITHM,
    JWT_SECRET_KEY,
    create_access_token,
    hash_password,
    verify_password,
)
from app.database import get_db
from app.models.patient import PatientProfile
from app.models.user import User
from app.schemas.user import UserRegister, UserResponse, TokenResponse

router = APIRouter(prefix="/auth", tags=["Authentication"])

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
)
def register_user(
    user_data: UserRegister,
    db: Session = Depends(get_db),
):
    existing_user = db.scalar(
        select(User).where(User.email == str(user_data.email).lower())
    )

    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    new_user = User(
        full_name=user_data.full_name.strip(),
        email=str(user_data.email).lower(),
        hashed_password=hash_password(user_data.password),
        role="patient",
    )

    db.add(new_user)
    db.flush()
    db.add(PatientProfile(user_id=new_user.id))
    write_audit(
        db,
        new_user.id,
        "auth.register",
        "authentication",
        str(new_user.id),
        {"role": "patient"},
    )
    db.commit()
    db.refresh(new_user)

    return new_user


@router.post("/login", response_model=TokenResponse)
def login_user(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    email = form_data.username.strip().lower()

    user = db.scalar(select(User).where(User.email == email))

    if (
        user is None
        or not verify_password(form_data.password, user.hashed_password)
        or not user.is_active
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(user.id)

    # Record successful login without storing credentials or tokens.
    write_audit(
        db,
        user.id,
        "auth.login",
        "authentication",
        str(user.id),
    )

    db.commit()

    return {
        "access_token": token,
        "token_type": "bearer",
    }


def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> User:
    credentials_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = jwt.decode(
            token,
            JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM],
        )
        user_id = int(payload.get("sub", ""))
        token_id = payload.get("jti")

        if not token_id:
            raise credentials_error

    except (InvalidTokenError, TypeError, ValueError):
        raise credentials_error

    revoked_token = db.get(RevokedToken, token_id)
    if revoked_token is not None:
        raise credentials_error

    user = db.get(User, user_id)

    if user is None or not user.is_active:
        raise credentials_error

    return user


def require_roles(*allowed_roles: str):
    def role_checker(
        current_user: User = Depends(get_current_user)
    ) -> User:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to access this resource.",
            )
        return current_user

    return role_checker


@router.get("/admin/check")
def admin_check(
    current_user: User = Depends(require_roles("administrator"))
):
    return {"message": "Administrator access granted"}


@router.get("/research/check")
def research_check(
    current_user: User = Depends(require_roles("researcher"))
):
    return {"message": "Researcher access granted"}


@router.get("/me", response_model=UserResponse)
def read_current_user(
    current_user: User = Depends(get_current_user),
):
    return current_user

@router.post("/logout")
def logout_user(
    token: str = Depends(oauth2_scheme),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    payload = jwt.decode(
        token,
        JWT_SECRET_KEY,
        algorithms=[JWT_ALGORITHM],
    )

    token_id = payload["jti"]
    expires_at = datetime.fromtimestamp(
        payload["exp"],
        tz=timezone.utc,
    )

    db.add(
        RevokedToken(
            jti=token_id,
            expires_at=expires_at,
        )
    )

    write_audit(
        db,
        current_user.id,
        "auth.logout",
        "authentication",
        str(current_user.id),
    )

    db.commit()

    return {"message": "Logout successful."}
