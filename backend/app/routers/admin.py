from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.core.access import write_audit
from app.database import get_db
from app.models.audit import AuditLog
from app.models.user import User
from app.routers.auth import require_roles
from app.schemas.clinical import RoleUpdate
from app.schemas.user import UserResponse
from app.schemas.user import AdminUserCreate
from app.core.security import hash_password

router = APIRouter(prefix="/admin", tags=["Administration"])


@router.get("/users/page")
def list_users_page(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    search: str | None = Query(default=None, max_length=100),
    role: str | None = Query(default=None, pattern="^(patient|clinician|researcher|data_scientist|administrator)$"),
    is_active: bool | None = Query(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("administrator")),
):
    """Paginated account directory. Password fields are excluded by construction."""
    filters = []
    if search and search.strip():
        pattern = f"%{search.strip()}%"
        filters.append(or_(User.full_name.ilike(pattern), User.email.ilike(pattern)))
    if role:
        filters.append(User.role == role)
    if is_active is not None:
        filters.append(User.is_active == is_active)
    total = db.scalar(select(func.count(User.id)).where(*filters)) or 0
    users = db.scalars(select(User).where(*filters).order_by(User.id.asc()).offset(skip).limit(limit)).all()
    return {
        "items": [
            {"id": user.id, "full_name": user.full_name, "email": user.email,
             "role": user.role, "is_active": user.is_active}
            for user in users
        ],
        "total": total,
        "skip": skip,
        "limit": limit,
    }


@router.post("/users", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def create_user(
    payload: AdminUserCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("administrator")),
):
    existing_user = db.scalar(
        select(User).where(User.email == payload.email.lower())
    )
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already registered.",
        )

    user = User(
        full_name=payload.full_name,
        email=payload.email.lower(),
        hashed_password=hash_password(payload.password),
        role=payload.role,
        is_active=True,
    )
    db.add(user)
    db.flush()

    write_audit(
        db,
        current_user.id,
        "user.created",
        "user",
        str(user.id),
        {"role": user.role},
    )
    db.commit()
    db.refresh(user)
    return user

@router.get("/users", response_model=list[UserResponse])
def list_users(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("administrator")),
):
    users = db.scalars(
        select(User).order_by(User.id.asc()).offset(skip).limit(limit)
    ).all()
    return users


@router.patch("/users/{user_id}/role", response_model=UserResponse)
def update_user_role(
    user_id: int,
    payload: RoleUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("administrator")),
):
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    previous_role = user.role
    user.role = payload.role
    write_audit(
        db,
        current_user.id,
        "user.role_change",
        "user",
        str(user.id),
        {"from_role": previous_role, "to_role": payload.role},
    )
    db.commit()
    db.refresh(user)
    return user


@router.get("/audit-logs")
def list_audit_logs(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    search: str | None = Query(default=None, max_length=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("administrator")),
):
    filters = []
    if search and search.strip():
        pattern = f"%{search.strip()}%"
        filters.append(or_(AuditLog.action.ilike(pattern), AuditLog.resource_type.ilike(pattern)))
    total = db.scalar(select(func.count(AuditLog.id)).where(*filters)) or 0
    logs = db.scalars(
        select(AuditLog).where(*filters)
        .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
        .offset(skip)
        .limit(limit)
    ).all()
    return {
        "items": [
            {
                "id": log.id,
                "actor_id": log.actor_id,
                "action": log.action,
                "resource_type": log.resource_type,
                "created_at": log.created_at,
            }
            for log in logs
        ],
        "skip": skip,
        "limit": limit,
        "total": total,
    }
