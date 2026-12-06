import hashlib
import hmac

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.core.access import require_permission
from app.database import get_db
from app.models.case import Case
from app.models.user import User
from app.routers.auth import get_current_user
from app.core.security import JWT_SECRET_KEY

router = APIRouter(prefix="/research", tags=["Research"])


@router.get("/cases")
def list_deidentified_cases(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    search: str | None = Query(default=None, max_length=100),
    status: str | None = Query(default=None, max_length=30),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_permission(current_user, "research:read")

    filters = []
    if search and search.strip():
        pattern = f"%{search.strip()}%"
        filters.append(or_(Case.body_location.ilike(pattern), Case.analysis_status.ilike(pattern)))
    if status:
        filters.append(Case.analysis_status == status)
    total = db.scalar(select(func.count()).select_from(Case).where(*filters)) or 0
    cases = db.scalars(
        select(Case)
        .options(selectinload(Case.images), selectinload(Case.analyses))
        .where(*filters)
        .order_by(Case.id.asc())
        .offset(skip)
        .limit(limit)
    ).unique().all()

    items = []
    for case in cases:
        latest = case.analyses[0] if case.analyses else None
        # Expose a stable, role-specific pseudonym rather than the internal case
        # primary key. Researchers cannot use this value to address case APIs.
        opaque_id = hmac.new(
            JWT_SECRET_KEY.encode("utf-8"),
            f"research-case:{case.id}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:16]
        items.append(
            {
                "research_case_id": opaque_id,
                "body_location": case.body_location,
                "analysis_status": case.analysis_status,
                "model_version": case.model_version,
                "image_count": len(case.images),
                "latest_analysis_status": latest.status if latest else None,
                "has_prediction": bool(latest and latest.prediction_label),
            }
        )

    return {"items": items, "total": total, "skip": skip, "limit": limit}
