from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.case import Case
from app.models.notification import Notification
from app.models.workflow_notification import WorkflowNotification
from app.models.case import CaseAssignment
from app.models.user import User
from app.routers.auth import get_current_user
from app.schemas.notifications import NotificationResponse

router = APIRouter(prefix="/notifications", tags=["Notifications"])


def _display_fields(event_type: str, case_id: int, status: str) -> dict:
    messages = {
        "follow_up_created": ("Follow-up plan added", f"A follow-up plan was added to Case #{case_id}.", "information"),
        "follow_up_status_changed": ("Follow-up plan updated", f"A follow-up for Case #{case_id} was marked {status}.", "information"),
        "analysis_completed": ("Analysis saved", f"A research analysis is available for Case #{case_id}. It is not a diagnosis.", "information"),
        "poor_image_quality": ("Image quality needs review", f"Technical image-quality feedback is available for Case #{case_id}.", "priority"),
        "clinician_assigned": ("Case assigned", f"You have been assigned to Case #{case_id} for review.", "priority"),
        "case_assignment_recorded": ("Case assignment recorded", f"A clinician was assigned to Case #{case_id}.", "information"),
    }
    title, message, severity = messages.get(
        event_type, ("Case update", f"There is an update for Case #{case_id}.", "information")
    )
    return {"title": title, "message": message, "severity": severity}


def _authorized_case_filter(current_user: User):
    if current_user.role == "patient":
        return Case.patient_id == current_user.id
    if current_user.role == "clinician":
        assigned = select(CaseAssignment.case_id).where(
            CaseAssignment.clinician_id == current_user.id
        )
        return Case.id.in_(assigned)
    if current_user.role == "administrator":
        return True
    # Research and data-science accounts receive no identifying case events.
    return False


def _require_supported_role(user: User) -> None:
    if user.role not in {"patient", "clinician", "researcher", "data_scientist", "administrator"}:
        raise HTTPException(status_code=403, detail="Notifications are not available to this role.")


@router.get("", response_model=list[NotificationResponse])
def list_notifications(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_supported_role(current_user)
    case_access = _authorized_case_filter(current_user)
    follow_ups = db.scalars(
        select(Notification)
        .join(Case, Case.id == Notification.case_id)
        .where(
            Notification.recipient_id == current_user.id,
            case_access,
        )
        .order_by(Notification.created_at.desc(), Notification.id.desc())
    ).all()
    workflow_events = db.scalars(
        select(WorkflowNotification)
        .join(Case, Case.id == WorkflowNotification.case_id)
        .where(
            WorkflowNotification.recipient_id == current_user.id,
            case_access,
        )
    ).all()
    items = [
        {
            "id": f"follow-up:{item.id}", "case_id": item.case_id,
            "follow_up_id": item.follow_up_id, "event_type": item.event_type,
            "status": item.status, **_display_fields(item.event_type, item.case_id, item.status),
            "created_at": item.created_at, "read_at": item.read_at,
        }
        for item in follow_ups
    ] + [
        {
            "id": f"event:{item.id}", "case_id": item.case_id,
            "follow_up_id": None, "event_type": item.event_type,
            "status": item.status, **_display_fields(item.event_type, item.case_id, item.status),
            "created_at": item.created_at, "read_at": item.read_at,
        }
        for item in workflow_events
    ]
    items.sort(key=lambda item: (item["created_at"], item["id"]), reverse=True)
    return items[:100]


@router.patch("/{notification_id}/read", response_model=NotificationResponse)
def mark_notification_read(
    notification_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_supported_role(current_user)
    case_access = _authorized_case_filter(current_user)
    try:
        source, raw_id = notification_id.split(":", 1)
        db_id = int(raw_id)
    except (ValueError, AttributeError):
        raise HTTPException(status_code=404, detail="Notification not found.") from None

    model = Notification if source == "follow-up" else WorkflowNotification if source == "event" else None
    if model is None:
        raise HTTPException(status_code=404, detail="Notification not found.")
    notification = db.scalar(
        select(model)
        .join(Case, Case.id == model.case_id)
        .where(
            model.id == db_id,
            model.recipient_id == current_user.id,
            case_access,
        )
    )
    if notification is None:
        raise HTTPException(status_code=404, detail="Notification not found.")
    if notification.read_at is None:
        notification.read_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(notification)
    return {
        "id": notification_id,
        "case_id": notification.case_id,
        "follow_up_id": getattr(notification, "follow_up_id", None),
        "event_type": notification.event_type,
        "status": notification.status,
        **_display_fields(notification.event_type, notification.case_id, notification.status),
        "created_at": notification.created_at,
        "read_at": notification.read_at,
    }
