from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.workflow_notification import WorkflowNotification


def add_workflow_notification(
    db: Session,
    *,
    recipient_id: int,
    case_id: int,
    event_type: str,
    source_key: str,
    analysis_id: int | None = None,
) -> WorkflowNotification:
    """Add one idempotent in-app informational event; delivery is never external."""
    existing = db.scalar(select(WorkflowNotification).where(
        WorkflowNotification.source_key == source_key
    ))
    if existing is not None:
        return existing
    notification = WorkflowNotification(
        recipient_id=recipient_id,
        case_id=case_id,
        analysis_id=analysis_id,
        event_type=event_type,
        status="informational",
        source_key=source_key,
    )
    db.add(notification)
    db.flush()
    return notification
