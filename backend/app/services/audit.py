from ..models import AuditLog, Notification

# Critical is available for explicitly justified escalation; an AI label alone must not trigger it.
ALERT_LEVELS = frozenset({"informational", "low", "medium", "high", "critical"})
FOLLOW_UP_LEVELS = {
    "informational": "Low",
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "critical": "Very High",
}
NOTIFICATION_CATEGORIES = frozenset({"general", "case", "analysis", "alert", "reminder", "report"})
DEFAULT_TITLES = {
    "general": "Update",
    "case": "Case update",
    "analysis": "Analysis update",
    "alert": "Health alert",
    "reminder": "Follow-up reminder",
    "report": "Report ready",
}


def audit(db, user_id, action, detail=""):
    db.add(AuditLog(user_id=user_id, action=action, detail=str(detail)[:500]))


def notify(db, user_id, level, message, due_at=None, *, title=None, category="general", case_id=None, analysis_id=None):
    if level not in ALERT_LEVELS:
        raise ValueError(f"Unsupported notification alert level: {level}")
    if category not in NOTIFICATION_CATEGORIES:
        raise ValueError(f"Unsupported notification category: {category}")
    db.add(Notification(
        user_id=user_id,
        level=level,
        title=(title or DEFAULT_TITLES[category])[:120],
        category=category,
        message=str(message)[:300],
        case_id=case_id,
        analysis_id=analysis_id,
        due_at=due_at,
    ))
