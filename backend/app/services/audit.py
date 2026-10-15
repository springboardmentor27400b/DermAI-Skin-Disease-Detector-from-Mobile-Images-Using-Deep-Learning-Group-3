from ..models import AuditLog, Notification


def audit(db, user_id, action, detail=""):
    db.add(AuditLog(user_id=user_id, action=action, detail=str(detail)[:500]))


def notify(db, user_id, level, message):
    db.add(Notification(user_id=user_id, level=level, message=message))
