"""
DermAI - Database-Backed Notifications Endpoints (MongoDB Edition)
Provides persistent per-user notifications for Patients, Clinicians, and Administrators
with category metadata, timestamps, unread counts, and mark-as-read operations.
"""

from datetime import datetime, timezone
import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.app.auth import get_current_user
from backend.app.mongo_db import get_mongo_db, serialize_doc

logger = logging.getLogger("dermai.routes.notifications")
router = APIRouter(prefix="/api/notifications", tags=["Notifications"])


@router.get("")
def list_user_notifications(
    limit: int = Query(50, ge=1, le=200),
    unread_only: bool = Query(False),
    category: Optional[str] = Query(None),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Lists notifications addressed to the authenticated user along with live unread count."""
    db = get_mongo_db()
    uid = current_user["id"]

    query: Dict[str, Any] = {"recipient_user_id": uid}
    if unread_only:
        query["is_read"] = False
    if category:
        query["category"] = category.strip()

    items = [
        serialize_doc(doc)
        for doc in db.notifications.find(query).sort("created_at", -1).limit(limit)
    ]
    unread_count = db.notifications.count_documents({"recipient_user_id": uid, "is_read": False})
    total_count = db.notifications.count_documents({"recipient_user_id": uid})

    return {
        "notifications": items,
        "unread_count": unread_count,
        "total_count": total_count,
    }


@router.post("/{notification_id}/read")
def mark_notification_read(
    notification_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Marks a single notification belonging to the current user as read."""
    db = get_mongo_db()
    notif = db.notifications.find_one({"notification_id": notification_id})
    if not notif:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Notification not found.")

    if notif.get("recipient_user_id") != current_user["id"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this notification.")

    now = datetime.now(timezone.utc)
    db.notifications.update_one(
        {"_id": notif["_id"]},
        {"$set": {"is_read": True, "read_at": now}},
    )
    updated = db.notifications.find_one({"_id": notif["_id"]})
    return serialize_doc(updated)


@router.post("/read-all")
def mark_all_notifications_read(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Marks all unread notifications for the authenticated user as read."""
    db = get_mongo_db()
    now = datetime.now(timezone.utc)
    res = db.notifications.update_many(
        {"recipient_user_id": current_user["id"], "is_read": False},
        {"$set": {"is_read": True, "read_at": now}},
    )
    return {"status": "success", "marked_count": res.modified_count}
