"""
DermAI - Administrator Management, Clinician Verification & Real MongoDB Telemetry
Provides system-level stats, analytics, patient/clinician governance, clinician credential review,
user suspension controls, monitoring feeds, and immutable audit logs.
"""

from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel

from backend.app.auth import VALID_ROLES, get_current_admin_user
from backend.app.ml.inference import get_inference_engine_status
from backend.app.mongo_db import (
    create_notification,
    get_mongo_db,
    log_audit_event,
    serialize_doc,
)

logger = logging.getLogger("dermai.routes.admin")
router = APIRouter(prefix="/api/admin", tags=["Administrator Dashboard & Governance"])

ACTIVE_WINDOW_MINUTES = 15


class RoleUpdateRequest(BaseModel):
    user_id: str
    new_role: str


class UserStatusUpdateRequest(BaseModel):
    user_id: str
    is_active: bool
    reason: Optional[str] = None


class ClinicianVerifyRequest(BaseModel):
    decision: str  # "approve" | "reject" | "suspend"
    reason: Optional[str] = None


@router.get("/stats")
def get_system_statistics(admin_user: Dict[str, Any] = Depends(get_current_admin_user)):
    """Computes complete real-time system metrics directly from MongoDB."""
    db = get_mongo_db()
    now = datetime.now(timezone.utc)
    active_cutoff = now - timedelta(minutes=ACTIVE_WINDOW_MINUTES)

    total_users = db.users.count_documents({})
    total_registered_patients = db.users.count_documents({"role": "patient"})
    total_registered_clinicians = db.users.count_documents({"role": "dermatologist"})
    total_researchers = db.users.count_documents({"role": "researcher"})
    total_ml_engineers = db.users.count_documents({"role": "ml_engineer"})
    verified_clinicians = db.users.count_documents({"role": "dermatologist", "verification_status": "approved", "is_active": True})
    pending_clinician_approvals = db.users.count_documents({"role": "dermatologist", "verification_status": {"$in": ["pending", None]}})
    pending_registrations = db.users.count_documents({
        "role": {"$in": ["dermatologist", "researcher", "ml_engineer"]},
        "verification_status": {"$in": ["pending", None]},
    })
    approved_accounts = db.users.count_documents({"verification_status": "approved"})
    rejected_accounts = db.users.count_documents({"verification_status": "rejected"})
    suspended_accounts = db.users.count_documents({"$or": [{"is_active": False}, {"verification_status": "suspended"}]})
    active_users = db.users.count_documents({"is_active": True, "last_active_at": {"$gte": active_cutoff}})

    login_agg = list(db.users.aggregate([{"$group": {"_id": None, "total": {"$sum": "$login_count"}}}]))
    total_logins = login_agg[0]["total"] if login_agg else 0

    total_cases = db.cases.count_documents({})
    total_patients = db.patients.count_documents({})
    total_images = db.images.count_documents({})

    completed_analyses = db.predictions.count_documents({"status": "completed"})
    pending_analyses = db.predictions.count_documents({"status": {"$in": ["pending", "model_weights_not_found"]}})
    failed_analyses = db.predictions.count_documents({"status": {"$in": ["failed", "inference_error", "quality_rejected"]}})
    quality_failures = db.image_quality.count_documents({"can_proceed_to_ai": False})

    total_consultations = db.consultations.count_documents({})
    pending_clinical_reviews = db.consultations.count_documents({"status": {"$in": ["pending_review", "in_review", "additional_images_requested"]}})
    completed_consultations = db.consultations.count_documents({"status": "completed"})
    total_notifications = db.notifications.count_documents({})
    audit_events_count = db.audit_logs.count_documents({})

    try:
        db.client.admin.command("ping")
        db_ok = True
    except Exception:
        db_ok = False
    engine_status = get_inference_engine_status()
    model_ok = engine_status.get("status") == "ready"
    health_label = "Operational" if (db_ok and model_ok) else ("Degraded (Model Pending)" if db_ok else "Unavailable")

    recent_users = []
    for u in db.users.find({}, {"hashed_password": 0}).sort("created_at", -1).limit(6):
        u_ser = serialize_doc(u)
        last_act = u.get("last_active_at")
        if last_act:
            if last_act.tzinfo is None:
                last_act = last_act.replace(tzinfo=timezone.utc)
            u_ser["is_online"] = bool(last_act >= active_cutoff)
        else:
            u_ser["is_online"] = False
        recent_users.append(u_ser)

    recent_activity = [
        serialize_doc(evt)
        for evt in db.audit_logs.find({}).sort("timestamp", -1).limit(8)
    ]

    return {
        "total_users": total_users,
        "total_registered_users": total_users,
        "total_registered_patients": total_registered_patients,
        "total_registered_clinicians": total_registered_clinicians,
        "total_researchers": total_researchers,
        "total_ml_engineers": total_ml_engineers,
        "verified_clinicians": verified_clinicians,
        "pending_clinician_approvals": pending_clinician_approvals,
        "pending_registrations": pending_registrations,
        "approved_accounts": approved_accounts,
        "rejected_accounts": rejected_accounts,
        "suspended_accounts": suspended_accounts,
        "active_model": engine_status.get("weights_filename") or "Unavailable",
        "active_users_now": active_users,
        "currently_active_users": active_users,
        "total_logins_all_time": total_logins,
        "total_login_events": total_logins,
        "total_patients": total_patients,
        "total_cases": total_cases,
        "total_images": total_images,
        "total_uploaded_images": total_images,
        "total_ai_analyses": completed_analyses,
        "total_completed_predictions": completed_analyses,
        "completed_analyses": completed_analyses,
        "pending_analyses": pending_analyses,
        "failed_analyses": failed_analyses,
        "quality_failures": quality_failures,
        "total_consultations": total_consultations,
        "pending_clinical_reviews": pending_clinical_reviews,
        "total_pending_consultations": pending_clinical_reviews,
        "completed_consultations": completed_consultations,
        "total_notifications": total_notifications,
        "audit_events_count": audit_events_count,
        "platform_health": health_label,
        "recent_users": recent_users,
        "recent_activity": recent_activity,
        "active_cutoff_minutes": ACTIVE_WINDOW_MINUTES,
        "timestamp": now.isoformat(),
    }


@router.get("/analytics")
def get_admin_analytics(admin_user: Dict[str, Any] = Depends(get_current_admin_user)):
    """Computes authentic registration, AI analysis, and consultation trend analytics from MongoDB."""
    db = get_mongo_db()
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=30)

    # Role distribution
    role_counts = [
        {"role": r["_id"] or "unknown", "count": r["count"]}
        for r in db.users.aggregate([
            {"$group": {"_id": "$role", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
        ])
    ]

    # Daily registration trends across all 4 registrable roles (real dates)
    reg_by_date: Dict[str, Dict[str, Any]] = {}
    for r in db.users.aggregate([
        {"$match": {"created_at": {"$gte": cutoff}}},
        {
            "$group": {
                "_id": {
                    "date": {"$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}},
                    "role": "$role",
                },
                "count": {"$sum": 1},
            }
        },
        {"$sort": {"_id.date": 1}},
    ]):
        dt = r["_id"]["date"]
        rl = r["_id"]["role"]
        entry = reg_by_date.setdefault(
            dt,
            {"date": dt, "patients": 0, "clinicians": 0, "researchers": 0, "ml_engineers": 0, "registrations": 0},
        )
        entry["registrations"] += r["count"]
        if rl == "patient":
            entry["patients"] += r["count"]
        elif rl == "dermatologist":
            entry["clinicians"] += r["count"]
        elif rl == "researcher":
            entry["researchers"] += r["count"]
        elif rl == "ml_engineer":
            entry["ml_engineers"] += r["count"]
    reg_trends = sorted(reg_by_date.values(), key=lambda x: x["date"])

    # AI prediction class distribution, disease category distribution, daily & monthly volume
    ai_trends = [
        {"date": r["_id"], "count": r["count"], "analyses": r["count"]}
        for r in db.predictions.aggregate([
            {"$match": {"created_at": {"$gte": cutoff}}},
            {"$group": {"_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}}, "count": {"$sum": 1}}},
            {"$sort": {"_id": 1}},
        ])
    ]

    monthly_analysis_trends = [
        {"month": r["_id"], "count": r["count"]}
        for r in db.predictions.aggregate([
            {"$match": {"status": "completed"}},
            {"$group": {"_id": {"$dateToString": {"format": "%Y-%m", "date": "$created_at"}}, "count": {"$sum": 1}}},
            {"$sort": {"_id": 1}},
        ])
    ]

    image_upload_trends = [
        {"date": r["_id"], "count": r["count"]}
        for r in db.images.aggregate([
            {"$match": {"uploaded_at": {"$gte": cutoff}}},
            {"$group": {"_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$uploaded_at"}}, "count": {"$sum": 1}}},
            {"$sort": {"_id": 1}},
        ])
    ]

    activity_trends = [
        {"date": r["_id"], "count": r["count"]}
        for r in db.audit_logs.aggregate([
            {"$match": {"timestamp": {"$gte": cutoff}}},
            {"$group": {"_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$timestamp"}}, "count": {"$sum": 1}}},
            {"$sort": {"_id": 1}},
        ])
    ]

    class_breakdown = [
        {"predicted_class": (r["_id"] or "unknown").upper(), "count": r["count"]}
        for r in db.predictions.aggregate([
            {"$match": {"status": "completed"}},
            {"$group": {"_id": "$predicted_class", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
        ])
    ]

    disease_category_distribution = [
        {"category": r["_id"] or "Unknown", "count": r["count"]}
        for r in db.predictions.aggregate([
            {"$match": {"status": "completed"}},
            {"$group": {"_id": "$category", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
        ])
    ]

    model_usage = [
        {"model_name": r["_id"] or "Unknown", "count": r["count"]}
        for r in db.predictions.aggregate([
            {"$group": {"_id": "$model_name", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
        ])
    ]

    # Consultation status breakdown + daily trends
    consultation_stats = [
        {"status": r["_id"] or "unknown", "count": r["count"]}
        for r in db.consultations.aggregate([
            {"$group": {"_id": "$status", "count": {"$sum": 1}}},
        ])
    ]
    consultation_trends = [
        {"date": r["_id"], "count": r["count"]}
        for r in db.consultations.aggregate([
            {"$match": {"created_at": {"$gte": cutoff}}},
            {"$group": {"_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}}, "count": {"$sum": 1}}},
            {"$sort": {"_id": 1}},
        ])
    ]

    # Clinician review activity
    clinician_activity = []
    for cl in db.users.find({"role": "dermatologist"}, {"hashed_password": 0}).limit(30):
        cid = str(cl["_id"])
        assigned = db.consultations.count_documents({"clinician_user_id": cid})
        completed = db.consultations.count_documents({"clinician_user_id": cid, "status": "completed"})
        name = cl.get("full_name") or cl.get("email") or "Clinician"
        clinician_activity.append({
            "clinician_id": cid,
            "name": name,
            "full_name": name,
            "verification_status": cl.get("verification_status") or "pending",
            "assigned_cases": assigned,
            "completed_reviews": completed,
        })

    return {
        "role_distribution": role_counts,
        "registration_trends": reg_trends,
        "ai_analysis_trends": ai_trends,
        "monthly_analysis_trends": monthly_analysis_trends,
        "image_upload_trends": image_upload_trends,
        "activity_trends": activity_trends,
        "ai_class_distribution": class_breakdown,
        "disease_category_distribution": disease_category_distribution,
        "model_usage": model_usage,
        "consultation_stats": consultation_stats,
        "consultation_trends": consultation_trends,
        "clinician_activity": clinician_activity,
    }


@router.get("/clinicians")
def list_clinicians(
    admin_user: Dict[str, Any] = Depends(get_current_admin_user),
):
    """Monitoring directory of all registered clinicians and consultation activity."""
    db = get_mongo_db()
    results = []
    for u in db.users.find({"role": "dermatologist"}, {"hashed_password": 0}).sort("created_at", -1):
        ser = serialize_doc(u)
        ser["assigned_consultations"] = db.consultations.count_documents({"clinician_user_id": ser["id"]})
        results.append(ser)
    return results


@router.get("/researchers")
def list_researchers(admin_user: Dict[str, Any] = Depends(get_current_admin_user)):
    """Monitoring directory of registered Medical Researchers."""
    db = get_mongo_db()
    return [
        serialize_doc(u)
        for u in db.users.find({"role": "researcher"}, {"hashed_password": 0}).sort("created_at", -1)
    ]


@router.get("/ml-engineers")
def list_ml_engineers(admin_user: Dict[str, Any] = Depends(get_current_admin_user)):
    """Monitoring directory of registered ML Engineers."""
    db = get_mongo_db()
    return [
        serialize_doc(u)
        for u in db.users.find({"role": "ml_engineer"}, {"hashed_password": 0}).sort("created_at", -1)
    ]


@router.get("/patients")
def list_admin_patients(
    search: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    admin_user: Dict[str, Any] = Depends(get_current_admin_user),
):
    """Lists registered patient accounts along with real case and analysis counts."""
    db = get_mongo_db()
    query: Dict[str, Any] = {"role": "patient"}
    if search:
        rgx = {"$regex": search.strip(), "$options": "i"}
        query["$or"] = [{"email": rgx}, {"full_name": rgx}, {"phone": rgx}]

    results = []
    for u in db.users.find(query, {"hashed_password": 0}).sort("created_at", -1).limit(limit):
        ser = serialize_doc(u)
        uid = ser["id"]
        ser["cases_count"] = db.cases.count_documents({"user_id": uid})
        ser["consultations_count"] = db.consultations.count_documents({"patient_user_id": uid})
        results.append(ser)
    return results


@router.get("/analyses")
def list_admin_analyses(
    limit: int = Query(50, ge=1, le=200),
    admin_user: Dict[str, Any] = Depends(get_current_admin_user),
):
    """Lists recent AI skin analyses metadata for system monitoring."""
    db = get_mongo_db()
    items = []
    for p in db.predictions.find({}).sort("created_at", -1).limit(limit):
        ser = serialize_doc(p)
        q = db.image_quality.find_one({"case_id": p.get("case_id")})
        if q:
            ser["overall_quality"] = q.get("overall_quality")
        items.append(ser)
    return items


@router.get("/consultations")
def list_admin_consultations(
    limit: int = Query(50, ge=1, le=200),
    admin_user: Dict[str, Any] = Depends(get_current_admin_user),
):
    """Admin consultation oversight (statuses and metadata only; private chat messages are excluded)."""
    db = get_mongo_db()
    user_cache: Dict[str, str] = {}
    for u in db.users.find({}, {"full_name": 1, "email": 1}):
        user_cache[str(u["_id"])] = u.get("full_name") or u.get("email") or "User"

    items = []
    for c in db.consultations.find({}, {"observations": 0, "recommendations": 0}).sort("updated_at", -1).limit(limit):
        ser = serialize_doc(c)
        ser["patient_name"] = user_cache.get(str(c.get("patient_user_id") or ""), "Patient")
        ser["clinician_name"] = (
            user_cache.get(str(c.get("clinician_user_id")), "Assigned Clinician")
            if c.get("clinician_user_id")
            else "Unassigned"
        )
        msg_total = db.messages.count_documents({"consultation_id": ser.get("consultation_id")})
        ser["messages_count"] = msg_total
        ser["message_count"] = msg_total
        items.append(ser)
    return items


@router.get("/cases")
def list_all_cases(
    limit: int = Query(50, ge=1, le=200),
    admin_user: Dict[str, Any] = Depends(get_current_admin_user),
):
    """Administrator endpoint to view all clinical cases across all patients."""
    db = get_mongo_db()
    cursor = db.cases.find({}).sort("created_at", -1).limit(limit)
    return [serialize_doc(c) for c in cursor]


@router.get("/users")
def list_system_users(
    limit: int = Query(100, ge=1, le=500),
    role: Optional[str] = Query(None),
    admin_user: Dict[str, Any] = Depends(get_current_admin_user),
):
    """Lists registered users from MongoDB with role, verification, and online indicators."""
    db = get_mongo_db()
    now = datetime.now(timezone.utc)
    active_cutoff = now - timedelta(minutes=ACTIVE_WINDOW_MINUTES)
    query = {}
    if role:
        query["role"] = role

    cursor = db.users.find(query, {"hashed_password": 0}).sort([("last_active_at", -1), ("created_at", -1)]).limit(limit)
    users = []
    for u in cursor:
        u_ser = serialize_doc(u)
        last_act = u.get("last_active_at")
        if last_act:
            if last_act.tzinfo is None:
                last_act = last_act.replace(tzinfo=timezone.utc)
            u_ser["is_online"] = bool(last_act >= active_cutoff)
        else:
            u_ser["is_online"] = False
        users.append(u_ser)
    return users


@router.post("/users/status")
def update_user_active_status(
    req: UserStatusUpdateRequest,
    admin_user: Dict[str, Any] = Depends(get_current_admin_user),
):
    """Activates or suspends a user account with persistent notification & audit log."""
    if len(req.user_id) != 24:
        raise HTTPException(status_code=400, detail="Invalid user ID format.")
    if req.user_id == admin_user["id"] and not req.is_active:
        raise HTTPException(status_code=400, detail="Administrators cannot suspend their own active account.")

    db = get_mongo_db()
    target = db.users.find_one({"_id": ObjectId(req.user_id)})
    if not target:
        raise HTTPException(status_code=404, detail="User account not found.")

    db.users.update_one({"_id": target["_id"]}, {"$set": {"is_active": bool(req.is_active)}})

    action = "ADMIN_ACTIVATE_USER" if req.is_active else "ADMIN_SUSPEND_USER"
    create_notification(
        recipient_user_id=str(target["_id"]),
        recipient_role=target.get("role", "patient"),
        category="account_status",
        title="Account Reactivated" if req.is_active else "Account Suspended",
        message=req.reason or ("Your account access was restored by an administrator." if req.is_active else "Your account was suspended by an administrator."),
    )
    log_audit_event(
        action=action,
        user_email=admin_user["email"],
        role="admin",
        details=f"{'Activated' if req.is_active else 'Suspended'} {target.get('email')}",
        status="SUCCESS",
    )
    updated = db.users.find_one({"_id": target["_id"]}, {"hashed_password": 0})
    return serialize_doc(updated)


@router.post("/update-role")
def update_user_role(
    req: RoleUpdateRequest,
    admin_user: Dict[str, Any] = Depends(get_current_admin_user),
):
    """Updates a user's role in MongoDB."""
    db = get_mongo_db()
    role_clean = req.new_role.lower().strip()
    if role_clean not in VALID_ROLES:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"Invalid role: {role_clean}")

    target_id = ObjectId(req.user_id) if len(req.user_id) == 24 else None
    if not target_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid user ID format.")

    if role_clean == "admin":
        existing_other_admin = db.users.count_documents({"role": "admin", "_id": {"$ne": target_id}})
        if existing_other_admin >= 1:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="DermAI enforces strictly one administrator account.",
            )

    updates: Dict[str, Any] = {"role": role_clean}
    if role_clean in ("dermatologist", "researcher", "ml_engineer"):
        updates["verification_status"] = "approved"
    db.users.update_one({"_id": target_id}, {"$set": updates})

    log_audit_event(
        action="ADMIN_UPDATE_ROLE",
        user_email=admin_user["email"],
        role=admin_user["role"],
        details=f"Updated user {req.user_id} role to {role_clean}",
        status="SUCCESS",
    )

    return {"status": "success", "message": f"User role updated to {role_clean}"}


@router.get("/audit-logs")
def get_audit_logs(
    limit: int = Query(50, ge=1, le=200),
    action: Optional[str] = Query(None),
    admin_user: Dict[str, Any] = Depends(get_current_admin_user),
):
    """Retrieves immutable audit logs from MongoDB."""
    db = get_mongo_db()
    query = {}
    if action:
        query["action"] = {"$regex": action.strip(), "$options": "i"}

    cursor = db.audit_logs.find(query).sort("timestamp", -1).limit(limit)
    return [serialize_doc(doc) for doc in cursor]


@router.get("/analyses/summary")
def get_admin_analyses_summary(admin_user: Dict[str, Any] = Depends(get_current_admin_user)):
    """Returns real MongoDB summary counts for AI analysis & image quality monitoring."""
    db = get_mongo_db()
    total_analyses = db.predictions.count_documents({})
    successful_analyses = db.predictions.count_documents({"status": "completed"})
    failed_analyses = db.predictions.count_documents(
        {"status": {"$in": ["failed", "inference_error", "quality_rejected", "model_weights_not_found"]}}
    )
    quality_failures = db.image_quality.count_documents({"can_proceed_to_ai": False})

    class_distribution = [
        {"predicted_class": (r["_id"] or "unknown").upper(), "count": r["count"]}
        for r in db.predictions.aggregate([
            {"$match": {"status": "completed"}},
            {"$group": {"_id": "$predicted_class", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
        ])
    ]
    model_usage = [
        {"model_name": r["_id"] or "Unknown", "count": r["count"]}
        for r in db.predictions.aggregate([
            {"$group": {"_id": "$model_name", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
        ])
    ]
    return {
        "total_analyses": total_analyses,
        "successful_analyses": successful_analyses,
        "failed_analyses": failed_analyses,
        "quality_failures": quality_failures,
        "class_distribution": class_distribution,
        "model_usage": model_usage,
    }


@router.get("/platform-health")
def get_admin_platform_health(admin_user: Dict[str, Any] = Depends(get_current_admin_user)):
    """Probes live backend, MongoDB latency, PyTorch model readiness, recent error count, and disk storage."""
    db = get_mongo_db()
    now = datetime.now(timezone.utc)

    # 1. MongoDB Ping & Latency
    db_connected = False
    db_latency_ms = None
    db_error = None
    collections_count = 0
    try:
        t0 = time.perf_counter()
        db.client.admin.command("ping")
        db_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        collections_count = len(db.list_collection_names())
        db_connected = True
    except Exception as exc:
        db_error = str(exc)

    # 2. Model & Inference Engine Status
    engine = get_inference_engine_status()

    # 3. API Error Counts from real audit logs (non-SUCCESS events in last 24h & total)
    cutoff_24h = now - timedelta(hours=24)
    total_errors = db.audit_logs.count_documents({"status": {"$ne": "SUCCESS"}}) if db_connected else 0
    recent_errors_24h = (
        db.audit_logs.count_documents({"status": {"$ne": "SUCCESS"}, "timestamp": {"$gte": cutoff_24h}})
        if db_connected
        else 0
    )

    # 4. Measurable Local Upload & Artifact Storage
    project_root = Path(__file__).resolve().parents[3]
    upload_dirs = {
        "original_uploads": project_root / "uploads",
        "backend_uploads": project_root / "backend" / "uploads",
        "models_dir": project_root / "models",
    }
    storage_stats = []
    for label, dpath in upload_dirs.items():
        if dpath.exists():
            files = [p for p in dpath.rglob("*") if p.is_file()]
            total_mb = round(sum(p.stat().st_size for p in files) / (1024 * 1024), 2)
            storage_stats.append({
                "label": label,
                "path": str(dpath.name),
                "exists": True,
                "file_count": len(files),
                "size_mb": total_mb,
            })
        else:
            storage_stats.append({
                "label": label,
                "path": str(dpath.name),
                "exists": False,
                "file_count": 0,
                "size_mb": 0.0,
            })

    return {
        "backend": {"status": "online", "service": "FastAPI"},
        "mongodb": {
            "connected": db_connected,
            "database_name": db.name if db_connected else None,
            "latency_ms": db_latency_ms,
            "collections_count": collections_count,
            "error": db_error,
        },
        "inference_engine": engine,
        "errors": {
            "total_logged_errors": total_errors,
            "errors_last_24h": recent_errors_24h,
        },
        "storage": storage_stats,
        "checked_at": now.isoformat(),
    }
