"""
DermAI - Clinical Consultations & Private Patient-Clinician Messaging (MongoDB Edition)
Enforces verified clinician access, case assignment isolation, consultation review updates,
follow-up tracking, and strict private 1-to-1 messaging membership.
"""

from datetime import datetime, timezone
import logging
import re
from typing import Any, Dict, List, Optional
from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from backend.app.auth import (
    canonicalize_role,
    get_current_user,
    get_current_verified_clinician,
)
from backend.app.mongo_db import (
    create_notification,
    generate_custom_id,
    get_mongo_db,
    log_audit_event,
    notify_admins,
    serialize_doc,
)

logger = logging.getLogger("dermai.routes.consultations")
router = APIRouter(prefix="/api/consultations", tags=["Clinical Consultations & Messaging"])


class ConsultationRequestPayload(BaseModel):
    case_id: str
    clinician_user_id: Optional[str] = None
    clinician_email: Optional[str] = None
    patient_notes: Optional[str] = None


class ClinicianReviewPayload(BaseModel):
    observations: str = Field(..., min_length=2)
    recommendations: Optional[str] = ""
    request_additional_images: bool = False
    in_person_recommended: bool = False
    follow_up_date: Optional[str] = None
    status: str = "completed"  # in_review | additional_images_requested | completed


class SendMessagePayload(BaseModel):
    body: str = Field(..., min_length=1, max_length=3000)


class ClinicianRespondPayload(BaseModel):
    decision: str  # "accept" | "decline"
    reason: Optional[str] = None


def _hydrate_consultation(db, doc: Dict[str, Any], viewer_id: str) -> Dict[str, Any]:
    con = serialize_doc(doc)
    cid = con.get("case_id")

    case_doc = db.cases.find_one({"case_id": cid})
    if case_doc:
        con["case"] = serialize_doc(case_doc)
        con["images"] = [serialize_doc(i) for i in db.images.find({"case_id": cid})]
        con["predictions"] = [serialize_doc(p) for p in db.predictions.find({"case_id": cid}).sort("created_at", -1)]
        con["image_quality"] = [serialize_doc(q) for q in db.image_quality.find({"case_id": cid})]

    # Clinician public info
    clin_id = con.get("clinician_user_id")
    if clin_id and len(str(clin_id)) == 24:
        clin = db.users.find_one({"_id": ObjectId(clin_id)}, {"hashed_password": 0})
        if clin:
            con["clinician_info"] = {
                "id": str(clin["_id"]),
                "full_name": clin.get("full_name"),
                "specialization": clin.get("specialization") or "Dermatology",
                "medical_qualification": clin.get("medical_qualification"),
                "clinic_name": clin.get("clinic_name"),
                "years_of_experience": clin.get("years_of_experience"),
            }

    # Patient public clinical info (permitted only to participants)
    pat_uid = con.get("patient_user_id")
    if pat_uid and len(str(pat_uid)) == 24:
        pat_user = db.users.find_one({"_id": ObjectId(pat_uid)}, {"hashed_password": 0})
        pat_prof = db.patients.find_one({"user_id": pat_uid})
        con["patient_info"] = {
            "id": pat_uid,
            "full_name": (pat_prof or {}).get("full_name") or (pat_user or {}).get("full_name") or "Patient",
            "patient_id": (pat_prof or {}).get("patient_id") or (case_doc or {}).get("patient_id"),
            "age": (case_doc or {}).get("patient_age") or (pat_prof or {}).get("age"),
            "sex": (case_doc or {}).get("patient_sex") or (pat_prof or {}).get("sex"),
        }

    con["unread_messages_count"] = db.messages.count_documents({
        "consultation_id": con.get("consultation_id"),
        "recipient_id": viewer_id,
        "is_read": False,
    })
    last_msg = db.messages.find_one(
        {"consultation_id": con.get("consultation_id")},
        sort=[("created_at", -1)],
    )
    if last_msg:
        con["latest_message"] = {
            "body": last_msg.get("body"),
            "sender_name": last_msg.get("sender_name"),
            "sender_role": last_msg.get("sender_role"),
            "created_at": serialize_doc(last_msg).get("created_at"),
        }
    else:
        con["latest_message"] = None
    return con


@router.get("/clinicians")
def list_verified_clinicians(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Returns active registered clinicians available for patient communication."""
    db = get_mongo_db()
    cursor = db.users.find(
        {"role": "dermatologist", "is_active": True},
        {
            "email": 1,
            "full_name": 1,
            "specialization": 1,
            "medical_qualification": 1,
            "years_of_experience": 1,
            "clinic_name": 1,
        },
    ).sort("full_name", 1)

    clinicians = []
    for c in cursor:
        clinicians.append({
            "id": str(c["_id"]),
            "email": c.get("email"),
            "full_name": c.get("full_name"),
            "specialization": c.get("specialization") or "Dermatology",
            "medical_qualification": c.get("medical_qualification"),
            "years_of_experience": c.get("years_of_experience"),
            "clinic_name": c.get("clinic_name"),
        })
    return clinicians


@router.post("/request", status_code=status.HTTP_201_CREATED)
def request_clinical_review(
    req: ConsultationRequestPayload,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Patient requests an AI-assisted case review from a verified clinician."""
    role = canonicalize_role(current_user.get("role"))
    if role != "patient":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only patients may initiate clinical review requests.")

    db = get_mongo_db()
    case = db.cases.find_one({"case_id": req.case_id})
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Clinical case not found.")
    if case.get("user_id") != current_user["id"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to request review for this case.")

    # Check if an active consultation already exists for this case
    existing = db.consultations.find_one({
        "case_id": req.case_id,
        "status": {"$in": ["pending_review", "in_review", "additional_images_requested"]},
    })
    if existing:
        return _hydrate_consultation(db, existing, current_user["id"])

    # Resolve verified clinician (chosen by email, ID, or least-loaded verified clinician)
    assigned_clinician = None
    if req.clinician_email and req.clinician_email.strip():
        clean_clin_email = req.clinician_email.strip().lower()
        cand = db.users.find_one({"email": {"$regex": f"^{re.escape(clean_clin_email)}$", "$options": "i"}})
        if not cand:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No clinician account found matching '{req.clinician_email.strip()}'.",
            )
        if canonicalize_role(cand.get("role")) != "dermatologist":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The specified email address does not belong to a Clinician account.",
            )
        if not cand.get("is_active", True):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This clinician account is currently inactive and cannot accept consultations.",
            )
        assigned_clinician = cand
    elif req.clinician_user_id and len(req.clinician_user_id) == 24:
        assigned_clinician = db.users.find_one({
            "_id": ObjectId(req.clinician_user_id),
            "role": "dermatologist",
            "is_active": True,
        })
        if not assigned_clinician:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Selected clinician is not active or found.")
    else:
        verified_list = list(db.users.find({
            "role": "dermatologist",
            "is_active": True,
        }))
        if verified_list:
            # Deterministic least-loaded verified clinician assignment
            def _load(doc):
                return db.consultations.count_documents({
                    "clinician_user_id": str(doc["_id"]),
                    "status": {"$ne": "completed"},
                })
            assigned_clinician = min(verified_list, key=_load)

    clinician_id_str = str(assigned_clinician["_id"]) if assigned_clinician else None
    now = datetime.now(timezone.utc)
    con_id = generate_custom_id("consultations", "CON")

    con_doc = {
        "consultation_id": con_id,
        "case_id": req.case_id,
        "patient_user_id": current_user["id"],
        "patient_id": case.get("patient_id"),
        "clinician_user_id": clinician_id_str,
        "status": "pending_review",
        "patient_notes": (req.patient_notes or "").strip(),
        "observations": "",
        "recommendations": "",
        "request_additional_images": False,
        "in_person_recommended": False,
        "follow_up_date": None,
        "reviewed_at": None,
        "created_at": now,
        "updated_at": now,
    }
    db.consultations.insert_one(con_doc)
    db.cases.update_one(
        {"_id": case["_id"]},
        {
            "$set": {
                "consultation_status": "pending_review",
                "assigned_clinician_id": clinician_id_str,
                "updated_at": now,
            }
        },
    )

    # Persistent notifications
    create_notification(
        recipient_user_id=current_user["id"],
        recipient_role="patient",
        category="review_requested",
        title=f"Clinical Review Requested ({req.case_id})",
        message=(
            f"Assigned to {assigned_clinician.get('full_name')} for evaluation."
            if assigned_clinician
            else "Review queued; awaiting verified clinician assignment."
        ),
        related_case_id=req.case_id,
        related_consultation_id=con_id,
    )

    if clinician_id_str:
        create_notification(
            recipient_user_id=clinician_id_str,
            recipient_role="dermatologist",
            category="new_review_request",
            title=f"New Patient Review Request ({req.case_id})",
            message=f"{current_user.get('full_name') or 'A patient'} requested clinical review for case {req.case_id}.",
            related_case_id=req.case_id,
            related_consultation_id=con_id,
        )
    else:
        notify_admins(
            category="platform_event",
            title="Unassigned Clinical Review Request",
            message=f"Case {req.case_id} awaits an approved clinician assignment.",
            related_case_id=req.case_id,
        )

    log_audit_event(
        action="CONSULTATION_REQUESTED",
        user_email=current_user["email"],
        role="patient",
        details=f"Requested clinical review {con_id} for case {req.case_id}",
        status="SUCCESS",
    )

    return _hydrate_consultation(db, con_doc, current_user["id"])


@router.post("/connect-by-email", status_code=status.HTTP_201_CREATED)
def connect_clinician_by_email(
    req: ConsultationRequestPayload,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Connects a patient case with an approved clinician using the clinician's email address."""
    if not req.clinician_email or not req.clinician_email.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Clinician email address is required.",
        )
    return request_clinical_review(req, current_user)


@router.get("")
def list_consultations(
    status_filter: Optional[str] = Query(None),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Lists consultations strictly scoped to caller's role & identity:
    - Patient: own consultations only.
    - Verified Clinician: consultations assigned to this clinician (and unassigned open requests).
    - Researcher / ML Engineer: 403 Forbidden (private clinical workflows).
    """
    db = get_mongo_db()
    role = canonicalize_role(current_user.get("role"))

    if role == "patient":
        query: Dict[str, Any] = {"patient_user_id": current_user["id"]}
    elif role == "dermatologist":
        query = {
            "$or": [
                {"clinician_user_id": current_user["id"]},
                {"clinician_user_id": None},
            ]
        }
    elif role == "admin":
        query = {}
    else:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to clinical consultations.")

    if status_filter:
        query["status"] = status_filter.strip()

    cursor = db.consultations.find(query).sort("updated_at", -1).limit(100)
    return [_hydrate_consultation(db, doc, current_user["id"]) for doc in cursor]


@router.get("/{consultation_id}")
def get_consultation_detail(
    consultation_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Retrieves full consultation detail strictly for authorized participants."""
    db = get_mongo_db()
    con = db.consultations.find_one({"consultation_id": consultation_id})
    if not con:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Consultation not found.")

    role = canonicalize_role(current_user.get("role"))
    uid = current_user["id"]

    if role == "patient" and con.get("patient_user_id") != uid:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this consultation.")
    elif role == "dermatologist":
        if con.get("clinician_user_id") not in (uid, None):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Case is assigned to another clinician.")
    elif role not in ("patient", "dermatologist"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only case patient or assigned clinician may open consultation dossier.")

    return _hydrate_consultation(db, con, uid)


@router.post("/{consultation_id}/respond")
def respond_to_consultation_request(
    consultation_id: str,
    req: ClinicianRespondPayload,
    clinician_user: Dict[str, Any] = Depends(get_current_verified_clinician),
):
    """Verified clinician accepts or declines a pending clinical review request with optional reason."""
    decision = req.decision.strip().lower()
    if decision not in ("accept", "decline"):
        raise HTTPException(status_code=422, detail="Decision must be 'accept' or 'decline'.")

    db = get_mongo_db()
    con = db.consultations.find_one({"consultation_id": consultation_id})
    if not con:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Consultation not found.")

    cid_owner = con.get("clinician_user_id")
    if cid_owner is not None and cid_owner != clinician_user["id"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Consultation is assigned to another clinician.")

    now = datetime.now(timezone.utc)
    if decision == "accept":
        updates: Dict[str, Any] = {
            "clinician_user_id": clinician_user["id"],
            "status": "in_review",
            "decline_reason": None,
            "updated_at": now,
        }
        case_status = "in_review"
        notif_title = f"Clinician Accepted Review ({con['case_id']})"
        notif_msg = f"{clinician_user.get('full_name') or 'A verified dermatologist'} accepted your clinical review request."
        audit_act = "CLINICIAN_ACCEPTED_REVIEW"
    else:
        clean_reason = (req.reason or "").strip()
        if not clean_reason:
            raise HTTPException(status_code=422, detail="Please provide a brief reason when declining a review request.")
        updates = {
            "clinician_user_id": None,
            "status": "declined",
            "decline_reason": clean_reason,
            "updated_at": now,
        }
        case_status = "declined"
        notif_title = f"Clinical Review Update ({con['case_id']})"
        notif_msg = f"Clinician declined review ({clean_reason}). You may re-request another verified dermatologist."
        audit_act = "CLINICIAN_DECLINED_REVIEW"

    db.consultations.update_one({"_id": con["_id"]}, {"$set": updates})
    db.cases.update_one(
        {"case_id": con["case_id"]},
        {
            "$set": {
                "consultation_status": case_status,
                "assigned_clinician_id": updates["clinician_user_id"],
                "updated_at": now,
            }
        },
    )

    patient_uid = con.get("patient_user_id")
    if patient_uid:
        create_notification(
            recipient_user_id=patient_uid,
            recipient_role="patient",
            category="consultation",
            title=notif_title,
            message=notif_msg,
            related_case_id=con["case_id"],
            related_consultation_id=consultation_id,
            link_tab="consultations",
            action_label="Open Review",
        )

    log_audit_event(
        action=audit_act,
        user_email=clinician_user["email"],
        role="dermatologist",
        details=f"{decision.upper()} consultation {consultation_id} for case {con['case_id']}",
        status="SUCCESS",
    )

    updated = db.consultations.find_one({"_id": con["_id"]})
    return _hydrate_consultation(db, updated, clinician_user["id"])


@router.post("/{consultation_id}/review")
def submit_clinician_review(
    consultation_id: str,
    req: ClinicianReviewPayload,
    clinician_user: Dict[str, Any] = Depends(get_current_verified_clinician),
):
    """Verified clinician adds clinical observations, recommendations, follow-up, or marks completed."""
    db = get_mongo_db()
    con = db.consultations.find_one({"consultation_id": consultation_id})
    if not con:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Consultation not found.")

    cid_owner = con.get("clinician_user_id")
    if cid_owner is not None and cid_owner != clinician_user["id"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Consultation is assigned to another clinician.")

    valid_statuses = {"in_review", "additional_images_requested", "completed"}
    next_status = req.status.strip()
    if next_status not in valid_statuses:
        raise HTTPException(status_code=422, detail=f"Invalid review status. Allowed: {sorted(valid_statuses)}")

    now = datetime.now(timezone.utc)
    updates = {
        "clinician_user_id": clinician_user["id"],
        "observations": req.observations.strip(),
        "recommendations": (req.recommendations or "").strip(),
        "request_additional_images": bool(req.request_additional_images),
        "in_person_recommended": bool(req.in_person_recommended),
        "follow_up_date": req.follow_up_date.strip() if req.follow_up_date else None,
        "status": next_status,
        "reviewed_at": now if next_status == "completed" else con.get("reviewed_at"),
        "updated_at": now,
    }
    db.consultations.update_one({"_id": con["_id"]}, {"$set": updates})
    db.cases.update_one(
        {"case_id": con["case_id"]},
        {"$set": {"consultation_status": next_status, "assigned_clinician_id": clinician_user["id"], "updated_at": now}},
    )

    # Notify patient
    patient_uid = con.get("patient_user_id")
    if patient_uid:
        create_notification(
            recipient_user_id=patient_uid,
            recipient_role="patient",
            category="clinician_response",
            title=f"Clinician Review Updated ({con['case_id']})",
            message=(
                f"{clinician_user.get('full_name') or 'Your clinician'} added clinical observations"
                + (" and requested additional images." if req.request_additional_images else ".")
            ),
            related_case_id=con["case_id"],
            related_consultation_id=consultation_id,
        )
        if req.follow_up_date:
            create_notification(
                recipient_user_id=patient_uid,
                recipient_role="patient",
                category="follow_up_reminder",
                title=f"Follow-Up Scheduled ({con['case_id']})",
                message=f"Follow-up target date noted: {req.follow_up_date}.",
                related_case_id=con["case_id"],
                related_consultation_id=consultation_id,
            )

    log_audit_event(
        action="CLINICIAN_CASE_REVIEW",
        user_email=clinician_user["email"],
        role="dermatologist",
        details=f"Clinician submitted review for {consultation_id} (status={next_status})",
        status="SUCCESS",
    )

    updated = db.consultations.find_one({"_id": con["_id"]})
    return _hydrate_consultation(db, updated, clinician_user["id"])


def _verify_conversation_participant(db, consultation_id: str, current_user: Dict[str, Any]) -> Dict[str, Any]:
    con = db.consultations.find_one({"consultation_id": consultation_id})
    if not con:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Consultation conversation not found.")

    role = canonicalize_role(current_user.get("role"))
    uid = current_user["id"]

    if role == "patient" and con.get("patient_user_id") == uid:
        return con
    if role == "dermatologist":
        if con.get("clinician_user_id") == uid:
            return con

    # Admins intentionally do NOT have unrestricted access to private 1-to-1 clinical chat messages
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this private conversation.")


@router.get("/{consultation_id}/messages")
def get_consultation_messages(
    consultation_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Returns chronological messages for a verified patient-clinician consultation and marks incoming read."""
    db = get_mongo_db()
    con = _verify_conversation_participant(db, consultation_id, current_user)

    uid = current_user["id"]
    now = datetime.now(timezone.utc)
    db.messages.update_many(
        {"consultation_id": consultation_id, "recipient_id": uid, "is_read": False},
        {"$set": {"is_read": True, "read_at": now}},
    )

    msgs = [
        serialize_doc(m)
        for m in db.messages.find({"consultation_id": consultation_id}).sort("created_at", 1)
    ]
    return {"consultation_id": consultation_id, "case_id": con.get("case_id"), "messages": msgs}


@router.post("/{consultation_id}/messages", status_code=status.HTTP_201_CREATED)
def send_consultation_message(
    consultation_id: str,
    req: SendMessagePayload,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Sends a private 1-to-1 message between patient and assigned verified clinician."""
    db = get_mongo_db()
    con = _verify_conversation_participant(db, consultation_id, current_user)

    uid = current_user["id"]
    sender_role = canonicalize_role(current_user.get("role"))
    recipient_id = con.get("clinician_user_id") if sender_role == "patient" else con.get("patient_user_id")
    recipient_role = "dermatologist" if sender_role == "patient" else "patient"

    if not recipient_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No verified clinician assigned to this consultation yet.")

    now = datetime.now(timezone.utc)
    msg_id = generate_custom_id("messages", "MSG")
    msg_doc = {
        "message_id": msg_id,
        "consultation_id": consultation_id,
        "case_id": con.get("case_id"),
        "sender_id": uid,
        "sender_name": current_user.get("full_name") or current_user.get("email"),
        "sender_role": sender_role,
        "recipient_id": recipient_id,
        "body": req.body.strip(),
        "is_read": False,
        "created_at": now,
    }
    db.messages.insert_one(msg_doc)
    db.consultations.update_one({"_id": con["_id"]}, {"$set": {"updated_at": now}})

    create_notification(
        recipient_user_id=recipient_id,
        recipient_role=recipient_role,
        category="new_message",
        title=f"New Message ({con.get('case_id')})",
        message=f"{msg_doc['sender_name']}: {req.body.strip()[:90]}",
        related_case_id=con.get("case_id"),
        related_consultation_id=consultation_id,
    )

    return serialize_doc(msg_doc)
