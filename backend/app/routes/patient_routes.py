"""
DermAI - Patient Management Endpoints (Milestone 1 & 2)
Provides patient profile creation, ID generation, medical history,
and case association directly in MongoDB.
"""

from datetime import datetime, timezone
import logging
from typing import Any, Dict, List, Optional
from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel

from backend.app.auth import (
    ensure_approved_account,
    get_current_clinician_or_admin,
    get_current_user,
)
from backend.app.mongo_db import (
    generate_custom_id,
    get_mongo_db,
    log_audit_event,
    serialize_doc,
)

logger = logging.getLogger("dermai.routes.patients")
router = APIRouter(prefix="/api/patients", tags=["Patient Profiles & Demographics"])


class PatientCreateRequest(BaseModel):
    full_name: str
    age: Optional[int] = None
    sex: Optional[str] = "unknown"
    blood_group: Optional[str] = None
    allergies: Optional[List[str]] = None
    medical_history: Optional[str] = None
    notes: Optional[str] = None


@router.post("", status_code=status.HTTP_201_CREATED)
def create_patient_profile(
    req: PatientCreateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Creates a patient profile in MongoDB."""
    db = get_mongo_db()
    patient_id = generate_custom_id("patients", "PAT")
    now = datetime.now(timezone.utc)

    doc = {
        "patient_id": patient_id,
        "user_id": current_user["id"],
        "full_name": req.full_name.strip(),
        "age": req.age,
        "sex": req.sex or "unknown",
        "blood_group": req.blood_group,
        "allergies": req.allergies or [],
        "medical_history": req.medical_history or "",
        "notes": req.notes or "",
        "created_at": now,
        "updated_at": now,
    }

    db.patients.insert_one(doc)

    log_audit_event(
        action="PATIENT_CREATE",
        user_email=current_user["email"],
        role=current_user["role"],
        details=f"Created patient profile {patient_id} ({req.full_name})",
        status="SUCCESS",
    )

    return serialize_doc(doc)


@router.get("")
def list_patients(
    limit: int = Query(50, ge=1, le=200),
    search: Optional[str] = Query(None),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Lists patient profiles:
    Patients only see their own profile.
    Dermatologists, Researchers, ML Engineers, and Admins can browse all clinical profiles.
    """
    db = get_mongo_db()
    query: Dict[str, Any] = {}
    role = current_user.get("role")

    if role == "patient":
        query["user_id"] = current_user["id"]
    elif role == "dermatologist":
        assigned_cons = list(
            db.consultations.find(
                {"$or": [{"clinician_user_id": current_user["id"]}, {"clinician_user_id": None}]},
                {"patient_user_id": 1, "patient_id": 1},
            )
        )
        pat_uids = [c["patient_user_id"] for c in assigned_cons if c.get("patient_user_id")]
        pat_ids = [c["patient_id"] for c in assigned_cons if c.get("patient_id")]
        query["$or"] = [{"user_id": {"$in": pat_uids}}, {"patient_id": {"$in": pat_ids}}]
    elif role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to patient records.")

    if search:
        search_rgx = {"$regex": search.strip(), "$options": "i"}
        s_filter = [
            {"patient_id": search_rgx},
            {"full_name": search_rgx},
            {"notes": search_rgx},
        ]
        if "$or" in query:
            query = {"$and": [query, {"$or": s_filter}]}
        else:
            query["$or"] = s_filter

    cursor = db.patients.find(query).sort("created_at", -1).limit(limit)
    return [serialize_doc(p) for p in cursor]


@router.get("/{patient_id}")
def get_patient_detail(
    patient_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Retrieves full patient dossier and all associated clinical cases."""
    db = get_mongo_db()
    patient = db.patients.find_one({"$or": [{"patient_id": patient_id}, {"_id": ObjectId(patient_id) if len(patient_id) == 24 else None}]})
    if not patient:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Patient profile not found.")

    role = current_user.get("role")
    if role == "patient" and patient.get("user_id") != current_user["id"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this patient profile.")
    if role == "dermatologist":
        linked = db.consultations.find_one({
            "clinician_user_id": current_user["id"],
            "$or": [{"patient_user_id": patient.get("user_id")}, {"patient_id": patient.get("patient_id")}],
        })
        if not linked:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Patient is not assigned to your clinical queue.")
    elif role not in ("patient", "dermatologist", "admin"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to private patient dossier.")

    pid = patient.get("patient_id")
    cases = list(db.cases.find({"patient_id": pid}).sort("created_at", -1))

    p_serial = serialize_doc(patient)
    p_serial["cases"] = [serialize_doc(c) for c in cases]
    return p_serial

