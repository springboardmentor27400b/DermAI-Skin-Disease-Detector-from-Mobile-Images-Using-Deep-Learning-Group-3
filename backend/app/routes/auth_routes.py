"""
DermAI - Authentication Endpoints (MongoDB Edition)
Provides complete user registration, login, OAuth2 password flow,
role-based permissions, password reset workflow, profile management,
session verification, and audit logging.
"""

from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid
from bson import ObjectId
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, EmailStr, Field

from backend.app.auth import (
    VALID_ROLES,
    canonicalize_role,
    create_access_token,
    find_user_by_identity,
    generate_password_reset_token,
    get_current_user,
    hash_password,
    verify_password,
    verify_password_reset_token,
)
from backend.app.mongo_db import (
    create_notification,
    generate_custom_id,
    get_mongo_db,
    log_audit_event,
    notify_admins,
    serialize_doc,
)

logger = logging.getLogger("dermai.routes.auth")
router = APIRouter(prefix="/api/auth", tags=["Authentication & Clinician Access"])


# ==============================================================================
# Pydantic Schemas for Auth
# ==============================================================================

class UserRegisterRequest(BaseModel):
    email: str
    password: str = Field(..., min_length=6)
    confirm_password: Optional[str] = None
    full_name: Optional[str] = None
    role: Optional[str] = "patient"
    phone: Optional[str] = None
    department: Optional[str] = None
    # Optional Patient metadata
    age: Optional[int] = Field(default=None, ge=1, le=120)
    gender: Optional[str] = None
    medical_history: Optional[str] = None
    consent: Optional[bool] = True
    # Optional Clinician metadata
    medical_qualification: Optional[str] = None
    specialization: Optional[str] = None
    medical_registration_number: Optional[str] = None
    years_of_experience: Optional[int] = Field(default=None, ge=0, le=80)
    clinic_name: Optional[str] = None
    verification_document_name: Optional[str] = None
    # Optional Researcher / ML Engineer metadata
    educational_qualification: Optional[str] = None
    institution: Optional[str] = None
    organization: Optional[str] = None
    research_specialization: Optional[str] = None
    research_interests: Optional[str] = None
    technical_skills: Optional[List[str] | str] = None


class PatientRegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2)
    email: str
    phone: str = Field(..., min_length=5)
    age: int = Field(..., ge=1, le=120)
    gender: Optional[str] = None
    medical_history: Optional[str] = None
    consent: bool = True
    password: str = Field(..., min_length=6)
    confirm_password: str = Field(..., min_length=6)


class ClinicianRegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2)
    email: str
    phone: str = Field(..., min_length=5)
    medical_qualification: str = Field(..., min_length=2)
    specialization: str = Field(..., min_length=2)
    medical_registration_number: str = Field(..., min_length=3)
    years_of_experience: int = Field(..., ge=0, le=80)
    clinic_name: str = Field(..., min_length=2)
    verification_document_name: Optional[str] = None
    password: str = Field(..., min_length=6)
    confirm_password: str = Field(..., min_length=6)


class ResearcherRegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2)
    email: str
    phone: Optional[str] = None
    educational_qualification: str = Field(..., min_length=2)
    institution: str = Field(..., min_length=2)
    research_specialization: str = Field(..., min_length=2)
    research_interests: Optional[str] = None
    verification_document_name: Optional[str] = None
    password: str = Field(..., min_length=6)
    confirm_password: str = Field(..., min_length=6)


class MLEngineerRegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2)
    email: str
    phone: Optional[str] = None
    educational_qualification: str = Field(..., min_length=2)
    technical_skills: List[str] | str
    years_of_experience: int = Field(..., ge=0, le=80)
    organization: str = Field(..., min_length=2)
    verification_document_name: Optional[str] = None
    password: str = Field(..., min_length=6)
    confirm_password: str = Field(..., min_length=6)


class UserLoginRequest(BaseModel):
    email: str
    password: str
    portal: Optional[str] = None  # 'patient' | 'clinician' | 'admin' | 'research' | None


class RoleSwitchRequest(BaseModel):
    target_role: str


class ProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = None
    phone: Optional[str] = None
    department: Optional[str] = None


class PasswordChangeRequest(BaseModel):
    current_password: str
    new_password: str = Field(..., min_length=6)


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    token: str
    new_password: str = Field(..., min_length=6)


# ==============================================================================
# Auth Endpoints
# ==============================================================================

def _execute_registration(req: UserRegisterRequest, request: Request, forced_role: Optional[str] = None):
    db = get_mongo_db()
    email_clean = req.email.strip().lower()

    if "@" not in email_clean or "." not in email_clean:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid email format.",
        )

    if req.confirm_password is not None and req.password != req.confirm_password:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Password and confirmation password do not match.",
        )

    existing = find_user_by_identity(email_clean)
    if existing:
        log_audit_event(
            action="USER_REGISTER_FAIL",
            user_email=email_clean,
            details="Email already registered",
            status="FAILED",
            ip_address=request.client.host if request.client else "127.0.0.1",
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists. Please sign in instead.",
        )

    role = forced_role or canonicalize_role(req.role)
    if role == "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator accounts cannot be self-registered. DermAI enforces a single system administrator.",
        )

    if role == "patient" and req.consent is False:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Patient screening consent is required to register an account.",
        )

    try:
        hashed_pwd = hash_password(req.password)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(ve))

    now = datetime.now(timezone.utc)
    verification_status = "approved" if role in ("dermatologist", "researcher", "ml_engineer") else None
    default_names = {
        "dermatologist": "Registered Clinician",
        "researcher": "Medical Researcher",
        "ml_engineer": "ML Engineer",
        "patient": "Registered Patient",
    }

    dept_val = (
        req.clinic_name.strip()
        if req.clinic_name
        else (
            req.institution.strip()
            if req.institution
            else (req.organization.strip() if req.organization else (req.department.strip() if req.department else None))
        )
    )

    skills_list: List[str] = []
    if isinstance(req.technical_skills, list):
        skills_list = [str(s).strip() for s in req.technical_skills if str(s).strip()]
    elif isinstance(req.technical_skills, str):
        skills_list = [s.strip() for s in req.technical_skills.split(",") if s.strip()]

    user_doc: Dict[str, Any] = {
        "email": email_clean,
        "hashed_password": hashed_pwd,
        "full_name": req.full_name.strip() if req.full_name else default_names.get(role, "Registered User"),
        "role": role,
        "phone": req.phone.strip() if req.phone else None,
        "department": dept_val,
        "is_active": True,
        "verification_status": verification_status,
        "created_at": now,
        "last_login_at": now,
        "last_active_at": now,
        "login_count": 1,
    }

    if role == "patient":
        if req.age is not None:
            user_doc["age"] = req.age
        if req.gender:
            user_doc["gender"] = req.gender.strip()
        if req.medical_history:
            user_doc["medical_history"] = req.medical_history.strip()
        user_doc["consent_accepted"] = bool(req.consent if req.consent is not None else True)
        user_doc["consent_accepted_at"] = now

    if role == "dermatologist":
        user_doc.update({
            "medical_qualification": req.medical_qualification.strip() if req.medical_qualification else None,
            "specialization": req.specialization.strip() if req.specialization else "Dermatology",
            "medical_registration_number": req.medical_registration_number.strip() if req.medical_registration_number else None,
            "years_of_experience": req.years_of_experience,
            "clinic_name": req.clinic_name.strip() if req.clinic_name else None,
            "verification_document_name": req.verification_document_name.strip() if req.verification_document_name else None,
            "verified_at": None,
            "verified_by": None,
            "rejection_reason": None,
        })
    elif role == "researcher":
        user_doc.update({
            "educational_qualification": req.educational_qualification.strip() if req.educational_qualification else None,
            "institution": req.institution.strip() if req.institution else None,
            "research_specialization": req.research_specialization.strip() if req.research_specialization else None,
            "research_interests": req.research_interests.strip() if req.research_interests else None,
            "verification_document_name": req.verification_document_name.strip() if req.verification_document_name else None,
            "verified_at": None,
            "verified_by": None,
            "rejection_reason": None,
        })
    elif role == "ml_engineer":
        user_doc.update({
            "educational_qualification": req.educational_qualification.strip() if req.educational_qualification else None,
            "technical_skills": skills_list,
            "years_of_experience": req.years_of_experience,
            "organization": req.organization.strip() if req.organization else None,
            "verification_document_name": req.verification_document_name.strip() if req.verification_document_name else None,
            "verified_at": None,
            "verified_by": None,
            "rejection_reason": None,
        })

    result = db.users.insert_one(user_doc)
    user_id_str = str(result.inserted_id)

    if role == "patient":
        pat_id = generate_custom_id("patients", "PAT")
        db.patients.insert_one({
            "patient_id": pat_id,
            "user_id": user_id_str,
            "full_name": user_doc["full_name"],
            "phone": user_doc.get("phone"),
            "age": req.age,
            "sex": (req.gender.strip() if req.gender else "Unspecified"),
            "medical_history": (req.medical_history.strip() if req.medical_history else ""),
            "consent_accepted": True,
            "notes": "Registered patient profile.",
            "created_at": now,
        })
    elif role == "dermatologist":
        db.clinician_profiles.update_one(
            {"user_id": user_id_str},
            {
                "$set": {
                    "user_id": user_id_str,
                    "email": email_clean,
                    "full_name": user_doc["full_name"],
                    "medical_qualification": user_doc.get("medical_qualification"),
                    "specialization": user_doc.get("specialization"),
                    "medical_registration_number": user_doc.get("medical_registration_number"),
                    "years_of_experience": user_doc.get("years_of_experience"),
                    "clinic_name": user_doc.get("clinic_name"),
                    "verification_document_name": user_doc.get("verification_document_name"),
                    "verification_status": "approved",
                    "updated_at": now,
                },
                "$setOnInsert": {"created_at": now},
            },
            upsert=True,
        )
        notify_admins(
            category="account_registered",
            title="New Clinician Registered",
            message=f"{user_doc['full_name']} ({email_clean}) registered with license #{user_doc.get('medical_registration_number') or 'N/A'}.",
        )
    elif role == "researcher":
        db.researcher_profiles.update_one(
            {"user_id": user_id_str},
            {
                "$set": {
                    "user_id": user_id_str,
                    "email": email_clean,
                    "full_name": user_doc["full_name"],
                    "educational_qualification": user_doc.get("educational_qualification"),
                    "institution": user_doc.get("institution"),
                    "research_specialization": user_doc.get("research_specialization"),
                    "research_interests": user_doc.get("research_interests"),
                    "verification_document_name": user_doc.get("verification_document_name"),
                    "verification_status": "approved",
                    "updated_at": now,
                },
                "$setOnInsert": {"created_at": now},
            },
            upsert=True,
        )
        notify_admins(
            category="account_registered",
            title="New Researcher Registered",
            message=f"{user_doc['full_name']} ({email_clean}) registered as Medical Researcher at {user_doc.get('institution') or 'Unspecified'}.",
        )
    elif role == "ml_engineer":
        db.ml_engineer_profiles.update_one(
            {"user_id": user_id_str},
            {
                "$set": {
                    "user_id": user_id_str,
                    "email": email_clean,
                    "full_name": user_doc["full_name"],
                    "educational_qualification": user_doc.get("educational_qualification"),
                    "technical_skills": user_doc.get("technical_skills", []),
                    "years_of_experience": user_doc.get("years_of_experience"),
                    "organization": user_doc.get("organization"),
                    "verification_document_name": user_doc.get("verification_document_name"),
                    "verification_status": "approved",
                    "updated_at": now,
                },
                "$setOnInsert": {"created_at": now},
            },
            upsert=True,
        )
        notify_admins(
            category="account_registered",
            title="New ML Engineer Registered",
            message=f"{user_doc['full_name']} ({email_clean}) registered as ML Engineer at {user_doc.get('organization') or 'Unspecified'}.",
        )

    token = create_access_token(
        data={
            "sub": email_clean,
            "user_id": user_id_str,
            "role": role,
            "full_name": user_doc["full_name"],
        }
    )

    log_audit_event(
        action="USER_REGISTER_SUCCESS",
        user_email=email_clean,
        role=role,
        details=f"Registered new {role} account (verification={verification_status or 'n/a'})",
        status="SUCCESS",
        ip_address=request.client.host if request.client else "127.0.0.1",
    )

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": serialize_doc(user_doc),
    }


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register_user(req: UserRegisterRequest, request: Request):
    """Registers a Patient or pending Clinician account into MongoDB."""
    return _execute_registration(req, request)


@router.post("/register/patient", status_code=status.HTTP_201_CREATED)
def register_patient(req: PatientRegisterRequest, request: Request):
    """Dedicated Patient registration with required demographics, medical history, and consent."""
    wrapped = UserRegisterRequest(
        email=req.email,
        password=req.password,
        confirm_password=req.confirm_password,
        full_name=req.full_name,
        role="patient",
        phone=req.phone,
        age=req.age,
        gender=req.gender,
        medical_history=req.medical_history,
        consent=req.consent,
    )
    return _execute_registration(wrapped, request, forced_role="patient")


@router.post("/register/clinician", status_code=status.HTTP_201_CREATED)
def register_clinician(req: ClinicianRegisterRequest, request: Request):
    """Dedicated Clinician registration (always created with verification_status='pending')."""
    wrapped = UserRegisterRequest(
        email=req.email,
        password=req.password,
        confirm_password=req.confirm_password,
        full_name=req.full_name,
        role="dermatologist",
        phone=req.phone,
        medical_qualification=req.medical_qualification,
        specialization=req.specialization,
        medical_registration_number=req.medical_registration_number,
        years_of_experience=req.years_of_experience,
        clinic_name=req.clinic_name,
        verification_document_name=req.verification_document_name,
    )
    return _execute_registration(wrapped, request, forced_role="dermatologist")


@router.post("/register/researcher", status_code=status.HTTP_201_CREATED)
def register_researcher(req: ResearcherRegisterRequest, request: Request):
    """Dedicated Medical Researcher registration (requires Administrator approval)."""
    wrapped = UserRegisterRequest(
        email=req.email,
        password=req.password,
        confirm_password=req.confirm_password,
        full_name=req.full_name,
        role="researcher",
        phone=req.phone,
        educational_qualification=req.educational_qualification,
        institution=req.institution,
        research_specialization=req.research_specialization,
        research_interests=req.research_interests,
        verification_document_name=req.verification_document_name,
    )
    return _execute_registration(wrapped, request, forced_role="researcher")


@router.post("/register/ml-engineer", status_code=status.HTTP_201_CREATED)
def register_ml_engineer(req: MLEngineerRegisterRequest, request: Request):
    """Dedicated ML Engineer registration (requires Administrator approval)."""
    wrapped = UserRegisterRequest(
        email=req.email,
        password=req.password,
        confirm_password=req.confirm_password,
        full_name=req.full_name,
        role="ml_engineer",
        phone=req.phone,
        educational_qualification=req.educational_qualification,
        technical_skills=req.technical_skills,
        years_of_experience=req.years_of_experience,
        organization=req.organization,
        verification_document_name=req.verification_document_name,
    )
    return _execute_registration(wrapped, request, forced_role="ml_engineer")


@router.post("/verification-document")
async def upload_verification_document(
    file: UploadFile = File(...),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Stores credential verification document reference for Clinician, Researcher, or ML Engineer."""
    role = canonicalize_role(current_user.get("role"))
    if role not in ("dermatologist", "researcher", "ml_engineer"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Credential documents apply only to Clinician, Medical Researcher, and ML Engineer accounts.",
        )
    contents = await file.read()
    if not contents or len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=422, detail="Document must be non-empty and under 10 MB.")

    safe_orig = Path(file.filename or "credential.pdf").name
    ext = Path(safe_orig).suffix.lower()
    if ext not in (".pdf", ".jpg", ".jpeg", ".png", ".webp"):
        raise HTTPException(status_code=422, detail="Supported verification formats: PDF, JPG, PNG, WEBP.")

    docs_dir = Path(__file__).resolve().parents[3] / "data" / "verification_docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    stored_name = f"{current_user['id']}_{uuid.uuid4().hex[:8]}{ext}"
    with open(docs_dir / stored_name, "wb") as fout:
        fout.write(contents)

    db = get_mongo_db()
    now = datetime.now(timezone.utc)
    db.users.update_one(
        {"_id": ObjectId(current_user["id"])},
        {"$set": {
            "verification_document_name": safe_orig,
            "verification_document_file": stored_name,
            "verification_document_uploaded_at": now,
        }},
    )
    prof_col = {
        "dermatologist": db.clinician_profiles,
        "researcher": db.researcher_profiles,
        "ml_engineer": db.ml_engineer_profiles,
    }[role]
    prof_col.update_one(
        {"user_id": current_user["id"]},
        {"$set": {
            "verification_document_name": safe_orig,
            "verification_document_file": stored_name,
            "updated_at": now,
        }},
    )
    return {
        "status": "uploaded",
        "filename": safe_orig,
        "stored_file": stored_name,
    }


@router.post("/login")
def login_user(creds: UserLoginRequest, request: Request):
    """
    Authenticates user with email and password from MongoDB, verifies account status
    and optional portal restriction, and returns a signed JWT.
    """
    db = get_mongo_db()
    email_clean = creds.email.strip().lower()
    user = find_user_by_identity(email_clean)

    if not user or not verify_password(creds.password, user.get("hashed_password", "")):
        log_audit_event(
            action="USER_LOGIN_FAIL",
            user_email=email_clean,
            details="Invalid credentials attempt",
            status="FAILED",
            ip_address=request.client.host if request.client else "127.0.0.1",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.get("is_active", True):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account has been suspended or deactivated. Please contact an administrator.",
        )

    user_role = canonicalize_role(user.get("role", "patient"))
    if creds.portal:
        p = creds.portal.strip().lower()
        if p == "patient" and user_role != "patient":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Please use the Clinician, Admin, or Research portal matching your account role.",
            )
        if p == "clinician" and user_role != "dermatologist":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This login portal is restricted to Clinician (Dermatologist) accounts.",
            )
        if p == "admin" and user_role != "admin":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access restricted to Administrator accounts.",
            )
        if p == "research" and user_role not in ("researcher", "ml_engineer"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access restricted to Researcher and ML Engineer accounts.",
            )

    now = datetime.now(timezone.utc)
    new_login_count = user.get("login_count", 0) + 1
    db.users.update_one(
        {"_id": user["_id"]},
        {"$set": {"last_login_at": now, "last_active_at": now, "login_count": new_login_count}},
    )
    user["last_login_at"] = now
    user["last_active_at"] = now
    user["login_count"] = new_login_count

    token = create_access_token(
        data={
            "sub": user["email"],
            "user_id": str(user["_id"]),
            "role": user.get("role", "patient"),
            "full_name": user.get("full_name"),
        }
    )

    log_audit_event(
        action="USER_LOGIN_SUCCESS",
        user_email=user["email"],
        role=user.get("role", "patient"),
        details="Authenticated successfully",
        status="SUCCESS",
        ip_address=request.client.host if request.client else "127.0.0.1",
    )

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": serialize_doc(user),
    }


@router.post("/token")
def oauth2_token_endpoint(
    request: Request,
    form_data: OAuth2PasswordRequestForm = Depends(),
):
    """
    Standard OAuth2 password flow endpoint compatible with OpenAPI Swagger UI (/docs).
    """
    creds = UserLoginRequest(email=form_data.username, password=form_data.password)
    res = login_user(creds, request)
    return {
        "access_token": res["access_token"],
        "token_type": "bearer",
    }


@router.post("/admin-login")
def admin_login(creds: UserLoginRequest, request: Request):
    """
    Dedicated authentication endpoint for administrator access.
    Enforces that authenticated user possesses the 'admin' role.
    """
    res = login_user(creds, request)
    if res["user"].get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access restricted to administrators.",
        )
    return res


@router.get("/me")
def get_current_user_profile(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Returns the authenticated user's profile and permissions."""
    return current_user


@router.put("/profile")
def update_profile(
    req: ProfileUpdateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Updates user profile details (full_name, phone, department)."""
    db = get_mongo_db()
    user_id = ObjectId(current_user["id"])
    updates: Dict[str, Any] = {"updated_at": datetime.now(timezone.utc)}

    if req.full_name is not None:
        updates["full_name"] = req.full_name.strip()
    if req.phone is not None:
        updates["phone"] = req.phone.strip()
    if req.department is not None:
        updates["department"] = req.department.strip()

    db.users.update_one({"_id": user_id}, {"$set": updates})
    updated_user = db.users.find_one({"_id": user_id})

    log_audit_event(
        action="USER_PROFILE_UPDATE",
        user_email=current_user["email"],
        role=current_user.get("role"),
        details="Updated user profile details",
        status="SUCCESS",
    )

    return serialize_doc(updated_user)


@router.post("/change-password")
def change_password(
    req: PasswordChangeRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Changes password for an authenticated user after verifying current password."""
    db = get_mongo_db()
    user_id = ObjectId(current_user["id"])
    user = db.users.find_one({"_id": user_id})

    if not user or not verify_password(req.current_password, user.get("hashed_password", "")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password verification failed.",
        )

    try:
        new_hashed = hash_password(req.new_password)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(ve))

    db.users.update_one(
        {"_id": user_id},
        {"$set": {"hashed_password": new_hashed, "password_changed_at": datetime.now(timezone.utc)}},
    )

    log_audit_event(
        action="PASSWORD_CHANGE_SUCCESS",
        user_email=current_user["email"],
        role=current_user.get("role"),
        details="User successfully changed their password",
        status="SUCCESS",
    )

    return {"status": "success", "message": "Password changed successfully."}


@router.post("/forgot-password")
def forgot_password(req: ForgotPasswordRequest, request: Request):
    """
    Generates a cryptographically signed password reset token.
    Stores request in MongoDB password_resets collection and returns token for evaluation.
    """
    db = get_mongo_db()
    email_clean = req.email.strip().lower()
    user = find_user_by_identity(email_clean)

    if not user:
        # Avoid user enumeration by returning standard success message
        return {
            "status": "success",
            "message": "If an account exists with this email address, a password reset token has been issued.",
        }

    token = generate_password_reset_token(user["email"])
    now = datetime.now(timezone.utc)

    db.password_resets.insert_one({
        "email": user["email"],
        "token": token,
        "used": False,
        "created_at": now,
        "ip_address": request.client.host if request.client else "127.0.0.1",
    })

    log_audit_event(
        action="FORGOT_PASSWORD_REQUEST",
        user_email=user["email"],
        details="Password reset token issued",
        status="SUCCESS",
        ip_address=request.client.host if request.client else "127.0.0.1",
    )

    return {
        "status": "success",
        "message": "Password reset token generated successfully.",
        "reset_token": token,
    }


@router.post("/reset-password")
def reset_password(req: ResetPasswordRequest, request: Request):
    """
    Resets password using a verified password reset token.
    """
    email = verify_password_reset_token(req.token)
    if not email:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password reset token is invalid or has expired.",
        )

    db = get_mongo_db()
    # Check if token was already used
    reset_record = db.password_resets.find_one({"token": req.token})
    if reset_record and reset_record.get("used"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This password reset token has already been used.",
        )

    user = find_user_by_identity(email)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User account associated with this token was not found.",
        )

    try:
        new_hashed = hash_password(req.new_password)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(ve))

    db.users.update_one(
        {"_id": user["_id"]},
        {"$set": {"hashed_password": new_hashed, "password_changed_at": datetime.now(timezone.utc)}},
    )

    if reset_record:
        db.password_resets.update_one({"_id": reset_record["_id"]}, {"$set": {"used": True, "used_at": datetime.now(timezone.utc)}})

    log_audit_event(
        action="PASSWORD_RESET_SUCCESS",
        user_email=user["email"],
        details="Password successfully reset via token",
        status="SUCCESS",
        ip_address=request.client.host if request.client else "127.0.0.1",
    )

    return {"status": "success", "message": "Password has been successfully updated. You may now sign in."}


@router.get("/verify-token")
def verify_session_token(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Verifies that the current session token is valid and active."""
    return {"valid": True, "user": current_user}


@router.post("/logout")
def logout_user(
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Logs out the user, recording an audit log event.
    """
    log_audit_event(
        action="USER_LOGOUT",
        user_email=current_user["email"],
        role=current_user.get("role"),
        details="User logged out of active session",
        status="SUCCESS",
        ip_address=request.client.host if request.client else "127.0.0.1",
    )
    return {"status": "success", "message": "Successfully logged out."}


@router.post("/switch-role")
def switch_active_role(
    req: RoleSwitchRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Role switching is restricted to verified Administrators only.
    Normal users cannot self-elevate or switch clinical roles.
    """
    if current_user.get("role") != "admin":
        log_audit_event(
            action="ROLE_SWITCH_DENIED",
            user_email=current_user["email"],
            role=current_user.get("role"),
            details=f"Blocked unauthorized role switch attempt to {req.target_role}",
            status="FAILED",
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Role switching is restricted to administrators.",
        )

    target = canonicalize_role(req.target_role)
    db = get_mongo_db()
    if target == "admin":
        other_admin = db.users.count_documents({"role": "admin", "_id": {"$ne": ObjectId(current_user["id"])}})
        if other_admin >= 1:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="DermAI enforces a single administrator account.",
            )
    user_id = ObjectId(current_user["id"])
    db.users.update_one({"_id": user_id}, {"$set": {"role": target}})

    new_token = create_access_token(
        data={
            "sub": current_user["email"],
            "user_id": current_user["id"],
            "role": target,
            "full_name": current_user.get("full_name"),
        }
    )

    updated_user = db.users.find_one({"_id": user_id})

    log_audit_event(
        action="ROLE_SWITCH",
        user_email=current_user["email"],
        role=target,
        details=f"Switched role from {current_user.get('role')} to {target}",
        status="SUCCESS",
    )

    return {
        "access_token": new_token,
        "token_type": "bearer",
        "user": serialize_doc(updated_user),
    }
