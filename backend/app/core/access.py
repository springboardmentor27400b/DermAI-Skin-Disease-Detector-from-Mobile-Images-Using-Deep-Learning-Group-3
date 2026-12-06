from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.audit import AuditLog
from app.models.case import Case, CaseAssignment
from app.models.user import User

ALLOWED_ROLES = {
    "patient",
    "clinician",
    "researcher",
    "data_scientist",
    "administrator",
}

ROLE_PERMISSIONS = {
    "patient": [
        "profile:read",
        "profile:update_own",
        "cases:create",
        "cases:read_own",
        "cases:update_own",
        "images:upload_own",
        "notes:own",
    ],
    "clinician": [
        "profile:read",
        "cases:read_assigned",
        "cases:review",
        "notes:clinical",
    ],
    "researcher": [
        "profile:read",
        "research:read",
    ],
    "data_scientist": [
        "profile:read",
        "models:evaluate",
        "datasets:read",
    ],
    "administrator": [
        "profile:read",
        "users:manage",
        "audit:read",
        "cases:assign",
    ],
}

IMAGE_SOURCES = {"upload", "camera"}
ANALYSIS_STATUSES = {"pending", "processing", "completed", "failed"}
NOTE_KINDS = {"personal", "clinical"}
GENDERS = {"female", "male", "other", "prefer_not_to_say"}


def has_permission(user: User, permission: str) -> bool:
    return permission in ROLE_PERMISSIONS.get(user.role, [])


def require_permission(user: User, permission: str) -> None:
    if not has_permission(user, permission):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this resource.",
        )


def clinician_assigned(db: Session, clinician_id: int, case_id: int) -> bool:
    assignment = db.scalar(
        select(CaseAssignment).where(
            CaseAssignment.case_id == case_id,
            CaseAssignment.clinician_id == clinician_id,
        )
    )
    return assignment is not None


def get_case_or_404(db: Session, case_id: int) -> Case:
    case = db.get(Case, case_id)
    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found.",
        )
    return case


def assert_can_view_case(db: Session, user: User, case: Case) -> None:
    # Patients can view only their own cases.
    if user.role == "patient" and case.patient_id == user.id:
        require_permission(user, "cases:read_own")
        return

    # Clinicians can view only cases assigned to them.
    if (
        user.role == "clinician"
        and clinician_assigned(db, user.id, case.id)
    ):
        require_permission(user, "cases:read_assigned")
        return

    # Administrators may open operational case records for assignment.
    # Clinical notes and patient profile data are stripped in serializers.
    if user.role == "administrator":
        require_permission(user, "cases:assign")
        return

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You are not authorized to access this case.",
    )


def assert_can_update_case(db: Session, user: User, case: Case) -> None:
    # Only the patient who owns the case can update patient-controlled fields.
    if user.role == "patient" and case.patient_id == user.id:
        require_permission(user, "cases:update_own")
        return

    # Clinicians should use the clinical notes workflow instead.
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You are not authorized to update this case.",
    )


def assert_can_add_image(db: Session, user: User, case: Case) -> None:
    # Only the owning patient can upload images to this case.
    if user.role == "patient" and case.patient_id == user.id:
        require_permission(user, "images:upload_own")
        return

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Only the patient who owns this case can add images.",
    )


def write_audit(
    db: Session,
    actor_id: int | None,
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    details: dict | None = None,
) -> None:
    db.add(
        AuditLog(
            actor_id=actor_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            details=details,
        )
    )
