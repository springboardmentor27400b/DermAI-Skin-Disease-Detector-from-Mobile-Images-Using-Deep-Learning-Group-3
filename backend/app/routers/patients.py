import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.core.access import require_permission
from app.core.serializers import profile_to_response
from app.core.storage import PROFILES_DIR
from app.database import get_db
from app.models.patient import PatientProfile
from app.models.user import User
from app.routers.auth import get_current_user
from app.schemas.clinical import PatientProfileResponse, PatientProfileUpdate

router = APIRouter(prefix="/patients", tags=["Patients"])


@router.get("/me", response_model=PatientProfileResponse)
def read_own_profile(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.role != "patient":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only patient accounts have a personal clinical profile.",
        )

    profile = db.get(PatientProfile, current_user.id)
    if profile is None:
        profile = PatientProfile(user_id=current_user.id)
        db.add(profile)
        db.commit()
        db.refresh(profile)

    return profile_to_response(profile, current_user.id)


@router.patch("/me", response_model=PatientProfileResponse)
def update_own_profile(
    payload: PatientProfileUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_permission(current_user, "profile:update_own")
    if current_user.role != "patient":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only patient accounts can update this profile.",
        )

    profile = db.get(PatientProfile, current_user.id)
    if profile is None:
        profile = PatientProfile(user_id=current_user.id)
        db.add(profile)
        db.flush()

    data = payload.model_dump(exclude_unset=True)
    for field, value in data.items():
        setattr(profile, field, value)

    # Sync year_of_birth from date_of_birth if date_of_birth was supplied and year_of_birth was not explicitly provided
    if "date_of_birth" in data and data["date_of_birth"] is not None and "year_of_birth" not in data:
        profile.year_of_birth = data["date_of_birth"].year

    profile.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(profile)
    return profile_to_response(profile, current_user.id)


@router.post("/me/photo", response_model=PatientProfileResponse)
async def upload_patient_photo(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_permission(current_user, "profile:update_own")
    if current_user.role != "patient":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only patient accounts can update this profile.",
        )

    allowed_types = {"image/jpeg", "image/png", "image/webp"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image format. Supported formats: JPEG, PNG, WebP.",
        )

    contents = await file.read()
    if len(contents) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Profile photo exceeds 5MB size limit.",
        )
    if len(contents) < 50:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Profile photo file is empty or corrupted.",
        )

    ext = "jpg"
    if file.filename and "." in file.filename:
        guessed = file.filename.split(".")[-1].lower()
        if guessed in {"jpg", "jpeg", "png", "webp"}:
            ext = guessed

    filename = f"patient_{current_user.id}_{uuid.uuid4().hex[:8]}.{ext}"
    target_path = PROFILES_DIR / filename
    target_path.write_bytes(contents)

    profile = db.get(PatientProfile, current_user.id)
    if profile is None:
        profile = PatientProfile(user_id=current_user.id)
        db.add(profile)
        db.flush()

    if profile.profile_photo_url:
        old_name = profile.profile_photo_url.split("/")[-1]
        old_file = PROFILES_DIR / old_name
        if old_file.exists():
            try:
                old_file.unlink()
            except OSError:
                pass

    profile.profile_photo_url = f"/profile-photos/{filename}"
    profile.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(profile)
    return profile_to_response(profile, current_user.id)


@router.delete("/me/photo", response_model=PatientProfileResponse)
def delete_patient_photo(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_permission(current_user, "profile:update_own")
    if current_user.role != "patient":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only patient accounts can update this profile.",
        )

    profile = db.get(PatientProfile, current_user.id)
    if profile is None:
        profile = PatientProfile(user_id=current_user.id)
        db.add(profile)
        db.flush()

    if profile.profile_photo_url:
        old_name = profile.profile_photo_url.split("/")[-1]
        old_file = PROFILES_DIR / old_name
        if old_file.exists():
            try:
                old_file.unlink()
            except OSError:
                pass
        profile.profile_photo_url = None
        profile.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(profile)

    return profile_to_response(profile, current_user.id)
