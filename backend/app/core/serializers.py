from datetime import date
from sqlalchemy.orm import Session

from app.models.analysis import AnalysisRecord
from app.models.case import Case, CaseNote
from app.models.patient import PatientProfile
from app.models.user import User
from app.models.follow_up import CaseFollowUp
from app.core.media import sign_asset_references
from app.core import storage
from pathlib import Path
from app.schemas.clinical import (
    AnalysisRecordResponse,
    CaseDetailResponse,
    CaseFollowUpResponse,
    CaseImageResponse,
    CaseNoteResponse,
    CaseSummaryResponse,
    PatientProfileResponse,
)


def profile_to_response(
    profile: PatientProfile | None,
    media_user_id: int | None = None,
) -> PatientProfileResponse | None:
    if profile is None:
        return None

    today = date.today()
    age = None
    if profile.date_of_birth:
        age = today.year - profile.date_of_birth.year - (
            (today.month, today.day) < (profile.date_of_birth.month, profile.date_of_birth.day)
        )
    elif profile.year_of_birth:
        age = today.year - profile.year_of_birth

    user_name = profile.user.full_name if profile.user else None
    user_email = profile.user.email if profile.user else None

    return PatientProfileResponse(
        patient_id=profile.user_id,
        full_name=user_name,
        email=user_email,
        year_of_birth=profile.year_of_birth,
        date_of_birth=profile.date_of_birth,
        age=age,
        phone_number=profile.phone_number,
        gender=profile.gender,
        medical_history=profile.medical_history,
        known_allergies=profile.known_allergies,
        profile_photo_url=sign_asset_references(
            profile.profile_photo_url,
            media_user_id if media_user_id is not None else profile.user_id,
        ) if profile.profile_photo_url else None,
    )


def analysis_to_response(
    record: AnalysisRecord,
    media_user_id: int | None = None,
) -> AnalysisRecordResponse:
    response = AnalysisRecordResponse.model_validate(record)
    if media_user_id is None:
        return response
    payload = sign_asset_references(response.model_dump(), media_user_id)
    return AnalysisRecordResponse.model_validate(payload)


def _latest_image(case: Case):
    images = list(case.images or [])
    if not images:
        return None
    return max(images, key=lambda image: image.created_at or image.id)


def case_summary(
    case: Case,
    include_patient_id: bool = True,
    include_image_url: bool = True,
    media_user_id: int | None = None,
) -> CaseSummaryResponse:
    latest = _latest_image(case)
    quality_status = None
    if latest and isinstance(latest.quality_assessment, dict):
        quality_status = latest.quality_assessment.get("status")
    latest_prediction = None
    if latest and include_image_url:
        matching_analyses = [
            record for record in case.analyses
            if record.image_id == latest.id and record.prediction_payload
        ]
        if matching_analyses:
            newest = max(matching_analyses, key=lambda record: record.created_at or record.id)
            payload = newest.prediction_payload
            latest_prediction = {
                "predicted_class": newest.prediction_label,
                "score": newest.prediction_confidence,
                "model_version": newest.model_version,
                "created_at": newest.created_at.isoformat() if newest.created_at else None,
                "top_predictions": payload.get("top_predictions", [])[:1],
            }

    return CaseSummaryResponse(
        id=case.id,
        patient_id=case.patient_id if include_patient_id else None,
        body_location=case.body_location,
        image_source=case.image_source,
        analysis_status=case.analysis_status,
        model_version=case.model_version,
        image_count=len(case.images),
        latest_image_url=(
            sign_asset_references(latest.processed_image_url, media_user_id)
            if include_image_url and latest and media_user_id is not None
            else latest.processed_image_url
            if include_image_url and latest
            else None
        ),
        latest_image_id=latest.id if include_image_url and latest else None,
        latest_prediction=latest_prediction,
        latest_quality_status=quality_status if include_image_url else None,
        created_at=case.created_at,
        updated_at=case.updated_at,
    )


def case_detail(db: Session, user: User, case: Case) -> CaseDetailResponse:
    clinical_access = user.role in {"patient", "clinician"}
    admin_ops = user.role == "administrator"

    notes: list[CaseNote] = []
    profile = None
    patient_notes = None
    patient_id = case.patient_id
    images = list(case.images)
    analyses = list(case.analyses)
    follow_ups: list[CaseFollowUp] = []

    if clinical_access:
        notes = list(case.notes)
        notes.sort(key=lambda note: (note.created_at, note.id))
        follow_ups = list(case.follow_ups)
        patient_notes = case.patient_notes
        if case.patient is not None:
            profile = profile_to_response(case.patient.patient_profile, user.id)
    elif admin_ops:
        # Assignment workflow only: no notes, profile, images or analyses.
        patient_notes = None
        profile = None
        images = []
        analyses = []
        notes = []
        follow_ups = []

    return CaseDetailResponse(
        id=case.id,
        patient_id=patient_id,
        body_location=case.body_location,
        image_source=case.image_source,
        analysis_status=case.analysis_status,
        model_version=case.model_version,
        prediction_result=None if admin_ops else case.prediction_result,
        patient_notes=patient_notes,
        created_at=case.created_at,
        updated_at=case.updated_at,
        patient_profile=profile,
        images=[_case_image_response(image, user.id) for image in images],
        notes=[CaseNoteResponse.model_validate(note) for note in notes],
        follow_ups=[CaseFollowUpResponse.model_validate(item) for item in follow_ups],
        analyses=[analysis_to_response(item, user.id) for item in analyses],
    )


def _case_image_response(image, user_id: int) -> CaseImageResponse:
    payload = CaseImageResponse.model_validate(image).model_dump()
    assessment = image.quality_assessment if isinstance(image.quality_assessment, dict) else {}
    processing = assessment.get("processing_metadata") if isinstance(assessment.get("processing_metadata"), dict) else {}
    retention = processing.get("retention") if isinstance(processing.get("retention"), dict) else {}
    retained_name = retention.get("retained_source_filename")
    if isinstance(retained_name, str) and Path(retained_name).name == retained_name:
        if (storage.ORIGINAL_DIR / retained_name).is_file():
            payload["original_image_url"] = f"/original-images/{retained_name}"
    return CaseImageResponse.model_validate(sign_asset_references(payload, user_id))
