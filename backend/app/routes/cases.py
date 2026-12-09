"""
DermAI - Clinical Skin Case & Image Upload Endpoints (MongoDB Edition)
Provides complete integration across all Milestone 1 & Milestone 2 modules:
- Patient and Case Management in MongoDB
- Image Quality Evaluation (Module 11)
- Aspect-Ratio Preserving Preprocessing (Module 4)
- Lesion Localization & Boundary Detection (Module 5)
- Real PyTorch Disease Classification & Top-3 Probabilities (Module 6)
- MongoDB Persistence across images, image_quality, preprocessing, predictions, and audit_logs
"""

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional
import uuid
import cv2
import numpy as np
from bson import ObjectId
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.app.auth import (
    ensure_approved_account,
    get_authenticated_user_flexible,
    get_current_clinician_or_admin,
    get_current_user,
    security,
)
from backend.app.ml.gradcam import GRADCAM_DIR, generate_gradcam_visualization
from backend.app.ml.image_quality import evaluate_image_quality
from backend.app.ml.inference import (
    CLASS_ORDER,
    DISEASE_TAXONOMY,
    find_model_weights_file,
    get_inference_engine_status,
    load_model_from_checkpoint,
    run_inference_on_image,
)
from backend.app.ml.localization import localize_lesion_cv
from backend.app.ml.preprocessing import (
    MAX_FILE_SIZE_BYTES,
    PreprocessingError,
    convert_to_rgb,
    correct_exif_orientation,
    process_single_image,
    validate_image_file,
)
from backend.app.reports_generator import (
    generate_case_csv,
    generate_case_json,
    generate_case_pdf,
)
from backend.app.mongo_db import (
    create_notification,
    generate_custom_id,
    get_mongo_db,
    log_audit_event,
    serialize_doc,
)

logger = logging.getLogger("dermai.routes.cases")
router = APIRouter(prefix="/api/cases", tags=["Skin Cases & Analysis"])

PROJECT_ROOT = Path(__file__).resolve().parents[3]
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
PROCESSED_UPLOADS_DIR = UPLOADS_DIR / "processed"
LESIONS_UPLOADS_DIR = UPLOADS_DIR / "lesions"
GRADCAM_DIR = UPLOADS_DIR / "gradcam"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
LESIONS_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)


class CaseCreateRequest(BaseModel):
    patient_id: Optional[str] = None
    patient_age: Optional[int] = None
    patient_sex: Optional[str] = "unknown"
    anatomical_site: Optional[str] = "unspecified"
    symptoms: Optional[List[str]] = None
    duration: Optional[str] = None
    clinical_notes: Optional[str] = None


# ==============================================================================
# Case Management Endpoints
# ==============================================================================

@router.post("", status_code=status.HTTP_201_CREATED)
def create_case(
    req: CaseCreateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Creates a new clinical case record in MongoDB (authenticated & approved accounts only)."""
    ensure_approved_account(current_user)
    if current_user.get("role") not in ("patient", "dermatologist", "admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only patients, approved clinicians, or administrators may create clinical cases.",
        )
    db = get_mongo_db()
    case_id = generate_custom_id("cases", "CAS")
    now = datetime.now(timezone.utc)

    # Determine or generate patient_id
    patient_id = req.patient_id
    if not patient_id and current_user:
        # Check if user already has a patient profile
        existing_pat = db.patients.find_one({"user_id": current_user["id"]})
        if existing_pat:
            patient_id = existing_pat.get("patient_id")
        else:
            patient_id = generate_custom_id("patients", "PAT")
            db.patients.insert_one({
                "patient_id": patient_id,
                "user_id": current_user["id"],
                "full_name": current_user.get("full_name", "Clinical Patient"),
                "age": req.patient_age,
                "sex": req.patient_sex,
                "created_at": now,
            })
    elif not patient_id:
        patient_id = generate_custom_id("patients", "PAT")

    case_doc = {
        "case_id": case_id,
        "case_code": case_id,
        "patient_id": patient_id,
        "user_id": current_user["id"] if current_user else None,
        "patient_age": req.patient_age,
        "patient_sex": req.patient_sex or "unknown",
        "anatomical_site": req.anatomical_site or "unspecified",
        "symptoms": req.symptoms or [],
        "duration": req.duration or "unknown",
        "clinical_notes": req.clinical_notes or "",
        "status": "created",
        "created_at": now,
        "updated_at": now,
    }

    db.cases.insert_one(case_doc)

    log_audit_event(
        action="CASE_CREATE",
        user_email=current_user["email"] if current_user else "anonymous",
        role=current_user["role"] if current_user else "patient",
        details=f"Created clinical case {case_id} for patient {patient_id}",
        status="SUCCESS",
    )

    return serialize_doc(case_doc)


def _assert_case_access(db, case: Dict[str, Any], current_user: Optional[Dict[str, Any]]) -> None:
    """Enforces strict patient ownership, verified-clinician assignment, and admin access rules."""
    if not current_user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required to access this clinical case.")

    role = current_user.get("role", "patient")
    uid = current_user.get("id")

    if role == "patient":
        if case.get("user_id") != uid:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this patient case.")
        return

    if role == "dermatologist":
        cid = case.get("case_id")
        if case.get("assigned_clinician_id") == uid:
            return
        con = db.consultations.find_one({
            "case_id": cid,
            "$or": [{"clinician_user_id": uid}, {"clinician_user_id": None}],
        })
        if con:
            return
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied: case is not assigned to you.")

    if role == "admin":
        return

    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to private clinical case records.")


@router.get("")
def list_cases(
    limit: int = Query(50, ge=1, le=200),
    search: Optional[str] = Query(None),
    status_filter: Optional[str] = Query(None),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Lists clinical cases from MongoDB with strict role isolation:
    - Unauthenticated callers receive 401.
    - Patients only see their own cases.
    - Verified Clinicians see only their assigned cases (and open unassigned review requests).
    - Admins see system-wide case records.
    """
    ensure_approved_account(current_user)
    db = get_mongo_db()
    query: Dict[str, Any] = {}

    role = current_user.get("role", "patient")
    if role == "patient":
        query["user_id"] = current_user["id"]
    elif role == "dermatologist":
        assigned_cons = list(
            db.consultations.find(
                {"$or": [{"clinician_user_id": current_user["id"]}, {"clinician_user_id": None}]},
                {"case_id": 1},
            )
        )
        assigned_case_ids = [c["case_id"] for c in assigned_cons if c.get("case_id")]
        query["$or"] = [
            {"assigned_clinician_id": current_user["id"]},
            {"case_id": {"$in": assigned_case_ids}},
        ]
    elif role in ("researcher", "ml_engineer"):
        return []

    if status_filter:
        query["status"] = status_filter

    if search:
        search_rgx = {"$regex": search.strip(), "$options": "i"}
        search_filter = [
            {"case_id": search_rgx},
            {"anatomical_site": search_rgx},
            {"clinical_notes": search_rgx},
            {"patient_id": search_rgx},
        ]
        if "$or" in query:
            query = {"$and": [query, {"$or": search_filter}]}
        else:
            query["$or"] = search_filter

    cursor = db.cases.find(query).sort("created_at", -1).limit(limit)
    cases = []

    for c in cursor:
        case_id = c.get("case_id")
        images = list(db.images.find({"case_id": case_id}))
        predictions = list(db.predictions.find({"case_id": case_id}).sort("created_at", -1))
        qualities = list(db.image_quality.find({"case_id": case_id}))
        preps = list(db.preprocessing.find({"case_id": case_id}))
        cons = list(db.consultations.find({"case_id": case_id}).sort("updated_at", -1))

        c_serial = serialize_doc(c)
        c_serial["images"] = [serialize_doc(img) for img in images]
        c_serial["predictions"] = [serialize_doc(pred) for pred in predictions]
        c_serial["image_quality"] = [serialize_doc(q) for q in qualities]
        c_serial["preprocessing"] = [serialize_doc(pr) for pr in preps]
        c_serial["consultations"] = [serialize_doc(co) for co in cons]
        cases.append(c_serial)

    return cases


@router.get("/model-status")
def get_model_status():
    """Returns authentic engine status and PyTorch model readiness."""
    return get_inference_engine_status()


@router.get("/{case_id}")
def get_case_detail(
    case_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Retrieves full case dossier with images, quality checks, preprocessing, predictions, and consultations."""
    db = get_mongo_db()
    case = db.cases.find_one({"$or": [{"case_id": case_id}, {"_id": ObjectId(case_id) if len(case_id) == 24 else None}]})
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found.")

    _assert_case_access(db, case, current_user)

    cid = case.get("case_id")
    images = [serialize_doc(img) for img in db.images.find({"case_id": cid})]
    predictions = [serialize_doc(p) for p in db.predictions.find({"case_id": cid}).sort("created_at", -1)]
    quality = [serialize_doc(q) for q in db.image_quality.find({"case_id": cid})]
    preprocessing = [serialize_doc(pr) for pr in db.preprocessing.find({"case_id": cid})]
    consultations = [serialize_doc(co) for co in db.consultations.find({"case_id": cid}).sort("updated_at", -1)]

    c_serial = serialize_doc(case)
    c_serial["images"] = images
    c_serial["predictions"] = predictions
    c_serial["image_quality"] = quality
    c_serial["preprocessing"] = preprocessing
    c_serial["consultations"] = consultations
    return c_serial


@router.post("/{case_id}/analyze")
def analyze_case(
    case_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Triggers or re-runs clinical AI analysis for an existing case in MongoDB.
    Verifies user permissions before executing.
    """
    db = get_mongo_db()
    case = db.cases.find_one({"$or": [{"case_id": case_id}, {"_id": ObjectId(case_id) if len(case_id) == 24 else None}]})
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found.")

    _assert_case_access(db, case, current_user)

    cid = case.get("case_id")
    img_doc = db.images.find_one({"case_id": cid}, sort=[("uploaded_at", -1)])
    if not img_doc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No image attached to this case for analysis.")

    image_path = UPLOADS_DIR / img_doc["filename"]
    if not image_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case image file not found on disk.")

    now = datetime.now(timezone.utc)
    inference_result = run_inference_on_image(image_path)

    cam_result = None
    cam_error: Optional[str] = None
    try:
        weights_file = find_model_weights_file()
        if not weights_file or weights_file.suffix.lower() not in [".pth", ".pt"]:
            cam_error = "PyTorch model checkpoint unavailable for Grad-CAM explainability."
        else:
            cam_model, cam_arch = load_model_from_checkpoint(weights_file, device="cpu", use_cache=True)
            pred_cls = inference_result.get("predicted_class")
            pred_idx = CLASS_ORDER.index(pred_cls) if pred_cls in CLASS_ORDER else None
            cam_prefix = f"cam_{cid}_{img_doc.get('image_id', 'img')}"
            cam_result = generate_gradcam_visualization(
                image_input=image_path,
                model=cam_model,
                arch=cam_arch,
                target_class_idx=pred_idx,
                output_dir=GRADCAM_DIR,
                filename_prefix=cam_prefix,
                include_base64=False,
            )
    except Exception as cam_err:
        cam_error = f"Grad-CAM explainability generation failed: {cam_err}"
        logger.warning(f"Grad-CAM generation failed during re-analysis of {cid}: {cam_err}")

    if cam_result:
        db.images.update_one(
            {"_id": img_doc["_id"]},
            {"$set": {
                "gradcam_overlay": cam_result.get("overlay_filename"),
                "gradcam_heatmap": cam_result.get("heatmap_filename"),
                "gradcam_status": "completed",
                "gradcam_error": None,
                "gradcam_target_layer": cam_result.get("target_layer"),
                "gradcam_explanation": cam_result.get("explanation"),
            }},
        )
    else:
        db.images.update_one(
            {"_id": img_doc["_id"]},
            {"$set": {"gradcam_status": "failed", "gradcam_error": cam_error}},
        )

    pred_custom_id = generate_custom_id("predictions", "PRED")
    pred_doc = {
        "prediction_id": pred_custom_id,
        "case_id": cid,
        "image_id": img_doc.get("image_id"),
        "filename": img_doc.get("filename"),
        "model_name": inference_result.get("model_name", "PyTorch MobileNetV3/ResNet18"),
        "model_version": inference_result.get("model_version", "v2.0-milestone2"),
        "status": inference_result.get("status", "completed"),
        "predicted_class": inference_result.get("predicted_class"),
        "predicted_name": inference_result.get("predicted_name"),
        "category": inference_result.get("category"),
        "urgency": inference_result.get("urgency"),
        "confidence_score": inference_result.get("confidence_score"),
        "top_3_predictions": inference_result.get("top_3_predictions", []),
        "class_probabilities": inference_result.get("class_probabilities", {}),
        "gradcam_status": "completed" if cam_result else "failed",
        "gradcam_error": cam_error,
        "gradcam_explanation": cam_result.get("explanation") if cam_result else None,
        "recommendations": inference_result.get("structured_recommendations"),
        "medical_disclaimer": (
            "DermAI provides automated deep learning screening assistance strictly for educational and "
            "academic research exploration. It is not a certified medical device and does not replace "
            "an in-person clinical biopsy or professional diagnosis by a qualified dermatologist."
        ),
        "created_at": now,
    }
    db.predictions.insert_one(pred_doc)
    db.cases.update_one({"_id": case["_id"]}, {"$set": {"status": "analyzed", "updated_at": now}})

    return serialize_doc(pred_doc)


# ==============================================================================
# Comprehensive Image Ingestion & Analysis Pipeline (Milestone 2)
# ==============================================================================

@router.post("/quality-check")
async def precheck_image_quality(
    file: UploadFile = File(...),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Fast pre-upload image validation & quality assessment endpoint (zero DB writes).
    Requires authentication and approved account status.
    """
    ensure_approved_account(current_user)
    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image file exceeds maximum allowable limit of {MAX_FILE_SIZE_BYTES // (1024*1024)} MB.",
        )

    try:
        val_img, val_format = validate_image_file(contents)
    except PreprocessingError as pe:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(pe))

    rgb_img = convert_to_rgb(correct_exif_orientation(val_img))
    rgb_np = np.asarray(rgb_img)
    orig_w, orig_h = rgb_img.size
    quality_result = evaluate_image_quality(rgb_np)

    try:
        if val_img is not rgb_img:
            val_img.close()
        rgb_img.close()
    except Exception:
        pass
    del rgb_np

    return {
        "valid": True,
        "format": val_format,
        "dimensions": {"width": orig_w, "height": orig_h},
        "image_quality": quality_result,
    }


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_and_analyze_image(
    file: UploadFile = File(...),
    case_id: Optional[str] = Form(None),
    patient_age: Optional[int] = Form(None),
    patient_sex: Optional[str] = Form("unknown"),
    anatomical_site: Optional[str] = Form("unspecified"),
    symptoms: Optional[str] = Form(None),
    duration: Optional[str] = Form("unknown"),
    clinical_notes: Optional[str] = Form(None),
    enforce_quality_gate: bool = Form(False),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Executes the full 5-stage clinical screening workflow for authenticated users only.
    Public/unauthenticated requests are rejected with 401.
    """
    ensure_approved_account(current_user)
    if current_user.get("role") not in ("patient", "dermatologist", "admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Skin lesion analysis uploads are restricted to Patients, approved Clinicians, or Administrators.",
        )
    db = get_mongo_db()
    now = datetime.now(timezone.utc)
    t_pipeline_start = time.perf_counter()

    # 1. Read & Single-Pass Decode / Validate Bytes
    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image file exceeds maximum allowable limit of {MAX_FILE_SIZE_BYTES // (1024*1024)} MB.",
        )

    t_s = time.perf_counter()
    try:
        val_img, val_format = validate_image_file(contents)
    except PreprocessingError as pe:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(pe))

    # Align EXIF orientation and standardize RGB once in memory for downstream CV & AI stages
    rgb_img = convert_to_rgb(correct_exif_orientation(val_img))
    rgb_np = np.asarray(rgb_img)
    orig_w, orig_h = rgb_img.size
    t_validate_ms = round((time.perf_counter() - t_s) * 1000.0, 2)

    format_str = val_format.upper()
    mime_type_map = {
        "JPEG": "image/jpeg",
        "JPG": "image/jpeg",
        "PNG": "image/png",
        "WEBP": "image/webp",
    }
    mime_type = mime_type_map.get(format_str, f"image/{val_format.lower()}")

    # 2. Resolve or Create Case in MongoDB
    if case_id:
        case = db.cases.find_one({"case_id": case_id})
        if not case:
            case = db.cases.find_one({"_id": ObjectId(case_id) if len(case_id) == 24 else None})
    else:
        case = None

    if not case:
        actual_case_id = generate_custom_id("cases", "CAS")
        pat_id = None
        if current_user:
            existing_pat = db.patients.find_one({"user_id": current_user["id"]})
            if existing_pat:
                pat_id = existing_pat.get("patient_id")
            else:
                pat_id = generate_custom_id("patients", "PAT")
                db.patients.insert_one({
                    "patient_id": pat_id,
                    "user_id": current_user["id"],
                    "full_name": current_user.get("full_name", "Registered Patient"),
                    "age": patient_age,
                    "sex": patient_sex or "unknown",
                    "created_at": now,
                })
        else:
            pat_id = generate_custom_id("patients", "PAT")

        # Parse symptoms list from form data
        symptoms_list = [s.strip() for s in symptoms.split(",")] if symptoms else []

        case = {
            "case_id": actual_case_id,
            "case_code": actual_case_id,
            "patient_id": pat_id,
            "user_id": current_user["id"] if current_user else None,
            "patient_age": patient_age,
            "patient_sex": patient_sex or "unknown",
            "anatomical_site": anatomical_site or "unspecified",
            "symptoms": symptoms_list,
            "duration": duration or "unknown",
            "clinical_notes": clinical_notes or "",
            "status": "analyzed",
            "created_at": now,
            "updated_at": now,
        }
        db.cases.insert_one(case)
    else:
        if current_user and current_user.get("role") == "patient" and case.get("user_id") != current_user["id"]:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to attach image to this patient case.")
        actual_case_id = case.get("case_id")
        db.cases.update_one({"_id": case["_id"]}, {"$set": {"status": "analyzed", "updated_at": now}})

    # 3. Save Original Image Safely
    image_custom_id = generate_custom_id("images", "IMG")
    ext = Path(file.filename or "upload.jpg").suffix.lower()
    if ext not in [".jpg", ".jpeg", ".png", ".webp"]:
        ext = ".jpg"
    unique_filename = f"{actual_case_id}_{image_custom_id}_{uuid.uuid4().hex[:8]}{ext}"
    original_save_path = UPLOADS_DIR / unique_filename

    with open(original_save_path, "wb") as f_out:
        f_out.write(contents)

    # 4. Stage 2: Module 11 - Image Quality Audit (uses pre-decoded in-memory array)
    t_s = time.perf_counter()
    quality_result = evaluate_image_quality(rgb_np)
    t_quality_ms = round((time.perf_counter() - t_s) * 1000.0, 2)

    quality_doc = {
        "quality_id": generate_custom_id("image_quality", "QUAL"),
        "case_id": actual_case_id,
        "image_id": image_custom_id,
        "filename": unique_filename,
        **quality_result,
        "evaluated_at": now,
    }
    db.image_quality.insert_one(quality_doc)

    # Quality Gate: If image quality is insufficient and quality enforcement is enabled,
    # do NOT silently generate predictions from unsuitable images.
    if enforce_quality_gate and not quality_result.get("can_proceed_to_ai", True):
        db.cases.update_one({"_id": case["_id"]}, {"$set": {"status": "quality_rejected", "updated_at": now}})
        db.images.insert_one({
            "image_id": image_custom_id,
            "case_id": actual_case_id,
            "filename": unique_filename,
            "original_filename": file.filename,
            "file_size_bytes": len(contents),
            "mime_type": mime_type,
            "dimensions": {"width": orig_w, "height": orig_h},
            "processed_filename": None,
            "localization_mask": None,
            "boundary_overlay": None,
            "roi_filename": None,
            "gradcam_overlay": None,
            "gradcam_heatmap": None,
            "uploaded_at": now,
        })
        db.predictions.insert_one({
            "prediction_id": generate_custom_id("predictions", "PRED"),
            "case_id": actual_case_id,
            "image_id": image_custom_id,
            "filename": unique_filename,
            "model_name": "N/A (Quality Gate Rejected)",
            "model_version": "N/A",
            "status": "quality_rejected",
            "predicted_class": None,
            "predicted_name": None,
            "confidence_score": None,
            "top_3_predictions": [],
            "class_probabilities": {},
            "diagnostic_message": quality_result.get("recapture_message"),
            "created_at": now,
        })
        if current_user:
            create_notification(
                recipient_user_id=current_user["id"],
                recipient_role=current_user.get("role", "patient"),
                category="poor_quality",
                title=f"Unsuitable Image Quality ({actual_case_id})",
                message=quality_result.get("recapture_message") or "Image quality failed validation. Please upload a sharper, well-lit photo.",
                related_case_id=actual_case_id,
            )
        log_audit_event(
            action="IMAGE_QUALITY_GATE_REJECTED",
            user_email=current_user["email"] if current_user else "anonymous",
            role=current_user["role"] if current_user else "patient",
            details=f"Halted inference for {actual_case_id} due to Poor Quality: {'; '.join(quality_result.get('issues_detected', []))}",
            status="SUCCESS",
        )
        try:
            if val_img is not rgb_img:
                val_img.close()
            rgb_img.close()
        except Exception:
            pass
        del rgb_np
        return {
            "case_id": actual_case_id,
            "case_code": actual_case_id,
            "image_id": image_custom_id,
            "filename": unique_filename,
            "original_url": f"/api/cases/image/{unique_filename}",
            "processed_url": None,
            "quality_blocked": True,
            "image_quality": quality_result,
            "inference": {
                "status": "quality_rejected",
                "model_name": "Quality Gate",
                "model_version": "v2.0",
                "preprocessing_completed": False,
                "diagnostic_message": quality_result.get("recapture_message"),
            },
            "case": serialize_doc(db.cases.find_one({"_id": case["_id"]})),
        }

    # 5. Stage 3: Module 4 - Preprocessing Pipeline (uses pre-validated in-memory image)
    t_s = time.perf_counter()
    prep_result = process_single_image(rgb_img)
    processed_filename = f"proc_{unique_filename}"
    processed_save_path = PROCESSED_UPLOADS_DIR / processed_filename

    # Save standardized 224x224 RGB image cleanly without altering original uploaded file
    if "processed_pil_image" in prep_result and prep_result["processed_pil_image"] is not None:
        prep_result["processed_pil_image"].save(str(processed_save_path), "JPEG", quality=95)
        prep_result["processed_pil_image"].close()
        prep_result["processed_pil_image"] = None
    elif "rgb_uint8" in prep_result:
        cv2.imwrite(str(processed_save_path), cv2.cvtColor(prep_result["rgb_uint8"], cv2.COLOR_RGB2BGR))

    tensor = prep_result.get("normalized_tensor")
    t_prep_ms = round((time.perf_counter() - t_s) * 1000.0, 2)

    prep_doc = {
        "preprocessing_id": generate_custom_id("preprocessing", "PREP"),
        "case_id": actual_case_id,
        "image_id": image_custom_id,
        "original_filename": file.filename,
        "processed_filename": processed_filename,
        "relative_path": f"/api/cases/image/{processed_filename}",
        "steps_applied": [
            "Magic-byte & PIL bitstream verification",
            "EXIF orientation transposition",
            "RGB 3-channel standardization",
            "Aspect-ratio preserving 224x224 Lanczos center-crop",
            "ImageNet float32 tensor normalization",
        ],
        "tensor_shape": list(tensor.shape) if tensor is not None else [3, 224, 224],
        "mean_pixel_value": float(np.mean(tensor)) if tensor is not None else 0.0,
        "std_pixel_value": float(np.std(tensor)) if tensor is not None else 1.0,
        "processed_at": now,
    }
    db.preprocessing.insert_one(prep_doc)

    # 6. Stage 4: Module 5 - Lesion Localization & Boundary Detection (uses in-memory rgb_np)
    t_s = time.perf_counter()
    loc_prefix = f"loc_{actual_case_id}_{image_custom_id}"
    loc_result = localize_lesion_cv(
        rgb_np,
        output_dir=LESIONS_UPLOADS_DIR,
        file_prefix=loc_prefix,
    )
    t_loc_ms = round((time.perf_counter() - t_s) * 1000.0, 2)

    # 7. Stage 5: Module 6 & 7 - Cached PyTorch Deep Learning Inference (reuses precomputed tensor)
    t_s = time.perf_counter()
    inference_result = run_inference_on_image(rgb_img, precomputed_tensor=tensor)
    t_infer_ms = round((time.perf_counter() - t_s) * 1000.0, 2)

    # 7.1 Stage 6: Module 13 - Explainable AI (Grad-CAM using cached model & precomputed tensor)
    t_s = time.perf_counter()
    cam_result = None
    cam_error: Optional[str] = None
    try:
        weights_file = find_model_weights_file()
        if not weights_file or weights_file.suffix.lower() not in [".pth", ".pt"]:
            cam_error = "PyTorch checkpoint weights (.pth/.pt) unavailable for Grad-CAM explainability."
        else:
            cam_model, cam_arch = load_model_from_checkpoint(weights_file, device="cpu", use_cache=True)
            pred_cls = inference_result.get("predicted_class")
            pred_idx = CLASS_ORDER.index(pred_cls) if pred_cls in CLASS_ORDER else None
            cam_prefix = f"cam_{actual_case_id}_{image_custom_id}"
            cam_result = generate_gradcam_visualization(
                image_input=rgb_np,
                model=cam_model,
                arch=cam_arch,
                target_class_idx=pred_idx,
                output_dir=GRADCAM_DIR,
                filename_prefix=cam_prefix,
                precomputed_tensor=tensor,
                include_base64=False,
            )
    except Exception as cam_err:
        cam_error = f"Grad-CAM explainability generation failed: {cam_err}"
        logger.warning(f"Grad-CAM generation failed for case {actual_case_id}: {cam_err}")
    t_gradcam_ms = round((time.perf_counter() - t_s) * 1000.0, 2)

    # Release large image buffers cleanly
    try:
        if val_img is not rgb_img:
            val_img.close()
        rgb_img.close()
    except Exception:
        pass
    del rgb_np

    t_total_ms = round((time.perf_counter() - t_pipeline_start) * 1000.0, 2)
    timings_ms = {
        "decode_and_validate": t_validate_ms,
        "image_quality": t_quality_ms,
        "preprocessing": t_prep_ms,
        "localization": t_loc_ms,
        "model_inference": t_infer_ms,
        "gradcam": t_gradcam_ms,
        "total_pipeline": t_total_ms,
    }

    pred_custom_id = generate_custom_id("predictions", "PRED")
    pred_doc = {
        "prediction_id": pred_custom_id,
        "case_id": actual_case_id,
        "image_id": image_custom_id,
        "filename": unique_filename,
        "model_name": inference_result.get("model_name", "PyTorch MobileNetV3/ResNet18"),
        "model_version": inference_result.get("model_version", "v2.0-milestone2"),
        "status": inference_result.get("status", "completed"),
        "predicted_class": inference_result.get("predicted_class"),
        "predicted_name": inference_result.get("predicted_name"),
        "category": inference_result.get("category"),
        "urgency": inference_result.get("urgency"),
        "confidence_score": inference_result.get("confidence_score"),
        "top_3_predictions": inference_result.get("top_3_predictions", []),
        "class_probabilities": inference_result.get("class_probabilities", {}),
        "gradcam_status": "completed" if cam_result else "failed",
        "gradcam_error": cam_error,
        "gradcam_explanation": cam_result.get("explanation") if cam_result else None,
        "recommendations": inference_result.get("structured_recommendations"),
        "medical_disclaimer": (
            "DermAI provides automated deep learning screening assistance strictly for educational and "
            "academic research exploration. It is not a certified medical device and does not replace "
            "an in-person clinical biopsy or professional diagnosis by a qualified dermatologist."
        ),
        "created_at": now,
    }
    db.predictions.insert_one(pred_doc)

    # 8. Save Image Metadata Document in MongoDB
    image_doc = {
        "image_id": image_custom_id,
        "case_id": actual_case_id,
        "filename": unique_filename,
        "original_filename": file.filename,
        "file_size_bytes": len(contents),
        "mime_type": mime_type,
        "dimensions": {"width": orig_w, "height": orig_h},
        "processed_filename": processed_filename,
        "localization_mask": loc_result.get("mask_filename"),
        "boundary_overlay": loc_result.get("boundary_filename"),
        "roi_filename": loc_result.get("roi_filename"),
        "gradcam_overlay": cam_result.get("overlay_filename") if cam_result else None,
        "gradcam_heatmap": cam_result.get("heatmap_filename") if cam_result else None,
        "gradcam_status": "completed" if cam_result else "failed",
        "gradcam_error": cam_error,
        "gradcam_target_layer": cam_result.get("target_layer") if cam_result else None,
        "gradcam_explanation": cam_result.get("explanation") if cam_result else None,
        "uploaded_at": now,
    }
    db.images.insert_one(image_doc)

    # Persistent MongoDB patient notifications on analysis completion & poor quality
    if current_user:
        pred_label = inference_result.get("predicted_name") or inference_result.get("predicted_class") or "Completed"
        conf_pct = round(float(inference_result.get("confidence_score") or 0) * 100, 1)
        create_notification(
            recipient_user_id=current_user["id"],
            recipient_role=current_user.get("role", "patient"),
            category="analysis_completed",
            title=f"AI Analysis Completed ({actual_case_id})",
            message=f"Preliminary screening result: {pred_label} ({conf_pct}% confidence). View Grad-CAM explainability or request clinician review.",
            related_case_id=actual_case_id,
        )
        if quality_result.get("overall_quality") == "Poor Quality":
            create_notification(
                recipient_user_id=current_user["id"],
                recipient_role=current_user.get("role", "patient"),
                category="poor_quality",
                title=f"Poor Image Quality Notice ({actual_case_id})",
                message=quality_result.get("recapture_message") or "Image clarity or lighting was low; consider retaking in natural daylight.",
                related_case_id=actual_case_id,
            )

    log_audit_event(
        action="IMAGE_UPLOAD_AND_SCREENING",
        user_email=current_user["email"] if current_user else "anonymous",
        role=current_user["role"] if current_user else "patient",
        details=f"Processed image {unique_filename} for case {actual_case_id}: Quality={quality_result['overall_quality']}, Pred={inference_result.get('predicted_class')}",
        status="SUCCESS",
    )

    # Return comprehensive analysis payload
    return {
        "case_id": actual_case_id,
        "case_code": actual_case_id,
        "image_id": image_custom_id,
        "filename": unique_filename,
        "original_url": f"/api/cases/image/{unique_filename}",
        "processed_url": f"/api/cases/image/{processed_filename}",
        "boundary_url": f"/api/cases/image/{loc_result.get('boundary_filename')}" if loc_result.get("boundary_filename") else None,
        "mask_url": f"/api/cases/image/{loc_result.get('mask_filename')}" if loc_result.get("mask_filename") else None,
        "roi_url": f"/api/cases/image/{loc_result.get('roi_filename')}" if loc_result.get("roi_filename") else None,
        "gradcam": cam_result,
        "gradcam_status": "completed" if cam_result else "failed",
        "gradcam_error": cam_error,
        "gradcam_url": cam_result.get("overlay_url") if cam_result else None,
        "gradcam_overlay_url": cam_result.get("overlay_url") if cam_result else None,
        "gradcam_heatmap_url": cam_result.get("heatmap_url") if cam_result else None,
        "image_quality": quality_result,
        "localization": loc_result,
        "inference": inference_result,
        "timings_ms": timings_ms,
        "case": serialize_doc(case),
    }


# ==============================================================================
# Safe Media Serving Endpoints
# ==============================================================================

@router.get("/image/{filename}")
async def get_uploaded_image(
    filename: str,
    request: Request,
):
    """
    Serves public HAM10000 dataset samples cleanly while strictly protecting private
    patient uploaded images (original, processed, mask, boundary, gradcam) behind JWT auth.
    """
    safe_name = Path(filename).name

    # Public reference dataset sample images (used on public dataset gallery)
    public_dataset_candidates = [
        PROJECT_ROOT / "data" / "raw" / "images" / safe_name,
        PROJECT_ROOT / "data" / "processed" / "images" / safe_name,
    ]
    for p in public_dataset_candidates:
        if p.exists() and p.is_file():
            suffix = p.suffix.lower()
            mime = "image/jpeg" if suffix in [".jpg", ".jpeg"] else ("image/webp" if suffix == ".webp" else "image/png")
            return FileResponse(p, media_type=mime, headers={"Cache-Control": "public, max-age=3600"})

    # Private clinical uploads & generated visualizations strictly require authentication
    creds = await security(request)
    current_user = await get_authenticated_user_flexible(request, creds)

    private_candidates = [
        UPLOADS_DIR / safe_name,
        PROCESSED_UPLOADS_DIR / safe_name,
        LESIONS_UPLOADS_DIR / safe_name,
        GRADCAM_DIR / safe_name,
    ]
    found_path: Optional[Path] = None
    for p in private_candidates:
        if p.exists() and p.is_file():
            found_path = p
            break

    if not found_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image file not found.")

    db = get_mongo_db()
    img_doc = db.images.find_one({
        "$or": [
            {"filename": safe_name},
            {"processed_filename": safe_name},
            {"localization_mask": safe_name},
            {"boundary_overlay": safe_name},
            {"roi_filename": safe_name},
            {"gradcam_overlay": safe_name},
            {"gradcam_heatmap": safe_name},
        ]
    })
    if img_doc and img_doc.get("case_id"):
        case_doc = db.cases.find_one({"case_id": img_doc["case_id"]})
        if case_doc:
            _assert_case_access(db, case_doc, current_user)
    elif current_user.get("role") != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to clinical image resource.")

    suffix = found_path.suffix.lower()
    mime = "image/jpeg" if suffix in [".jpg", ".jpeg"] else ("image/webp" if suffix == ".webp" else "image/png")
    return FileResponse(found_path, media_type=mime, headers={"Cache-Control": "private, max-age=1800"})


# ==============================================================================
# Clinical Report Export & Grad-CAM Endpoints (Milestones 3 & 4)
# ==============================================================================

def _get_case_full_dossier(case_id: str, current_user: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    db = get_mongo_db()
    case = db.cases.find_one({"$or": [{"case_id": case_id}, {"_id": ObjectId(case_id) if len(case_id) == 24 else None}]})
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found.")

    _assert_case_access(db, case, current_user)

    cid = case.get("case_id")
    images = [serialize_doc(img) for img in db.images.find({"case_id": cid})]
    predictions = [serialize_doc(p) for p in db.predictions.find({"case_id": cid}).sort("created_at", -1)]
    quality = [serialize_doc(q) for q in db.image_quality.find({"case_id": cid})]
    preprocessing = [serialize_doc(pr) for pr in db.preprocessing.find({"case_id": cid})]
    consultations = [serialize_doc(co) for co in db.consultations.find({"case_id": cid}).sort("updated_at", -1)]

    c_serial = serialize_doc(case)
    c_serial["images"] = images
    c_serial["predictions"] = predictions
    c_serial["image_quality"] = quality
    c_serial["preprocessing"] = preprocessing
    c_serial["consultations"] = consultations
    return c_serial


def _record_report_generation(case_id: str, fmt: str, current_user: Dict[str, Any]) -> None:
    try:
        db = get_mongo_db()
        db.reports.insert_one({
            "report_id": generate_custom_id("reports", "REP"),
            "case_id": case_id,
            "format": fmt.upper(),
            "generated_by_user_id": current_user["id"],
            "generated_by_email": current_user["email"],
            "generated_by_role": current_user.get("role"),
            "created_at": datetime.now(timezone.utc),
        })
    except Exception as exc:
        logger.warning(f"Failed to log report generation metadata: {exc}")


@router.get("/{case_id}/report/pdf")
def export_case_report_pdf(
    case_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Generates and downloads an authentic clinical PDF report dossier."""
    case_dossier = _get_case_full_dossier(case_id, current_user)
    try:
        pdf_bytes = generate_case_pdf(case_dossier)
        _record_report_generation(case_id, "PDF", current_user)
        create_notification(
            recipient_user_id=current_user["id"],
            recipient_role=current_user.get("role", "patient"),
            category="report_generated",
            title=f"PDF Report Downloaded ({case_id})",
            message=f"Generated clinical PDF screening report for case {case_id}.",
            related_case_id=case_id,
        )
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f"attachment; filename=DermAI_Report_{case_id}.pdf"},
        )
    except Exception as exc:
        logger.error(f"Failed to generate PDF report for case {case_id}: {exc}")
        raise HTTPException(status_code=500, detail=f"PDF generation failed: {exc}")


@router.get("/{case_id}/report/csv")
def export_case_report_csv(
    case_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Exports clinical case findings and predictions in structured CSV format."""
    case_dossier = _get_case_full_dossier(case_id, current_user)
    csv_str = generate_case_csv(case_dossier)
    _record_report_generation(case_id, "CSV", current_user)
    return Response(
        content=csv_str,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=DermAI_Report_{case_id}.csv"},
    )


@router.get("/{case_id}/report/json")
def export_case_report_json(
    case_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Exports comprehensive clinical case findings and predictions in JSON format."""
    case_dossier = _get_case_full_dossier(case_id, current_user)
    json_str = generate_case_json(case_dossier)
    _record_report_generation(case_id, "JSON", current_user)
    return Response(
        content=json_str,
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename=DermAI_Report_{case_id}.json"},
    )


@router.get("/{case_id}/gradcam")
def get_or_generate_gradcam(
    case_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Retrieves or computes Grad-CAM explainability maps for a given case."""
    case_dossier = _get_case_full_dossier(case_id, current_user)
    images = case_dossier.get("images", [])
    if not images:
        raise HTTPException(status_code=400, detail="No images attached to this case.")

    img_doc = images[0]
    filename = img_doc.get("filename")
    img_path = UPLOADS_DIR / filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Original image not found on disk.")

    weights_file = find_model_weights_file()
    if not weights_file or weights_file.suffix.lower() not in [".pth", ".pt"]:
        raise HTTPException(status_code=500, detail="PyTorch model weights unavailable for Grad-CAM.")

    cam_model, cam_arch = load_model_from_checkpoint(weights_file, device="cpu")
    cam_prefix = f"cam_{case_id}_{img_doc.get('image_id', 'img')}"
    cam_result = generate_gradcam_visualization(
        image_input=img_path,
        model=cam_model,
        arch=cam_arch,
        output_dir=GRADCAM_DIR,
        filename_prefix=cam_prefix,
    )

    db = get_mongo_db()
    db.images.update_one(
        {"_id": ObjectId(img_doc["_id"]) if len(str(img_doc.get("_id", ""))) == 24 else None},
        {"$set": {
            "gradcam_overlay": cam_result.get("overlay_filename"),
            "gradcam_heatmap": cam_result.get("heatmap_filename"),
        }}
    )

    return cam_result

