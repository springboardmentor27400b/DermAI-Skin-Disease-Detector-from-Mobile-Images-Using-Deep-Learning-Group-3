import logging
import io
import json
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_db
from ..deps import require
from ..models import Case, CaseImage, ProcessedImage, User
from ..services.audit import audit, notify
from ..services.quality import QualityError, UploadTooLargeError, load_image, read_upload_bounded
from ..services import preprocess, quality, segment

PREPROCESS_VERSION = "dermai-imagenet-v2"

router = APIRouter(prefix="/cases", tags=["cases"])
logger = logging.getLogger(__name__)
SUPPORTED_TYPES = {"image/jpeg": (".jpg", ".jpeg"), "image/png": (".png",)}


class CaseIn(BaseModel):
    age: int | None = Field(default=None, ge=0, le=120)
    gender: str | None = None
    body_location: str | None = None
    fitzpatrick: str | None = None
    diameter_mm: float | None = Field(default=None, ge=0)
    history: str = ""
    allergies: str = ""
    notes: str = ""


class CaseCreate(CaseIn):
    patient_id: int | None = None


class CaseImageOut(BaseModel):
    image_id: str
    storage_key: str
    content_type: str
    size_bytes: int
    status: str
    uploaded_at: str
    original_filename: str
    preprocessing: dict | None = None


class CaseUploadOut(BaseModel):
    case_id: int
    owner_id: int
    created_at: str
    status: str
    image: CaseImageOut
    message: str


class CaseOut(BaseModel):
    id: int
    owner_id: int
    patient_name: str
    age: int | None
    gender: str | None
    body_location: str | None
    fitzpatrick: str | None
    diameter_mm: float | None
    history: str
    allergies: str
    notes: str
    created: str
    analyses: list[int]
    images: list[CaseImageOut]


def ser(c):
    return {"id": c.id, "owner_id": c.user_id, "patient_name": (c.owner.name or "Name not provided") if c.owner else "Unknown patient",
            "age": c.age, "gender": c.gender, "body_location": c.body_location, "fitzpatrick": c.fitzpatrick,
            "diameter_mm": c.diameter_mm, "history": c.history, "allergies": c.allergies, "notes": c.notes,
            "created": c.created.isoformat(), "analyses": [a.id for a in c.analyses],
            "images": [serialize_image(i) for i in c.images]}


def serialize_image(image):
    return {"image_id": image.image_id, "storage_key": image.storage_key,
            "content_type": image.content_type, "size_bytes": image.size_bytes,
            "status": image.status, "uploaded_at": image.created.isoformat(),
            "original_filename": image.original_filename,
            "preprocessing": (json.loads(image.processed.metadata_json) | {
                "status": image.processed.status, "version": image.processed.version,
                "processed_at": image.processed.created.isoformat(),
                "preview_key": image.processed.preview_key, "array_key": image.processed.array_key,
            }) if image.processed else None}


def get_case(db, user, cid):
    c = db.get(Case, cid)
    if not c:
        raise HTTPException(404, "Case not found")
    if c.user_id != user.id and user.role != "clinician":
        raise HTTPException(403, "You are not permitted to access this case")
    return c


def notify_note_audience(db, case, actor):
    if actor.role == "clinician" and case.user_id != actor.id:
        notify(db, case.user_id, "informational", f"A clinician added a note to case #{case.id}.",
               title="Case note added", category="case", case_id=case.id)
    elif actor.role == "patient":
        for clinician_id, in db.query(User.id).filter_by(role="clinician", active=True).all():
            notify(db, clinician_id, "informational", f"A patient added a note to case #{case.id}; review the case when appropriate.",
                   title="Patient case updated", category="case", case_id=case.id)


@router.post("/upload", status_code=status.HTTP_201_CREATED, response_model=CaseUploadOut,
             responses={201: {"description": "Case and image stored; no AI analysis was run"},
                        401: {"description": "Missing or invalid bearer token"},
                        413: {"description": "Image exceeds the configured upload limit"},
                        415: {"description": "Only JPG and PNG uploads are supported"},
                        422: {"description": "Image is corrupt or fails image validation"},
                        500: {"description": "Storage or database failure; no successful upload is reported"}})
async def upload_case(image: UploadFile = File(..., description="JPG/JPEG or PNG image"),
                      case_id: int | None = Form(None, gt=0), patient_id: int | None = Form(None, gt=0),
                      age: int | None = Form(None, ge=0, le=120),
                      gender: str | None = Form(None), body_location: str | None = Form(None),
                      fitzpatrick: str | None = Form(None), diameter_mm: float | None = Form(None, ge=0),
                      history: str = Form(""), allergies: str = Form(""), notes: str = Form(""),
                      occlusion_present: bool | None = Form(None),
                      u: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    """Create an owned case and persist an image. This endpoint never runs AI inference."""
    target_case = None
    owner_id = u.id
    if case_id is not None:
        if patient_id is not None:
            raise HTTPException(422, "Choose either an existing case or a patient for a new case")
        target_case = get_case(db, u, case_id)
        owner_id = target_case.user_id
    elif patient_id is not None:
        if u.role != "clinician":
            raise HTTPException(403, "Only clinicians can create a case for another patient")
        patient = db.query(User).filter_by(id=patient_id, role="patient", active=True).first()
        if not patient:
            raise HTTPException(404, "Active patient account not found")
        owner_id = patient.id
    content_type = (image.content_type or "").split(";", 1)[0].strip().lower()
    filename = Path(image.filename or "").name.lower()
    allowed_extensions = SUPPORTED_TYPES.get(content_type)
    if not allowed_extensions or Path(filename).suffix not in allowed_extensions:
        raise HTTPException(415, "Only matching JPG/JPEG or PNG image uploads are supported")

    try:
        raw = await read_upload_bounded(image)
    except UploadTooLargeError as exc:
        raise HTTPException(413, str(exc)) from exc
    try:
        # Validate actual file bytes and decode fully before allocating a case ID.
        decoded = load_image(raw)
        with Image.open(io.BytesIO(raw)) as source_image:
            detected_type = {"JPEG": "image/jpeg", "PNG": "image/png"}.get(source_image.format)
            original_dimensions = list(source_image.size)
    except QualityError as exc:
        if str(exc).startswith("Only JPG and PNG"):
            raise HTTPException(415, "Only JPG/JPEG or PNG images are supported") from exc
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:  # Pillow can raise format-specific decoder errors.
        raise HTTPException(422, "Image could not be decoded") from exc
    if detected_type != content_type:
        raise HTTPException(415, "Image bytes do not match the declared JPG/PNG media type")

    lesion = segment.segment(decoded)
    q = quality.add_lesion_check(quality.assess(decoded), lesion["area"], lesion["border"],
                                  lesion["usable"], method=lesion["method"])
    q["lesion_visibility"]["method"] = lesion["method"]
    q = quality.add_occlusion_check(q, occlusion_present)
    if q["label"] == "Poor":
        alert = "Poor image quality: the photo was not stored or analyzed. Retake it with clearer focus and lighting."
        notify(db, u.id, "low", alert, title="Image quality alert", category="alert",
               case_id=target_case.id if target_case else None)
        if owner_id != u.id:
            notify(db, owner_id, "low", f"Case #{target_case.id}: {alert}",
                   title="Image quality alert", category="alert", case_id=target_case.id)
        db.commit()
        raise HTTPException(422, detail={
            "message": "Image quality is poor. Retake the photo before uploading.",
            "quality": q,
        })

    image_id = uuid.uuid4().hex
    extension = ".jpg" if content_type == "image/jpeg" else ".png"
    storage_key = f"case_{image_id}{extension}"
    preview_key = f"case_{image_id}_processed.png"
    array_key = f"case_{image_id}_normalized.npy"
    destination = settings.upload_dir / storage_key
    preview_path = settings.upload_dir / preview_key
    array_path = settings.upload_dir / array_key
    temp_paths = [settings.upload_dir / f".{image_id}{suffix}.uploading" for suffix in (".original", ".preview", ".array")]
    try:
        # The source bytes are kept exactly as received. Derivative files are separate.
        from ..services.inference import predictor
        preview, tensor = preprocess.preprocess(decoded, size=predictor.input_size)
        quality_status = "pass" if not q["failed"] and not q["pending"] else "warning"
        q["status"] = quality_status
        q["reasons"] = list(q["failed"]) + [f"review_required:{key}" for key in q["pending"]]
        metadata = {
            "original_filename": Path(image.filename or "upload").name[:255],
            "mime_type": content_type, "original_size_bytes": len(raw),
            "original_dimensions": original_dimensions,
            "oriented_dimensions": [decoded.width, decoded.height],
            "minimum_short_side_px": settings.min_side_px,
            "processed_dimensions": [preview.width, preview.height],
            "color": {"channel_order": "RGB", "grayscale": "replicated to RGB", "alpha": "composited onto white"},
            "resize": {"method": "direct square resize", "interpolation": "Pillow bilinear", "aspect_ratio": "stretched to match the optional classifier input"},
            "normalization": {"dtype": "float32", "layout": "CHW", "range": "(pixel/255 - mean)/std", "mean": preprocess.MEAN.tolist(), "std": preprocess.STD.tolist()},
            "pipeline": ["format and dimension validation", "quality assessment", "EXIF orientation", "RGB conversion", "alpha compositing on white", "bilinear resize", "ImageNet normalization", "CHW float32 tensor"],
            "roi": {"status": "not applied", "reason": "optional classifier input uses the full frame"},
            "filters": {"denoise": "not applied", "contrast_enhancement": "not applied", "color_correction": "not applied", "sharpening": "not applied", "hair_or_artifact_removal": "not applied"},
            "quality": q,
            "segmentation": segment.describe(lesion),
            "lesion_visibility": q["lesion_visibility"],
            "background_interference": {
                "status": "candidate_review_required",
                "validated": q["lesion_visibility"].get("validated", False),
            },
        }
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        preview_buffer = io.BytesIO()
        preview.save(preview_buffer, format="PNG")
        array_buffer = io.BytesIO()
        np.save(array_buffer, tensor, allow_pickle=False)
        for temp, content in zip(temp_paths, (raw, preview_buffer.getvalue(), array_buffer.getvalue())):
            with temp.open("xb") as handle:
                handle.write(content)
                handle.flush()
        for temp, final in zip(temp_paths, (destination, preview_path, array_path)):
            temp.replace(final)
    except Exception as exc:
        for path in [*temp_paths, destination, preview_path, array_path]:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        logger.error("Case image preprocessing/storage failed (%s)", type(exc).__name__)
        raise HTTPException(500, "Could not process and store uploaded image")

    try:
        case = target_case
        if case is None:
            case = Case(user_id=owner_id, age=age, gender=gender, body_location=body_location,
                        fitzpatrick=fitzpatrick, diameter_mm=diameter_mm,
                        history=history, allergies=allergies, notes=notes)
            db.add(case)
            db.flush()
        record = CaseImage(image_id=image_id, case_id=case.id, storage_key=storage_key,
                           content_type=content_type, size_bytes=len(raw), status="uploaded",
                           original_filename=Path(image.filename or "upload").name[:255])
        db.add(record)
        db.add(ProcessedImage(image_id=image_id, preview_key=preview_key, array_key=array_key,
                              status="completed", version=PREPROCESS_VERSION,
                              metadata_json=json.dumps(metadata, separators=(",", ":"))))
        audit(db, u.id, "case_image_upload", image_id)
        if owner_id != u.id:
            notify(db, owner_id, "informational", f"A new image was added to case #{case.id} ({case.body_location or 'location not specified'}).",
                   title="Case image added", category="case", case_id=case.id)
        db.flush()
        response = {"case_id": case.id, "owner_id": case.user_id, "created_at": case.created.isoformat(),
                    "status": "uploaded", "image": serialize_image(record),
                    "message": "Image uploaded and stored. AI analysis has not been run."}
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        try:
            for path in (destination, preview_path, array_path):
                path.unlink(missing_ok=True)
        except OSError:
            logger.error("Could not remove image after failed case transaction")
        logger.error("Case upload database transaction failed (%s)", type(exc).__name__)
        raise HTTPException(500, "Could not save uploaded case")

    return response


@router.post("")
def create(b: CaseCreate, u: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    owner_id = u.id
    if b.patient_id is not None:
        if u.role != "clinician":
            raise HTTPException(403, "Only clinicians can create a case for another patient")
        patient = db.query(User).filter_by(id=b.patient_id, role="patient", active=True).first()
        if not patient:
            raise HTTPException(404, "Active patient account not found")
        owner_id = patient.id
    c = Case(user_id=owner_id, **b.model_dump(exclude={"patient_id"}))
    db.add(c); db.flush(); audit(db, u.id, "case_create", c.id)
    if owner_id != u.id:
        notify(db, owner_id, "informational", f"A clinician created case #{c.id} for you ({c.body_location or 'location not specified'}).",
               title="New case created", category="case", case_id=c.id)
    db.commit()
    return ser(c)


@router.get("")
def list_(u: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    q = db.query(Case) if u.role == "clinician" else db.query(Case).filter_by(user_id=u.id)
    return [ser(c) for c in q.order_by(Case.id.desc()).limit(200)]


@router.get("/patients")
def patients(u: User = Depends(require("clinician")), db: Session = Depends(get_db)):
    rows = db.query(User).filter_by(role="patient", active=True).order_by(User.name, User.id).limit(1000)
    return [{"id": patient.id, "name": patient.name or "Unnamed patient", "username": patient.username}
            for patient in rows]


@router.get("/{cid}", response_model=CaseOut)
def one(cid: int, u: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    return ser(get_case(db, u, cid))


@router.get("/{cid}/images/{image_id}", responses={200: {"description": "Persisted case image"},
                                                    401: {"description": "Missing or invalid bearer token"},
                                                    403: {"description": "Case belongs to another user"},
                                                    404: {"description": "Case or image not found"}})
def get_case_image(cid: int, image_id: str, u: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    case = get_case(db, u, cid)
    record = db.query(CaseImage).filter_by(case_id=case.id, image_id=image_id).first()
    if not record:
        raise HTTPException(404, "Case image not found")
    root = settings.upload_dir.resolve()
    path = (root / record.storage_key).resolve()
    if path.parent != root or not path.is_file():
        raise HTTPException(404, "Case image not found")
    return FileResponse(path, media_type=record.content_type,
                        headers={"Content-Disposition": f'inline; filename="{record.storage_key}"'})


@router.get("/{cid}/images/{image_id}/processed")
def get_processed_image(cid: int, image_id: str, u: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    """Retrieve the RGB resized preview after applying the normal case access check."""
    case = get_case(db, u, cid)
    record = db.query(CaseImage).filter_by(case_id=case.id, image_id=image_id).first()
    if not record or not record.processed or record.processed.status != "completed":
        raise HTTPException(404, "Processed image not found")
    root = settings.upload_dir.resolve()
    path = (root / record.processed.preview_key).resolve()
    if path.parent != root or not path.is_file():
        raise HTTPException(404, "Processed image not found")
    return FileResponse(path, media_type="image/png", filename=record.processed.preview_key)


@router.get("/{cid}/images/{image_id}/tensor")
def get_processed_tensor(cid: int, image_id: str, u: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    """Retrieve the normalized NumPy CHW tensor for reproducibility/debugging."""
    case = get_case(db, u, cid)
    record = db.query(CaseImage).filter_by(case_id=case.id, image_id=image_id).first()
    if not record or not record.processed or record.processed.status != "completed":
        raise HTTPException(404, "Processed tensor not found")
    root = settings.upload_dir.resolve()
    path = (root / record.processed.array_key).resolve()
    if path.parent != root or not path.is_file():
        raise HTTPException(404, "Processed tensor not found")
    return FileResponse(path, media_type="application/octet-stream", filename=record.processed.array_key)


@router.patch("/{cid}")
def update(cid: int, b: CaseIn, u: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    c = get_case(db, u, cid)
    updates = b.model_dump(exclude_unset=True)
    notes_changed = "notes" in updates and c.notes != updates["notes"]
    for k, v in updates.items():
        setattr(c, k, v)
    audit(db, u.id, "case_update", cid)
    if notes_changed:
        notify_note_audience(db, c, u)
    db.commit()
    return ser(c)


@router.patch("/{cid}/notes")
def notes(cid: int, b: CaseIn, u: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    c = get_case(db, u, cid)
    changed = c.notes != b.notes
    c.notes = b.notes
    audit(db, u.id, "case_notes", cid)
    if changed:
        notify_note_audience(db, c, u)
    db.commit()
    return ser(c)
