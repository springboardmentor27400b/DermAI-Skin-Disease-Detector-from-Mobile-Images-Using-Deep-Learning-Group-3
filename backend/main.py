import cv2
import numpy as np
import csv
from backend.risk_assessment import build_risk_assessment
from backend.notification_system import build_analysis_notifications
from backend.segmentation.lesion_localization import localize_lesion
import os
import uuid
import json
import time
import hmac
import hashlib
import secrets
import base64
from backend.report_pdf import generate_analysis_pdf
from backend.image_validation import validate_and_assess_image
from backend.prediction import predict_skin_lesion
from backend.explainability import (
    generate_gradcam,
    generate_gradcam_overlay,
    generate_saliency_map,
    generate_saliency_overlay,
    generate_feature_activation_map,
    generate_feature_activation_overlay
)
from starlette.concurrency import run_in_threadpool
from datetime import datetime, timezone
from pathlib import Path
from io import BytesIO, StringIO
from typing import Literal

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException,
    Depends,
    Header,
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, EmailStr, ConfigDict
from pwdlib import PasswordHash
from PIL import Image, UnidentifiedImageError

from sqlalchemy import (
    Column,
    Integer,
    String,
    Text,
    Boolean,
    DateTime,
    ForeignKey,
    inspect,
    text,
)

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.database import Base, engine, SessionLocal, get_db


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

app = FastAPI(title="DermAI Backend")

FRONTEND_URL = os.getenv("DERMAI_FRONTEND_URL", "")

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

if FRONTEND_URL:
    ALLOWED_ORIGINS.append(FRONTEND_URL.rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

password_hash = PasswordHash.recommended()

ADMIN_INVITE_CODE = os.getenv("DERMAI_ADMIN_INVITE_CODE")
AUTH_SECRET = os.getenv("DERMAI_AUTH_SECRET")

if not AUTH_SECRET:
    AUTH_SECRET = secrets.token_urlsafe(48)
    print(
        "WARNING: DERMAI_AUTH_SECRET is not configured. "
        "Existing login tokens will stop working after a restart."
    )


# --------------------------------------------------
# DATABASE MODELS
# --------------------------------------------------

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(50), nullable=False)
    profile_json = Column(Text, nullable=False, default="{}")
    is_active = Column(Boolean, nullable=False, default=True)


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False,
        index=True,
    )

    filename = Column(String(255), nullable=False)
    stored_filename = Column(String(255), nullable=False)

    uploaded_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    status = Column(
        String(50),
        nullable=False,
        default="pending_model",
    )

    prediction = Column(String(255), nullable=True)
    report_json = Column(Text, nullable=True)
class PatientDermatologistAssignment(Base):
    __tablename__ = "patient_dermatologist_assignments"

    id = Column(Integer, primary_key=True, index=True)

    patient_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False,
        index=True,
    )

    dermatologist_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False,
        index=True,
    )

    assigned_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)

    actor_user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=True,
    )

    action = Column(String(100), nullable=False)
    target_type = Column(String(50), nullable=True)
    target_id = Column(String(100), nullable=True)
    details = Column(Text, nullable=False, default="{}")

    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


Base.metadata.create_all(bind=engine)
inspector = inspect(engine)

if "analyses" in inspector.get_table_names():
    existing_analysis_columns = {
        column["name"]
        for column in inspector.get_columns("analyses")
    }

    if "report_json" not in existing_analysis_columns:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "ALTER TABLE analyses "
                    "ADD COLUMN report_json TEXT"
                )
            )

        print("Report storage column added successfully.")
    else:
        print("Report storage column already exists.")
inspector = inspect(engine)

if "users" in inspector.get_table_names():
    existing_columns = {
        column["name"]
        for column in inspector.get_columns("users")
    }

    if "is_active" not in existing_columns:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "ALTER TABLE users "
                    "ADD COLUMN is_active BOOLEAN NOT NULL DEFAULT 1"
                )
            )


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class RegisterData(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    email: EmailStr
    password: str

    role: Literal[
        "patient",
        "ml_engineer",
        "dermatologist",
        "researcher",
        "administrator",
    ]

    admin_invite_code: str | None = None


class LoginData(BaseModel):
    email: EmailStr
    password: str


class AdminUserUpdate(BaseModel):
    role: Literal[
        "patient",
        "ml_engineer",
        "dermatologist",
        "researcher",
        "administrator",
    ] | None = None

    is_active: bool | None = None
class PatientAssignmentData(BaseModel):
    patient_id: int
    dermatologist_id: int
# --------------------------------------------------
# GENERAL HELPERS
# --------------------------------------------------

def public_user(user):
    return {
        "id": user.id,
        "name": user.name,
        "email": user.email,
        "role": user.role,
        "is_active": user.is_active,
    }


def write_audit_log(
    db: Session,
    actor_user_id: int | None,
    action: str,
    target_type: str | None = None,
    target_id: str | int | None = None,
    details: dict | None = None,
):
    entry = AuditLog(
        actor_user_id=actor_user_id,
        action=action,
        target_type=target_type,
        target_id=(
            str(target_id) if target_id is not None else None
        ),
        details=json.dumps(details or {}),
    )

    db.add(entry)


def encode_token(payload: dict) -> str:
    raw = json.dumps(
        payload,
        separators=(",", ":"),
    ).encode("utf-8")

    encoded = base64.urlsafe_b64encode(raw).decode().rstrip("=")

    signature = hmac.new(
        AUTH_SECRET.encode("utf-8"),
        encoded.encode("utf-8"),
        hashlib.sha256,
    ).digest()

    signature_text = (
        base64.urlsafe_b64encode(signature)
        .decode()
        .rstrip("=")
    )

    return f"{encoded}.{signature_text}"


def decode_token(token: str) -> dict:
    try:
        encoded, supplied_signature = token.split(".", 1)

        expected_signature = hmac.new(
            AUTH_SECRET.encode("utf-8"),
            encoded.encode("utf-8"),
            hashlib.sha256,
        ).digest()

        expected_text = (
            base64.urlsafe_b64encode(expected_signature)
            .decode()
            .rstrip("=")
        )

        if not hmac.compare_digest(
            supplied_signature,
            expected_text,
        ):
            raise ValueError("Invalid signature")

        padded = encoded + "=" * (-len(encoded) % 4)

        payload = json.loads(
            base64.urlsafe_b64decode(padded).decode("utf-8")
        )

        if payload.get("exp", 0) < int(time.time()):
            raise ValueError("Token expired")

        return payload

    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired login token.",
        )


def get_current_user(
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Please log in to continue.",
        )

    token = authorization.removeprefix("Bearer ").strip()
    payload = decode_token(token)

    user_id = payload.get("sub")

    if not isinstance(user_id, int):
        raise HTTPException(
            status_code=401,
            detail="Invalid login token.",
        )

    user = db.query(User).filter(User.id == user_id).first()

    if not user or not user.is_active:
        raise HTTPException(
            status_code=401,
            detail="User account is unavailable.",
        )

    return user


def require_admin(
    current_user: User = Depends(get_current_user),
):
    if current_user.role != "administrator":
        raise HTTPException(
            status_code=403,
            detail="Administrator access required.",
        )

    return current_user
def require_role(required_role: str):
    def role_checker(
        current_user: User = Depends(get_current_user),
    ):
        if current_user.role != required_role:
            raise HTTPException(
                status_code=403,
                detail=f"{required_role} access required.",
            )

        return current_user

    return role_checker


# --------------------------------------------------
# HOME
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "DermAI backend is running"
    }


# --------------------------------------------------
# REGISTRATION
# --------------------------------------------------

@app.post("/api/auth/register")
def register(
    data: RegisterData,
    db: Session = Depends(get_db),
):
    email = str(data.email).lower()

    if data.role == "administrator" and ADMIN_INVITE_CODE:
        if (
            not data.admin_invite_code
            or not secrets.compare_digest(
                data.admin_invite_code,
                ADMIN_INVITE_CODE,
            )
        ):
            raise HTTPException(
                status_code=403,
                detail="Invalid administrator invite code.",
            )

    existing = (
        db.query(User)
        .filter(User.email == email)
        .first()
    )

    if existing:
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists.",
        )

    profile = data.model_dump(
        exclude={
            "name",
            "email",
            "password",
            "role",
            "admin_invite_code",
        }
    )

    user = User(
        name=data.name,
        email=email,
        password_hash=password_hash.hash(data.password),
        role=data.role,
        profile_json=json.dumps(profile),
        is_active=True,
    )

    try:
        db.add(user)
        db.flush()

        write_audit_log(
            db,
            actor_user_id=user.id,
            action="account_registered",
            target_type="user",
            target_id=user.id,
            details={"role": user.role},
        )

        db.commit()
        db.refresh(user)

        return {
            "message": "Registration successful",
            "user": public_user(user),
        }

    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists.",
        )


# --------------------------------------------------
# LOGIN
# --------------------------------------------------

@app.post("/api/auth/login")
def login(
    data: LoginData,
    db: Session = Depends(get_db),
):
    email = str(data.email).lower()

    user = (
        db.query(User)
        .filter(User.email == email)
        .first()
    )

    if (
        not user
        or not password_hash.verify(
            data.password,
            user.password_hash,
        )
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password.",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=403,
            detail="This account has been deactivated.",
        )

    token = encode_token({
        "sub": user.id,
        "role": user.role,
        "exp": int(time.time()) + 60 * 60 * 8,
    })

    write_audit_log(
        db,
        actor_user_id=user.id,
        action="login_success",
        target_type="user",
        target_id=user.id,
    )

    db.commit()

    return {
        "message": "Login successful",
        "user": public_user(user),
        "access_token": token,
        "token_type": "bearer",
    }

# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------


# Use persistent storage on Render, or the existing local folder.
UPLOAD_DIR = Path(
    os.getenv(
        "DERMAI_UPLOAD_DIR",
        str(Path(__file__).parent / "uploads")
    )
)

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB

ALLOWED_IMAGE_FORMATS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}

def detect_candidate_regions(image_bytes: bytes):
    """
    Detect multiple candidate regions in an uploaded image
    and prepare an annotated image for the frontend.
    """

    # Decode uploaded image bytes into an OpenCV image.
    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Could not decode uploaded image.")

    # Run multiple-candidate localization.
    result = localize_lesion(image)

    # Convert annotated image into PNG bytes.
    success, encoded_image = cv2.imencode(
        ".png",
        result["localized_image"]
    )

    if not success:
        raise ValueError("Could not encode localized image.")

    # Convert PNG bytes into a data URL for React.
    image_base64 = base64.b64encode(
        encoded_image.tobytes()
    ).decode("utf-8")

    return {
        "lesion_count": result["lesion_count"],
        "candidate_regions": result["detected_lesions"],
        "localized_image": (
            f"data:image/png;base64,{image_base64}"
        )
    }



@app.post("/api/analysis")
async def analyze_skin(
    image: UploadFile = File(...),
    user_email: EmailStr = Form(...),
    db: Session = Depends(get_db),
):
    saved_path = None

    try:
        # 1. CHECK USER
        email = str(user_email).lower()

        user = (
            db.query(User)
            .filter(User.email == email)
            .first()
        )

        if not user or not user.is_active:
            raise HTTPException(
                status_code=404,
                detail="Active user account not found.",
            )

        # 2. READ IMAGE
        image_bytes = await image.read(MAX_IMAGE_SIZE + 1)

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Please upload an image.",
            )

        if len(image_bytes) > MAX_IMAGE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image size must not exceed 10 MB.",
            )

        # 3. IMAGE VALIDATION
        validation = validate_and_assess_image(image_bytes)

        if not validation.get("valid", False):
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "Image validation failed.",
                    "errors": validation.get("errors", []),
                },
            )

        # 4. VERIFY IMAGE FORMAT
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                img.verify()

            with Image.open(BytesIO(image_bytes)) as img:
                image_format = img.format
                image_width, image_height = img.size
                if image_format not in ALLOWED_IMAGE_FORMATS:
                    raise HTTPException(
                        status_code=400,
                        detail="Upload JPEG, PNG or WEBP images only.",
                    )

        except (UnidentifiedImageError, OSError, ValueError):
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid image.",
            )

        # 5. GENERATE UNIQUE FILE NAME
        extension = ALLOWED_IMAGE_FORMATS[image_format]
        stored_name = f"{uuid.uuid4().hex}{extension}"
        saved_path = UPLOAD_DIR / stored_name

        # 6. RUN MULTIPLE-CANDIDATE LESION DETECTION
        try:
            lesion_detection = await run_in_threadpool(
                detect_candidate_regions,
                image_bytes,
            )

        except Exception as detection_error:
            print(
                "Lesion localization error:",
                repr(detection_error)
            )

            raise HTTPException(
                status_code=500,
                detail="Lesion localization failed. Please try again.",
            )

        # 6. RUN THE TRAINED MODEL
        try:
            result = await run_in_threadpool(
                predict_skin_lesion,
                image_bytes,
            )

        except Exception as prediction_error:
            print("Model prediction error:", repr(prediction_error))

            raise HTTPException(
                status_code=500,
                detail="AI prediction failed. Please try again.",
            )

        predicted_class = result["prediction"]
        confidence = result["confidence"]
        probabilities = result["probabilities"]
        top_predictions = result["top_predictions"]
                # 7. GENERATE GRAD-CAM EXPLAINABILITY
        try:
            from backend.prediction import preprocess_image

            processed_image = await run_in_threadpool(
                preprocess_image,
                image_bytes,
            )

            predicted_index = list(
                result["probabilities"].keys()
            ).index(predicted_class)

            gradcam_heatmap = await run_in_threadpool(
                generate_gradcam,
                processed_image,
                predicted_index,
            )

            gradcam_overlay = await run_in_threadpool(
                generate_gradcam_overlay,
                image_bytes,
                gradcam_heatmap,
            )

        except Exception as explainability_error:
            print(
                "Grad-CAM generation error:",
                repr(explainability_error),
            )
            gradcam_overlay = None

        # 8. GENERATE SALIENCY MAP
        try:
            saliency_map = await run_in_threadpool(
                generate_saliency_map,
                processed_image,
                predicted_index,
            )

            saliency_overlay = await run_in_threadpool(
                generate_saliency_overlay,
                image_bytes,
                saliency_map,
            )

        except Exception as saliency_error:
            print(
                "Saliency Map generation error:",
                repr(saliency_error),
            )
            saliency_overlay = None

        # 9. GENERATE FEATURE ACTIVATION MAP
        try:
            feature_activation_map = await run_in_threadpool(
                generate_feature_activation_map,
                processed_image,
            )

            feature_activation_overlay = await run_in_threadpool(
                generate_feature_activation_overlay,
                image_bytes,
                feature_activation_map,
            )

        except Exception as activation_error:
            print(
                "Feature Activation Map generation error:",
                repr(activation_error),
            )
            feature_activation_overlay = None

        # 7. BUILD MODULE 8 RISK ASSESSMENT

        # Retrieve previous analyses for this user.
        # This happens before saving the current analysis.
        previous_records = (
            db.query(Analysis)
            .filter(Analysis.user_id == user.id)
            .order_by(Analysis.id.desc())
            .all()
        )

        previous_history = [
            {
                "prediction": item.prediction,
                "analysis_id": item.id,
                "uploaded_at": (
                    item.uploaded_at.isoformat()
                    if item.uploaded_at else None
                ),
            }
            for item in previous_records
        ]

        risk_assessment = build_risk_assessment(
            prediction_result=result,
            image_validation=validation,
            lesion_detection=lesion_detection,
            history=previous_history,
        )
        # Generate notifications for this analysis
        notifications = build_analysis_notifications(
            prediction_result=result,
            image_validation=validation,
            risk_assessment=risk_assessment,
            analysis_id=None,
            low_confidence_threshold=None,
            report_generated=False,
            follow_up_due=False,
)
        # 7. SAVE IMAGE
        saved_path.write_bytes(image_bytes)


        # 8. SAVE PREDICTION AND COMPLETE REPORT IN DATABASE
        prediction_text = (
            f"{predicted_class} ({confidence:.2f}%)"
        )
        record = Analysis(
            user_id=user.id,
            filename=(
                Path(image.filename or "uploaded_image").name
            )[:255],
            stored_filename=stored_name,
            status="completed",
            prediction=prediction_text,
        )

        db.add(record)

        # Obtain the case ID before building the report.
        db.flush()

        analysis_completed_at = datetime.now(timezone.utc).isoformat()

        # Extract the risk category from the assessment.
        risk_category = "Not established"

        if isinstance(risk_assessment, dict):
            category_data = risk_assessment.get("risk_assessment", {})
            if isinstance(category_data, dict):
                risk_category = category_data.get(
                    "category",
                    "Not established"
            )

        #       Build the complete report from the results already calculated.
        report = {
            "report_schema_version": "1.0",
            "case_id": record.id,
            "image_info": {
                "filename": record.filename,
                "format": image_format,
                "width": image_width,
                "height": image_height,
                "size_bytes": len(image_bytes),
            },

            "analysis_date": analysis_completed_at,

            "image_quality": {
                "valid": validation.get("valid", False),
                "suitable_for_analysis": validation.get(
                    "suitable_for_analysis", False
                ),
                "quality_status": validation.get(
                    "quality_status", "Not assessed"
                ),
                "errors": validation.get("errors", []),
                "warnings": validation.get("warnings", []),
                "quality": validation.get("quality", {}),
                "metrics": validation.get("metrics", {}),
            },

            "prediction": {
                "predicted_condition": predicted_class,
                "confidence_score": confidence,
                "probabilities": probabilities,
                "top_predictions": top_predictions,
            },

            "lesion_detection": {
                "lesion_count": lesion_detection.get("lesion_count"),
                "candidate_regions": lesion_detection.get(
                    "candidate_regions", []
                ),
            },

            "explainability_visualization": {
                "localized_image": lesion_detection.get(
                    "localized_image"
                ),
                "gradcam_overlay": gradcam_overlay,
                "description": (
                    "Candidate-region localization visualization. "
                    "It is not a confirmed segmentation mask or Grad-CAM map."
                ),
            },

            "risk_assessment": risk_assessment,
            "risk_category": risk_category,
            "notifications": notifications,
            "model_version": (
                "Not explicitly recorded by the current prediction pipeline"
            ),

            "analysis_summary": (
                f"The AI model predicted {predicted_class} "
                f"with a reported confidence score of {confidence:.2f}%. "
                "This result is intended for research support and "
                "requires appropriate professional interpretation."
            ),

            "disclaimer": (
                "This is AI-assisted analysis and is not a standalone "
                "medical diagnosis. The reported confidence score is "
                "not a calibrated clinical probability or measure of severity. "
                "Consult a qualified dermatologist for medical evaluation."
            ),
        }

        # Convert NumPy values, if present, into JSON-compatible values.
        record.report_json = json.dumps(
            report,
            ensure_ascii=False,
            default=lambda value: (
                value.tolist() if hasattr(value, "tolist")
                else value.item() if hasattr(value, "item")
                else str(value)
            ),
        )

        # Save the case and report together.
        db.commit()
        db.refresh(record)


                # 9. RETURN PREDICTION, QUALITY REPORT AND RISK ASSESSMENT
        return {
            "message": "Image prediction completed successfully.",

            "analysis_id": record.id,
            "filename": record.filename,
            "uploaded_at": (
                record.uploaded_at.isoformat()
                if record.uploaded_at else None
            ),

            "status": record.status,
            "prediction": record.prediction,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": probabilities,
            "top_predictions": top_predictions,

            "lesion_detection": {
                "lesion_count": lesion_detection["lesion_count"],
                "candidate_regions": lesion_detection["candidate_regions"],
                "localized_image": lesion_detection["localized_image"],
            },
            "explainability_visualization": {
                "gradcam_overlay": gradcam_overlay,
                "description": (
                    "Grad-CAM highlights image regions "
                    "that influenced the AI prediction. "
                    "It does not establish clinical correctness."
                ),
            },
            "image_validation": {
                "valid": validation.get("valid", False),
                "suitable_for_analysis": validation.get(
                    "suitable_for_analysis", False
                ),
                "quality_status": validation.get(
                    "quality_status", "Not assessed"
                ),
                "errors": validation.get("errors", []),
                "warnings": validation.get("warnings", []),
                "quality": validation.get("quality", {}),
                "metrics": validation.get("metrics", {}),
            },

            "risk_assessment": risk_assessment,
            "notifications": notifications,
        }
    except HTTPException:
        db.rollback()

        if saved_path and saved_path.exists():
            saved_path.unlink()

        raise

    except Exception as error:
        db.rollback()

        if saved_path and saved_path.exists():
            saved_path.unlink()

        print("Image upload error:", repr(error))

        raise HTTPException(
            status_code=500,
            detail="Could not process and save the image.",
        )

    finally:
        await image.close()

# --------------------------------------------------
# ANALYSIS HISTORY
# --------------------------------------------------

@app.get("/api/analysis/history")
def get_analysis_history(
    user_email: EmailStr,
    db: Session = Depends(get_db),
):
    email = str(user_email).lower()

    user = (
        db.query(User)
        .filter(User.email == email)
        .first()
    )

    if not user:
        raise HTTPException(
            status_code=404,
            detail="User account not found.",
        )

    records = (
        db.query(Analysis)
        .filter(Analysis.user_id == user.id)
        .order_by(Analysis.id.desc())
        .all()
    )

    return {
        "history": [
            {
                "analysis_id": item.id,
                "filename": item.filename,
                "uploaded_at": (
                    item.uploaded_at.isoformat()
                    if item.uploaded_at else None
                ),
                "status": item.status,
                "prediction": item.prediction,
            }
            for item in records
        ]
    }
# --------------------------------------------------
# VIEW SAVED ANALYSIS REPORT
# --------------------------------------------------

@app.get("/api/analysis/{analysis_id}/report")
def view_analysis_report(
    analysis_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    analysis = (
        db.query(Analysis)
        .filter(
            Analysis.id == analysis_id,
            Analysis.user_id == current_user.id
        )
        .first()
    )

    if not analysis:
        raise HTTPException(
            status_code=404,
            detail="Analysis case not found."
        )

    if not analysis.report_json:
        raise HTTPException(
            status_code=404,
            detail="No saved report is available for this case."
        )

    try:
        report = json.loads(analysis.report_json)

    except (json.JSONDecodeError, TypeError):
        raise HTTPException(
            status_code=500,
            detail="Saved analysis report is invalid."
        )

    return report
# --------------------------------------------------
# DOWNLOAD ANALYSIS REPORT AS PDF
# --------------------------------------------------

@app.get("/api/analysis/{analysis_id}/report.pdf")
def download_analysis_report(
    analysis_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    analysis = (
        db.query(Analysis)
        .filter(
            Analysis.id == analysis_id,
            Analysis.user_id == current_user.id
        )
        .first()
    )

    if not analysis:
        raise HTTPException(
            status_code=404,
            detail="Analysis case not found."
        )

    if not analysis.report_json:
        raise HTTPException(
            status_code=404,
            detail="No saved report is available for this case."
        )

    try:
        report = json.loads(analysis.report_json)
    except (json.JSONDecodeError, TypeError):
        raise HTTPException(
            status_code=500,
            detail="Saved analysis report is invalid."
        )

    if not analysis.stored_filename:
        raise HTTPException(
            status_code=404,
            detail="Original uploaded image is unavailable."
        )

    upload_root = UPLOAD_DIR.resolve()

    image_path = (
        upload_root / Path(analysis.stored_filename).name
    ).resolve()

    if image_path.parent != upload_root:
        raise HTTPException(
            status_code=400,
            detail="Invalid uploaded image path."
        )

    if not image_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Original uploaded image was not found."
        )

    try:
        pdf_bytes = generate_analysis_pdf(
            report=report,
            image_path=image_path
        )

    except Exception as error:
        print("PDF generation error:", repr(error))

        raise HTTPException(
            status_code=500,
            detail="Unable to generate PDF report."
        )

    filename = f"DermAI_Case_{analysis.id}.pdf"

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition":
                f'attachment; filename="{filename}"'
        }
    )
# --------------------------------------------------
# HELPER: CONVERT SAVED REPORT INTO CSV ROWS
# --------------------------------------------------

def flatten_report_for_csv(data, parent_key="", rows=None):

    if rows is None:
        rows = []

    if isinstance(data, dict):

        for key, value in data.items():

            new_key = f"{parent_key}.{key}" if parent_key else str(key)

            # Do not place large base64 image data inside CSV
            if key == "localized_image":
                rows.append({
                    "Field": new_key,
                    "Value": "Image visualization is available in PDF export"
                })

            elif isinstance(value, dict):
                flatten_report_for_csv(value, new_key, rows)

            elif isinstance(value, list):
                rows.append({
                    "Field": new_key,
                    "Value": json.dumps(
                        value,
                        ensure_ascii=False,
                        default=str
                    )
                })

            else:
                rows.append({
                    "Field": new_key,
                    "Value": "" if value is None else str(value)
                })

    else:
        rows.append({
            "Field": parent_key,
            "Value": str(data)
        })

    return rows
# --------------------------------------------------
# DOWNLOAD ANALYSIS REPORT AS CSV
# --------------------------------------------------

@app.get("/api/analysis/{analysis_id}/report.csv")
def download_analysis_csv(
    analysis_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):

    analysis = (
        db.query(Analysis)
        .filter(
            Analysis.id == analysis_id,
            Analysis.user_id == current_user.id
        )
        .first()
    )

    if not analysis:
        raise HTTPException(
            status_code=404,
            detail="Analysis case not found."
        )

    if not analysis.report_json:
        raise HTTPException(
            status_code=404,
            detail="No saved report is available for this case."
        )

    try:
        report = json.loads(analysis.report_json)

    except (json.JSONDecodeError, TypeError):
        raise HTTPException(
            status_code=500,
            detail="Saved analysis report is invalid."
        )

    csv_output = StringIO(newline="")

    writer = csv.writer(csv_output)

    writer.writerow(["Field", "Value"])

    rows = flatten_report_for_csv(report)

    for row in rows:
        writer.writerow([
            row["Field"],
            row["Value"]
        ])

    csv_content = "\ufeff" + csv_output.getvalue()

    filename = f"DermAI_Case_{analysis.id}.csv"

    return StreamingResponse(
        iter([csv_content]),
        media_type="text/csv",
        headers={
            "Content-Disposition":
                f'attachment; filename="{filename}"'
        }
    )
# --------------------------------------------------
# DOWNLOAD ANALYSIS REPORT AS JSON
# --------------------------------------------------

@app.get("/api/analysis/{analysis_id}/report.json")
def download_analysis_json(
    analysis_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):

    analysis = (
        db.query(Analysis)
        .filter(
            Analysis.id == analysis_id,
            Analysis.user_id == current_user.id
        )
        .first()
    )

    if not analysis:
        raise HTTPException(
            status_code=404,
            detail="Analysis case not found."
        )

    if not analysis.report_json:
        raise HTTPException(
            status_code=404,
            detail="No saved report is available for this case."
        )

    try:
        report = json.loads(analysis.report_json)

    except (json.JSONDecodeError, TypeError):
        raise HTTPException(
            status_code=500,
            detail="Saved analysis report is invalid."
        )

    json_content = json.dumps(
        report,
        ensure_ascii=False,
        indent=4
    )

    filename = f"DermAI_Case_{analysis.id}.json"

    return Response(
        content=json_content.encode("utf-8"),
        media_type="application/json",
        headers={
            "Content-Disposition":
                f'attachment; filename="{filename}"'
        }
    )
# ------------ffrom fastapi.responses import Response--------------------------------------
# ADMIN: LIST USERS
# GET /api/admin/users
# --------------------------------------------------

@app.get("/api/admin/users")
def admin_list_users(
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    users = db.query(User).order_by(User.id.desc()).all()

    return {
        "users": [public_user(user) for user in users]
    }


# --------------------------------------------------
# ADMIN: UPDATE USER ROLE / ACCOUNT STATUS
# PATCH /api/admin/users/{user_id}
# --------------------------------------------------

@app.patch("/api/admin/users/{user_id}")
def admin_update_user(
    user_id: int,
    data: AdminUserUpdate,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    target = (
        db.query(User)
        .filter(User.id == user_id)
        .first()
    )

    if not target:
        raise HTTPException(
            status_code=404,
            detail="User not found.",
        )

    changes = data.model_dump(exclude_unset=True)

    if not changes:
        raise HTTPException(
            status_code=400,
            detail="No changes were provided.",
        )

    # Prevent an administrator from disabling or demoting
    # their own account through this endpoint.
    if target.id == admin.id:
        if changes.get("is_active") is False:
            raise HTTPException(
                status_code=400,
                detail="You cannot deactivate your own account.",
            )

        if (
            "role" in changes
            and changes["role"] != "administrator"
        ):
            raise HTTPException(
                status_code=400,
                detail="You cannot remove your own administrator role.",
            )

    # Do not allow the last active administrator to be removed.
    removing_admin = (
        target.role == "administrator"
        and (
            (
                changes.get("role") is not None
                and changes["role"] != "administrator"
            )
            or changes.get("is_active") is False
        )
    )

    if removing_admin:
        active_admin_count = (
            db.query(User)
            .filter(
                User.role == "administrator",
                User.is_active.is_(True),
            )
            .count()
        )

        if active_admin_count <= 1:
            raise HTTPException(
                status_code=400,
                detail="At least one active administrator must remain.",
            )

    old_values = {
        key: getattr(target, key)
        for key in changes
    }

    for key, value in changes.items():
        setattr(target, key, value)

    write_audit_log(
        db,
        actor_user_id=admin.id,
        action="user_updated",
        target_type="user",
        target_id=target.id,
        details={
            "before": old_values,
            "after": changes,
        },
    )

    db.commit()
    db.refresh(target)

    return {
        "message": "User updated successfully.",
        "user": public_user(target),
    }
# --------------------------------------------------
# ADMIN: ASSIGN PATIENT TO DERMATOLOGIST
# --------------------------------------------------

@app.post("/api/admin/patient-assignments")
def admin_assign_patient(
    data: PatientAssignmentData,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    patient = (
        db.query(User)
        .filter(
            User.id == data.patient_id,
            User.role == "patient",
            User.is_active.is_(True),
        )
        .first()
    )

    if not patient:
        raise HTTPException(
            status_code=404,
            detail="Active patient account not found.",
        )

    dermatologist = (
        db.query(User)
        .filter(
            User.id == data.dermatologist_id,
            User.role == "dermatologist",
            User.is_active.is_(True),
        )
        .first()
    )

    if not dermatologist:
        raise HTTPException(
            status_code=404,
            detail="Active dermatologist account not found.",
        )

    existing = (
        db.query(PatientDermatologistAssignment)
        .filter(
            PatientDermatologistAssignment.patient_id == patient.id,
            PatientDermatologistAssignment.dermatologist_id == dermatologist.id,
        )
        .first()
    )

    if existing:
        raise HTTPException(
            status_code=409,
            detail="This patient is already assigned to this dermatologist.",
        )

    assignment = PatientDermatologistAssignment(
        patient_id=patient.id,
        dermatologist_id=dermatologist.id,
    )

    db.add(assignment)

    write_audit_log(
        db,
        actor_user_id=admin.id,
        action="patient_assigned_to_dermatologist",
        target_type="patient",
        target_id=patient.id,
        details={
            "dermatologist_id": dermatologist.id,
        },
    )

    db.commit()
    db.refresh(assignment)

    return {
        "message": "Patient assigned successfully.",
        "assignment_id": assignment.id,
        "patient_id": patient.id,
        "dermatologist_id": dermatologist.id,
    }

# --------------------------------------------------
# ADMIN: LIST ALL ANALYSES
# GET /api/admin/analyses
# --------------------------------------------------

@app.get("/api/admin/analyses")
def admin_list_analyses(
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    records = (
        db.query(Analysis, User)
        .join(User, Analysis.user_id == User.id)
        .order_by(Analysis.id.desc())
        .all()
    )

    return {
        "analyses": [
            {
                "analysis_id": analysis.id,
                "user_id": user.id,
                "user_name": user.name,
                "user_email": user.email,
                "filename": analysis.filename,
                "uploaded_at": (
                    analysis.uploaded_at.isoformat()
                    if analysis.uploaded_at else None
                ),
                "status": analysis.status,
                "prediction": analysis.prediction,
            }
            for analysis, user in records
        ]
    }

@app.get("/api/dermatologist/dashboard")
def dermatologist_dashboard(
    dermatologist: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if dermatologist.role != "dermatologist":
        raise HTTPException(
            status_code=403,
            detail="Dermatologist access required.",
        )

    assignments = (
        db.query(PatientDermatologistAssignment, User)
        .join(
            User,
            PatientDermatologistAssignment.patient_id == User.id,
        )
        .filter(
            PatientDermatologistAssignment.dermatologist_id
            == dermatologist.id,
            User.role == "patient",
            User.is_active.is_(True),
        )
        .all()
    )

    patients = []
    patient_ids = []

    for assignment, patient in assignments:
        patient_ids.append(patient.id)

        patients.append({
            "patient_id": patient.id,
            "patient_name": patient.name,
            "patient_email": patient.email,
            "assigned_at": (
                assignment.assigned_at.isoformat()
                if assignment.assigned_at else None
            ),
        })

    if not patient_ids:
        return {
            "patients": [],
            "analyses": [],
            "statistics": {
                "total_patients": 0,
                "total_analyses": 0,
                "completed_analyses": 0,
            },
        }

    records = (
        db.query(Analysis, User)
        .join(User, Analysis.user_id == User.id)
        .filter(Analysis.user_id.in_(patient_ids))
        .order_by(Analysis.id.desc())
        .all()
    )

    analyses = []

    for analysis, patient in records:
        report = {}

        if analysis.report_json:
            try:
                report = json.loads(analysis.report_json)
            except (json.JSONDecodeError, TypeError):
                report = {}

        prediction_data = report.get("prediction") or {}
        image_quality = report.get("image_quality") or {}

        analyses.append({
            "analysis_id": analysis.id,
            "patient_id": patient.id,
            "patient_name": patient.name,
            "patient_email": patient.email,
            "filename": analysis.filename,
            "uploaded_at": (
                analysis.uploaded_at.isoformat()
                if analysis.uploaded_at else None
            ),
            "status": analysis.status,
            "prediction": analysis.prediction,
            "predicted_condition": prediction_data.get(
                "predicted_condition"
            ),
            "confidence_score": prediction_data.get(
                "confidence_score"
            ),
            "risk_category": report.get("risk_category"),
            "image_quality_status": image_quality.get(
                "quality_status"
            ),
        })

    return {
        "patients": patients,
        "analyses": analyses,
        "statistics": {
            "total_patients": len(patients),
            "total_analyses": len(analyses),
            "completed_analyses": sum(
                1 for item in analyses
                if item["status"] == "completed"
            ),
        },
    }

# --------------------------------------------------
# DERMATOLOGIST: DASHBOARD
# --------------------------------------------------

@app.get("/api/dermatologist/dashboard")
def dermatologist_dashboard(
    doctor: User = Depends(require_role("dermatologist")),
    db: Session = Depends(get_db),
):
    records = (
        db.query(Analysis, User)
        .join(User, Analysis.user_id == User.id)
        .join(
            PatientDermatologistAssignment,
            PatientDermatologistAssignment.patient_id == User.id,
        )
        .filter(
            PatientDermatologistAssignment.dermatologist_id == doctor.id
        )
        .order_by(Analysis.id.desc())
        .all()
    )

    total_cases = len(records)
    disease_distribution = {}
    confidence_scores = []
    recent_cases = []

    for analysis, patient in records:
        prediction = analysis.prediction or "Unknown"
        disease = prediction.split(" (")[0]

        disease_distribution[disease] = (
            disease_distribution.get(disease, 0) + 1
        )

        if "(" in prediction and "%" in prediction:
            try:
                confidence = float(
                    prediction.split("(")[1].replace("%)", "")
                )
                confidence_scores.append(confidence)
            except (ValueError, IndexError):
                pass

        if len(recent_cases) < 10:
            recent_cases.append({
                "case_id": analysis.id,
                "patient_name": patient.name,
                "prediction": prediction,
                "status": analysis.status,
                "uploaded_at": (
                    analysis.uploaded_at.isoformat()
                    if analysis.uploaded_at else None
                ),
            })

    average_confidence = (
        round(sum(confidence_scores) / len(confidence_scores), 2)
        if confidence_scores else None
    )

    return {
        "total_cases": total_cases,
        "cases_requiring_review": None,
        "disease_distribution": disease_distribution,
        "average_confidence": average_confidence,
        "recent_cases": recent_cases,
    }
@app.get("/api/researcher/dashboard")
def researcher_dashboard(
    researcher: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if researcher.role != "researcher":
        raise HTTPException(
            status_code=403,
            detail="Medical Researcher access required."
        )

    records = (
        db.query(Analysis, User)
        .join(User, Analysis.user_id == User.id)
        .filter(User.is_active.is_(True))
        .order_by(Analysis.uploaded_at.desc())
        .all()
    )

    disease_counts = {}
    monthly_counts = {}
    quality_counts = {}
    status_counts = {}
    patient_ids = set()

    completed_count = 0

    for analysis, patient in records:
        patient_ids.add(patient.id)

        status = analysis.status or "Unknown"
        status_counts[status] = status_counts.get(status, 0) + 1

        if status.lower() == "completed":
            completed_count += 1

        report = {}

        if analysis.report_json:
            try:
                report = json.loads(analysis.report_json)
            except (json.JSONDecodeError, TypeError):
                report = {}

        prediction_data = report.get("prediction") or {}

        condition = prediction_data.get("predicted_condition")

        if not condition and analysis.prediction:
            condition = analysis.prediction.split(" (")[0]

        if condition:
            disease_counts[condition] = (
                disease_counts.get(condition, 0) + 1
            )

        if analysis.uploaded_at:
            month = analysis.uploaded_at.strftime("%Y-%m")
            monthly_counts[month] = monthly_counts.get(month, 0) + 1

        image_quality = report.get("image_quality") or {}
        quality_status = image_quality.get("quality_status")

        if quality_status:
            quality_counts[quality_status] = (
                quality_counts.get(quality_status, 0) + 1
            )

    return {
        "statistics": {
            "total_analyses": len(records),
            "patients_represented": len(patient_ids),
            "disease_categories": len(disease_counts),
            "completed_analyses": completed_count,
        },
        "disease_distribution": [
            {"condition": condition, "count": count}
            for condition, count in sorted(disease_counts.items())
        ],
        "monthly_trends": [
            {"month": month, "count": count}
            for month, count in sorted(monthly_counts.items())
        ],
        "image_quality_distribution": [
            {"status": status, "count": count}
            for status, count in sorted(quality_counts.items())
        ],
        "analysis_status_distribution": [
            {"status": status, "count": count}
            for status, count in sorted(status_counts.items())
        ],
    }

@app.get("/api/ml-engineer/dashboard")
def ml_engineer_dashboard(
    engineer: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if engineer.role != "ml_engineer":
        raise HTTPException(
            status_code=403,
            detail="ML Engineer access required."
        )

    records = (
        db.query(Analysis, User)
        .join(User, Analysis.user_id == User.id)
        .filter(User.is_active.is_(True))
        .order_by(Analysis.uploaded_at.desc())
        .all()
    )

    total_inferences = len(records)
    successful_inferences = 0
    failed_inferences = 0

    prediction_counts = {}
    model_versions = {}
    monthly_counts = {}
    recent_inferences = []

    for analysis, patient in records:
        status = (analysis.status or "unknown").lower()

        if status == "completed":
            successful_inferences += 1
        elif status in ("failed", "error"):
            failed_inferences += 1

        report = {}

        if analysis.report_json:
            try:
                report = json.loads(analysis.report_json)
            except (json.JSONDecodeError, TypeError):
                report = {}

        prediction_data = report.get("prediction") or {}
        condition = prediction_data.get("predicted_condition")

        if not condition and analysis.prediction:
            condition = analysis.prediction.split(" (")[0]

        if condition:
            prediction_counts[condition] = (
                prediction_counts.get(condition, 0) + 1
            )

        model_version = report.get("model_version")

        if model_version:
            model_versions[model_version] = (
                model_versions.get(model_version, 0) + 1
            )

        if analysis.uploaded_at:
            month = analysis.uploaded_at.strftime("%Y-%m")
            monthly_counts[month] = monthly_counts.get(month, 0) + 1

        recent_inferences.append({
            "case_id": analysis.id,
            "date": (
                analysis.uploaded_at.isoformat()
                if analysis.uploaded_at else None
            ),
            "status": analysis.status,
            "prediction": condition or "Not available",
            "model_version": model_version or "Not recorded",
        })

    return {
        "statistics": {
            "total_inferences": total_inferences,
            "successful_inferences": successful_inferences,
            "failed_inferences": failed_inferences,
            "model_versions_used": len(model_versions),
        },
        "prediction_distribution": [
            {"condition": condition, "count": count}
            for condition, count in sorted(prediction_counts.items())
        ],
        "model_usage": [
            {"model_version": version, "count": count}
            for version, count in sorted(model_versions.items())
        ],
        "inference_trends": [
            {"month": month, "count": count}
            for month, count in sorted(monthly_counts.items())
        ],
        "recent_inferences": recent_inferences[:10],
    }
# --------------------------------------------------
# ADMIN: AUDIT LOGS
# GET /api/admin/audit-logs
# --------------------------------------------------

@app.get("/api/admin/audit-logs")
def admin_list_audit_logs(
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    logs = (
        db.query(AuditLog)
        .order_by(AuditLog.id.desc())
        .limit(500)
        .all()
    )

    return {
        "audit_logs": [
            {
                "id": log.id,
                "actor_user_id": log.actor_user_id,
                "action": log.action,
                "target_type": log.target_type,
                "target_id": log.target_id,
                "details": json.loads(log.details or "{}"),
                "created_at": (
                    log.created_at.isoformat()
                    if log.created_at else None
                ),
            }
            for log in logs
        ]
    }
