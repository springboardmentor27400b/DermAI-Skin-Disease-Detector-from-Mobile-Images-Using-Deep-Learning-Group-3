import os
import logging
import math
import csv
import json
import warnings
from io import BytesIO, StringIO
from pathlib import Path
from datetime import date, datetime, timedelta, timezone
from contextlib import asynccontextmanager
from typing import Literal

import jwt
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
import cv2
import numpy as np
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    field_validator,
    model_validator,
)
from pwdlib import PasswordHash
from dotenv import load_dotenv
from torchvision import models, transforms

from database import get_db_connection
from segmentation.inference.segmentation_service import run_all_segmentations
from explainability.service import generate_explanations


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "dermai_model.pth"
RELEVANCE_MODEL_PATH = Path(
    os.getenv(
        "DERMAI_RELEVANCE_MODEL_PATH",
        str(
            PROJECT_ROOT.parent
            / "dermai_relevance_dataset"
            / "models"
            / "binary_relevance"
            / "best.pt"
        ),
    )
)

DEVICE = torch.device("cpu")
model = None
class_names = []
image_relevance_model: nn.Module | None = None
image_relevance_accept_threshold: float | None = None
image_relevance_reject_threshold: float | None = None
logger = logging.getLogger(__name__)

SECRET_KEY = os.getenv("JWT_SECRET_KEY")
if not SECRET_KEY:
    raise RuntimeError("JWT_SECRET_KEY is missing from .env")

ALGORITHM = "HS256"
MODEL_VERSION = os.getenv("DERMAI_MODEL_VERSION", "resnet18-unversioned")
password_hash = PasswordHash.recommended()
oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/auth/token",
    auto_error=False,
)
UserRole = Literal["patient", "clinician", "researcher", "ml_engineer", "admin"]

IMAGE_SIZE = 224
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MIN_IMAGE_WIDTH = 512
MIN_IMAGE_HEIGHT = 512
SUPPORTED_IMAGE_MIME_TYPES = {
    "image/jpeg": "JPEG",
    "image/jpg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
}
SUPPORTED_IMAGE_FORMATS = frozenset(SUPPORTED_IMAGE_MIME_TYPES.values())

def calculate_image_quality_metrics(image: Image.Image) -> dict:
    """
    Calculate technical image measurements only.
    These values are not clinical quality or disease-risk assessments.
    """
    grayscale = np.asarray(image.convert("L"), dtype=np.uint8)

    blur_score = float(
        cv2.Laplacian(grayscale, cv2.CV_64F).var()
    )
    brightness_mean = float(np.mean(grayscale))
    contrast_std = float(np.std(grayscale))

    return {
        "measurement_status": "metrics_calculated_thresholds_not_validated",
        "measurement_method": "opencv_laplacian_and_grayscale_statistics",
        "resolution_width": int(image.width),
        "resolution_height": int(image.height),
        "blur_laplacian_variance": round(blur_score, 4),
        "brightness_mean": round(brightness_mean, 4),
        "contrast_grayscale_std": round(contrast_std, 4),
        "clinical_quality_assessment": "not_established",
    }


image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# --------------------------------------------------
# 2. Load the trained AI model
# --------------------------------------------------
def load_ai_model():
    global model, class_names

    if not MODEL_PATH.is_file():
        print(f"WARNING: AI model not found at {MODEL_PATH}")
        print("Authentication and other API routes remain available.")
        return

    try:
        checkpoint = torch.load(
            str(MODEL_PATH),
            map_location=DEVICE,
            weights_only=True,
        )

        saved_classes = checkpoint.get("classes")
        if not isinstance(saved_classes, list) or not saved_classes:
            raise ValueError("Model checkpoint has no valid class list.")

        if checkpoint.get("architecture") != "resnet18":
            raise ValueError("Unexpected model architecture.")

        if checkpoint.get("image_size") != IMAGE_SIZE:
            raise ValueError("Unexpected model image size.")

        network = models.resnet18(weights=None)
        network.fc = nn.Linear(
            network.fc.in_features,
            len(saved_classes),
        )
        network.load_state_dict(checkpoint["model_state_dict"])
        network.to(DEVICE)
        network.eval()

        model = network
        class_names = saved_classes

        print("DermAI AI model loaded successfully.")
        print("Model file:", MODEL_PATH)
        print("Categories:", class_names)

    except Exception as error:
        model = None
        class_names = []
        print("ERROR: Could not load the DermAI AI model:", str(error))


def load_image_relevance_model() -> None:
    global image_relevance_model
    global image_relevance_accept_threshold
    global image_relevance_reject_threshold

    image_relevance_model = None
    image_relevance_accept_threshold = None
    image_relevance_reject_threshold = None
    if not RELEVANCE_MODEL_PATH.is_file():
        logger.warning(
            "Image relevance model is missing at %s; analysis will fail closed.",
            RELEVANCE_MODEL_PATH,
        )
        return

    try:
        checkpoint = torch.load(
            str(RELEVANCE_MODEL_PATH),
            map_location=DEVICE,
            weights_only=True,
        )
        if not isinstance(checkpoint, dict):
            raise ValueError("Relevance checkpoint must be a mapping.")
        if checkpoint.get("architecture") != "resnet18":
            raise ValueError("Unexpected relevance model architecture.")
        if checkpoint.get("classes") != ["unrelated", "suitable"]:
            raise ValueError("Unexpected relevance class mapping.")
        if checkpoint.get("image_size") != IMAGE_SIZE:
            raise ValueError("Unexpected relevance image size.")

        thresholds = checkpoint.get("thresholds")
        if not isinstance(thresholds, dict):
            raise ValueError("Relevance checkpoint has no thresholds.")
        accept_threshold = thresholds.get("accept")
        reject_threshold = thresholds.get("reject")
        if (
            isinstance(accept_threshold, bool)
            or not isinstance(accept_threshold, (int, float))
            or isinstance(reject_threshold, bool)
            or not isinstance(reject_threshold, (int, float))
        ):
            raise ValueError("Relevance thresholds must be numeric.")
        accept_threshold = float(accept_threshold)
        reject_threshold = float(reject_threshold)
        if (
            not math.isfinite(accept_threshold)
            or not math.isfinite(reject_threshold)
            or not 0 <= reject_threshold < accept_threshold <= 1
        ):
            raise ValueError("Relevance thresholds are invalid.")

        state_dict = checkpoint.get("model_state_dict")
        if not isinstance(state_dict, dict):
            raise ValueError("Relevance checkpoint has no model state.")
        network = models.resnet18(weights=None)
        network.fc = nn.Linear(network.fc.in_features, 2)
        network.load_state_dict(state_dict)
        network.to(DEVICE)
        network.eval()

        image_relevance_model = network
        image_relevance_accept_threshold = accept_threshold
        image_relevance_reject_threshold = reject_threshold
        logger.info("Image relevance model loaded from %s.", RELEVANCE_MODEL_PATH)
    except Exception:
        logger.exception(
            "Could not load the image relevance model from %s.",
            RELEVANCE_MODEL_PATH,
        )


def classify_image_relevance(input_tensor: torch.Tensor) -> dict[str, str]:
    if (
        image_relevance_model is None
        or image_relevance_accept_threshold is None
        or image_relevance_reject_threshold is None
    ):
        return {
            "status": "unavailable",
            "message": (
                "The relevance classifier is unavailable. "
                "No disease prediction was made."
            ),
        }

    try:
        with torch.inference_mode():
            logits = image_relevance_model(input_tensor)
            if (
                not isinstance(logits, torch.Tensor)
                or logits.ndim != 2
                or tuple(logits.shape) != (1, 2)
            ):
                raise ValueError("Relevance model returned invalid logits.")
            suitable_probability = float(torch.softmax(logits, dim=1)[0, 1].item())
        if not math.isfinite(suitable_probability):
            raise ValueError("Relevance model returned a non-finite probability.")
    except Exception:
        logger.exception("Image relevance prediction failed.")
        return {
            "status": "unavailable",
            "message": (
                "The relevance classifier could not evaluate this image. "
                "No disease prediction was made."
            ),
        }

    if suitable_probability <= image_relevance_reject_threshold:
        return {
            "status": "unrelated",
            "message": (
                "The image is unrelated to skin-lesion analysis. "
                "No disease prediction was made."
            ),
        }
    if suitable_probability >= image_relevance_accept_threshold:
        return {
            "status": "suitable",
            "message": "The image passed the relevance check.",
        }
    return {
        "status": "uncertain",
        "message": (
            "The relevance classifier is uncertain. "
            "No disease prediction was made."
        ),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_ai_model()
    load_image_relevance_model()
    yield


app = FastAPI(
    title="DermAI API",
    lifespan=lifespan,
)


# --------------------------------------------------
# 3. CORS configuration
# --------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://192.168.1.28:8080",
        "http://localhost:8080",
        "http://localhost:8083",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8083",
        "http://192.168.1.9:8083",
        "http://127.0.0.1:8080",
        "http://192.168.1.9:8080",
        "http://127.0.0.1:8082",
        "http://192.168.1.9:8082",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://192.168.0.157:8080",
        "http://192.168.0.157:8081",
        "http://192.168.0.157:8082",
        "https://jimmy-expert-pretty-beatles.trycloudflare.com",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 4. Authentication schemas and token helper
# --------------------------------------------------
class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        normalized = value.strip()
        if len(normalized) < 2:
            raise ValueError("Name must contain at least 2 non-whitespace characters")
        return normalized

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr) -> str:
        return str(value).strip().lower()


class ProfileUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=2, max_length=100)

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        normalized = value.strip()
        if len(normalized) < 2:
            raise ValueError("Name must contain at least 2 non-whitespace characters")
        return normalized


class PasswordChangeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)


class RoleUpdateRequest(BaseModel):
    role: UserRole


class AccountStatusUpdateRequest(BaseModel):
    is_active: bool


class AdminUserUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=2, max_length=100)
    email: EmailStr | None = None

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if len(normalized) < 2:
            raise ValueError("Name must contain at least 2 non-whitespace characters")
        return normalized

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: EmailStr | None) -> str | None:
        return str(value).strip().lower() if value is not None else None

    @model_validator(mode="after")
    def require_editable_field(self) -> "AdminUserUpdateRequest":
        if self.name is None and self.email is None:
            raise ValueError("Provide a name or email to update")
        return self
class PatientProfileUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: int | None = Field(default=None, ge=0, le=120)
    gender: Literal[
        "female",
        "male",
        "non_binary",
        "other",
        "prefer_not_to_say",
    ] | None = None
    medical_history: str = Field(default="", max_length=5000)
    known_allergies: str = Field(default="", max_length=3000)

    @field_validator("age", mode="before")
    @classmethod
    def reject_boolean_age(cls, value):
        if isinstance(value, bool):
            raise ValueError("Age must be a whole number")
        return value

    @field_validator("medical_history", "known_allergies")
    @classmethod
    def trim_profile_text(cls, value: str) -> str:
        return value.strip()


class ClinicalNoteCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=5000)

    @field_validator("content")
    @classmethod
    def validate_note_content(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Clinical note cannot be blank")
        return normalized


class ClinicianRiskAssessmentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    risk_category: Literal[
        "low_risk",
        "moderate_risk",
        "high_risk",
        "requires_clinical_review",
    ]

    reason: str = Field(min_length=1, max_length=5000)

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Assessment reason cannot be blank")
        return normalized


class PrescriptionItemRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    medicine_name: str = Field(min_length=1, max_length=300)
    dosage: str = Field(min_length=1, max_length=200)
    frequency: str = Field(min_length=1, max_length=200)
    duration: str = Field(min_length=1, max_length=200)
    instructions: str = Field(default="", max_length=2000)

    @field_validator("medicine_name", "dosage", "frequency", "duration", "instructions")
    @classmethod
    def normalize_prescription_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized and value != "":
            raise ValueError("This field cannot be blank")
        return normalized


class PrescriptionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prescription_date: date = Field(default_factory=date.today)
    items: list[PrescriptionItemRequest] = Field(min_length=1, max_length=30)


class PrescriptionUpdateRequest(PrescriptionCreateRequest):
    pass


class PrescriptionCancelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cancellation_reason: str = Field(min_length=1, max_length=2000)

    @field_validator("cancellation_reason")
    @classmethod
    def normalize_cancellation_reason(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Cancellation reason cannot be blank")
        return normalized

def create_token(user_id: int, email: str, token_version: int = 0):
    expires = datetime.now(timezone.utc) + timedelta(hours=12)

    return jwt.encode(
        {
            "sub": str(user_id),
            "email": email,
            "token_version": token_version,
            "exp": expires,
        },
        SECRET_KEY,
        algorithm=ALGORITHM,
    )


def get_current_user(
    token: str | None = Depends(oauth2_scheme),
):
    if token is None:
        logger.warning("Authentication required for protected request")
        raise HTTPException(
            status_code=401,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = int(payload["sub"])
        token_version = payload["token_version"]
        if (
            isinstance(token_version, bool)
            or not isinstance(token_version, int)
            or token_version < 0
        ):
            raise ValueError("Invalid token version")
    except (jwt.InvalidTokenError, KeyError, TypeError, ValueError):
        logger.warning("Rejected invalid or expired authentication token")
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    connection = get_db_connection()

    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT id, full_name, email, role, is_active, token_version
            FROM users
            WHERE id = %s;
            """,
            (user_id,),
        )
        user = cursor.fetchone()
        cursor.close()
    finally:
        connection.close()

    if not user or not user[4] or user[5] != token_version:
        logger.warning(
            "Rejected unavailable account or revoked token",
            extra={"actor_user_id": user_id},
        )
        raise HTTPException(
            status_code=401,
            detail="Account is unavailable or the token has been revoked",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return {
        "id": user[0],
        "name": user[1],
        "email": user[2],
        "role": user[3],
        "is_active": user[4],
    }


def get_optional_current_user(
    token: str | None = Depends(oauth2_scheme),
):
    if token is None:
        return None

    return get_current_user(token)


def require_admin(current_user=Depends(get_current_user)):
    if current_user["role"] != "admin":
        logger.warning(
            "Unauthorized administrative access",
            extra={"actor_user_id": current_user["id"], "role": current_user["role"]},
        )
        raise HTTPException(
            status_code=403,
            detail="Administrator access required",
        )

    return current_user


def write_audit_event(
    cursor,
    actor_user_id: int | None,
    event_type: str,
    target_type: str | None,
    target_id: int | None,
    details: dict | None = None,
) -> None:
    cursor.execute(
        """
        INSERT INTO audit_events
            (actor_user_id, event_type, target_type, target_id, details)
        VALUES (%s, %s, %s, %s, %s::jsonb);
        """,
        (
            actor_user_id,
            event_type,
            target_type,
            target_id,
            json.dumps(details or {}),
        ),
    )


# --------------------------------------------------
# 5. Health endpoints
# --------------------------------------------------
@app.get("/")
def home():
    return {"message": "DermAI backend is running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "ai_model_loaded": model is not None,
    }



@app.get("/notifications")
def get_notifications(
    limit: int = Query(default=20, ge=1, le=100),
    current_user=Depends(get_current_user),
):
    connection = get_db_connection()
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT id, notification_type, alert_level, title,
                   description, case_id, analysis_event_id,
                   is_read, created_at
            FROM notifications
            WHERE user_id = %s
            ORDER BY created_at DESC, id DESC
            LIMIT %s;
            """,
            (current_user["id"], limit),
        )
        rows = cursor.fetchall()
        return [
            {
                "id": row[0],
                "notification_type": row[1],
                "alert_level": row[2],
                "title": row[3],
                "description": row[4],
                "case_id": row[5],
                "analysis_event_id": row[6],
                "is_read": row[7],
                "created_at": row[8],
            }
            for row in rows
        ]
    except Exception as exc:
        logger.exception("Failed to retrieve notifications")
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve notifications",
        ) from exc
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


@app.get("/notifications/unread-count")
def get_unread_notification_count(
    current_user=Depends(get_current_user),
):
    connection = get_db_connection()
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT COUNT(*)
            FROM notifications
            WHERE user_id = %s AND is_read = FALSE;
            """,
            (current_user["id"],),
        )
        return {"unread_count": cursor.fetchone()[0]}
    except Exception as exc:
        logger.exception("Failed to retrieve unread notification count")
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve unread notification count",
        ) from exc
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


@app.patch("/notifications/{notification_id}/read")
def mark_notification_as_read(
    notification_id: int,
    current_user=Depends(get_current_user),
):
    connection = get_db_connection()
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            UPDATE notifications
            SET is_read = TRUE
            WHERE id = %s AND user_id = %s
            RETURNING id, is_read;
            """,
            (notification_id, current_user["id"]),
        )
        row = cursor.fetchone()
        if not row:
            raise HTTPException(
                status_code=404,
                detail="Notification not found",
            )
        connection.commit()
        return {
            "id": row[0],
            "is_read": row[1],
            "message": "Notification marked as read",
        }
    except HTTPException:
        connection.rollback()
        raise
    except Exception as exc:
        connection.rollback()
        logger.exception("Failed to mark notification as read")
        raise HTTPException(
            status_code=500,
            detail="Could not update notification",
        ) from exc
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


@app.post("/notifications/read-all")
def mark_all_notifications_as_read(
    current_user=Depends(get_current_user),
):
    connection = get_db_connection()
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            UPDATE notifications
            SET is_read = TRUE
            WHERE user_id = %s AND is_read = FALSE;
            """,
            (current_user["id"],),
        )
        updated_count = cursor.rowcount
        connection.commit()
        return {
            "updated_count": updated_count,
            "message": "All notifications marked as read",
        }
    except Exception as exc:
        connection.rollback()
        logger.exception("Failed to mark all notifications as read")
        raise HTTPException(
            status_code=500,
            detail="Could not update notifications",
        ) from exc
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()

@app.get("/auth/me")
def get_authenticated_user(current_user=Depends(get_current_user)):
    return current_user


@app.patch("/auth/me")
def update_authenticated_user(
    data: ProfileUpdateRequest,
    current_user=Depends(get_current_user),
):
    connection = get_db_connection()
    cursor = None

    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            UPDATE users
            SET full_name = %s
            WHERE id = %s
            RETURNING id, full_name, email, role;
            """,
            (data.name, current_user["id"]),
        )
        user = cursor.fetchone()
        if not user:
            raise HTTPException(status_code=404, detail="User profile not found")

        write_audit_event(
            cursor,
            current_user["id"],
            "profile_updated",
            "user",
            current_user["id"],
            {"updated_fields": ["name"]},
        )
        connection.commit()

        return {
            "id": user[0],
            "name": user[1],
            "email": user[2],
            "role": user[3],
        }
    except HTTPException:
        connection.rollback()
        raise
    except Exception as exc:
        connection.rollback()
        logger.exception("Profile update failed")
        raise HTTPException(
            status_code=500,
            detail="Profile update failed",
        ) from exc
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


@app.post("/auth/change-password")
def change_password(
    data: PasswordChangeRequest,
    current_user=Depends(get_current_user),
):
    if data.current_password == data.new_password:
        raise HTTPException(
            status_code=400,
            detail="New password must differ from the current password",
        )

    connection = get_db_connection()
    cursor = None

    try:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT password_hash FROM users WHERE id = %s;",
            (current_user["id"],),
        )
        password_row = cursor.fetchone()
        if not password_row:
            raise HTTPException(status_code=404, detail="User account not found")
        if not password_hash.verify(data.current_password, password_row[0]):
            raise HTTPException(
                status_code=400,
                detail="Current password is incorrect",
            )

        hashed_password = password_hash.hash(data.new_password)
        cursor.execute(
            """
            UPDATE users
            SET password_hash = %s,
                token_version = token_version + 1
            WHERE id = %s
            RETURNING token_version;
            """,
            (hashed_password, current_user["id"]),
        )
        version_row = cursor.fetchone()
        if not version_row:
            raise HTTPException(status_code=404, detail="User account not found")

        write_audit_event(
            cursor,
            current_user["id"],
            "password_changed",
            "user",
            current_user["id"],
        )
        connection.commit()
        return {"status": "password_changed"}
    except HTTPException:
        connection.rollback()
        raise
    except Exception as exc:
        connection.rollback()
        logger.exception("Password change failed")
        raise HTTPException(
            status_code=500,
            detail="Password change failed",
        ) from exc
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


@app.post("/auth/logout")
def logout(current_user=Depends(get_current_user)):
    connection = get_db_connection()
    cursor = None

    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            UPDATE users
            SET token_version = token_version + 1
            WHERE id = %s
            RETURNING token_version;
            """,
            (current_user["id"],),
        )
        if not cursor.fetchone():
            raise HTTPException(status_code=404, detail="User account not found")

        write_audit_event(
            cursor,
            current_user["id"],
            "logout",
            "user",
            current_user["id"],
        )
        connection.commit()
        return {"status": "logged_out"}
    except HTTPException:
        connection.rollback()
        raise
    except Exception as exc:
        connection.rollback()
        logger.exception("Logout failed")
        raise HTTPException(status_code=500, detail="Logout failed") from exc
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


@app.get("/health/db")
def database_health():
    connection = get_db_connection()

    try:
        cursor = connection.cursor()
        cursor.execute("SELECT 1;")
        result = cursor.fetchone()
        cursor.close()

        return {
            "status": "connected",
            "database_test": result[0],
        }
    finally:
        connection.close()


# --------------------------------------------------
# 6. Registration
# --------------------------------------------------
@app.post("/auth/register")
def register(data: RegisterRequest):
    connection = get_db_connection()
    cursor = None

    try:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT id FROM users WHERE LOWER(email) = %s;",
            (data.email,),
        )

        if cursor.fetchone():
            raise HTTPException(
                status_code=409,
                detail="An account with this email already exists",
            )

        hashed = password_hash.hash(data.password)

        cursor.execute(
            """
            INSERT INTO users (full_name, email, password_hash)
            VALUES (%s, %s, %s)
            RETURNING id, token_version;
            """,
            (data.name, data.email, hashed),
        )

        user_row = cursor.fetchone()
        user_id = user_row[0]
        token_version = user_row[1] if len(user_row) > 1 else 0
        write_audit_event(
            cursor,
            user_id,
            "user_registered",
            "user",
            user_id,
        )
        connection.commit()

        return {
            "access_token": create_token(user_id, data.email, token_version),
            "token_type": "bearer",
            "user": {
                "name": data.name,
                "email": data.email,
                "role": "patient",
            },
        }

    except HTTPException:
        connection.rollback()
        raise

    except Exception as exc:
        connection.rollback()
        logger.exception("Registration failed")
        raise HTTPException(
            status_code=500,
            detail="Registration failed",
        ) from exc

    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


# --------------------------------------------------
# 7. Login
# --------------------------------------------------
def authenticate_user(email: str, password: str):
    connection = get_db_connection()
    cursor = None
    committed = False

    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT id, full_name, email, password_hash, role, is_active,
                   token_version
            FROM users
            WHERE email = %s;
            """,
            (email,),
        )

        user = cursor.fetchone()

        if not user or not password_hash.verify(password, user[3]):
            write_audit_event(
                cursor,
                None,
                "login_failed",
                "user" if user else None,
                user[0] if user else None,
                {"reason": "invalid_credentials"},
            )
            connection.commit()
            committed = True
            raise HTTPException(
                status_code=401,
                detail="Incorrect email or password",
            )

        if not user[5]:
            write_audit_event(
                cursor,
                None,
                "login_failed",
                "user",
                user[0],
                {"reason": "inactive_account"},
            )
            connection.commit()
            committed = True
            raise HTTPException(
                status_code=403,
                detail="This account is inactive. Contact an administrator.",
            )

        write_audit_event(
            cursor,
            user[0],
            "login_succeeded",
            "user",
            user[0],
        )
        connection.commit()
        committed = True

        return {
            "access_token": create_token(user[0], user[2], user[6]),
            "token_type": "bearer",
            "user": {
                "name": user[1],
                "email": user[2],
                "role": user[4],
            },
        }
    except HTTPException:
        if not committed:
            connection.rollback()
        raise
    except Exception as exc:
        connection.rollback()
        logger.exception("Login failed")
        raise HTTPException(status_code=500, detail="Login failed") from exc
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


@app.post("/auth/login")
def login(data: LoginRequest):
    return authenticate_user(data.email, data.password)


@app.post("/auth/token")
def oauth2_token(form_data: OAuth2PasswordRequestForm = Depends()):
    return authenticate_user(form_data.username.strip().lower(), form_data.password)


# --------------------------------------------------
# 8. Skin image analysis
# --------------------------------------------------
@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    capture_date: date | None = Form(default=None),
    body_location: str | None = Form(default=None, max_length=100),
    image_source: Literal["mobile_camera", "uploaded_image"] = Form(
        default="uploaded_image",
    ),
    itch: Literal["yes", "no", "unknown"] = Form(default="unknown"),
    grew: Literal["yes", "no", "unknown"] = Form(default="unknown"),
    hurt: Literal["yes", "no", "unknown"] = Form(default="unknown"),
    changed: Literal["yes", "no", "unknown"] = Form(default="unknown"),
    bleed: Literal["yes", "no", "unknown"] = Form(default="unknown"),
    elevation: Literal["yes", "no", "unknown"] = Form(default="unknown"),
    current_user=Depends(get_optional_current_user),
):
    if body_location is not None:
        body_location = body_location.strip()
        if not body_location:
            raise HTTPException(
                status_code=422,
                detail="Body location must not be blank.",
            )
    else:
        body_location = "Unspecified"

    capture_date = capture_date or date.today()
    if capture_date > date.today():
        raise HTTPException(
            status_code=422,
            detail="Capture date cannot be in the future.",
        )

    declared_mime = (file.content_type or "").split(";", 1)[0].strip().lower()
    expected_format = SUPPORTED_IMAGE_MIME_TYPES.get(declared_mime)
    if expected_format is None:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPEG, JPG, PNG, or WebP image.",
        )

    image_data = await file.read(MAX_IMAGE_BYTES + 1)

    if not image_data:
        raise HTTPException(
            status_code=400,
            detail="The uploaded image is empty.",
        )

    if len(image_data) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB.",
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(image_data)) as uploaded_image:
                actual_format = uploaded_image.format
                if actual_format not in SUPPORTED_IMAGE_FORMATS:
                    raise HTTPException(
                        status_code=400,
                        detail="Only JPEG, JPG, PNG, and WebP image data is supported.",
                    )
                if actual_format != expected_format:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "The image format and declared content type "
                            "do not match."
                        ),
                    )

                with ImageOps.exif_transpose(uploaded_image) as oriented_image:
                    oriented_image.load()
                    width, height = oriented_image.size
                    if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                        raise HTTPException(
                            status_code=400,
                            detail=(
                                "Image resolution must be at least "
                                f"{MIN_IMAGE_WIDTH} \u00d7 {MIN_IMAGE_HEIGHT} pixels."
                            ),
                        )
                    image = oriented_image.convert("RGB")

        stored_image_data = image_data
        if isinstance(image, Image.Image):
            normalized_image = BytesIO()
            image.save(normalized_image, format=actual_format)
            stored_image_data = normalized_image.getvalue()

        input_tensor = image_transform(image).unsqueeze(0).to(DEVICE)
        image_quality_details = calculate_image_quality_metrics(image)

    except HTTPException:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise HTTPException(
            status_code=400,
            detail="The uploaded image is corrupted or could not be decoded.",
        ) from exc

    if model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "The DermAI model is not loaded. "
                "Check the backend terminal for model-loading errors."
            ),
        )

    relevance_result = classify_image_relevance(input_tensor)
    relevance_status = relevance_result.get("status")
    if relevance_status != "suitable":
        if relevance_status not in {"unrelated", "uncertain", "unavailable"}:
            relevance_status = "unavailable"
        status_code = 503 if relevance_status == "unavailable" else 422
        raise HTTPException(
            status_code=status_code,
            detail={
                "validation_status": relevance_status,
                "message": relevance_result.get(
                    "message",
                    "The relevance classifier is unavailable. "
                    "No disease prediction was made.",
                ),
            },
        )

    try:
        with torch.inference_mode():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]

        predicted_index = int(torch.argmax(probabilities).item())
        predicted_class = class_names[predicted_index]
        score = float(probabilities[predicted_index].item())

        top_k = min(3, len(class_names))
        top_values, top_indices = torch.topk(probabilities, k=top_k)
        top_predictions = [
            {
                "class_name": class_names[int(index.item())],
                "confidence": round(float(value.item()) * 100, 2),
            }
            for value, index in zip(top_values, top_indices)
        ]

        connection = get_db_connection()

        try:
            cursor = connection.cursor()
            try:
                user_id = current_user["id"] if current_user else None

                previous_case_count = None
                historical_analysis_status = "not_assessed"

                if user_id is not None:
                    cursor.execute(
                        """
                        SELECT COUNT(*)
                        FROM case_information c
                        JOIN analysis_events a
                            ON c.analysis_event_id = a.id
                        WHERE a.user_id = %s;
                        """,
                        (user_id,),
                    )
                    previous_case_count = int(cursor.fetchone()[0])

                    historical_analysis_status = (
                        "same_lesion_not_confirmed"
                        if previous_case_count > 0
                        else "no_previous_cases"
                    )

                dataset_evidence_status = (
                    "validated_risk_labels_unavailable"
                )

                risk_category = "not_established"

                lesion_characteristics = {
                    "itch": itch,
                    "grew": grew,
                    "hurt": hurt,
                    "changed": changed,
                    "bleed": bleed,
                    "elevation": elevation,
                }

                assessment_details = {
                    "assessment_version": "module8_initial",
                    "risk_category": risk_category,
                    "risk_assessment_status": "not_established",
                    "factors": {
                        "predicted_disease_category": {
                            "status": "available",
                            "value": predicted_class,
                        },
                        "model_confidence": {
                            "status": "available",
                            "value_percent": round(score * 100, 2),
                            "interpretation": (
                                "Model confidence is not clinical risk."
                            ),
                        },
                        "lesion_characteristics": {
                            "status": "self_reported",
                            "values": lesion_characteristics,
                        },
                        "image_quality": {
                            "status": (
                                "metrics_calculated_thresholds_not_validated"
                            ),
                            "measurements": image_quality_details,
                        },
                        "historical_analysis": {
                            "status": historical_analysis_status,
                            "previous_case_count": previous_case_count,
                            "same_lesion_confirmed": (
                                False if previous_case_count else None
                            ),
                        },
                        "dataset_supported_clinical_labels": {
                            "status": dataset_evidence_status,
                            "dataset": "PAD-UFES-20",
                            "available_labels": "disease_diagnosis_categories",
                            "validated_severity_or_risk_labels": False,
                        },
                    },
                    "limitations": [
                        "Model confidence does not establish disease severity.",
                        "Lesion characteristics are self-reported.",
                        "Image quality thresholds are not clinically validated.",
                        "Previous cases do not confirm the same lesion.",
                        "PAD-UFES-20 does not provide validated risk labels.",
                        "Clinical risk classification requires a validated protocol.",
                    ],
                }

                cursor.execute(
                    """
                    INSERT INTO analysis_events (user_id)
                    VALUES (%s)
                    RETURNING id;
                    """,
                    (user_id,),
                )
                analysis_event_id = cursor.fetchone()[0]

                cursor.execute(
                    """
                    INSERT INTO prediction_history
                        (filename, prediction, confidence, user_id,
                         analysis_event_id, image_data, image_media_type)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    RETURNING id;
                    """,
                    (
                        file.filename or "uploaded-image",
                        predicted_class,
                        round(score * 100, 2),
                        user_id,
                        analysis_event_id,
                        stored_image_data,
                        declared_mime,
                    ),
                )
                image_id = cursor.fetchone()[0]

                cursor.execute(
                    """
                    INSERT INTO case_information
                        (
                            analysis_event_id, capture_date, body_location,
                            image_source, model_version, prediction_result,
                            itch, grew, hurt, changed, bleed, elevation,
                            image_quality_details,
                            historical_analysis_status,
                            dataset_evidence_status,
                            risk_category,
                            assessment_details
                        )
                    VALUES (
                        %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s,
                        %s::jsonb, %s, %s, %s, %s::jsonb
                    )
                    RETURNING case_id;
                    """,
                    (
                        analysis_event_id,
                        capture_date,
                        body_location,
                        image_source,
                        MODEL_VERSION,
                        predicted_class,
                        itch,
                        grew,
                        hurt,
                        changed,
                        bleed,
                        elevation,
                        json.dumps(image_quality_details),
                        historical_analysis_status,
                        dataset_evidence_status,
                        risk_category,
                        json.dumps(assessment_details),
                    ),
                )
                case_id = cursor.fetchone()[0]

                if user_id is not None:
                    cursor.execute(
                        """
                        INSERT INTO notifications (
                            user_id,
                            notification_type,
                            alert_level,
                            title,
                            description,
                            case_id,
                            analysis_event_id,
                            event_key
                        )
                        VALUES (
                            %s,
                            'ANALYSIS_COMPLETED',
                            'INFORMATIONAL',
                            %s,
                            %s,
                            %s,
                            %s,
                            %s
                        )
                        ON CONFLICT (event_key) DO NOTHING;
                        """,
                        (
                            user_id,
                            "Analysis completed",
                            "Your skin image analysis has completed. This experimental AI result is not a medical diagnosis.",
                            case_id,
                            analysis_event_id,
                            f"analysis_completed:{analysis_event_id}",
                        ),
                    )
                write_audit_event(
                    cursor,
                    user_id,
                    "analysis_completed",
                    "analysis",
                    analysis_event_id,
                )

                connection.commit()

            except Exception:
                connection.rollback()
                raise

            finally:
                cursor.close()

        finally:
            connection.close()

        try:
            segmentation_results = run_all_segmentations(image)
        except Exception:
            logger.exception("Segmentation pipeline failed")
            segmentation_results = []

        try:
            explainability_results = generate_explanations(
                model=model,
                input_tensor=input_tensor,
                original_image=image,
                class_index=predicted_index,
            )
        except Exception:
            logger.exception("Explainability generation failed")
            explainability_results = {
                "status": "unavailable",
                "message": "Explainability could not be generated for this image.",
            }

        return {
            "status": "success",
            "segmentation_results": segmentation_results,
            "explainability": explainability_results,
            "validation_status": "suitable",
            "filename": file.filename,
            "image_id": image_id,
            "case_id": case_id,
            "prediction": predicted_class,
            "confidence": round(score * 100, 2),
            "top_predictions": top_predictions,
            "capture_date": capture_date.isoformat(),
            "body_location": body_location,
            "image_source": image_source,
            "lesion_characteristics": {
                "itch": itch,
                "grew": grew,
                "hurt": hurt,
                "changed": changed,
                "bleed": bleed,
                "elevation": elevation,
            },
            "image_quality_status": "not_assessed",
            "image_quality_details": image_quality_details,
            "historical_analysis_status": historical_analysis_status,
            "dataset_evidence_status": dataset_evidence_status,
            "risk_category": risk_category,
            "assessment_details": assessment_details,
            "analysis_status": "completed",
            "model_version": MODEL_VERSION,
            "validation_message": relevance_result.get("message"),
            "message": (
                "Experimental image classification completed. "
                "This result is not a medical diagnosis."
            ),
            "disclaimer": (
                "This model has limited test performance. "
                "Do not use its predictions to diagnose, rule out, "
                "or make treatment decisions about a skin condition. "
                "Consult a qualified healthcare professional."
            ),
        }

    except Exception as exc:
        logger.exception("Image analysis failed")
        raise HTTPException(
            status_code=500,
            detail="Image analysis failed. Check the backend logs.",
        ) from exc


# --------------------------------------------------
@app.get("/clinician/overview")
def clinician_overview(
    clinician=Depends(get_current_user),
):
    if clinician["role"] not in ("clinician", "admin"):
        raise HTTPException(
            status_code=403,
            detail="Clinician access required",
        )

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT COUNT(*)
            FROM users
            WHERE role = 'patient';
        """)
        total_patients = cursor.fetchone()[0]

        cursor.execute("""
            SELECT COUNT(*)
            FROM analysis_events a
            JOIN users u ON a.user_id = u.id
            WHERE u.role = 'patient';
        """)
        total_analyses = cursor.fetchone()[0]

        cursor.execute("""
            SELECT COUNT(DISTINCT a.user_id)
            FROM analysis_events a
            JOIN users u ON a.user_id = u.id
            WHERE u.role = 'patient';
        """)
        patients_with_analyses = cursor.fetchone()[0]

        cursor.execute("""
            SELECT
                COUNT(DISTINCT c.case_id),
                COUNT(DISTINCT c.case_id) FILTER (
                    WHERE c.image_quality_status = 'review_required'
                       OR c.risk_category = 'requires_clinical_review'
                )
            FROM case_information c
            JOIN analysis_events a
                ON c.analysis_event_id = a.id
            JOIN users u
                ON a.user_id = u.id
            WHERE u.role = 'patient';
        """)
        case_counts = cursor.fetchone()

        cursor.execute("""
            SELECT prediction, COUNT(*)
            FROM prediction_history p
            JOIN users u ON p.user_id = u.id
            WHERE u.role = 'patient'
            GROUP BY prediction
            ORDER BY COUNT(*) DESC;
        """)
        disease_distribution = [
            {"prediction": row[0], "count": row[1]}
            for row in cursor.fetchall()
        ]

        cursor.execute("""
            SELECT AVG(p.confidence)
            FROM prediction_history p
            JOIN users u ON p.user_id = u.id
            WHERE u.role = 'patient';
        """)
        average_confidence = cursor.fetchone()[0]

        cursor.close()

        return {
            "total_patients": total_patients,
            "total_analyses": total_analyses,
            "patients_with_analyses": patients_with_analyses,
            "total_cases": case_counts[0] or 0,
            "cases_requiring_review": case_counts[1] or 0,
            "disease_distribution": disease_distribution,
            "average_prediction_confidence": (
                round(float(average_confidence), 2)
                if average_confidence is not None else None
            ),
        }

    finally:
        connection.close()


@app.get("/clinician/model-performance")
def clinician_model_performance(
    clinician=Depends(get_current_user),
):
    if clinician["role"] not in ("clinician", "admin"):
        raise HTTPException(
            status_code=403,
            detail="Clinician access required",
        )

    evaluation_dir = (
        PROJECT_ROOT
        / "backend"
        / "runs"
        / "classification"
        / "evaluation"
    )

    reports = []

    if evaluation_dir.exists():
        report_files = sorted(
            list(evaluation_dir.glob("*_validation_metrics.json"))
            + list(evaluation_dir.glob("*_test_metrics.json"))
        )

        for report_file in report_files:
            try:
                with report_file.open("r", encoding="utf-8") as file:
                    report = json.load(file)

                overall = report.get("overall", {})

                reports.append({
                    "model_name": report.get("model_name", report_file.stem),
                    "split": report.get("split"),
                    "total_samples": report.get("total_samples"),
                    "accuracy": overall.get("accuracy"),
                    "balanced_accuracy": overall.get("balanced_accuracy"),
                    "precision_macro": overall.get("precision_macro"),
                    "recall_macro": overall.get("recall_macro"),
                    "f1_macro": overall.get("f1_macro"),
                })

            except (OSError, json.JSONDecodeError) as exc:
                logger.warning(
                    "Unable to read evaluation report %s: %s",
                    report_file.name,
                    exc,
                )

    return {"reports": reports}
# 15. Clinician dashboard - patient records
# --------------------------------------------------
@app.get("/clinician/patients")
def clinician_patients(
    clinician=Depends(get_current_user),
):
    if clinician["role"] not in ("clinician", "admin"):
        logger.warning(
            "Unauthorized clinician patient-list access",
            extra={"actor_user_id": clinician["id"], "role": clinician["role"]},
        )
        raise HTTPException(
            status_code=403,
            detail="Clinician access required",
        )

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                u.id,
                u.full_name,
                u.email,
                u.is_active,
                COUNT(a.id) AS total_analyses,
                MAX(a.completed_at) AS last_analysis
            FROM users u
            LEFT JOIN analysis_events a
                ON u.id = a.user_id
            WHERE u.role = 'patient'
            GROUP BY
                u.id, u.full_name, u.email, u.is_active
            ORDER BY u.id DESC;
        """)

        patients = [
            {
                "id": row[0],
                "name": row[1],
                "email": row[2],
                "is_active": row[3],
                "total_analyses": row[4],
                "last_analysis": (
                    row[5].isoformat() if row[5] else None
                ),
            }
            for row in cursor.fetchall()
        ]

        cursor.close()

        return {
            "patients": patients,
            "total": len(patients),
        }

    finally:
        connection.close()


# --------------------------------------------------
# 16. Clinician dashboard - recent analysis activity
# --------------------------------------------------
@app.get("/clinician/activity")
def clinician_activity(
    limit: int = Query(default=20, ge=1, le=100),
    clinician=Depends(get_current_user),
):
    if clinician["role"] not in ("clinician", "admin"):
        logger.warning(
            "Unauthorized clinician activity access",
            extra={"actor_user_id": clinician["id"], "role": clinician["role"]},
        )
        raise HTTPException(
            status_code=403,
            detail="Clinician access required",
        )

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                u.id,
                u.full_name,
                a.completed_at
            FROM analysis_events a
            JOIN users u ON a.user_id = u.id
            WHERE u.role = 'patient'
            ORDER BY a.completed_at DESC
            LIMIT %s;
        """, (limit,))

        events = [
            {
                "patient_id": row[0],
                "patient_name": row[1],
                "completed_at": row[2].isoformat(),
            }
            for row in cursor.fetchall()
        ]

        write_audit_event(
            cursor,
            clinician["id"],
            "clinician_activity_viewed",
            "patient_collection",
            None,
        )
        connection.commit()
        cursor.close()

        return {"events": events}

    finally:
        connection.close()

@app.get("/clinician/predictions")
def clinician_predictions(
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    clinician=Depends(get_current_user),
):
    if clinician["role"] not in ("clinician", "admin"):
        logger.warning(
            "Unauthorized clinician prediction access",
            extra={"actor_user_id": clinician["id"], "role": clinician["role"]},
        )
        raise HTTPException(
            status_code=403,
            detail="Clinician access required",
        )

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        try:
            cursor.execute(
                """
                SELECT
                    p.id,
                    u.id,
                    u.full_name,
                    u.email,
                    p.filename,
                    p.prediction,
                    p.confidence,
                    p.created_at,
                    c.case_id,
                    c.capture_date,
                    c.analysis_status,
                    c.model_version,
                    c.image_source,
                    (p.image_data IS NOT NULL AND p.image_media_type IS NOT NULL)
                FROM prediction_history p
                JOIN users u ON p.user_id = u.id
                LEFT JOIN case_information c
                    ON c.analysis_event_id = p.analysis_event_id
                WHERE u.role = 'patient'
                ORDER BY p.created_at DESC, p.id DESC
                LIMIT %s OFFSET %s;
                """,
                (limit, offset),
            )

            rows = cursor.fetchall()
            predictions = [
                {
                    "id": row[0],
                    "patient_id": row[1],
                    "patient_name": row[2],
                    "patient_email": row[3],
                    "filename": row[4],
                    "prediction": row[5],
                    "confidence": row[6],
                    "created_at": row[7].isoformat(),
                    "case_id": row[8],
                    "capture_date": row[9].isoformat() if row[9] else "",
                    "analysis_status": row[10] or "pending",
                    "model_version": row[11] or MODEL_VERSION,
                    "image_source": row[12],
                    "image_available": row[13],
                }
                for row in rows
            ]

            write_audit_event(
                cursor,
                clinician["id"],
                "clinician_predictions_viewed",
                "patient_collection",
                None,
            )
            connection.commit()
            return {
                "predictions": predictions,
                "next_offset": offset + len(rows) if len(rows) == limit else None,
            }

        except Exception as exc:
            connection.rollback()
            logger.exception("Clinician prediction history failed")
            raise HTTPException(
                status_code=500,
                detail="Could not load clinician prediction history",
            ) from exc
        finally:
            cursor.close()

    finally:
        connection.close()

# 9. Admin overview
# --------------------------------------------------
@app.get("/admin/overview")
def admin_overview(admin=Depends(require_admin)):
    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        # Total registered users
        cursor.execute("SELECT COUNT(*) FROM users;")
        total_users = cursor.fetchone()[0]

        # Total completed analyses
        cursor.execute("SELECT COUNT(*) FROM analysis_events;")
        total_analyses = cursor.fetchone()[0]

        # User role distribution
        cursor.execute(
            "SELECT role, COUNT(*) FROM users GROUP BY role ORDER BY role;"
        )
        role_counts = {
            role: count for role, count in cursor.fetchall()
        }

        # Total predictions made for patient accounts
        cursor.execute(
            """
            SELECT COUNT(*)
            FROM prediction_history p
            JOIN users u ON p.user_id = u.id
            WHERE u.role = 'patient';
            """
        )
        total_patient_predictions = cursor.fetchone()[0]

        # Patient prediction category distribution
        cursor.execute(
            """
            SELECT p.prediction, COUNT(*)
            FROM prediction_history p
            JOIN users u ON p.user_id = u.id
            WHERE u.role = 'patient'
            GROUP BY p.prediction
            ORDER BY p.prediction;
            """
        )
        category_distribution = [
            {"category": category, "count": count}
            for category, count in cursor.fetchall()
        ]

        # Model usage based on the version stored for each prediction
        cursor.execute(
            """
            SELECT COALESCE(c.model_version, 'unknown'), COUNT(*)
            FROM prediction_history p
            LEFT JOIN case_information c
                ON c.analysis_event_id = p.analysis_event_id
            GROUP BY COALESCE(c.model_version, 'unknown')
            ORDER BY COALESCE(c.model_version, 'unknown');
            """
        )
        model_usage = [
            {"model_version": version, "prediction_count": count}
            for version, count in cursor.fetchall()
        ]

        # Database connectivity
        cursor.execute("SELECT 1;")
        database_connected = cursor.fetchone()[0] == 1

        cursor.close()
    finally:
        connection.close()

    return {
        "total_users": total_users,
        "total_completed_analyses": total_analyses,
        "role_distribution": role_counts,
        "prediction_statistics": {
            "total_patient_predictions": total_patient_predictions,
            "category_distribution": category_distribution,
        },
        "model_usage": model_usage,
        "services": {
            "backend": "connected",
            "database": "connected" if database_connected else "unavailable",
            "model": "available" if model is not None else "unavailable",
        },
    }

# --------------------------------------------------
# 10. Admin users
# --------------------------------------------------
@app.get("/admin/users")
def admin_users(
    search: str = Query(default="", max_length=200),
    role: UserRole | None = None,
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    admin=Depends(require_admin),
):
    conditions = []
    parameters: list[object] = []

    if search.strip():
        conditions.append("(full_name ILIKE %s OR email ILIKE %s)")
        search_term = f"%{search.strip()}%"
        parameters.extend([search_term, search_term])

    if role is not None:
        conditions.append("role = %s")
        parameters.append(role)

    where_clause = (
        f"WHERE {' AND '.join(conditions)}"
        if conditions
        else ""
    )

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            f"SELECT COUNT(*) FROM users {where_clause};",
            tuple(parameters),
        )
        total = cursor.fetchone()[0]

        cursor.execute(
            f"""
            SELECT id, full_name, email, role, is_active
            FROM users
            {where_clause}
            ORDER BY id DESC
            LIMIT %s OFFSET %s;
            """,
            tuple(parameters + [limit, offset]),
        )

        users = [
            {
                "id": row[0],
                "name": row[1],
                "email": row[2],
                "role": row[3],
                "is_active": row[4],
            }
            for row in cursor.fetchall()
        ]

        cursor.close()
    finally:
        connection.close()

    return {
        "users": users,
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@app.get("/admin/users/{user_id}")
def admin_user_details(user_id: int, admin=Depends(require_admin)):
    connection = get_db_connection()
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT id, full_name, email, role, is_active
            FROM users
            WHERE id = %s;
            """,
            (user_id,),
        )
        user = cursor.fetchone()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        write_audit_event(
            cursor,
            admin["id"],
            "admin_user_viewed",
            "user",
            user_id,
        )
        connection.commit()
        return {
            "id": user[0],
            "name": user[1],
            "email": user[2],
            "role": user[3],
            "is_active": user[4],
        }
    except HTTPException:
        connection.rollback()
        raise
    except Exception as exc:
        connection.rollback()
        logger.exception("Admin user details lookup failed")
        raise HTTPException(
            status_code=500,
            detail="Could not load user details",
        ) from exc
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


@app.patch("/admin/users/{user_id}")
def admin_update_user(
    user_id: int,
    data: AdminUserUpdateRequest,
    admin=Depends(require_admin),
):
    connection = get_db_connection()
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT full_name, email, role, is_active
            FROM users
            WHERE id = %s FOR UPDATE;
            """,
            (user_id,),
        )
        current = cursor.fetchone()
        if not current:
            raise HTTPException(status_code=404, detail="User not found")

        updated_name = data.name if data.name is not None else current[0]
        updated_email = data.email if data.email is not None else current[1]
        if data.email is not None and updated_email.lower() != current[1].lower():
            cursor.execute(
                """
                SELECT id
                FROM users
                WHERE LOWER(email) = %s AND id <> %s;
                """,
                (updated_email, user_id),
            )
            if cursor.fetchone():
                raise HTTPException(
                    status_code=409,
                    detail="An account with this email already exists",
                )

        updated_fields = []
        assignments = []
        parameters: list[object] = []
        if updated_name != current[0]:
            updated_fields.append("name")
            assignments.append("full_name = %s")
            parameters.append(updated_name)
        if updated_email != current[1]:
            updated_fields.append("email")
            assignments.append("email = %s")
            parameters.append(updated_email)

        if not updated_fields:
            connection.rollback()
            return {
                "status": "unchanged",
                "user": {
                    "id": user_id,
                    "name": current[0],
                    "email": current[1],
                    "role": current[2],
                    "is_active": current[3],
                },
            }

        cursor.execute(
            f"""
            UPDATE users
            SET {", ".join(assignments)}
            WHERE id = %s
            RETURNING id, full_name, email, role, is_active;
            """,
            tuple(parameters + [user_id]),
        )
        user = cursor.fetchone()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")

        write_audit_event(
            cursor,
            admin["id"],
            "admin_user_updated",
            "user",
            user_id,
            {"updated_fields": updated_fields},
        )
        connection.commit()
        return {
            "status": "updated",
            "user": {
                "id": user[0],
                "name": user[1],
                "email": user[2],
                "role": user[3],
                "is_active": user[4],
            },
        }
    except HTTPException:
        connection.rollback()
        raise
    except Exception as exc:
        connection.rollback()
        logger.exception("Admin user update failed")
        if getattr(exc, "sqlstate", None) == "23505":
            raise HTTPException(
                status_code=409,
                detail="An account with this email already exists",
            ) from exc
        raise HTTPException(
            status_code=500,
            detail="Could not update user",
        ) from exc
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


# --------------------------------------------------
# 11. Admin activity
# --------------------------------------------------
@app.get("/admin/activity")
def admin_activity(
    limit: int = Query(default=25, ge=1, le=100),
    admin=Depends(require_admin),
):
    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT event_type, actor_user_id, target_type, target_id,
                   details, occurred_at
            FROM audit_events
            ORDER BY occurred_at DESC, id DESC
            LIMIT %s;
            """,
            (limit,),
        )

        events = [
            {
                "type": row[0],
                "event_type": row[0],
                "actor_user_id": row[1],
                "target_type": row[2],
                "target_id": row[3],
                "target_user_id": row[3] if row[2] == "user" else None,
                "details": (
                    json.loads(row[4]) if isinstance(row[4], str) else row[4]
                ),
                "old_value": (
                    (json.loads(row[4]) if isinstance(row[4], str) else row[4]).get(
                        "old_value",
                    )
                ),
                "new_value": (
                    (json.loads(row[4]) if isinstance(row[4], str) else row[4]).get(
                        "new_value",
                    )
                ),
                "created_at": row[5].isoformat(),
            }
            for row in cursor.fetchall()
        ]

        cursor.close()
    finally:
        connection.close()

    return {"events": events}


# --------------------------------------------------
# 12. Admin role updates
# --------------------------------------------------
@app.patch("/admin/users/{user_id}/role")
def admin_update_role(
    user_id: int,
    data: RoleUpdateRequest,
    admin=Depends(require_admin),
):
    if user_id == admin["id"]:
        raise HTTPException(
            status_code=400,
            detail="You cannot change your own role",
        )

    connection = get_db_connection()
    cursor = None

    try:
        cursor = connection.cursor()
        cursor.execute("LOCK TABLE users IN EXCLUSIVE MODE;")
        cursor.execute(
            "SELECT role FROM users WHERE id = %s FOR UPDATE;",
            (user_id,),
        )

        target = cursor.fetchone()

        if not target:
            raise HTTPException(
                status_code=404,
                detail="User not found",
            )

        old_role = target[0]

        if old_role == data.role:
            return {
                "status": "unchanged",
                "role": old_role,
            }

        if old_role == "admin":
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM users
                WHERE role = 'admin' AND is_active = TRUE;
                """
            )
            active_admin_count = cursor.fetchone()[0]

            cursor.execute(
                "SELECT is_active FROM users WHERE id = %s;",
                (user_id,),
            )
            target_is_active = cursor.fetchone()[0]

            if target_is_active and active_admin_count <= 1:
                raise HTTPException(
                    status_code=409,
                    detail="Cannot demote the last active administrator",
                )

        cursor.execute(
            "UPDATE users SET role = %s WHERE id = %s;",
            (data.role, user_id),
        )

        cursor.execute(
            """
            INSERT INTO admin_audit_log
                (actor_user_id, target_user_id, action, old_value, new_value)
            VALUES (%s, %s, 'role_changed', %s, %s);
            """,
            (admin["id"], user_id, old_role, data.role),
        )
        write_audit_event(
            cursor,
            admin["id"],
            "role_changed",
            "user",
            user_id,
            {"old_value": old_role, "new_value": data.role},
        )

        connection.commit()

    except HTTPException:
        connection.rollback()
        raise
    except Exception as exc:
        connection.rollback()
        logger.exception("Role update failed")
        raise HTTPException(status_code=500, detail="Role update failed") from exc

    finally:
        if cursor is not None:
            cursor.close()
        connection.close()

    return {
        "status": "updated",
        "role": data.role,
    }


# --------------------------------------------------
# 13. Admin account status updates
# --------------------------------------------------
@app.patch("/admin/users/{user_id}/status")
def admin_update_account_status(
    user_id: int,
    data: AccountStatusUpdateRequest,
    admin=Depends(require_admin),
):
    if user_id == admin["id"] and not data.is_active:
        raise HTTPException(
            status_code=400,
            detail="You cannot deactivate your own account",
        )

    connection = get_db_connection()
    cursor = None

    try:
        cursor = connection.cursor()
        cursor.execute("LOCK TABLE users IN EXCLUSIVE MODE;")

        cursor.execute(
            """
            SELECT role, is_active
            FROM users
            WHERE id = %s FOR UPDATE;
            """,
            (user_id,),
        )

        target = cursor.fetchone()

        if not target:
            raise HTTPException(
                status_code=404,
                detail="User not found",
            )

        old_active = target[1]

        if old_active == data.is_active:
            return {
                "status": "unchanged",
                "is_active": old_active,
            }

        if target[0] == "admin" and not data.is_active:
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM users
                WHERE role = 'admin' AND is_active = TRUE;
                """
            )

            if cursor.fetchone()[0] <= 1:
                raise HTTPException(
                    status_code=409,
                    detail="Cannot deactivate the last active administrator",
                )

        cursor.execute(
            "UPDATE users SET is_active = %s WHERE id = %s;",
            (data.is_active, user_id),
        )

        cursor.execute(
            """
            INSERT INTO admin_audit_log
                (actor_user_id, target_user_id, action, old_value, new_value)
            VALUES (%s, %s, 'account_status_changed', %s, %s);
            """,
            (
                admin["id"],
                user_id,
                str(old_active).lower(),
                str(data.is_active).lower(),
            ),
        )
        write_audit_event(
            cursor,
            admin["id"],
            "account_status_changed",
            "user",
            user_id,
            {
                "old_value": str(old_active).lower(),
                "new_value": str(data.is_active).lower(),
            },
        )

        connection.commit()

    except HTTPException:
        connection.rollback()
        raise
    except Exception as exc:
        connection.rollback()
        logger.exception("Account status update failed")
        raise HTTPException(
            status_code=500,
            detail="Account status update failed",
        ) from exc

    finally:
        if cursor is not None:
            cursor.close()
        connection.close()

    return {
        "status": "updated",
        "is_active": data.is_active,
    }   


def require_dashboard_role(current_user: dict, role: str) -> None:
    if current_user["role"] not in (role, "admin"):
        logger.warning(
            "Unauthorized dashboard access",
            extra={
                "actor_user_id": current_user["id"],
                "role": current_user["role"],
                "required_role": role,
            },
        )
        raise HTTPException(
            status_code=403,
            detail=f"{role.replace('_', ' ').title()} access required",
        )


@app.get("/patient/predictions")
def patient_predictions(
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user=Depends(get_current_user),
):
    if current_user["role"] != "patient":
        logger.warning(
            "Unauthorized patient prediction-history access",
            extra={"actor_user_id": current_user["id"], "role": current_user["role"]},
        )
        raise HTTPException(status_code=403, detail="Patient access required")

    connection = get_db_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT p.id, p.filename, p.prediction, p.confidence, p.created_at,
                   c.case_id, c.capture_date, c.analysis_status,
                   c.model_version, c.image_source,
                   (p.image_data IS NOT NULL AND p.image_media_type IS NOT NULL)
            FROM prediction_history p
            LEFT JOIN case_information c
                ON c.analysis_event_id = p.analysis_event_id
            WHERE p.user_id = %s
            ORDER BY p.created_at DESC, p.id DESC
            LIMIT %s OFFSET %s;
            """,
            (current_user["id"], limit, offset),
        )
        rows = cursor.fetchall()
        predictions = [
            {
                "id": row[0],
                "filename": row[1],
                "prediction": row[2],
                "confidence": row[3],
                "created_at": row[4].isoformat(),
                "case_id": row[5],
                "capture_date": row[6].isoformat() if row[6] else "",
                "analysis_status": row[7] or "pending",
                "model_version": row[8] or MODEL_VERSION,
                "image_source": row[9],
                "image_available": row[10],
            }
            for row in rows
        ]
        cursor.close()
        return {
            "predictions": predictions,
            "next_offset": offset + len(rows) if len(rows) == limit else None,
        }
    finally:
        connection.close()


def researcher_history_conditions(
    category: str | None,
    search: str | None,
    date_from: date | None,
    date_to: date | None,
) -> tuple[list[str], list[object]]:
    conditions = ["u.role = 'patient'"]
    parameters: list[object] = []
    if category:
        conditions.append("p.prediction = %s")
        parameters.append(category)
    if search:
        conditions.append("(p.prediction ILIKE %s OR p.filename ILIKE %s)")
        search_pattern = f"%{search}%"
        parameters.extend((search_pattern, search_pattern))
    if date_from:
        conditions.append("p.created_at >= %s")
        parameters.append(date_from)
    if date_to:
        conditions.append("p.created_at < %s")
        parameters.append(date_to + timedelta(days=1))
    return conditions, parameters


@app.get("/researcher/overview")
def researcher_overview(current_user=Depends(get_current_user)):
    require_dashboard_role(current_user, "researcher")
    connection = get_db_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT COUNT(*)
            FROM prediction_history p
            JOIN users u ON p.user_id = u.id
            WHERE u.role = 'patient';
            """
        )
        total_analyses = cursor.fetchone()[0]

        cursor.execute(
            """
            SELECT p.prediction, COUNT(*)
            FROM prediction_history p
            JOIN users u ON p.user_id = u.id
            WHERE u.role = 'patient'
            GROUP BY p.prediction
            ORDER BY p.prediction;
            """
        )
        category_distribution = [
            {"category": row[0], "count": row[1]}
            for row in cursor.fetchall()
        ]

        cursor.execute(
            """
            SELECT DATE(p.created_at), COUNT(*)
            FROM prediction_history p
            JOIN users u ON p.user_id = u.id
            WHERE u.role = 'patient'
              AND p.created_at >= CURRENT_DATE - INTERVAL '29 days'
            GROUP BY DATE(p.created_at)
            ORDER BY DATE(p.created_at);
            """
        )
        daily_activity = [
            {
                "date": row[0].isoformat(),
                "count": row[1],
            }
            for row in cursor.fetchall()
        ]
        cursor.close()
    finally:
        connection.close()

    metadata_file = PROJECT_ROOT / "PAD-UFES-20_metadata.csv"
    image_directory = PROJECT_ROOT / "images"
    return {
        "total_completed_analyses": total_analyses,
        "category_distribution": category_distribution,
        "daily_activity": daily_activity,
        "dataset": {
            "name": "PAD-UFES-20",
            "metadata_file_available": metadata_file.is_file(),
            "image_directory_available": image_directory.is_dir(),
            "training_script_available": (
                Path(__file__).parent / "train_model.py"
            ).is_file(),
        },
        "available_research_data": ["De-identified analysis history"],
    }


@app.get("/researcher/history")
def researcher_history(
    category: str | None = Query(default=None, max_length=100),
    search: str | None = Query(default=None, max_length=200),
    date_from: date | None = None,
    date_to: date | None = None,
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user=Depends(get_current_user),
):
    require_dashboard_role(current_user, "researcher")
    if date_from and date_to and date_from > date_to:
        raise HTTPException(
            status_code=422,
            detail="date_from must be on or before date_to",
        )

    conditions, parameters = researcher_history_conditions(
        category,
        search.strip() if search and search.strip() else None,
        date_from,
        date_to,
    )
    where_clause = " AND ".join(conditions)
    connection = get_db_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"""
            SELECT COUNT(*)
            FROM prediction_history p
            JOIN users u ON p.user_id = u.id
            WHERE {where_clause};
            """,
            tuple(parameters),
        )
        total = cursor.fetchone()[0]

        cursor.execute(
            f"""
            SELECT p.prediction, p.confidence, p.created_at,
                   COALESCE(c.model_version, %s)
            FROM prediction_history p
            JOIN users u ON p.user_id = u.id
            LEFT JOIN case_information c
                ON c.analysis_event_id = p.analysis_event_id
            WHERE {where_clause}
            ORDER BY p.created_at DESC, p.id DESC
            LIMIT %s OFFSET %s;
            """,
            tuple([MODEL_VERSION] + parameters + [limit, offset]),
        )
        history = [
            {
                "category": row[0],
                "confidence": row[1],
                "created_at": row[2].isoformat(),
                "model_version": row[3],
            }
            for row in cursor.fetchall()
        ]
        cursor.close()
    finally:
        connection.close()

    return {
        "history": history,
        "total": total,
        "limit": limit,
        "offset": offset,
        "next_offset": offset + len(history) if len(history) == limit else None,
    }


@app.get("/researcher/export.csv")
def researcher_export(
    category: str | None = Query(default=None, max_length=100),
    search: str | None = Query(default=None, max_length=200),
    date_from: date | None = None,
    date_to: date | None = None,
    current_user=Depends(get_current_user),
):
    require_dashboard_role(current_user, "researcher")
    if date_from and date_to and date_from > date_to:
        raise HTTPException(
            status_code=422,
            detail="date_from must be on or before date_to",
        )
    conditions, parameters = researcher_history_conditions(
        category,
        search.strip() if search and search.strip() else None,
        date_from,
        date_to,
    )
    where_clause = " AND ".join(conditions)
    connection = get_db_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"""
            SELECT p.prediction, p.confidence, p.created_at,
                   COALESCE(c.model_version, %s)
            FROM prediction_history p
            JOIN users u ON p.user_id = u.id
            LEFT JOIN case_information c
                ON c.analysis_event_id = p.analysis_event_id
            WHERE {where_clause}
            ORDER BY p.created_at DESC, p.id DESC;
            """,
            tuple([MODEL_VERSION] + parameters),
        )
        rows = cursor.fetchall()
        cursor.close()
    finally:
        connection.close()

    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(("category", "confidence", "created_at", "model_version"))
    for row in rows:
        writer.writerow((row[0], row[1], row[2].isoformat(), row[3]))
    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="research.csv"'},
    )


@app.get("/ml-engineer/overview")
def ml_engineer_overview(current_user=Depends(get_current_user)):
    require_dashboard_role(current_user, "ml_engineer")
    connection = get_db_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT COUNT(*)
            FROM prediction_history p
            JOIN users u ON p.user_id = u.id
            WHERE u.role = 'patient';
            """
        )
        total_predictions = cursor.fetchone()[0]

        cursor.execute(
            """
            SELECT p.prediction, COUNT(*)
            FROM prediction_history p
            JOIN users u ON p.user_id = u.id
            WHERE u.role = 'patient'
            GROUP BY p.prediction
            ORDER BY p.prediction;
            """
        )
        category_distribution = [
            {"category": row[0], "count": row[1]}
            for row in cursor.fetchall()
        ]

        cursor.execute(
            """
            SELECT p.prediction, p.confidence, p.created_at,
                   COALESCE(c.model_version, %s)
            FROM prediction_history p
            JOIN users u ON p.user_id = u.id
            LEFT JOIN case_information c
                ON c.analysis_event_id = p.analysis_event_id
            WHERE u.role = 'patient'
            ORDER BY p.created_at DESC, p.id DESC
            LIMIT 10;
            """,
            (MODEL_VERSION,),
        )
        recent_predictions = [
            {
                "category": row[0],
                "confidence": row[1],
                "created_at": row[2].isoformat(),
                "model_version": row[3],
            }
            for row in cursor.fetchall()
        ]
        cursor.close()
    finally:
        connection.close()

    return {
        "model": {
            "name": "DermAI ResNet18",
            "architecture": "ResNet18",
            "version": MODEL_VERSION if model is not None else None,
            "input_image_size": IMAGE_SIZE,
            "categories": list(class_names) if model is not None else [],
            "loaded": model is not None,
            "service_health": "available" if model is not None else "unavailable",
            "checkpoint_available": MODEL_PATH.is_file(),
        },
        "prediction_statistics": {
            "total_patient_predictions": total_predictions,
            "category_distribution": category_distribution,
        },
        "recent_predictions": recent_predictions,
        "training": {
            "training_script_available": (
                Path(__file__).parent / "train_model.py"
            ).is_file(),
            "metrics_available": False,
            "message": "Training metrics are not available in the configured project.",
        },
    }

# ============================================================
# PATIENT PROFILE AND CLINICAL NOTES
# ============================================================


@app.get("/patient/profile")
def get_patient_profile(current_user=Depends(get_current_user)):
    if current_user["role"] != "patient":
        raise HTTPException(
            status_code=403,
            detail="Only patients can access their profile",
        )

    connection = get_db_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(
            """
            SELECT
                u.id,
                u.full_name,
                u.email,
                pp.age,
                pp.gender,
                COALESCE(pp.medical_history, ''),
                COALESCE(pp.known_allergies, ''),
                pp.updated_at
            FROM users u
            LEFT JOIN patient_profiles pp
                ON pp.patient_id = u.id
            WHERE u.id = %s AND u.role = 'patient'
            """,
            (current_user["id"],),
        )

        row = cursor.fetchone()

        if row is None:
            raise HTTPException(
                status_code=404,
                detail="Patient profile not found",
            )

        return {
            "patient_id": row[0],
            "full_name": row[1],
            "email": row[2],
            "age": row[3],
            "gender": row[4],
            "medical_history": row[5],
            "known_allergies": row[6],
            "updated_at": row[7].isoformat() if row[7] else None,
        }

    finally:
        cursor.close()
        connection.close()


def load_patient_details_payload(connection, current_user: dict) -> dict:
    cursor = connection.cursor()
    try:
        cursor.execute(
            """
            SELECT
                u.id,
                u.full_name,
                u.email,
                pp.age,
                pp.gender,
                COALESCE(pp.medical_history, ''),
                COALESCE(pp.known_allergies, ''),
                pp.updated_at
            FROM users u
            LEFT JOIN patient_profiles pp
                ON pp.patient_id = u.id
            WHERE u.id = %s AND u.role = 'patient';
            """,
            (current_user["id"],),
        )
        profile_row = cursor.fetchone()
        if profile_row is None:
            raise HTTPException(status_code=404, detail="Patient details not found")

        cursor.execute(
            """
            SELECT
                c.case_id,
                p.id,
                c.capture_date,
                c.analysis_status,
                c.model_version,
                c.prediction_result,
                p.confidence,
                a.completed_at,
                c.body_location,
                c.image_source,
                latest_risk_assessment.risk_category,
                latest_risk_assessment.reason,
                latest_risk_assessment.clinician_name,
                latest_risk_assessment.created_at
            FROM case_information c
            JOIN analysis_events a
                ON c.analysis_event_id = a.id
            JOIN prediction_history p
                ON p.analysis_event_id = a.id
            LEFT JOIN LATERAL (
                SELECT
                    ra.risk_category,
                    ra.reason,
                    clinician.full_name AS clinician_name,
                    ra.created_at
                FROM case_risk_assessments ra
                JOIN users clinician
                    ON clinician.id = ra.clinician_id
                WHERE ra.case_id = c.case_id
                ORDER BY ra.created_at DESC, ra.assessment_id DESC
                LIMIT 1
            ) latest_risk_assessment ON TRUE
            WHERE a.user_id = %s
            ORDER BY COALESCE(a.completed_at, c.created_at) DESC, c.case_id DESC;
            """,
            (current_user["id"],),
        )
        case_rows = cursor.fetchall()

        cursor.execute(
            """
            SELECT
                n.id,
                n.content,
                author.full_name,
                n.created_at
            FROM clinical_notes n
            JOIN users author
                ON author.id = n.author_id
            WHERE n.patient_id = %s
            ORDER BY n.created_at DESC, n.id DESC;
            """,
            (current_user["id"],),
        )
        note_rows = cursor.fetchall()

        cursor.execute(
            """
            SELECT
                p.prescription_id,
                p.case_id,
                p.prescription_date,
                p.status,
                p.cancellation_reason,
                p.cancelled_at,
                p.created_at,
                p.updated_at,
                clinician.full_name
            FROM prescriptions p
            JOIN users clinician ON clinician.id = p.clinician_id
            WHERE p.patient_id = %s
            ORDER BY p.prescription_date DESC, p.prescription_id DESC;
            """,
            (current_user["id"],),
        )
        prescription_rows = cursor.fetchall()

        prescriptions = []
        for row in prescription_rows:
            prescriptions.append({
                "prescription_id": row[0],
                "case_id": row[1],
                "prescription_date": row[2].isoformat() if row[2] else None,
                "status": row[3],
                "cancellation_reason": row[4],
                "cancelled_at": row[5].isoformat() if row[5] else None,
                "created_at": row[6].isoformat() if row[6] else None,
                "updated_at": row[7].isoformat() if row[7] else None,
                "clinician_name": row[8] or "Not provided",
                "items": _get_prescription_items(cursor, row[0]),
            })

    finally:
        cursor.close()

    analyses = []
    for row in case_rows:
        analyses.append(
            {
                "case_id": row[0],
                "prediction_id": row[1],
                "analysis_date": (
                    row[7].isoformat()
                    if row[7]
                    else row[2].isoformat()
                    if row[2]
                    else None
                ),
                "analysis_status": row[3] or "pending",
                "model_version": row[4] or MODEL_VERSION,
                "prediction": row[5] or "Not provided",
                "confidence": float(row[6]) if row[6] is not None else None,
                "body_location": row[8] or "Not provided",
                "image_source": row[9] or "Not provided",
                "clinician_risk_assessment": {
                    "risk_category": row[10],
                    "reason": row[11] or "Not provided",
                    "clinician_name": row[12] or "Not provided",
                    "assessment_date": row[13].isoformat() if row[13] else None,
                } if row[10] is not None else None,
            }
        )

    clinical_notes = [
        {
            "id": row[0],
            "content": row[1],
            "author_name": row[2] or "Care team",
            "created_at": row[3].isoformat() if row[3] else None,
        }
        for row in note_rows
    ]

    gender = profile_row[4]
    return {
        "patient": {
            "patient_id": profile_row[0],
            "full_name": profile_row[1] or "Not provided",
            "email": profile_row[2] or "Not provided",
            "age": profile_row[3],
            "gender": gender or "Not provided",
            "contact_information": "Not provided",
            "medical_history": profile_row[5] or "Not provided",
            "known_allergies": profile_row[6] or "Not provided",
            "profile_updated_at": profile_row[7].isoformat() if profile_row[7] else None,
        },
        "analysis_history": analyses,
        "clinical_notes": clinical_notes,
        "prescriptions": prescriptions,
    }


def patient_details_pdf(report: dict) -> bytes:
    import textwrap

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    buffer = BytesIO()
    with PdfPages(
        buffer,
        metadata={
            "Title": "DermAI Patient Report",
            "Author": "DermAI",
            "Subject": "Personal, analysis, and clinical patient information",
        },
    ) as pdf:
        patient = report["patient"]
        generated_at = datetime.now(timezone.utc).isoformat()

        def render_page(lines: list[tuple[str, str, str]]) -> None:
            figure = Figure(figsize=(8.27, 11.69), facecolor="white")
            axes = figure.add_axes([0.08, 0.06, 0.84, 0.88])
            axes.axis("off")
            axes.text(
                0,
                1,
                "DermAI — Patient Details Report",
                fontsize=18,
                fontweight="bold",
                color="#14344A",
                transform=axes.transAxes,
            )
            axes.text(
                0,
                0.965,
                f"Report generated: {generated_at}",
                fontsize=8,
                color="#666666",
                transform=axes.transAxes,
            )

            y = 0.925
            for kind, label, text in lines:
                if kind == "heading":
                    axes.text(
                        0,
                        y,
                        label,
                        fontsize=12,
                        fontweight="bold",
                        color="#1F5D78",
                        transform=axes.transAxes,
                    )
                    y -= 0.035
                elif kind == "field":
                    wrapped = textwrap.wrap(str(text), width=78) or [""]
                    axes.text(
                        0,
                        y,
                        f"{label}: ",
                        fontsize=9,
                        fontweight="bold",
                        color="#202020",
                        transform=axes.transAxes,
                    )
                    axes.text(
                        0.22,
                        y,
                        wrapped[0],
                        fontsize=9,
                        color="#202020",
                        transform=axes.transAxes,
                    )
                    for continuation in wrapped[1:]:
                        y -= 0.022
                        axes.text(
                            0.22,
                            y,
                            continuation,
                            fontsize=9,
                            color="#202020",
                            transform=axes.transAxes,
                        )
                    y -= 0.032
                else:
                    wrapped = textwrap.wrap(f"• {text}", width=96) or [""]
                    for wrapped_line in wrapped:
                        axes.text(
                            0,
                            y,
                            wrapped_line,
                            fontsize=9,
                            color="#202020",
                            transform=axes.transAxes,
                        )
                        y -= 0.022
                    y -= 0.018
            pdf.savefig(figure)

        lines: list[tuple[str, str, str]] = [
            ("heading", "Personal Information", ""),
            ("field", "Patient name", patient["full_name"]),
            ("field", "Email address", patient["email"]),
            ("field", "Patient ID", str(patient["patient_id"])),
            ("field", "Age", str(patient["age"]) if patient["age"] is not None else "Not provided"),
            ("field", "Gender", str(patient["gender"])),
            ("field", "Contact information", str(patient["contact_information"])),
            ("heading", "Medical Information", ""),
            ("field", "Medical history", str(patient["medical_history"])),
            ("field", "Known allergies", str(patient["known_allergies"])),
            ("heading", "Analysis History", ""),
        ]

        analyses = report["analysis_history"]
        if not analyses:
            lines.append(("bullet", "", "No analysis records available."))
        else:
            for index, analysis in enumerate(analyses, start=1):
                lines.append(("heading", f"Analysis {index}", ""))
                lines.append(("field", "Case ID", str(analysis["case_id"])))
                lines.append(("field", "Analysis date", analysis["analysis_date"] or "Not provided"))
                lines.append(("field", "Prediction", str(analysis["prediction"])))
                confidence = analysis["confidence"]
                lines.append(
                    (
                        "field",
                        "Confidence",
                        f"{confidence:.2f}%" if confidence is not None else "Not provided",
                    )
                )
                lines.append(("field", "Status", str(analysis["analysis_status"])))
                lines.append(("field", "Model version", str(analysis["model_version"])))
                lines.append(("field", "Body location", str(analysis["body_location"])))
                lines.append(("field", "Image source", str(analysis["image_source"])))

                risk = analysis["clinician_risk_assessment"]
                if risk:
                    lines.append(("field", "Clinician risk", str(risk["risk_category"])))
                    lines.append(("field", "Risk reason", str(risk["reason"])))
                    lines.append(("field", "Clinician", str(risk["clinician_name"])))
                    lines.append(
                        (
                            "field",
                            "Assessment date",
                            risk["assessment_date"] or "Not provided",
                        )
                    )
                else:
                    lines.append(("field", "Clinician risk assessment", "Not provided"))

        lines.append(("heading", "Clinical Information", ""))
        notes = report["clinical_notes"]
        if not notes:
            lines.append(("bullet", "", "No clinical notes available."))
        else:
            for note in notes:
                lines.append(("bullet", "", str(note["content"])))
                lines.append(
                    (
                        "field",
                        "Clinician",
                        f"{note['author_name']} — {note['created_at'] or 'Date not provided'}",
                    )
                )

        # Prescription section in patient PDF
        lines.append(("heading", "Prescriptions", ""))
        prescriptions = report.get("prescriptions", [])

        if not prescriptions:
            lines.append(("bullet", "", "No prescriptions available."))
        else:
            for index, prescription in enumerate(prescriptions, start=1):
                lines.append((
                    "heading",
                    f"Prescription {index} (ID: {prescription['prescription_id']})",
                    "",
                ))
                lines.append(("field", "Case ID", str(prescription["case_id"])))
                lines.append((
                    "field",
                    "Prescription date",
                    prescription["prescription_date"] or "Not provided",
                ))
                lines.append((
                    "field",
                    "Prescribing clinician",
                    prescription["clinician_name"],
                ))
                lines.append(("field", "Status", prescription["status"].upper()))

                if prescription["status"] == "cancelled":
                    lines.append((
                        "field",
                        "Cancellation reason",
                        prescription["cancellation_reason"] or "Not provided",
                    ))
                    lines.append((
                        "field",
                        "Cancelled at",
                        prescription["cancelled_at"] or "Not provided",
                    ))

                lines.append(("field", "Medicines", ""))
                for medicine_index, medicine in enumerate(
                    prescription["items"], start=1
                ):
                    lines.append((
                        "bullet",
                        "",
                        f"Medicine {medicine_index}: {medicine['medicine_name']}",
                    ))
                    lines.append(("field", "Dosage", medicine["dosage"]))
                    lines.append(("field", "Frequency", medicine["frequency"]))
                    lines.append(("field", "Duration", medicine["duration"]))
                    lines.append((
                        "field",
                        "Instructions",
                        medicine["instructions"] or "None provided",
                    ))

        lines.append((
            "bullet",
            "",
            "Prescriptions are clinician-entered records and are not AI-generated treatment advice.",
        ))
        # Expand wrapped fields and notes into visual rows, then split pages
        # before rendering so long clinical notes continue across pages.
        visual_lines: list[tuple[str, str, str]] = []
        for kind, label, text in lines:
            if kind == "heading":
                visual_lines.append((kind, label, text))
            elif kind == "field":
                wrapped = textwrap.wrap(str(text), width=78) or [""]
                visual_lines.append(("field", label, wrapped[0]))
                for continuation in wrapped[1:]:
                    visual_lines.append(("field", "", continuation))
            else:
                wrapped = textwrap.wrap(f"• {text}", width=96) or [""]
                visual_lines.extend(("bullet", "", wrapped_line) for wrapped_line in wrapped)

        visual_rows_per_page = 26
        for start in range(0, len(visual_lines), visual_rows_per_page):
            render_page(visual_lines[start:start + visual_rows_per_page])

    return buffer.getvalue()


@app.get("/patient/details")
def get_patient_details(current_user=Depends(get_current_user)):
    if current_user["role"] != "patient":
        raise HTTPException(status_code=403, detail="Patient access required")

    connection = get_db_connection()
    cursor = None
    try:
        report = load_patient_details_payload(connection, current_user)
        cursor = connection.cursor()
        write_audit_event(
            cursor,
            current_user["id"],
            "patient_details_viewed",
            "patient",
            current_user["id"],
        )
        connection.commit()
        return report
    except HTTPException:
        connection.rollback()
        raise
    except Exception as exc:
        connection.rollback()
        logger.exception("Unable to load patient details")
        raise HTTPException(status_code=500, detail="Unable to load patient details") from exc
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


@app.get("/patient/details/pdf")
def download_patient_details_pdf(current_user=Depends(get_current_user)):
    if current_user["role"] != "patient":
        raise HTTPException(status_code=403, detail="Patient access required")

    connection = get_db_connection()
    cursor = None
    try:
        report = load_patient_details_payload(connection, current_user)
        pdf_bytes = patient_details_pdf(report)
        cursor = connection.cursor()
        write_audit_event(
            cursor,
            current_user["id"],
            "patient_details_pdf_downloaded",
            "patient",
            current_user["id"],
        )

        cursor.execute(
            """
            INSERT INTO notifications (
                user_id, notification_type, alert_level,
                title, description
            )
            VALUES (
                %s, 'REPORT_GENERATED', 'INFORMATIONAL',
                %s, %s
            );
            """,
            (
                current_user["id"],
                "Patient report generated",
                "Your patient details PDF report has been generated successfully.",
            ),
        )

        connection.commit()
        filename = f"dermai-patient-details-{current_user['id']}.pdf"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except HTTPException:
        connection.rollback()
        raise
    except Exception as exc:
        connection.rollback()
        logger.exception("Unable to generate patient details PDF")
        raise HTTPException(status_code=500, detail="Unable to generate patient details PDF") from exc
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


@app.put("/patient/profile")
def update_patient_profile(
    data: PatientProfileUpdateRequest,
    current_user=Depends(get_current_user),
):
    if current_user["role"] != "patient":
        raise HTTPException(
            status_code=403,
            detail="Only patients can update their profile",
        )

    connection = get_db_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(
            """
            INSERT INTO patient_profiles (
                age,
                gender,
                medical_history,
                known_allergies,
                patient_id
            )
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (patient_id) DO UPDATE
            SET
                age = EXCLUDED.age,
                gender = EXCLUDED.gender,
                medical_history = EXCLUDED.medical_history,
                known_allergies = EXCLUDED.known_allergies,
                updated_at = CURRENT_TIMESTAMP
            RETURNING
                patient_id,
                age,
                gender,
                medical_history,
                known_allergies,
                updated_at
            """,
            (
                data.age,
                data.gender,
                data.medical_history,
                data.known_allergies,
                current_user["id"],
            ),
        )

        row = cursor.fetchone()

        if row is None:
            raise HTTPException(
                status_code=500,
                detail="Unable to save patient profile",
            )

        connection.commit()

        return {
            "patient_id": row[0],
            "full_name": current_user["name"],
            "email": current_user["email"],
            "age": row[1],
            "gender": row[2],
            "medical_history": row[3],
            "known_allergies": row[4],
            "updated_at": row[5].isoformat() if row[5] else None,
        }

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()


@app.get("/patients/{patient_id}/clinical-notes")
def get_patient_clinical_notes(
    patient_id: int,
    current_user=Depends(get_current_user),
):
    role = current_user["role"]

    if role == "patient" and patient_id != current_user["id"]:
        raise HTTPException(
            status_code=403,
            detail="You can only view your own clinical notes",
        )

    if role not in ("patient", "clinician", "admin"):
        raise HTTPException(
            status_code=403,
            detail="You are not allowed to view clinical notes",
        )

    connection = get_db_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(
            """
            SELECT
                n.id,
                n.patient_id,
                n.author_id,
                author.full_name,
                n.content,
                n.created_at,
                n.updated_at
            FROM clinical_notes n
            JOIN users author
                ON author.id = n.author_id
            WHERE n.patient_id = %s
            ORDER BY n.created_at DESC, n.id DESC
            """,
            (patient_id,),
        )

        rows = cursor.fetchall()

        notes = []

        for row in rows:
            notes.append({
                "id": row[0],
                "patient_id": row[1],
                "author_id": row[2],
                "author_name": row[3],
                "content": row[4],
                "created_at": row[5].isoformat() if row[5] else None,
                "updated_at": row[6].isoformat() if row[6] else None,
            })

        return {"notes": notes}

    finally:
        cursor.close()
        connection.close()


@app.post("/patients/{patient_id}/clinical-notes", status_code=201)
def create_patient_clinical_note(
    patient_id: int,
    data: ClinicalNoteCreateRequest,
    current_user=Depends(get_current_user),
):
    if current_user["role"] not in ("clinician", "admin"):
        raise HTTPException(
            status_code=403,
            detail="Only clinicians can create clinical notes",
        )

    connection = get_db_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(
            """
            INSERT INTO clinical_notes (
                patient_id,
                author_id,
                content
            )
            SELECT
                u.id,
                %s,
                %s
            FROM users u
            WHERE u.id = %s
              AND u.role = 'patient'
            RETURNING
                id,
                patient_id,
                author_id,
                content,
                created_at,
                updated_at
            """,
            (
                current_user["id"],
                data.content,
                patient_id,
            ),
        )

        row = cursor.fetchone()

        if row is None:
            connection.rollback()
            raise HTTPException(
                status_code=404,
                detail="Patient not found",
            )

        connection.commit()

        return {
            "id": row[0],
            "patient_id": row[1],
            "author_id": row[2],
            "author_name": current_user["name"],
            "content": row[3],
            "created_at": row[4].isoformat() if row[4] else None,
            "updated_at": row[5].isoformat() if row[5] else None,
        }

    except HTTPException:
        raise

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()

@app.post("/cases/{case_id}/risk-assessments", status_code=201)
def create_case_risk_assessment(
    case_id: int,
    data: ClinicianRiskAssessmentCreateRequest,
    current_user=Depends(get_current_user),
):
    if current_user["role"] not in ("clinician", "admin"):
        raise HTTPException(
            status_code=403,
            detail="Only clinicians can create risk assessments",
        )

    connection = get_db_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(
            """
            INSERT INTO case_risk_assessments (
                case_id,
                clinician_id,
                risk_category,
                reason
            )
            SELECT
                c.case_id,
                %s,
                %s,
                %s
            FROM case_information c
            JOIN analysis_events a
                ON a.id = c.analysis_event_id
            JOIN users patient
                ON patient.id = a.user_id
            WHERE c.case_id = %s
              AND patient.role = 'patient'
            RETURNING
                assessment_id,
                case_id,
                clinician_id,
                risk_category,
                reason,
                created_at;
            """,
            (
                current_user["id"],
                data.risk_category,
                data.reason,
                case_id,
            ),
        )

        row = cursor.fetchone()

        if row is None:
            connection.rollback()
            raise HTTPException(
                status_code=404,
                detail="Patient case not found",
            )

        write_audit_event(
            cursor,
            current_user["id"],
            "case_risk_assessment_created",
            "case_information",
            case_id,
            {
                "assessment_id": row[0],
                "risk_category": row[3],
            },
        )

        # Find the patient who owns this case.
        cursor.execute(
            """
            SELECT a.user_id, c.analysis_event_id
            FROM case_information c
            JOIN analysis_events a
                ON a.id = c.analysis_event_id
            WHERE c.case_id = %s;
            """,
            (case_id,),
        )
        patient_info = cursor.fetchone()

        notification_details = {
            "high_risk": (
                "HIGH_RISK_PREDICTION",
                "HIGH",
                "High-risk assessment recorded",
                "A clinician has recorded a high-risk assessment for your case. "
                "Please contact your healthcare professional for guidance. "
                "This assessment is not a diagnosis.",
            ),
            "requires_clinical_review": (
                "CLINICAL_REVIEW_RECOMMENDED",
                "HIGH",
                "Clinical review recommended",
                "A clinician has recommended a clinical review for your case. "
                "Please contact your healthcare professional for guidance.",
            ),
        }

        notification = notification_details.get(row[3])

        if patient_info is not None and patient_info[0] is not None and notification:
            notification_type, alert_level, title, description = notification

            cursor.execute(
                """
                INSERT INTO notifications (
                    user_id, notification_type, alert_level,
                    title, description, case_id,
                    analysis_event_id, event_key
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (event_key) DO NOTHING;
                """,
                (
                    patient_info[0],
                    notification_type,
                    alert_level,
                    title,
                    description,
                    case_id,
                    patient_info[1],
                    f"clinician_risk_assessment:{row[0]}",
                ),
            )

        connection.commit()

        return {
            "assessment_id": row[0],
            "case_id": row[1],
            "clinician_id": row[2],
            "risk_category": row[3],
            "reason": row[4],
            "created_at": row[5].isoformat() if row[5] else None,
        }

    except HTTPException:
        raise

    except Exception:
        connection.rollback()
        logger.exception("Creating clinician risk assessment failed")
        raise HTTPException(
            status_code=500,
            detail="Could not save risk assessment",
        )

    finally:
        cursor.close()
        connection.close()

# --------------------------------------------------
# CASE MANAGEMENT ROUTES
# --------------------------------------------------

@app.get("/patient/cases")
def patient_cases(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user=Depends(get_current_user),
):
    if current_user["role"] != "patient":
        raise HTTPException(
            status_code=403,
            detail="Patient access required",
        )

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        try:
            cursor.execute(
                """
                SELECT
                    c.case_id,
                    p.id,
                    a.user_id,
                    u.full_name,
                    u.email,
                    p.filename,
                    c.capture_date,
                    c.body_location,
                    c.image_source,
                    c.analysis_status,
                    c.model_version,
                    c.prediction_result,
                    a.completed_at,
                    (
                        p.image_data IS NOT NULL
                        AND p.image_media_type IS NOT NULL
                    ),
                    c.itch,
                    c.grew,
                    c.hurt,
                    c.changed,
                    c.bleed,
                    c.elevation,
                    c.image_quality_status,
                    c.historical_analysis_status,
                    c.dataset_evidence_status,
                    c.risk_category,
                    c.image_quality_details,
                    c.assessment_details,
                    latest_risk_assessment.assessment_id,
                    latest_risk_assessment.risk_category,
                    latest_risk_assessment.reason,
                    latest_risk_assessment.clinician_id,
                    latest_risk_assessment.clinician_name,
                    latest_risk_assessment.created_at
                FROM case_information c
                JOIN analysis_events a
                    ON c.analysis_event_id = a.id
                JOIN users u
                    ON a.user_id = u.id
                JOIN prediction_history p
                    ON p.analysis_event_id = a.id
                LEFT JOIN LATERAL (
                    SELECT
                        ra.assessment_id,
                        ra.risk_category,
                        ra.reason,
                        ra.clinician_id,
                        clinician.full_name AS clinician_name,
                        ra.created_at
                    FROM case_risk_assessments ra
                    JOIN users clinician
                        ON clinician.id = ra.clinician_id
                    WHERE ra.case_id = c.case_id
                    ORDER BY ra.created_at DESC, ra.assessment_id DESC
                    LIMIT 1
                ) latest_risk_assessment ON TRUE
                WHERE a.user_id = %s
                ORDER BY a.completed_at DESC, c.case_id DESC
                LIMIT %s OFFSET %s;
                """,
                (current_user["id"], limit, offset),
            )

            rows = cursor.fetchall()

            cases = [
                {
                    "case_id": row[0],
                    "prediction_id": row[1],
                    "patient_id": row[2],
                    "patient_name": row[3],
                    "patient_email": row[4],
                    "filename": row[5],
                    "capture_date": row[6].isoformat() if row[6] else "",
                    "body_location": row[7],
                    "image_source": row[8],
                    "analysis_status": row[9] or "pending",
                    "model_version": row[10] or MODEL_VERSION,
                    "prediction_result": row[11],
                    "completed_at": row[12].isoformat() if row[12] else None,
                    "image_available": row[13],
                    "image_id": row[1],
                    "image_filename": row[5],
                    "created_at": row[12].isoformat() if row[12] else "",
                    "itch": row[14] or "unknown",
                    "grew": row[15] or "unknown",
                    "hurt": row[16] or "unknown",
                    "changed": row[17] or "unknown",
                    "bleed": row[18] or "unknown",
                    "elevation": row[19] or "unknown",
                    "image_quality_status": row[20] or "not_assessed",
                    "historical_analysis_status": row[21] or "not_assessed",
                    "dataset_evidence_status": row[22] or "not_assessed",
                    "risk_category": row[23] or "not_established",
                    "image_quality_details": row[24] or {},
                    "assessment_details": row[25] or {},
                    "clinician_risk_assessment": {
                        "assessment_id": row[26],
                        "risk_category": row[27],
                        "reason": row[28],
                        "clinician_id": row[29],
                        "clinician_name": row[30],
                        "created_at": row[31].isoformat() if row[31] else None,
                    } if row[26] is not None else None,
                }
                for row in rows
            ]

            return {
                "cases": cases,
                "next_offset": (
                    offset + len(rows) if len(rows) == limit else None
                ),
            }

        finally:
            cursor.close()

    finally:
        connection.close()


def _get_prescription_items(cursor, prescription_id: int) -> list:
    cursor.execute(
        """
        SELECT item_id, medicine_name, dosage, frequency, duration, instructions
        FROM prescription_items
        WHERE prescription_id = %s AND is_current = TRUE
        ORDER BY item_id;
        """,
        (prescription_id,),
    )
    return [
        {
            "item_id": row[0],
            "medicine_name": row[1],
            "dosage": row[2],
            "frequency": row[3],
            "duration": row[4],
            "instructions": row[5],
        }
        for row in cursor.fetchall()
    ]


def _insert_prescription_items(cursor, prescription_id: int, items: list) -> None:
    for item in items:
        values = item.model_dump() if hasattr(item, "model_dump") else item
        cursor.execute(
            """
            INSERT INTO prescription_items
                (prescription_id, medicine_name, dosage, frequency, duration, instructions)
            VALUES (%s, %s, %s, %s, %s, %s);
            """,
            (
                prescription_id,
                values["medicine_name"],
                values["dosage"],
                values["frequency"],
                values["duration"],
                values.get("instructions", ""),
            ),
        )


@app.post("/cases/{case_id}/prescriptions", status_code=201)
def create_prescription(
    case_id: int,
    data: PrescriptionCreateRequest,
    current_user=Depends(get_current_user),
):
    if current_user["role"] != "clinician":
        raise HTTPException(status_code=403, detail="Only clinicians can create prescriptions")

    connection = get_db_connection()
    cursor = connection.cursor()
    try:
        cursor.execute(
            """
            INSERT INTO prescriptions
                (case_id, patient_id, clinician_id, prescription_date)
            SELECT c.case_id, a.user_id, %s, %s
            FROM case_information c
            JOIN analysis_events a ON a.id = c.analysis_event_id
            JOIN users patient ON patient.id = a.user_id
            WHERE c.case_id = %s
              AND patient.role = 'patient'
            RETURNING prescription_id, case_id, patient_id, clinician_id,
                      prescription_date, status, created_at, updated_at;
            """,
            (current_user["id"], data.prescription_date, case_id),
        )
        row = cursor.fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Patient case not found")

        _insert_prescription_items(cursor, row[0], data.items)

        write_audit_event(
            cursor,
            current_user["id"],
            "prescription_created",
            "prescription",
            row[0],
            {"case_id": case_id, "number_of_medicines": len(data.items)},
        )
        connection.commit()

        return {
            "prescription_id": row[0],
            "case_id": row[1],
            "patient_id": row[2],
            "clinician_id": row[3],
            "prescription_date": row[4],
            "status": row[5],
            "created_at": row[6],
            "updated_at": row[7],
            "items": _get_prescription_items(cursor, row[0]),
        }
    except HTTPException:
        connection.rollback()
        raise
    except Exception as exc:
        connection.rollback()
        logger.exception("Unable to create prescription")
        raise HTTPException(status_code=500, detail="Unable to create prescription") from exc
    finally:
        cursor.close()
        connection.close()


@app.get("/cases/{case_id}/prescriptions")
def get_case_prescriptions(
    case_id: int,
    current_user=Depends(get_current_user),
):
    if current_user["role"] != "clinician":
        raise HTTPException(status_code=403, detail="Clinician access required")

    connection = get_db_connection()
    cursor = connection.cursor()
    try:
        cursor.execute(
            """
            SELECT c.case_id
            FROM case_information c
            JOIN analysis_events a ON a.id = c.analysis_event_id
            JOIN users patient ON patient.id = a.user_id
            WHERE c.case_id = %s AND patient.role = 'patient';
            """,
            (case_id,),
        )
        if cursor.fetchone() is None:
            raise HTTPException(status_code=404, detail="Patient case not found")

        cursor.execute(
            """
            SELECT p.prescription_id, p.case_id, p.patient_id, p.clinician_id,
                   p.prescription_date, p.status, p.cancellation_reason,
                   p.cancelled_at, p.created_at, p.updated_at,
                   clinician.full_name
            FROM prescriptions p
            JOIN users clinician ON clinician.id = p.clinician_id
            WHERE p.case_id = %s
            ORDER BY p.prescription_date DESC, p.prescription_id DESC;
            """,
            (case_id,),
        )

        prescriptions = []
        for row in cursor.fetchall():
            prescriptions.append({
                "prescription_id": row[0],
                "case_id": row[1],
                "patient_id": row[2],
                "clinician_id": row[3],
                "prescription_date": row[4],
                "status": row[5],
                "cancellation_reason": row[6],
                "cancelled_at": row[7],
                "created_at": row[8],
                "updated_at": row[9],
                "clinician_name": row[10],
                "items": _get_prescription_items(cursor, row[0]),
            })

        return {"prescriptions": prescriptions}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unable to retrieve case prescriptions")
        raise HTTPException(status_code=500, detail="Unable to retrieve prescriptions") from exc
    finally:
        cursor.close()
        connection.close()


@app.put("/prescriptions/{prescription_id}")
def update_prescription(
    prescription_id: int,
    data: PrescriptionUpdateRequest,
    current_user=Depends(get_current_user),
):
    if current_user["role"] != "clinician":
        raise HTTPException(status_code=403, detail="Only clinicians can edit prescriptions")

    connection = get_db_connection()
    cursor = connection.cursor()
    try:
        cursor.execute(
            """
            SELECT prescription_id, case_id, patient_id, clinician_id,
                   prescription_date, status, created_at
            FROM prescriptions
            WHERE prescription_id = %s
            FOR UPDATE;
            """,
            (prescription_id,),
        )
        row = cursor.fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Prescription not found")
        if row[5] != "active":
            raise HTTPException(status_code=409, detail="Cancelled prescriptions cannot be edited")

        old_items = _get_prescription_items(cursor, prescription_id)
        cursor.execute(
            """
            SELECT COALESCE(MAX(version_no), 0) + 1
            FROM prescription_history
            WHERE prescription_id = %s;
            """,
            (prescription_id,),
        )
        version_no = cursor.fetchone()[0]

        snapshot = {
            "prescription_id": row[0],
            "case_id": row[1],
            "patient_id": row[2],
            "clinician_id": row[3],
            "prescription_date": row[4].isoformat(),
            "status": row[5],
            "created_at": row[6].isoformat(),
            "items": old_items,
        }

        cursor.execute(
            """
            INSERT INTO prescription_history
                (prescription_id, version_no, edited_by, snapshot)
            VALUES (%s, %s, %s, %s::jsonb);
            """,
            (
                prescription_id,
                version_no,
                current_user["id"],
                json.dumps(snapshot, default=str),
            ),
        )

        cursor.execute(
            """
            UPDATE prescriptions
            SET prescription_date = %s, updated_at = NOW()
            WHERE prescription_id = %s;
            """,
            (data.prescription_date, prescription_id),
        )

        cursor.execute(
            """
            UPDATE prescription_items
            SET is_current = FALSE
            WHERE prescription_id = %s AND is_current = TRUE;
            """,
            (prescription_id,),
        )
        _insert_prescription_items(cursor, prescription_id, data.items)

        write_audit_event(
            cursor,
            current_user["id"],
            "prescription_updated",
            "prescription",
            prescription_id,
            {"case_id": row[1], "history_version": version_no,
             "number_of_medicines": len(data.items)},
        )
        connection.commit()

        return {
            "message": "Prescription updated successfully",
            "prescription_id": prescription_id,
            "history_version": version_no,
            "status": "active",
            "items": _get_prescription_items(cursor, prescription_id),
        }
    except HTTPException:
        connection.rollback()
        raise
    except Exception as exc:
        connection.rollback()
        logger.exception("Unable to update prescription")
        raise HTTPException(status_code=500, detail="Unable to update prescription") from exc
    finally:
        cursor.close()
        connection.close()


@app.post("/prescriptions/{prescription_id}/cancel")
def cancel_prescription(
    prescription_id: int,
    data: PrescriptionCancelRequest,
    current_user=Depends(get_current_user),
):
    if current_user["role"] != "clinician":
        raise HTTPException(status_code=403, detail="Only clinicians can cancel prescriptions")

    connection = get_db_connection()
    cursor = connection.cursor()
    try:
        cursor.execute(
            """
            SELECT prescription_id, case_id, status
            FROM prescriptions
            WHERE prescription_id = %s
            FOR UPDATE;
            """,
            (prescription_id,),
        )
        row = cursor.fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Prescription not found")
        if row[2] == "cancelled":
            raise HTTPException(status_code=409, detail="Prescription is already cancelled")

        cursor.execute(
            """
            UPDATE prescriptions
            SET status = 'cancelled',
                cancellation_reason = %s,
                cancelled_at = NOW(),
                cancelled_by = %s,
                updated_at = NOW()
            WHERE prescription_id = %s;
            """,
            (data.cancellation_reason, current_user["id"], prescription_id),
        )

        write_audit_event(
            cursor,
            current_user["id"],
            "prescription_cancelled",
            "prescription",
            prescription_id,
            {"case_id": row[1], "cancellation_reason": data.cancellation_reason},
        )
        connection.commit()

        return {
            "message": "Prescription cancelled successfully",
            "prescription_id": prescription_id,
            "status": "cancelled",
            "cancellation_reason": data.cancellation_reason,
        }
    except HTTPException:
        connection.rollback()
        raise
    except Exception as exc:
        connection.rollback()
        logger.exception("Unable to cancel prescription")
        raise HTTPException(status_code=500, detail="Unable to cancel prescription") from exc
    finally:
        cursor.close()
        connection.close()

@app.get("/clinician/cases")
def clinician_cases(
    limit: int = Query(default=100, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    clinician=Depends(get_current_user),
):
    if clinician["role"] not in ("clinician", "admin"):
        raise HTTPException(
            status_code=403,
            detail="Clinician access required",
        )

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        try:
            cursor.execute(
                """
                SELECT
                    c.case_id,
                    p.id,
                    a.user_id,
                    u.full_name,
                    u.email,
                    p.filename,
                    c.capture_date,
                    c.body_location,
                    c.image_source,
                    c.analysis_status,
                    c.model_version,
                    c.prediction_result,
                    a.completed_at,
                    (
                        p.image_data IS NOT NULL
                        AND p.image_media_type IS NOT NULL
                    ),
                    c.itch,
                    c.grew,
                    c.hurt,
                    c.changed,
                    c.bleed,
                    c.elevation,
                    c.image_quality_status,
                    c.historical_analysis_status,
                    c.dataset_evidence_status,
                    c.risk_category,
                    c.image_quality_details,
                    c.assessment_details,
                    latest_risk_assessment.assessment_id,
                    latest_risk_assessment.risk_category,
                    latest_risk_assessment.reason,
                    latest_risk_assessment.clinician_id,
                    latest_risk_assessment.clinician_name,
                    latest_risk_assessment.created_at
                FROM case_information c
                JOIN analysis_events a
                    ON c.analysis_event_id = a.id
                JOIN users u
                    ON a.user_id = u.id
                JOIN prediction_history p
                    ON p.analysis_event_id = a.id
                LEFT JOIN LATERAL (
                    SELECT
                        ra.assessment_id,
                        ra.risk_category,
                        ra.reason,
                        ra.clinician_id,
                        clinician.full_name AS clinician_name,
                        ra.created_at
                    FROM case_risk_assessments ra
                    JOIN users clinician
                        ON clinician.id = ra.clinician_id
                    WHERE ra.case_id = c.case_id
                    ORDER BY ra.created_at DESC, ra.assessment_id DESC
                    LIMIT 1
                ) latest_risk_assessment ON TRUE
                WHERE u.role = 'patient'
                ORDER BY a.completed_at DESC, c.case_id DESC
                LIMIT %s OFFSET %s;
                """,
                (limit, offset),
            )

            rows = cursor.fetchall()

            cases = [
                {
                    "case_id": row[0],
                    "prediction_id": row[1],
                    "patient_id": row[2],
                    "patient_name": row[3],
                    "patient_email": row[4],
                    "filename": row[5],
                    "capture_date": row[6].isoformat() if row[6] else "",
                    "body_location": row[7],
                    "image_source": row[8],
                    "analysis_status": row[9] or "pending",
                    "model_version": row[10] or MODEL_VERSION,
                    "prediction_result": row[11],
                    "completed_at": row[12].isoformat() if row[12] else None,
                    "image_available": row[13],
                    "image_id": row[1],
                    "image_filename": row[5],
                    "created_at": row[12].isoformat() if row[12] else "",
                    "itch": row[14] or "unknown",
                    "grew": row[15] or "unknown",
                    "hurt": row[16] or "unknown",
                    "changed": row[17] or "unknown",
                    "bleed": row[18] or "unknown",
                    "elevation": row[19] or "unknown",
                    "image_quality_status": row[20] or "not_assessed",
                    "historical_analysis_status": row[21] or "not_assessed",
                    "dataset_evidence_status": row[22] or "not_assessed",
                    "risk_category": row[23] or "not_established",
                    "image_quality_details": row[24] or {},
                    "assessment_details": row[25] or {},
                    "clinician_risk_assessment": {
                        "assessment_id": row[26],
                        "risk_category": row[27],
                        "reason": row[28],
                        "clinician_id": row[29],
                        "clinician_name": row[30],
                        "created_at": row[31].isoformat() if row[31] else None,
                    } if row[26] is not None else None,
                }
                for row in rows
            ]

            write_audit_event(
                cursor,
                clinician["id"],
                "clinician_cases_viewed",
                "patient_collection",
                None,
            )

            connection.commit()

            return {
                "cases": cases,
                "next_offset": (
                    offset + len(rows) if len(rows) == limit else None
                ),
            }

        except Exception as exc:
            connection.rollback()
            logger.exception("Clinician case listing failed")
            raise HTTPException(
                status_code=500,
                detail="Could not load clinician cases",
            ) from exc

        finally:
            cursor.close()

    finally:
        connection.close()


@app.get("/predictions/{prediction_id}/image")
def get_prediction_image(
    prediction_id: int,
    current_user=Depends(get_current_user),
):
    role = current_user["role"]

    if role not in ("patient", "clinician", "admin"):
        raise HTTPException(
            status_code=403,
            detail="Image access not permitted",
        )

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        try:
            if role == "patient":
                cursor.execute(
                    """
                    SELECT p.image_data, p.image_media_type
                    FROM prediction_history p
                    WHERE p.id = %s AND p.user_id = %s;
                    """,
                    (prediction_id, current_user["id"]),
                )

            else:
                cursor.execute(
                    """
                    SELECT p.image_data, p.image_media_type
                    FROM prediction_history p
                    JOIN users u ON p.user_id = u.id
                    WHERE p.id = %s
                      AND u.role = 'patient';
                    """,
                    (prediction_id,),
                )

            image_row = cursor.fetchone()

            if not image_row or not image_row[0] or not image_row[1]:
                raise HTTPException(
                    status_code=404,
                    detail="Image not found",
                )

            image_data = bytes(image_row[0])
            media_type = image_row[1]

            if role in ("clinician", "admin"):
                write_audit_event(
                    cursor,
                    current_user["id"],
                    "clinician_analysis_image_viewed",
                    "prediction",
                    prediction_id,
                )
                connection.commit()

            return Response(
                content=image_data,
                media_type=media_type,
                headers={
                    "Cache-Control": "private, no-store",
                    "X-Content-Type-Options": "nosniff",
                },
            )

        except HTTPException:
            raise

        except Exception as exc:
            connection.rollback()
            logger.exception("Prediction image retrieval failed")
            raise HTTPException(
                status_code=500,
                detail="Could not retrieve analysis image",
            ) from exc

        finally:
            cursor.close()

    finally:
        connection.close()
from classification.routes import create_classification_router

app.include_router(
    create_classification_router(
        get_current_user,
        require_dashboard_role,
    )
)



