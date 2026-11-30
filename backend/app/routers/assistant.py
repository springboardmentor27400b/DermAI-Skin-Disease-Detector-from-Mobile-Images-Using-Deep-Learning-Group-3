from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from ..deps import require
from ..models import User
from ..services import assistant as assistant_service

router = APIRouter(prefix="/assistant", tags=["assistant"])
ALL_ROLES = ("patient", "clinician", "researcher", "ml_engineer", "admin")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1200)

    @field_validator("message")
    @classmethod
    def message_has_text(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Enter a message")
        return value


@router.get("/status")
def status(user: User = Depends(require(*ALL_ROLES))):
    return {"available": True, "mode": "ai" if assistant_service.ai_enabled() else "guided"}


@router.post("/chat")
async def chat(payload: ChatRequest, user: User = Depends(require(*ALL_ROLES))):
    # Only the submitted text is sent to the configured provider; no image,
    # account profile, case record, or analysis result is attached or stored.
    return await assistant_service.answer(payload.message)
