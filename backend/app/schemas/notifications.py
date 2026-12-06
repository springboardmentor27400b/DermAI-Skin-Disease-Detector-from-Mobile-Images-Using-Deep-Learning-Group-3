from datetime import datetime

from pydantic import BaseModel, ConfigDict


class NotificationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    case_id: int
    follow_up_id: int | None = None
    event_type: str
    status: str
    title: str | None = None
    message: str | None = None
    severity: str = "information"
    created_at: datetime
    read_at: datetime | None
