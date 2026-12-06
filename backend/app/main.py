from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import os
from urllib.parse import urlsplit
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.routers.admin import router as admin_router
from app.routers.auth import router as auth_router
from app.routers.cases import router as cases_router
from app.routers.images import router as images_router
from app.routers.ml import router as ml_router
from app.routers.patients import router as patients_router
from app.routers.notifications import router as notifications_router
from app.routers.research import router as research_router
from app.routers.dashboard import router as dashboard_router
from app.database import engine

app = FastAPI(title="DermAI API")
EDA_OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "eda_outputs"


def parse_cors_origins(value: str | None = None) -> list[str]:
    """Read explicit browser origins while keeping credentials out of wildcard CORS."""
    raw = os.getenv("CORS_ORIGINS") if value is None else value
    if not raw or not raw.strip():
        return ["http://localhost:5173"]

    origins = [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
    if not origins or "*" in origins:
        raise ValueError("CORS_ORIGINS must contain explicit HTTP(S) origins; wildcard is not allowed.")
    for origin in origins:
        parsed = urlsplit(origin)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.path or parsed.query or parsed.fragment:
            raise ValueError("Each CORS_ORIGINS entry must be an HTTP(S) origin without a path.")
    return origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(images_router)
app.include_router(patients_router)
app.include_router(notifications_router)
app.include_router(cases_router)
app.include_router(research_router)
app.include_router(ml_router)
app.include_router(admin_router)
app.include_router(dashboard_router)

app.mount(
    "/eda-assets",
    StaticFiles(directory=str(EDA_OUTPUTS_DIR)),
    name="eda-assets",
)


@app.get("/")
def home():
    return {"message": "Welcome to DermAI API"}


@app.get("/health")
def health_check():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError as error:
        raise HTTPException(status_code=503, detail="Database is not ready") from error
    return {"status": "healthy", "database": "ready"}
