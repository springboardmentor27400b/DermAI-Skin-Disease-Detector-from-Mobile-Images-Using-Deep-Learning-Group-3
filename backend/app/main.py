"""
DermAI - Main FastAPI Application (Milestone 1 Correction & Milestone 2)
Provides RESTful endpoints for skin disease screening, clinician authentication,
role-based permissions, MongoDB management, dataset telemetry, and secure image ingestion.
"""

from contextlib import asynccontextmanager
import logging
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.app.mongo_db import get_mongo_db
from backend.app.ml.inference import warmup_primary_model
from backend.app.routes import (
    admin_routes,
    assistant_routes,
    auth_routes,
    cases,
    consultation_routes,
    database_routes,
    dataset_routes,
    model_routes,
    notification_routes,
    patient_routes,
)

logger = logging.getLogger("dermai.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler: connects to MongoDB and initializes collections and indexes on startup.
    """
    logger.info("Starting DermAI API service...")
    try:
        db = get_mongo_db()
        db.client.admin.command("ping")
        logger.info(f"MongoDB connected successfully to database: '{db.name}'. Collections verified.")
    except Exception as e:
        logger.error(f"Error initializing MongoDB on startup: {e}")
    warmup_primary_model(device="cpu")
    yield
    logger.info("Shutting down DermAI API service.")


app = FastAPI(
    title="DermAI API",
    description=(
        "Backend API for the DermAI skin lesion screening platform. "
        "Provides user authentication, role-based dashboards, dataset telemetry, EDA reports, "
        "clinical case records, MongoDB database governance, and deep learning image ingestion. "
        "Notice: Educational and academic research exploration only; not a clinically certified medical device."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# CORS Configuration: Explicit origins and broad regex prevent 'Failed to fetch' with credentials
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register route modules
app.include_router(auth_routes.router)
app.include_router(assistant_routes.router)
app.include_router(admin_routes.router)
app.include_router(cases.router)
app.include_router(consultation_routes.router)
app.include_router(notification_routes.router)
app.include_router(patient_routes.router)
app.include_router(database_routes.router)
app.include_router(model_routes.router)
app.include_router(dataset_routes.router)


@app.get("/")
def home():
    """Root health and welcome endpoint."""
    return {
        "message": "Welcome to DermAI Clinical Screening API",
        "project": "DermAI: Skin Disease Detector from Mobile Images Using Deep Learning",
        "milestone": "Milestone 1 Corrected & Milestone 2 Implemented",
        "database": "MongoDB (dermai_db)",
        "status": "running",
        "disclaimer": "Academic research and educational exploration only. Not a clinically validated diagnostic tool.",
    }


@app.get("/health")
def health_check():
    """Basic service liveness probe."""
    return {"status": "healthy"}


@app.get("/db-health")
def database_health_check():
    """MongoDB connectivity and readiness probe."""
    try:
        db = get_mongo_db()
        db.client.admin.command("ping")
        col_names = db.list_collection_names()
        return {
            "database": "connected",
            "engine": "MongoDB",
            "database_name": db.name,
            "collections_count": len(col_names),
        }
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        raise HTTPException(
            status_code=503,
            detail=f"MongoDB connection failed: {e}",
        )
