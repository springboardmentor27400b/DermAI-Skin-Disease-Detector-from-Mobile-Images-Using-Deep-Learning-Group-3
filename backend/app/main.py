from contextlib import asynccontextmanager
import logging
from pathlib import Path
import re

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from .config import settings
from .db import Base, SessionLocal, engine
from .models import User
from .routers import analysis, assistant, auth, cases, dashboard, registry
from .security import hash_pw
from .services.inference import predictor

logger = logging.getLogger("uvicorn.error")


def migrate_legacy_schema():
    """Add columns introduced after the first local database was created.

    SQLAlchemy's create_all creates missing tables, but does not add columns to
    existing tables. Keep this small migration for the app's SQLite/Postgres
    development and single-container deployments.
    """
    from sqlalchemy import inspect, text

    additions = {
        "users": {
            "token_version": "INTEGER NOT NULL DEFAULT 0",
            "requested_role": "VARCHAR(20)",
        },
        "analyses": {
            "image_id": "VARCHAR(40)",
            "captured": "VARCHAR(10)",
            "preprocessed_path": "VARCHAR(300)",
            "mask_path": "VARCHAR(300)",
            "actual_result": "VARCHAR(120)",
            "review_basis": "VARCHAR(32)",
            "review_note": "TEXT",
            "reviewed_by": "INTEGER",
            "reviewed_at": "TIMESTAMP WITH TIME ZONE" if engine.dialect.name == "postgresql" else "DATETIME",
        },
        "case_images": {"original_filename": "VARCHAR(255) NOT NULL DEFAULT 'upload'"},
        "notifications": {
            "title": "VARCHAR(120) NOT NULL DEFAULT 'Update'",
            "category": "VARCHAR(32) NOT NULL DEFAULT 'general'",
            "case_id": "INTEGER",
            "analysis_id": "INTEGER",
            "due_at": "TIMESTAMP WITH TIME ZONE" if engine.dialect.name == "postgresql" else "DATETIME",
        },
    }
    inspector = inspect(engine)
    with engine.begin() as conn:
        if inspector.has_table("users"):
            existing_users = {column["name"] for column in inspector.get_columns("users")}
            if "username" not in existing_users:
                conn.execute(text('ALTER TABLE "users" ADD COLUMN "username" VARCHAR(32)'))
                rows = conn.execute(text('SELECT id, email FROM "users" ORDER BY id')).mappings().all()
                taken = set()
                for row in rows:
                    base = re.sub(r"[^a-z0-9._-]", "", (row["email"] or "").split("@", 1)[0].lower())[:32]
                    if len(base) < 3:
                        base = (base + "user")[:32]
                    candidate, suffix = base, 1
                    while candidate in taken:
                        tail = str(suffix)
                        candidate = f"{base[:32 - len(tail)]}{tail}"
                        suffix += 1
                    taken.add(candidate)
                    conn.execute(text('UPDATE "users" SET username = :username WHERE id = :id'),
                                 {"username": candidate, "id": row["id"]})
            conn.execute(text('CREATE UNIQUE INDEX IF NOT EXISTS "ix_users_username" ON "users" ("username")'))
        for table, columns in additions.items():
            if not inspector.has_table(table):
                continue
            existing = {column["name"] for column in inspector.get_columns(table)}
            for name, definition in columns.items():
                if name not in existing:
                    conn.execute(text(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {definition}'))
        if engine.dialect.name == "postgresql" and inspector.has_table("analyses"):
            conn.execute(text('ALTER TABLE "analyses" ALTER COLUMN "pred_class" TYPE VARCHAR(32)'))


def remove_2fa_schema():
    """Remove database state that was introduced only for email OTP sign-in."""
    from sqlalchemy import inspect, text

    inspector = inspect(engine)
    with engine.begin() as conn:
        if inspector.has_table("login_otps"):
            conn.execute(text('DROP TABLE "login_otps"'))
        if inspector.has_table("users"):
            columns = {column["name"] for column in inspector.get_columns("users")}
            if "email_verified" in columns:
                conn.execute(text('ALTER TABLE "users" DROP COLUMN "email_verified"'))


@asynccontextmanager
async def lifespan(app):
    logger.info("Initializing database schema")
    Base.metadata.create_all(engine)
    migrate_legacy_schema()
    remove_2fa_schema()
    logger.info("Database schema is ready")
    with SessionLocal() as db:
        if settings.admin_email and settings.admin_password and not db.query(User).filter_by(email=settings.admin_email).first():
            logger.info("Creating configured administrator account")
            db.add(User(email=settings.admin_email.lower(), username=auth.make_username(db, settings.admin_email),
                        name="Administrator", role="admin", hashed_password=hash_pw(settings.admin_password)))
            db.commit()
        logger.info("Registering available model checkpoints")
        registry.init_models(db)
    logger.info("Application startup is ready")
    yield


app = FastAPI(title="DermAI API", version="1.0", lifespan=lifespan,
              description="Skin-lesion screening and decision support. Not a medical diagnostic system.")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^(null|http://(localhost|127\.0\.0\.1)(:\d+)?)$",
    allow_methods=["*"],
    allow_headers=["*"],
)
api = APIRouter(prefix="/api")
for r in (auth.router, cases.router, analysis.router, dashboard.router, registry.router, assistant.router):
    api.include_router(r)


@api.get("/health")
def health():
    from sqlalchemy import text
    from sqlalchemy.exc import SQLAlchemyError
    from fastapi.responses import JSONResponse

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError:
        return JSONResponse(status_code=503, content={"status": "degraded", "database": "unavailable",
            "model": predictor.version, "simulated": predictor.demo,
            "inference_available": predictor.model is not None})
    return {"status": "ok", "database": "ok", "model": predictor.version, "simulated": predictor.demo,
            "inference_available": predictor.model is not None,
            "inference_unavailable_reason": predictor.load_error if predictor.model is None else None}


app.include_router(api)
UI = Path(__file__).resolve().parents[2] / "frontend"
if not UI.exists():
    UI = Path("/app/frontend")
REACT_UI = UI / "react" / "dist"


@app.get("/uploader", include_in_schema=False)
def uploader_redirect():
    """Redirect to the built React client when available, otherwise the legacy workspace."""
    return RedirectResponse(url="/uploader/" if REACT_UI.exists() else "/", status_code=307)

if REACT_UI.exists():
    app.mount("/uploader", StaticFiles(directory=REACT_UI, html=True), name="react-ui")
if UI.exists():
    app.mount("/", StaticFiles(directory=UI, html=True), name="ui")
