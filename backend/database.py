import os
from pathlib import Path
from typing import Union

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import declarative_base, sessionmaker

BASE_DIR = Path(__file__).resolve().parent

# Load database settings from .env
load_dotenv(BASE_DIR / ".env")


def get_database_url(url_override: Union[str, None] = None) -> Union[str, URL]:
    """
    Resolve the database connection URL.
    Supports Render composite DATABASE_URL with automatic scheme normalization
    for Psycopg 3 (postgresql+psycopg://), while falling back to individual
    DB_* environment variables when DATABASE_URL is not set.
    """
    raw_url = (url_override if url_override is not None else os.getenv("DATABASE_URL") or "").strip()
    if raw_url:
        if raw_url.startswith("sqlite"):
            return raw_url
        if raw_url.startswith("postgres://"):
            raw_url = "postgresql+psycopg://" + raw_url[len("postgres://"):]
        elif raw_url.startswith("postgresql://") and not raw_url.startswith("postgresql+"):
            raw_url = "postgresql+psycopg://" + raw_url[len("postgresql://"):]
        return raw_url

    return URL.create(
        drivername="postgresql+psycopg",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", "5432") or "5432"),
        database=os.getenv("DB_NAME"),
    )


def build_engine_kwargs(url: Union[str, URL, None] = None) -> dict:
    """
    Build engine configuration kwargs appropriate for dialect.
    Enables connection liveness checks (pool_pre_ping) and recycling (pool_recycle)
    for PostgreSQL to prevent dropped idle connection errors on hosted platforms.
    """
    target = str(url if url is not None else DATABASE_URL)
    kwargs = {}
    if target.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["pool_pre_ping"] = True
        kwargs["pool_recycle"] = int(os.getenv("DB_POOL_RECYCLE", "1800") or "1800")
        kwargs["pool_size"] = int(os.getenv("DB_POOL_SIZE", "5") or "5")
        kwargs["max_overflow"] = int(os.getenv("DB_MAX_OVERFLOW", "10") or "10")
    return kwargs


DATABASE_URL = get_database_url()
engine_kwargs = build_engine_kwargs(DATABASE_URL)
engine = create_engine(DATABASE_URL, **engine_kwargs)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
