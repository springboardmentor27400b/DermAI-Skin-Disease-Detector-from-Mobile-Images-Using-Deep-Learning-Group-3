
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, sessionmaker

# Find the main DermAI project folder.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load database settings from .env.
load_dotenv(PROJECT_ROOT / ".env")

# Build the PostgreSQL connection URL safely.
DATABASE_URL = URL.create(
    drivername="postgresql+psycopg",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", "5432")),
    database=os.getenv("DB_NAME"),
)

# Create the database engine.
engine = create_engine(DATABASE_URL, pool_pre_ping=True)

# Create database sessions.
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)

# Base class for future database models.
class Base(DeclarativeBase):
    pass
