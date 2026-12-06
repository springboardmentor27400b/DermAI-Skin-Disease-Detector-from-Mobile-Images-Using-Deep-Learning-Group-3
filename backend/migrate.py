"""Safely adopt the legacy SQLAlchemy schema and apply versioned migrations."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect
from sqlalchemy import text

from app.database import engine


BASELINE_REVISION = "ec2bcf1e5e0b"


def migrate() -> None:
    """Stamp a verified unversioned legacy schema, then upgrade to the head."""
    config = Config(str(Path(__file__).resolve().with_name("alembic.ini")))
    with engine.connect() as connection:
        tables = set(inspect(connection).get_table_names())
        current_revision = None
        if "alembic_version" in tables:
            current_revision = connection.execute(
                text("SELECT version_num FROM alembic_version LIMIT 1")
            ).scalar_one_or_none()

    if tables and current_revision is None:
        # env.py compares every existing table/column/index against the
        # baseline before stamping. It refuses to adopt unexpected drift.
        command.stamp(config, BASELINE_REVISION)

    command.upgrade(config, "head")


if __name__ == "__main__":
    migrate()
