from __future__ import annotations

import sqlite3
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine

from app.database import Base
from app import models  # noqa: F401 - register all model metadata


BASELINE = "ec2bcf1e5e0b"
HEAD = "d4a91c7e2b60"
FEATURE_TABLES = {
    "case_follow_ups",
    "model_registrations",
    "notifications",
    "workflow_notifications",
}


def _config(monkeypatch, db_path: Path) -> Config:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    return Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))


def _revision(db_path: Path) -> str | None:
    with sqlite3.connect(db_path) as connection:
        row = connection.execute("SELECT version_num FROM alembic_version").fetchone()
    return row[0] if row else None


def test_fresh_database_upgrades_to_head_and_matches_metadata(tmp_path, monkeypatch):
    db_path = tmp_path / "fresh.db"
    config = _config(monkeypatch, db_path)

    command.upgrade(config, "head")
    command.check(config)

    assert _revision(db_path) == HEAD


def test_legacy_schema_is_stamped_and_upgraded_without_losing_rows(tmp_path, monkeypatch):
    db_path = tmp_path / "legacy.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    legacy_tables = [table for table in Base.metadata.sorted_tables if table.name not in FEATURE_TABLES]
    Base.metadata.create_all(engine, tables=legacy_tables)
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "INSERT INTO users (id, full_name, email, hashed_password, role, is_active, created_at) "
            "VALUES (41, 'Legacy User', 'legacy@example.test', 'hash', 'patient', 1, '2026-01-01 00:00:00')"
        )
    engine.dispose()

    config = _config(monkeypatch, db_path)
    command.stamp(config, BASELINE)
    command.upgrade(config, "head")
    command.check(config)

    with sqlite3.connect(db_path) as connection:
        assert connection.execute("SELECT id, email FROM users WHERE id = 41").fetchone() == (
            41,
            "legacy@example.test",
        )
        assert _revision(db_path) == HEAD


def test_legacy_create_all_schema_with_existing_feature_rows_is_adopted_safely(tmp_path, monkeypatch):
    db_path = tmp_path / "legacy-create-all.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "INSERT INTO users (id, full_name, email, hashed_password, role, is_active, created_at) "
            "VALUES (41, 'Legacy User', 'legacy-full@example.test', 'hash', 'administrator', 1, '2026-01-01 00:00:00')"
        )
        connection.exec_driver_sql(
            "INSERT INTO model_registrations "
            "(id, run_id, architecture, availability_state, metadata_snapshot, registered_by_id, registered_at) "
            "VALUES (73, 'legacy-run', 'efficientnet_b0', 'available', '{}', 41, '2026-01-01 00:00:00')"
        )
    engine.dispose()

    config = _config(monkeypatch, db_path)
    command.stamp(config, BASELINE)
    command.upgrade(config, "head")
    command.check(config)

    with sqlite3.connect(db_path) as connection:
        assert connection.execute(
            "SELECT id, run_id FROM model_registrations WHERE id = 73"
        ).fetchone() == (73, "legacy-run")
        assert _revision(db_path) == HEAD
